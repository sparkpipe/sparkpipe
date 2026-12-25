#include <math.h>
#include <stdio.h>
#include <string.h>

#include "inference/runner/device_layers.h"
#include "inference/runner/device_indexer.h"
#include "sparkpipe/spark_rope_plan.h"
#include "inference/runner/device_stage_runner.h"

#define DL_OK(call) do { if ( status == SPARK_STATUS_OK ) status = (call); } while ( 0 )

uint32_t SparkDeviceGatedDeltaQk(const SparkDeviceGatedDeltaShape *s) { return s->key_heads * s->key_dimension; }
uint32_t SparkDeviceGatedDeltaValues(const SparkDeviceGatedDeltaShape *s) { return s->value_heads * s->value_dimension; }
uint32_t SparkDeviceGatedDeltaChannels(const SparkDeviceGatedDeltaShape *s) { return 2u * SparkDeviceGatedDeltaQk(s) + SparkDeviceGatedDeltaValues(s); }
uint32_t SparkDeviceGatedDeltaMix(const SparkDeviceGatedDeltaShape *s) { return SparkDeviceGatedDeltaChannels(s) + SparkDeviceGatedDeltaValues(s); }
uint32_t SparkDeviceGatedDeltaGates(const SparkDeviceGatedDeltaShape *s) { return 2u * s->value_heads; }
uint64_t SparkDeviceGatedDeltaStateBytes(const SparkDeviceGatedDeltaShape *s) { return (uint64_t)s->value_heads * s->key_dimension * s->value_dimension * 4u; }
uint64_t SparkDeviceGatedDeltaWindowBytes(const SparkDeviceGatedDeltaShape *s) { return (uint64_t)SparkDeviceGatedDeltaChannels(s) * s->conv_taps * 2u; }
uint64_t SparkDeviceGatedDeltaKeepBytes(const SparkDeviceGatedDeltaShape *s, uint32_t rows, uint32_t layers)
{ return (uint64_t)layers * rows * (SparkDeviceGatedDeltaMix(s) + SparkDeviceGatedDeltaGates(s)) * 2u; }
uint64_t SparkDeviceGatedDeltaSnapshotBytes(const SparkDeviceGatedDeltaShape *s)
{ return (uint64_t)SPARK_DELTA_SNAPSHOT_MAX * s->value_heads * s->key_dimension * s->value_dimension * 4u; }
static SparkTensor GatedDeltaKeepSlab(const SparkDeviceStage *stage, const SparkDeviceGatedDeltaShape *shape, const SparkDeviceGatedDeltaScratch *scratch,
	uint32_t recurrent_layer, uint32_t gates)
{
	const uint64_t mix_bytes = (uint64_t)stage->verify_rows * SparkDeviceGatedDeltaMix(shape) * 2u;
	const uint64_t gate_bytes = (uint64_t)stage->verify_rows * SparkDeviceGatedDeltaGates(shape) * 2u;
	return SparkTensorSlice(scratch->keep,(uint64_t)recurrent_layer * (mix_bytes + gate_bytes) + (gates != 0u ? mix_bytes : 0u),gates != 0u ? gate_bytes : mix_bytes);
}
static SparkDeltaParams GatedDeltaParams(const SparkDeviceGatedDeltaShape *shape, uint32_t rows, const SparkOpsSequences *sequences)
{
	const uint32_t qk = SparkDeviceGatedDeltaQk(shape);
	return (SparkDeltaParams){ .rows = rows, .sequences = sequences->sequences, .key_heads = shape->key_heads, .value_heads = shape->value_heads,
		.key_dimension = shape->key_dimension, .value_dimension = shape->value_dimension, .mix_stride = SparkDeviceGatedDeltaMix(shape),
		.key_offset = qk, .value_offset = 2u * qk, .gate_stride = SparkDeviceGatedDeltaGates(shape), .decay_offset = shape->value_heads,
		.output_stride = SparkDeviceGatedDeltaValues(shape), .commit = sequences->commit, .epsilon = shape->epsilon, .tree = sequences->tree };
}
static SparkConvParams GatedDeltaConvParams(const SparkDeviceGatedDeltaShape *shape, const SparkOpsSequences *sequences)
{
	return (SparkConvParams){ .channels = SparkDeviceGatedDeltaChannels(shape), .row_stride = SparkDeviceGatedDeltaMix(shape),
		.sequences = sequences->sequences, .kernel_taps = shape->conv_taps, .commit = sequences->commit, .tree = sequences->tree };
}
SparkStatus SparkDeviceGatedDeltaBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceGatedDeltaShape *shape, SparkDeviceGatedDeltaWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden;
	SparkStatus status = SparkDeviceStageLayerWeight(stage,weights,layer,"gdn_qkvz",SparkDeviceGatedDeltaMix(shape),hidden,&bound->mix);
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"gdn_out",hidden,SparkDeviceGatedDeltaValues(shape),&bound->out));
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"gdn_ba",SparkDeviceGatedDeltaGates(shape),hidden,&bound->gates));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"gdn_conv","bf16",SparkDeviceGatedDeltaWindowBytes(shape),&bound->conv));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"gdn_a_log","f32",(uint64_t)shape->value_heads * 4u,&bound->log_scale));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"gdn_dt_bias","f32",(uint64_t)shape->value_heads * 4u,&bound->bias));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"gdn_norm","bf16",(uint64_t)shape->value_dimension * 2u,&bound->norm));
	return status;
}

SparkStatus SparkDeviceGatedDelta(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceGatedDeltaShape *shape,
	const SparkDeviceStepTensors *tensors, const SparkDeviceGatedDeltaWeights *weights, uint32_t recurrent_layer,
	const SparkDeviceGatedDeltaScratch *scratch, SparkTensor normed, SparkTensor output)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows, mix = SparkDeviceGatedDeltaMix(shape);
	const uint32_t gates = SparkDeviceGatedDeltaGates(shape), values = SparkDeviceGatedDeltaValues(shape);
	SparkOpsSequences sequences = tensors->sequences;
	if ( sequences.tree != 0u ) sequences.snapshots = scratch->snapshots;
	const SparkConvParams conv = GatedDeltaConvParams(shape,&sequences);
	const SparkDeltaParams delta = GatedDeltaParams(shape,rows,&sequences);
	const SparkGatedNormParams gate = { .rows = rows, .heads = shape->value_heads, .head_dimension = shape->value_dimension,
		.input_stride = values, .gate_stride = mix, .gate_offset = SparkDeviceGatedDeltaChannels(shape), .output_stride = values,
		.epsilon = shape->epsilon, .sigmoid_gate = shape->sigmoid_gate };
	SparkStatus status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->mix,scratch->mix,mix,rows,hidden,mix);
	DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gates,scratch->gates,gates,rows,hidden,gates));
	if ( tensors->sequences.commit == 0u )
	{
		DL_OK(SparkOpsGather(stage->ops,queue,scratch->mix,tensors->row_identity,GatedDeltaKeepSlab(stage,shape,scratch,recurrent_layer,0u),rows,mix,rows));
		DL_OK(SparkOpsGather(stage->ops,queue,scratch->gates,tensors->row_identity,GatedDeltaKeepSlab(stage,shape,scratch,recurrent_layer,1u),rows,gates,rows));
	}
	DL_OK(SparkOpsCausalConv(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_WINDOW_POOL,recurrent_layer),&sequences,
		sequences.tree != 0u ? GatedDeltaKeepSlab(stage,shape,scratch,recurrent_layer,0u) : scratch->mix,weights->conv,scratch->mix,&conv));
	DL_OK(SparkOpsGatedDelta(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_STATE_POOL,recurrent_layer),&sequences,
		scratch->mix,scratch->gates,weights->log_scale,weights->bias,scratch->delta,scratch->core,&delta));
	DL_OK(SparkOpsRmsNormGate(stage->ops,queue,scratch->core,scratch->mix,weights->norm,scratch->gated,&gate));
	DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->gated,values,&weights->out,output,hidden,rows,values,hidden));
	return status;
}

SparkStatus SparkDeviceGatedDeltaKeep(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceGatedDeltaShape *shape,
	const SparkDeviceKeepTensors *keep, const SparkDeviceGatedDeltaWeights *weights, uint32_t recurrent_layer, const SparkDeviceGatedDeltaScratch *scratch)
{
	const uint32_t mix = SparkDeviceGatedDeltaMix(shape), gates = SparkDeviceGatedDeltaGates(shape);
	const SparkConvParams conv = GatedDeltaConvParams(shape,&keep->sequences);
	const SparkDeltaParams delta = GatedDeltaParams(shape,keep->rows,&keep->sequences);
	SparkStatus status = SPARK_STATUS_OK;
	if ( keep->rows == 0u ) return SPARK_STATUS_OK;
	status = SparkOpsGather(stage->ops,queue,GatedDeltaKeepSlab(stage,shape,scratch,recurrent_layer,0u),keep->kept_rows,scratch->mix,keep->rows,mix,keep->frame_rows);
	DL_OK(SparkOpsGather(stage->ops,queue,GatedDeltaKeepSlab(stage,shape,scratch,recurrent_layer,1u),keep->kept_rows,scratch->gates,keep->rows,gates,keep->frame_rows));
	DL_OK(SparkOpsCausalConv(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_WINDOW_POOL,recurrent_layer),&keep->sequences,scratch->mix,weights->conv,scratch->mix,&conv));
	DL_OK(SparkOpsGatedDelta(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_STATE_POOL,recurrent_layer),&keep->sequences,scratch->mix,scratch->gates,weights->log_scale,weights->bias,scratch->delta,scratch->core,&delta));
	return status;
}

uint32_t SparkDeviceChannelDeltaWidth(const SparkDeviceChannelDeltaShape *s) { return s->heads * s->dimension; }
uint64_t SparkDeviceChannelDeltaStateBytes(const SparkDeviceChannelDeltaShape *s) { return (uint64_t)s->heads * s->dimension * s->dimension * 4u; }
uint64_t SparkDeviceChannelDeltaWindowBytes(const SparkDeviceChannelDeltaShape *s) { return (uint64_t)3u * SparkDeviceChannelDeltaWidth(s) * s->conv_taps * 2u; }
uint64_t SparkDeviceChannelDeltaKeepBytes(const SparkDeviceChannelDeltaShape *s, uint32_t rows, uint32_t layers)
{ return (uint64_t)layers * rows * (4u * SparkDeviceChannelDeltaWidth(s) + s->heads) * 2u; }
static SparkTensor ChannelDeltaKeepSlab(const SparkDeviceStage *stage, const SparkDeviceChannelDeltaShape *shape,
	const SparkDeviceChannelDeltaScratch *scratch, uint32_t recurrent_layer, uint32_t part)
{
	const uint64_t width = SparkDeviceChannelDeltaWidth(shape);
	const uint64_t qkv_b = (uint64_t)stage->verify_rows * 3u * width * 2u, dec_b = (uint64_t)stage->verify_rows * width * 2u;
	const uint64_t beta_b = (uint64_t)stage->verify_rows * shape->heads * 2u, base = (uint64_t)recurrent_layer * (qkv_b + dec_b + beta_b);
	return part == 0u ? SparkTensorSlice(scratch->keep,base,qkv_b) : part == 1u ? SparkTensorSlice(scratch->keep,base + qkv_b,dec_b) : SparkTensorSlice(scratch->keep,base + qkv_b + dec_b,beta_b);
}

static SparkConvParams ChannelDeltaConvParams(const SparkDeviceChannelDeltaShape *shape, const SparkOpsSequences *sequences)
{
	const uint32_t channels = 3u * SparkDeviceChannelDeltaWidth(shape);
	return((SparkConvParams){ .channels = channels, .row_stride = channels, .sequences = sequences->sequences, .kernel_taps = shape->conv_taps,
		.commit = sequences->commit, .weight_f32 = shape->conv_f32, .swish_once = shape->conv_swish_once });
}
static SparkDeltaParams ChannelDeltaParams(const SparkDeviceChannelDeltaShape *shape, uint32_t rows, const SparkOpsSequences *sequences)
{
	const uint32_t width = SparkDeviceChannelDeltaWidth(shape);
	return((SparkDeltaParams){ .rows = rows, .sequences = sequences->sequences, .key_heads = shape->heads, .value_heads = shape->heads,
		.key_dimension = shape->dimension, .value_dimension = shape->dimension, .mix_stride = 3u * width, .key_offset = width, .value_offset = 2u * width,
		.gate_stride = width, .beta_stride = shape->heads, .output_stride = width, .commit = sequences->commit,
		.epsilon = shape->l2_epsilon != 0.0f ? shape->l2_epsilon : shape->epsilon, .minimum_log_decay = shape->minimum_log_decay,
		.beta_mode = shape->beta_mode, .prenorm_epsilon = shape->prenorm_epsilon });
}
SparkStatus SparkDeviceChannelDeltaBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceChannelDeltaShape *shape, SparkDeviceChannelDeltaWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden, width = SparkDeviceChannelDeltaWidth(shape), source = shape->low_rank != 0u ? shape->low_rank : hidden;
	SparkStatus status = SparkDeviceStageLayerWeight(stage,weights,layer,"kda_qkv",3u * width,hidden,&bound->qkv);
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_beta",shape->heads,hidden,&bound->beta));
	if ( shape->low_rank != 0u ) DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_f_a",shape->low_rank,hidden,&bound->decay_down));
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_f",width,source,&bound->decay));
	if ( shape->low_rank != 0u && shape->gate_full_rank == 0u ) DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_g_a",shape->low_rank,hidden,&bound->gate_down));
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_g",width,shape->gate_full_rank != 0u ? hidden : source,&bound->gate));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"kda_conv",shape->conv_f32 != 0u ? "f32" : "bf16",3u * width * shape->conv_taps * (shape->conv_f32 != 0u ? 4u : 2u),&bound->conv));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"kda_a_log","f32",(uint64_t)shape->heads * 4u,&bound->log_scale));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"kda_dt_bias","f32",width * 4u,&bound->bias));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"kda_norm",shape->norm_f32 != 0u ? "f32" : "bf16",(uint64_t)shape->dimension * (shape->norm_f32 != 0u ? 4u : 2u),&bound->norm));
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,"kda_out",hidden,width,&bound->out));
	return status;
}
static SparkStatus LinearOut(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor x, uint32_t x_stride, const SparkDeviceWeight *w, SparkTensor y,
	uint32_t y_stride, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension, uint32_t output_f32)
{
	if ( output_f32 == 0u )
		return SparkDeviceLinearWeight(stage,queue,x,x_stride,w,y,y_stride,rows,input_dimension,output_dimension);
	if ( w->scale.bytes != 0u )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"an FP32 partial needs a BF16 projection");
	const SparkGemvParams params = { .rows = rows, .input_dimension = input_dimension, .output_dimension = output_dimension,
		.input_stride = x_stride, .output_stride = y_stride, .projection = stage->shape->projection, .row_exact = stage->step_exact, .output_f32 = 1u };
	return SparkOpsLinear(stage->ops,queue,x,w->values,y,&params);
}
SparkStatus SparkDeviceChannelDelta(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceChannelDeltaShape *shape,
	const SparkDeviceStepTensors *tensors, const SparkDeviceChannelDeltaWeights *weights, uint32_t recurrent_layer,
	const SparkDeviceChannelDeltaScratch *scratch, SparkTensor normed, SparkTensor output)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows, width = SparkDeviceChannelDeltaWidth(shape), channels = 3u * width;
	const SparkConvParams conv = ChannelDeltaConvParams(shape,&tensors->sequences);
	const SparkDeltaParams delta = ChannelDeltaParams(shape,rows,&tensors->sequences);
	const SparkGatedNormParams gate = { .rows = rows, .heads = shape->heads, .head_dimension = shape->dimension,
		.input_stride = width, .gate_stride = width, .output_stride = width, .epsilon = shape->epsilon, .sigmoid_gate = 1u,
		.weight_f32 = shape->norm_f32, .round_norm = shape->norm_round, .round_once = shape->norm_round_once };
	SparkStatus status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->qkv,scratch->qkv,channels,rows,hidden,channels);
	DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->beta,scratch->beta,shape->heads,rows,hidden,shape->heads));
	if ( shape->low_rank != 0u )
	{
		DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->decay_down,scratch->low,shape->low_rank,rows,hidden,shape->low_rank));
		DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->low,shape->low_rank,&weights->decay,scratch->decay,width,rows,shape->low_rank,width));
		if ( shape->gate_full_rank != 0u )
			DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gate,scratch->gate,width,rows,hidden,width));
		else
		{
			DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gate_down,scratch->low,shape->low_rank,rows,hidden,shape->low_rank));
			DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->low,shape->low_rank,&weights->gate,scratch->gate,width,rows,shape->low_rank,width));
		}
	}
	else
	{
		DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->decay,scratch->decay,width,rows,hidden,width));
		DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gate,scratch->gate,width,rows,hidden,width));
	}
	if ( tensors->sequences.commit == 0u && scratch->keep.bytes != 0u )
	{
		DL_OK(SparkOpsGather(stage->ops,queue,scratch->qkv,tensors->row_identity,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,0u),rows,channels,rows));
		DL_OK(SparkOpsGather(stage->ops,queue,scratch->decay,tensors->row_identity,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,1u),rows,width,rows));
		DL_OK(SparkOpsGather(stage->ops,queue,scratch->beta,tensors->row_identity,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,2u),rows,shape->heads,rows));
	}
	DL_OK(SparkOpsCausalConv(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_WINDOW_POOL,recurrent_layer),&tensors->sequences,scratch->qkv,weights->conv,scratch->qkv,&conv));
	DL_OK(SparkOpsChannelDelta(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_STATE_POOL,recurrent_layer),&tensors->sequences,scratch->qkv,scratch->decay,scratch->beta,weights->log_scale,weights->bias,scratch->delta,scratch->core,&delta));
	DL_OK(SparkOpsRmsNormGate(stage->ops,queue,scratch->core,scratch->gate,weights->norm,scratch->gated,&gate));
	DL_OK(LinearOut(stage,queue,scratch->gated,width,&weights->out,output,hidden,rows,width,hidden,shape->output_f32));
	return status;
}
SparkStatus SparkDeviceChannelDeltaKeep(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceChannelDeltaShape *shape,
	const SparkDeviceKeepTensors *keep, const SparkDeviceChannelDeltaWeights *weights, uint32_t recurrent_layer,
	const SparkDeviceChannelDeltaScratch *scratch)
{
	const uint32_t width = SparkDeviceChannelDeltaWidth(shape), channels = 3u * width;
	const SparkConvParams conv = ChannelDeltaConvParams(shape,&keep->sequences);
	const SparkDeltaParams delta = ChannelDeltaParams(shape,keep->rows,&keep->sequences);
	SparkStatus status;
	if ( keep->rows == 0u ) return SPARK_STATUS_OK;
	status = SparkOpsGather(stage->ops,queue,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,0u),keep->kept_rows,scratch->qkv,keep->rows,channels,keep->frame_rows);
	DL_OK(SparkOpsGather(stage->ops,queue,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,1u),keep->kept_rows,scratch->decay,keep->rows,width,keep->frame_rows));
	DL_OK(SparkOpsGather(stage->ops,queue,ChannelDeltaKeepSlab(stage,shape,scratch,recurrent_layer,2u),keep->kept_rows,scratch->beta,keep->rows,shape->heads,keep->frame_rows));
	DL_OK(SparkOpsCausalConv(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_WINDOW_POOL,recurrent_layer),&keep->sequences,scratch->qkv,weights->conv,scratch->qkv,&conv));
	DL_OK(SparkOpsChannelDelta(stage->ops,queue,SparkDeviceStageRecurrent(stage,SPARK_DEVICE_GATED_DELTA_STATE_POOL,recurrent_layer),&keep->sequences,scratch->qkv,scratch->decay,scratch->beta,weights->log_scale,weights->bias,scratch->delta,scratch->core,&delta));
	return status;
}
static uint32_t AttentionValueDimension(const SparkDeviceAttentionShape *s) { return s->value_dimension != 0u ? s->value_dimension : s->head_dimension; }
uint32_t SparkDeviceAttentionQueryWidth(const SparkDeviceAttentionShape *s) { return s->heads * s->head_dimension; }
uint32_t SparkDeviceAttentionKvWidth(const SparkDeviceAttentionShape *s) { return s->kv_heads * s->head_dimension; }
uint32_t SparkDeviceAttentionValueWidth(const SparkDeviceAttentionShape *s) { return s->kv_heads * AttentionValueDimension(s); }
uint32_t SparkDeviceAttentionOutputWidth(const SparkDeviceAttentionShape *s) { return s->heads * AttentionValueDimension(s); }
uint32_t SparkDeviceAttentionHeadGateRows(const SparkDeviceAttentionShape *s, uint32_t degree) { const uint32_t local = s->heads / degree; return local + (local & 1u); }
static uint32_t AttentionKeyOffset(const SparkDeviceAttentionShape *s) { return (s->output_gate != 0u && s->gate_projection == 0u ? 2u : 1u) * SparkDeviceAttentionQueryWidth(s); }
static uint32_t AttentionValueOffset(const SparkDeviceAttentionShape *s) { return AttentionKeyOffset(s) + (s->key_is_value != 0u ? 0u : SparkDeviceAttentionKvWidth(s)); }
uint32_t SparkDeviceAttentionFusedWidth(const SparkDeviceAttentionShape *s)
{ return AttentionKeyOffset(s) + SparkDeviceAttentionKvWidth(s) + (s->key_is_value != 0u ? 0u : SparkDeviceAttentionValueWidth(s)); }
static void AttentionRopeParams(const SparkDeviceAttentionShape *shape, SparkHeadRopeParams *params, uint32_t heads, uint32_t head_dimension,
	uint32_t input_offset, uint32_t head_stride, uint32_t rotate, uint32_t weighted, uint32_t plain, float multiply)
{
	const uint32_t pairs = shape->rope_pairs != 0u ? shape->rope_pairs : shape->rope_dimension / 2u;
	uint32_t pair;
	*params = (SparkHeadRopeParams){ .heads = heads, .head_dimension = head_dimension, .input_stride = SparkDeviceAttentionFusedWidth(shape),
		.input_offset = input_offset, .input_head_stride = head_stride, .output_stride = heads * head_dimension, .plain = plain,
		.rope_dimension = rotate != 0u ? shape->rope_dimension : 0u, .epsilon = shape->epsilon, .has_weight = weighted,
		.round_first = shape->norm_round_first, .rope_rounding = shape->rope_rounding, .multiply = multiply,
		.scale = shape->rope_scale != 0.0f ? shape->rope_scale : 1.0f };
	for ( pair = 0u; rotate != 0u && pair < pairs && pair < SPARK_KERNEL_ROPE_PAIRS; pair++ )
		params->inverse_frequency[pair] = (float)(1.0 / pow(shape->rope_theta,(double)(2u * pair) / (double)shape->rope_dimension));
	if ( rotate != 0u && shape->yarn_factor > 1.0f )
	{
		const SparkRopePlanDomain yarn = { (float)shape->rope_theta, shape->yarn_factor, shape->yarn_original, shape->yarn_beta_fast, shape->yarn_beta_slow, params->scale, shape->rope_dimension };
		memset(params->inverse_frequency,0,sizeof(params->inverse_frequency));
		SparkRopePlanBuildYarnInvFrequency(&yarn,params->inverse_frequency);
	}
}
void SparkDeviceAttentionRopePrepare(const SparkDeviceAttentionShape *shape, SparkDeviceAttentionRope *rope)
{
	const uint32_t query_head_stride = (shape->output_gate != 0u && shape->gate_projection == 0u ? 2u : 1u) * shape->head_dimension;
	const uint32_t weighted = shape->qk_weightless != 0u || shape->qk_plain != 0u ? 0u : 1u, values = AttentionValueDimension(shape);
	AttentionRopeParams(shape,&rope->query,shape->heads,shape->head_dimension,0u,query_head_stride,1u,weighted,shape->qk_plain,shape->query_multiply);
	AttentionRopeParams(shape,&rope->key,shape->kv_heads,shape->head_dimension,AttentionKeyOffset(shape),shape->head_dimension,1u,weighted,shape->qk_plain,0.0f);
	AttentionRopeParams(shape,&rope->value,shape->kv_heads,values,AttentionValueOffset(shape),values,0u,0u,shape->value_norm != 0u ? 0u : 1u,shape->value_scale);
}

SparkStatus SparkDeviceAttentionBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceAttentionShape *shape, SparkDeviceAttentionWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden;
	const uint32_t pairs = shape->rope_pairs != 0u ? shape->rope_pairs : shape->rope_dimension / 2u, degree = stage->tp_degree;
	const char *prefix = shape->tensor_prefix != 0 ? shape->tensor_prefix : "attn";
	char qkv[48], out[48], gate[48], q_norm[48], k_norm[48];
	SparkStatus status;
	if ( shape->rope_dimension % 2u != 0u || shape->rope_dimension > shape->head_dimension || pairs > shape->rope_dimension / 2u ||
		pairs > SPARK_KERNEL_ROPE_PAIRS || (shape->key_is_value != 0u && (shape->value_norm == 0u || shape->value_dimension != 0u)) ||
		(uint64_t)shape->kv_heads * (shape->head_dimension + AttentionValueDimension(shape)) > (uint64_t)2u * stage->shape->kv_heads * stage->shape->kv_head_dimension )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,
			"device attention needs an even rotary span within the head and the kernel's table, a normed value when keys are values, and a KV slot within the stage's"));
	if ( SparkDeviceAttentionFusedWidth(shape) % degree != 0u || shape->heads % degree != 0u )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"device attention splits the fused projection rows and whole heads evenly over the ranks");
	snprintf(qkv,sizeof(qkv),"%s_qkv",prefix); snprintf(out,sizeof(out),"%s_out",prefix); snprintf(gate,sizeof(gate),"%s_gate",prefix);
	snprintf(q_norm,sizeof(q_norm),"%s_q_norm",prefix); snprintf(k_norm,sizeof(k_norm),"%s_k_norm",prefix);
	status = SparkDeviceStageLayerWeight(stage,weights,layer,qkv,SparkDeviceAttentionFusedWidth(shape) / degree,hidden,&bound->qkv);
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,out,hidden,SparkDeviceAttentionOutputWidth(shape) / degree,&bound->out));
	if ( shape->gate_projection != 0u ) DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,gate,SparkDeviceAttentionQueryWidth(shape) / degree,hidden,&bound->gate));
	if ( shape->head_gate != 0u ) DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,gate,SparkDeviceAttentionHeadGateRows(shape,degree),hidden,&bound->gate));
	if ( shape->qk_weightless == 0u && shape->qk_plain == 0u ) {
		char kq[64]; SparkNamedPackEntry e; snprintf(kq,sizeof(kq),"layers.%u.%s",layer,q_norm); const int32_t fb = SparkNamedPackEntryLoad(&stage->pack,kq,&e) != SPARK_STATUS_OK;
		DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,fb ? "q_norm" : q_norm,"f32",(uint64_t)shape->head_dimension * 4u,&bound->q_norm));
		DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,fb ? "k_norm" : k_norm,"f32",(uint64_t)shape->head_dimension * 4u,&bound->k_norm));
	}
	if ( shape->sinks != 0u ) DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"sinks","f32",(uint64_t)shape->heads * 4u,&bound->sinks));
	DL_OK(SparkDeviceStageNoteKvRead(stage,shape->window,((uint64_t)SparkDeviceAttentionKvWidth(shape) + SparkDeviceAttentionValueWidth(shape)) * sizeof(uint16_t)));
	return status;
}

static SparkStatus AttentionPostGate(SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkDeviceAttentionShape *shape, const SparkDeviceAttentionWeights *weights,
	const SparkDeviceAttentionScratch *scratch, const SparkAttentionParams *a, SparkTensor normed, SparkTensor g_in)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( weights->gate_bias.bytes != 0u && shape->output_gate != 0u )
	{
		const uint32_t act = shape->output_gate == SPARK_ATTENTION_GATE_SIGMOID_BF16 ? SPARK_HEAD_GATE_SIGMOID_BF16 : SPARK_HEAD_GATE_SIGMOID;
		const SparkHeadGateParams bg = { .rows = a->rows, .heads = a->heads, .head_dimension = AttentionValueDimension(shape),
			.gate_stride = a->gate_stride, .gate_head_stride = a->gate_head_stride, .gate_offset = a->gate_offset, .activation = act };
		status = SparkOpsHeadGateBiased(stage->ops, queue, scratch->gated, g_in, &weights->gate_bias, &bg);
	}
	if ( status == SPARK_STATUS_OK && shape->head_gate != 0u )
	{
		const uint32_t gr = SparkDeviceAttentionHeadGateRows(shape, stage->tp_degree);
		const SparkHeadGateParams hg = { .rows = a->rows, .heads = a->heads, .head_dimension = AttentionValueDimension(shape), .gate_stride = gr };
		status = SparkDeviceLinearWeight(stage, queue, normed, stage->shape->hidden, &weights->gate, scratch->gate, gr, a->rows, stage->shape->hidden, gr);
		DL_OK(SparkOpsHeadGate(stage->ops, queue, scratch->gated, scratch->gate, &hg));
	}
	return status;
}
static SparkStatus AttentionSelected(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceAttentionShape *shape,
	const SparkDeviceAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceAttentionScratch *scratch, const SparkDeviceAttentionSelection *selection, SparkTensor normed, SparkTensor output)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows, fused = SparkDeviceAttentionFusedWidth(shape);
	const uint32_t q = SparkDeviceAttentionQueryWidth(shape), kv = SparkDeviceAttentionKvWidth(shape), values = SparkDeviceAttentionValueWidth(shape);
	const uint32_t separate_value = shape->value_norm != 0u || shape->value_scale != 0.0f ? 1u : 0u, degree = stage->tp_degree;
	const uint32_t heads_out = SparkDeviceAttentionOutputWidth(shape) / degree, local_heads = shape->heads / degree, first_head = stage->tp_rank * local_heads;
	const uint32_t gate_width = shape->gate_projection != 0u ? q / degree : 0u;
	SparkOpsPaged paged = SparkDeviceStagePaged(stage,tensors,kv_layer);
	SparkHeadRopeParams query = rope->query, key = rope->key, value = rope->value;
	SparkTensor sinks = weights->sinks;
	SparkStatus status;
	if ( degree > 1u )
	{
		status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->qkv,scratch->qkv_local,fused / degree,rows,hidden,fused / degree);
		DL_OK(SparkDeviceStageGatherRows(stage,queue,scratch->qkv_local,scratch->qkv_gathered,scratch->qkv,rows,fused / degree));
	}
	else
		status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->qkv,scratch->qkv,fused,rows,hidden,fused);
	if ( shape->gate_projection != 0u ) DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gate,scratch->gate,gate_width,rows,hidden,gate_width));
	paged.kv_heads = shape->kv_heads;
	query.rows = key.rows = value.rows = rows;
	DL_OK(SparkOpsHeadRmsNormRope(stage->ops,queue,scratch->qkv,weights->q_norm,tensors->positions,scratch->query,&query));
	DL_OK(SparkOpsHeadRmsNormRope(stage->ops,queue,scratch->qkv,weights->k_norm,tensors->positions,scratch->key,&key));
	if ( separate_value != 0u ) DL_OK(SparkOpsHeadRmsNormRope(stage->ops,queue,scratch->qkv,weights->k_norm,tensors->positions,scratch->value,&value));
	const SparkKvParams store = { .rows = rows, .kv_heads = shape->kv_heads, .head_dimension = shape->head_dimension, .value_dimension = shape->value_dimension,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = stage->pages_per_sequence, .key_stride = kv,
		.value_stride = separate_value != 0u ? values : fused, .value_offset = separate_value != 0u ? 0u : AttentionValueOffset(shape), .pool_pages = stage->pool_pages };
	DL_OK(SparkOpsKvStore(stage->ops,queue,&paged,scratch->key,separate_value != 0u ? scratch->value : scratch->qkv,&store));
	const uint32_t gate_head_stride = (shape->gate_projection != 0u ? 1u : 2u) * shape->head_dimension;
	const SparkAttentionParams attention = { .rows = rows, .heads = local_heads, .first_head = first_head, .group = shape->heads / shape->kv_heads,
		.kv_heads = shape->kv_heads, .head_dimension = shape->head_dimension, .value_dimension = shape->value_dimension, .has_sinks = shape->sinks,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = stage->pages_per_sequence, .pool_pages = stage->pool_pages, .query_stride = q,
		.gate_stride = shape->gate_projection != 0u ? gate_width : fused, .gate_head_stride = gate_head_stride,
		.gate_offset = shape->gate_projection != 0u ? 0u : shape->head_dimension + first_head * gate_head_stride, .output_stride = heads_out,
		.scale = shape->scale, .row_exact = stage->step_exact, .window = shape->window, .output_gate = weights->gate_bias.bytes != 0u ? 0u : shape->output_gate };
	if ( shape->sinks != 0u )
		sinks = SparkTensorSlice(weights->sinks,(uint64_t)first_head * 4u,(uint64_t)local_heads * 4u);
	const SparkTensor q_slice = SparkTensorSlice(scratch->query,(uint64_t)first_head * shape->head_dimension * 2u,
		scratch->query.bytes - (uint64_t)first_head * shape->head_dimension * 2u);
	const SparkTensor g_in = shape->gate_projection != 0u ? scratch->gate : scratch->qkv;
	if ( selection != 0 )
		DL_OK(SparkIndexerAttention(stage->ops,queue,&paged,q_slice,g_in,shape->sinks != 0u ? &sinks : 0,selection->selected,selection->topk,selection->key_ratio,scratch->records,scratch->gated,&attention));
	else
		DL_OK(SparkOpsAttention(stage->ops,queue,&paged,q_slice,g_in,shape->sinks != 0u ? &sinks : 0,scratch->records,scratch->gated,&attention,tensors->host_positions,tensors->host_sequence_of_row));
	DL_OK(AttentionPostGate(stage,queue,shape,weights,scratch,&attention,normed,g_in));
	DL_OK(LinearOut(stage,queue,scratch->gated,heads_out,&weights->out,output,hidden,rows,heads_out,hidden,shape->output_f32));
	return status;
}
SparkStatus SparkDeviceAttention(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceAttentionShape *shape,
	const SparkDeviceAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceAttentionScratch *scratch, SparkTensor normed, SparkTensor output)
{ return AttentionSelected(stage,queue,shape,rope,tensors,weights,kv_layer,scratch,0,normed,output); }
SparkStatus SparkDeviceAttentionSelected(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceAttentionShape *shape,
	const SparkDeviceAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceAttentionScratch *scratch, const SparkDeviceAttentionSelection *selection, SparkTensor normed, SparkTensor output)
{
	if ( selection == 0 || selection->topk == 0u || selection->topk > SPARK_INDEXER_MAX_TOPK + SPARK_INDEXER_MAX_RATIO || selection->key_ratio == 0u || shape->window != 0u )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"selected-key attention needs a selection of at most the indexer's keys in blocks of at least one key, and no sliding window");
	return AttentionSelected(stage,queue,shape,rope,tensors,weights,kv_layer,scratch,selection,normed,output);
}
uint32_t SparkDeviceLatentAttentionSlot(const SparkDeviceLatentAttentionShape *shape) { return shape->latent + shape->rope; }
static void LatentRopeParams(const SparkDeviceLatentAttentionShape *shape, SparkHeadRopeParams *params, uint32_t heads, uint32_t input_stride,
	uint32_t input_offset, uint32_t input_head_stride, uint32_t output_stride, uint32_t output_head_stride)
{
	uint32_t pair;
	*params = (SparkHeadRopeParams){ .heads = heads, .head_dimension = shape->rope, .input_stride = input_stride, .input_offset = input_offset,
		.input_head_stride = input_head_stride, .output_stride = output_stride, .output_head_stride = output_head_stride, .rope_dimension = shape->rope,
		.plain = 1u, .interleaved = shape->rope_half != 0u ? 0u : 1u, .rope_rounding = shape->rope_rounding, .scale = 1.0f };
	if ( shape->rope_unrotated != 0u ) return;
	if ( shape->rope_factor > 0.0f && shape->rope / 2u <= SPARK_KERNEL_ROPE_PAIRS )
	{
		SparkRopeYarnRampTable(params->inverse_frequency,shape->rope,(float)shape->rope_theta,shape->rope_factor,shape->rope_beta_fast,shape->rope_beta_slow,shape->rope_original);
		return;
	}
	for ( pair = 0u; pair < shape->rope / 2u && pair < SPARK_KERNEL_ROPE_PAIRS; pair++ )
		params->inverse_frequency[pair] = (float)(1.0 / pow(shape->rope_theta,(double)(2u * pair) / (double)shape->rope));
}

void SparkDeviceLatentAttentionRopePrepare(const SparkDeviceLatentAttentionShape *shape, uint32_t local_heads, SparkDeviceLatentAttentionRope *rope)
{
	const uint32_t qhead = shape->nope + shape->rope + shape->query_gate, slot = SparkDeviceLatentAttentionSlot(shape);
	LatentRopeParams(shape,&rope->query,local_heads,local_heads * qhead,shape->nope,qhead,local_heads * slot,slot);
	LatentRopeParams(shape,&rope->key,1u,slot,shape->latent,shape->rope,slot,shape->rope);
}

static const char *LatentName(char *name, size_t bytes, const SparkDeviceLatentAttentionShape *shape, const char *suffix)
{
	snprintf(name,bytes,"%s%s",shape->tensor_prefix != 0 ? shape->tensor_prefix : "mla_",suffix);
	return name;
}

SparkStatus SparkDeviceLatentAttentionBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceLatentAttentionShape *shape, SparkDeviceLatentAttentionWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden, slot = SparkDeviceLatentAttentionSlot(shape), qhead = shape->nope + shape->rope + shape->query_gate;
	const uint64_t query_input = shape->query_concat != 0u ? 2u * (uint64_t)shape->query_lora : shape->query_lora;
	const uint32_t degree = stage->tp_degree, heads = shape->heads / degree;
	const uint64_t gate_rows = shape->head_gate == SPARK_LATENT_GATE_ELEMENT ? (uint64_t)heads * shape->value_dimension : heads;
	const uint32_t signals = shape->differential != 0u ? heads / shape->differential * (shape->differential - 1u) : heads;
	char name[48];
	SparkStatus status = SPARK_STATUS_OK;
	if ( shape->differential != 0u && (shape->differential < 2u || heads % shape->differential != 0u || shape->query_lora == 0u || shape->query_concat != 0u || shape->head_gate != 0u || shape->query_gate != 0u) )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"device differential latent attention needs whole signal-and-noise groups per rank and a query LoRA for its gate, with no other gate");
	if ( shape->heads % degree != 0u || shape->rope % 2u != 0u || shape->rope / 2u > SPARK_KERNEL_ROPE_PAIRS ||
		slot != (shape->rope != 0u ? SPARK_OPS_ATTENTION_LATENT_KEY_DIM : SPARK_OPS_ATTENTION_WIDE_HEAD_DIM) ||
		shape->latent != SPARK_OPS_ATTENTION_LATENT_VALUE_DIM || slot + shape->latent > (uint64_t)2u * stage->shape->kv_heads * stage->shape->kv_head_dimension ||
		(shape->query_concat != 0u && shape->query_lora == 0u) || (shape->query_gate != 0u && (shape->query_gate != shape->value_dimension || shape->head_gate != 0u)) )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,
			"device latent attention needs whole heads per rank, an even rotary span, a 512-wide latent with the kernel's 576-wide slot (or none rope-free), "
			"a KV slot within the stage's, a query LoRA for the concatenated query input and a query gate as wide as the values"));
#define LNAME(s) LatentName(name,sizeof(name),shape,(s))
	const char *nt = shape->norm_bf16 != 0u ? "bf16" : "f32";
	const uint64_t nb = shape->norm_bf16 != 0u ? 2u : 4u;
	if ( shape->query_lora != 0u )
	{
		DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("q_a"),shape->query_lora,hidden,&bound->query_down));
		DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,LNAME(shape->norm_a_name != 0u ? "q_a_norm" : "q_norm"),nt,(uint64_t)shape->query_lora * nb,&bound->query_norm));
		DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("q_b"),(uint64_t)heads * qhead,query_input,&bound->query));
	}
	else
		DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("q"),(uint64_t)heads * qhead,hidden,&bound->query));
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("kv_a"),slot,hidden,&bound->kv));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,LNAME(shape->norm_a_name != 0u ? "kv_a_norm" : "kv_norm"),nt,(uint64_t)shape->latent * nb,&bound->kv_norm));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,LNAME("uk"),"bf16",(uint64_t)heads * shape->latent * shape->nope * 2u,&bound->key_up));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,LNAME("uv"),"bf16",(uint64_t)heads * shape->value_dimension * shape->latent * 2u,&bound->value_up));
	if ( shape->head_gate != 0u ) DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("gate"),gate_rows,hidden,&bound->gate));
	if ( shape->differential != 0u )
	{
		DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("gate"),(uint64_t)signals * shape->value_dimension,shape->query_lora,&bound->gate));
		DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("lambda"),(uint64_t)shape->heads / shape->differential * (shape->differential - 1u),hidden,&bound->lambda));
	}
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,LNAME("out"),hidden,(uint64_t)signals * shape->value_dimension,&bound->out));
	if ( shape->sinks != 0u ) DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,LNAME("sinks"),"f32",(uint64_t)shape->heads * 4u,&bound->sinks));
#undef LNAME
	DL_OK(SparkDeviceStageNoteKvRead(stage,shape->window,(slot + shape->latent) * 2u));
	return status;
}
static SparkStatus LatentHeads(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor input, uint32_t input_head_stride, uint32_t input_offset,
	SparkTensor weight, SparkTensor output, uint32_t output_head_stride, uint32_t heads, uint32_t rows, uint32_t in, uint32_t out)
{
	const uint64_t weight_bytes = (uint64_t)in * out * 2u;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t head;
	for ( head = 0u; status == SPARK_STATUS_OK && head < heads; head++ )
	{
		const uint64_t input_at = ((uint64_t)head * input_head_stride + input_offset) * 2u, output_at = (uint64_t)head * output_head_stride * 2u;
		status = SparkDeviceLinear(stage,queue,SparkTensorSlice(input,input_at,input.bytes - input_at),heads * input_head_stride,
			SparkTensorSlice(weight,(uint64_t)head * weight_bytes,weight_bytes),SparkTensorSlice(output,output_at,output.bytes - output_at),
			heads * output_head_stride,rows,in,out);
	}
	return status;
}

static SparkStatus LatentPosScale(SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkDeviceLatentAttentionWeights *weights, const SparkDeviceStepTensors *tensors,
	SparkTensor query, uint32_t rows, uint32_t heads, uint32_t qhead)
{
	if ( weights->query_pos_scale.bytes == 0u ) return SPARK_STATUS_OK;
	const SparkPosHeadScaleParams sp = { .rows = rows, .heads = heads, .head_dimension = qhead, .row_stride = heads * qhead };
	return SparkOpsHeadScale(stage->ops, queue, query, weights->query_pos_scale,
		weights->query_pos_bias.bytes != 0u ? &weights->query_pos_bias : 0, tensors->positions, &sp);
}
static SparkStatus LatentKvStore(SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkDeviceLatentAttentionShape *shape, const SparkDeviceStepTensors *tensors,
	const SparkDeviceLatentAttentionWeights *weights, const SparkDeviceLatentAttentionScratch *scratch,
	SparkHeadRopeParams *key, SparkOpsPaged *paged, uint32_t rows, uint32_t slot)
{
	const SparkNormParams kvn = { .rows = rows, .dimension = shape->latent, .input_stride = slot, .output_stride = slot,
		.epsilon = shape->epsilon, .round_first = stage->shape->norm_round_first };
	SparkStatus status = shape->norm_bf16 != 0u ? SparkOpsRmsNormBf16(stage->ops,queue,scratch->kv,weights->kv_norm,scratch->kv,&kvn) :
		SparkOpsRmsNormResidual(stage->ops,queue,scratch->kv,0,weights->kv_norm,scratch->kv,&kvn);
	if ( shape->rope != 0u )
		DL_OK(SparkOpsHeadRmsNormRope(stage->ops,queue,scratch->kv,scratch->kv,tensors->positions,
			SparkTensorSlice(scratch->kv,(uint64_t)shape->latent * 2u,scratch->kv.bytes - (uint64_t)shape->latent * 2u),key));
	paged->kv_heads = 1u;
	const SparkKvParams store = { .rows = rows, .kv_heads = 1u, .head_dimension = slot, .value_dimension = shape->latent,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = stage->pages_per_sequence,
		.key_stride = slot, .value_stride = slot, .pool_pages = stage->pool_pages };
	DL_OK(SparkOpsKvStore(stage->ops,queue,paged,scratch->kv,scratch->kv,&store));
	return status;
}
SparkStatus SparkDeviceLatentAttentionProject(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceLatentAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceLatentAttentionScratch *scratch, SparkTensor normed)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows, degree = stage->tp_degree, heads = shape->heads / degree;
	const uint32_t qk = shape->nope + shape->rope, slot = SparkDeviceLatentAttentionSlot(shape), values = heads * shape->value_dimension;
	const uint32_t qhead = qk + shape->query_gate, query_input = shape->query_concat != 0u ? 2u * shape->query_lora : shape->query_lora;
	const uint32_t gate_width = shape->head_gate == SPARK_LATENT_GATE_ELEMENT ? values : heads;
	const uint32_t groups = shape->differential != 0u ? heads / shape->differential : 0u, signal = shape->differential != 0u ? shape->differential - 1u : 0u;
	const uint32_t lambdas = shape->differential != 0u ? shape->heads / shape->differential * signal : 0u, signals = groups * signal;
	const uint32_t out_width = shape->differential != 0u ? signals * shape->value_dimension : values;
	SparkOpsPaged paged = SparkDeviceStagePaged(stage,tensors,kv_layer);
	SparkHeadRopeParams query = rope->query, key = rope->key;
	SparkStatus status = SPARK_STATUS_OK;
	if ( shape->query_lora != 0u )
	{
		const uint64_t raw_at = shape->query_concat != 0u ? (uint64_t)shape->query_lora * 2u : 0u;
		const SparkTensor raw = SparkTensorSlice(scratch->query_lora,raw_at,scratch->query_lora.bytes - raw_at);
		const SparkNormParams qn = { .rows = rows, .dimension = shape->query_lora, .input_stride = query_input, .output_stride = query_input,
			.epsilon = shape->epsilon, .round_first = shape->query_norm_once != 0u ? 0u : stage->shape->norm_round_first };
		status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->query_down,raw,query_input,rows,hidden,shape->query_lora);
		DL_OK(shape->norm_bf16 != 0u ? SparkOpsRmsNormBf16(stage->ops,queue,raw,weights->query_norm,scratch->query_lora,&qn) :
			SparkOpsRmsNormResidual(stage->ops,queue,raw,0,weights->query_norm,scratch->query_lora,&qn));
		DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->query_lora,query_input,&weights->query,scratch->query,heads * qhead,rows,query_input,heads * qhead));
	}
	else
		status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->query,scratch->query,heads * qhead,rows,hidden,heads * qhead);
	DL_OK(LatentPosScale(stage,queue,weights,tensors,scratch->query,rows,heads,qhead));
	if ( weights->kv.values.bytes != 0u )
		DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->kv,scratch->kv,slot,rows,hidden,slot));
	if ( shape->head_gate != 0u )
	{
		const uint32_t gdim = shape->gate_query_lora != 0u ? query_input : hidden;
		DL_OK(SparkDeviceLinearWeight(stage,queue,shape->gate_query_lora != 0u ? scratch->query_lora : normed,
			gdim,&weights->gate,scratch->gate,gate_width,rows,gdim,gate_width));
	}
	if ( shape->differential != 0u )
	{
		DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->query_lora,query_input,&weights->gate,scratch->gate,out_width,rows,shape->query_lora,out_width));
		DL_OK(SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->lambda,scratch->lambda,lambdas,rows,hidden,lambdas));
	}
	DL_OK(LatentHeads(stage,queue,scratch->query,qhead,0u,weights->key_up,scratch->packed,slot,heads,rows,shape->nope,shape->latent));
	query.rows = key.rows = rows;
	if ( shape->rope != 0u )
		DL_OK(SparkOpsHeadRmsNormRope(stage->ops,queue,scratch->query,scratch->query,tensors->positions,
			SparkTensorSlice(scratch->packed,(uint64_t)shape->latent * 2u,scratch->packed.bytes - (uint64_t)shape->latent * 2u),&query));
	if ( weights->kv.values.bytes != 0u )
		DL_OK(LatentKvStore(stage,queue,shape,tensors,weights,scratch,&key,&paged,rows,slot));
	return status;
}

void SparkDeviceLatentAttentionParams(const SparkDeviceStage *stage, const SparkDeviceLatentAttentionShape *shape, uint32_t rows, SparkAttentionParams *attention)
{
	const uint32_t heads = shape->heads / stage->tp_degree, slot = SparkDeviceLatentAttentionSlot(shape);
	*attention = (SparkAttentionParams){ .rows = rows, .heads = heads, .first_head = stage->tp_rank * heads, .group = shape->heads, .kv_heads = 1u,
		.head_dimension = slot, .value_dimension = shape->latent, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.pages_per_sequence = stage->pages_per_sequence, .pool_pages = stage->pool_pages, .query_stride = heads * slot,
		.output_stride = heads * shape->latent, .scale = shape->scale, .row_exact = stage->step_exact, .has_sinks = shape->sinks, .window = shape->window };
}

typedef struct LatentRun { SparkOpsPaged paged; SparkTensor query, output, sinks; SparkAttentionParams attention; } LatentRun;

static SparkStatus LatentRunPrepare(SparkDeviceStage *stage, const SparkDeviceLatentAttentionShape *shape, const SparkDeviceStepTensors *tensors,
	const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer, const SparkDeviceLatentAttentionScratch *scratch, uint32_t first_row, uint32_t rows, LatentRun *run)
{
	const uint32_t heads = shape->heads / stage->tp_degree, slot = SparkDeviceLatentAttentionSlot(shape);
	const uint64_t query_row = (uint64_t)heads * slot * 2u, output_row = (uint64_t)heads * shape->latent * 2u;
	if ( rows == 0u || (uint64_t)first_row + rows > tensors->rows || (first_row != 0u && tensors->tree != 0u) )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,"latent attention takes a run of the step's rows, and a tree frame whole");
	run->paged = SparkDeviceStagePaged(stage,tensors,kv_layer);
	run->paged.kv_heads = 1u;
	run->paged.sequence_of_row = SparkTensorSlice(tensors->sequence_of_row,(uint64_t)first_row * 4u,(uint64_t)rows * 4u);
	run->paged.positions = SparkTensorSlice(tensors->positions,(uint64_t)first_row * 4u,(uint64_t)rows * 4u);
	if ( tensors->tree == 0u ) run->paged.slots = run->paged.positions;
	run->query = SparkTensorSlice(scratch->packed,(uint64_t)first_row * query_row,(uint64_t)rows * query_row);
	run->output = SparkTensorSlice(scratch->latent,(uint64_t)first_row * output_row,(uint64_t)rows * output_row);
	SparkDeviceLatentAttentionParams(stage,shape,rows,&run->attention);
	run->sinks = shape->sinks != 0u && weights->sinks.bytes > (uint64_t)heads * 4u ? SparkTensorSlice(weights->sinks,(uint64_t)run->attention.first_head * 4u,(uint64_t)heads * 4u) : weights->sinks;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceLatentAttentionAttend(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceLatentAttentionScratch *scratch, uint32_t first_row, uint32_t rows)
{
	LatentRun run;
	SparkStatus status = LatentRunPrepare(stage,shape,tensors,weights,kv_layer,scratch,first_row,rows,&run);
	DL_OK(SparkOpsAttention(stage->ops,queue,&run.paged,run.query,run.query,shape->sinks != 0u ? &run.sinks : 0,scratch->records,run.output,
		&run.attention,tensors->host_positions != 0 ? tensors->host_positions + first_row : 0,tensors->host_sequence_of_row != 0 ? tensors->host_sequence_of_row + first_row : 0));
	return status;
}

SparkStatus SparkDeviceLatentAttentionAttendSelected(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceLatentAttentionScratch *scratch, const SparkDeviceLatentSelection *selection, SparkTensor partial, uint32_t first_row, uint32_t rows)
{
	const uint64_t selected_row = (uint64_t)selection->topk * sizeof(uint32_t);
	LatentRun run;
	SparkStatus status = LatentRunPrepare(stage,shape,tensors,weights,kv_layer,scratch,first_row,rows,&run);
	if ( status == SPARK_STATUS_OK && (shape->window != 0u || selection->topk == 0u || selection->key_ratio == 0u) )
		status = SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"selected latent attention needs a top-k, a key ratio and no window");
	DL_OK(SparkIndexerAttention(stage->ops,queue,&run.paged,run.query,run.query,shape->sinks != 0u ? &run.sinks : 0,
		SparkTensorSlice(selection->selected,(uint64_t)first_row * selected_row,(uint64_t)rows * selected_row),selection->topk,selection->key_ratio,partial,run.output,&run.attention));
	return status;
}

SparkStatus SparkDeviceLatentAttentionOutput(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, const SparkDeviceLatentAttentionScratch *scratch, SparkTensor output)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows, degree = stage->tp_degree, heads = shape->heads / degree;
	const uint32_t qk = shape->nope + shape->rope, values = heads * shape->value_dimension, qhead = qk + shape->query_gate;
	const uint32_t gate_width = shape->head_gate == SPARK_LATENT_GATE_ELEMENT ? values : heads;
	const uint32_t groups = shape->differential != 0u ? heads / shape->differential : 0u, signal = shape->differential != 0u ? shape->differential - 1u : 0u;
	const uint32_t lambdas = shape->differential != 0u ? shape->heads / shape->differential * signal : 0u, signals = groups * signal;
	const uint32_t out_width = shape->differential != 0u ? signals * shape->value_dimension : values;
	SparkStatus status = LatentHeads(stage,queue,scratch->latent,shape->latent,0u,weights->value_up,scratch->value,shape->value_dimension,heads,rows,shape->latent,shape->value_dimension);
	if ( shape->head_gate != 0u )
	{
		const SparkHeadGateParams gate = { .rows = rows, .heads = shape->head_gate == SPARK_LATENT_GATE_ELEMENT ? values : heads,
			.head_dimension = shape->head_gate == SPARK_LATENT_GATE_ELEMENT ? 1u : shape->value_dimension, .gate_stride = gate_width,
			.activation = shape->gate_unrounded != 0u ? SPARK_HEAD_GATE_SIGMOID : SPARK_HEAD_GATE_SIGMOID_BF16 };
		DL_OK(SparkOpsHeadGate(stage->ops,queue,scratch->value,scratch->gate,&gate));
	}
	if ( shape->query_gate != 0u )
	{
		const SparkHeadGateParams gate = { .rows = rows, .heads = heads, .head_dimension = shape->value_dimension, .gate_stride = heads * qhead,
			.gate_head_stride = qhead, .gate_offset = qk, .activation = SPARK_HEAD_GATE_SIGMOID };
		DL_OK(SparkOpsHeadGate(stage->ops,queue,scratch->value,scratch->query,&gate));
	}
	if ( shape->differential != 0u )
	{
		const SparkDifferentialGateParams differential = { .rows = rows, .groups = groups, .signal = signal, .dimension = shape->value_dimension,
			.heads_stride = values, .lambda_stride = lambdas, .lambda_offset = stage->tp_rank * signals, .gate_stride = out_width, .output_stride = out_width };
		DL_OK(SparkOpsDifferentialGate(stage->ops,queue,scratch->value,scratch->lambda,scratch->gate,scratch->differential,&differential));
	}
	DL_OK(SparkDeviceLinearWeight(stage,queue,shape->differential != 0u ? scratch->differential : scratch->value,out_width,&weights->out,output,hidden,rows,out_width,hidden));
	return status;
}

SparkStatus SparkDeviceLatentAttentionSelected(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceLatentAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceLatentAttentionScratch *scratch, const SparkDeviceLatentSelection *selection, SparkTensor normed, SparkTensor output)
{
	const uint32_t query_input = shape->query_concat != 0u ? 2u * shape->query_lora : shape->query_lora;
	SparkStatus status = SparkDeviceLatentAttentionProject(stage,queue,shape,rope,tensors,weights,kv_layer,scratch,normed);
	if ( status == SPARK_STATUS_OK && selection != 0 && (shape->window != 0u || selection->topk == 0u || selection->key_ratio == 0u) )
		status = SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"selected latent attention needs a top-k, a key ratio and no window");
	if ( selection != 0 && selection->select != 0 )
		DL_OK(selection->select(selection->context,queue,shape->query_lora != 0u ? scratch->query_lora : normed,shape->query_lora != 0u ? query_input : stage->shape->hidden));
	if ( selection != 0 && selection->sparse != 0u )
		DL_OK(SparkDeviceLatentAttentionAttendSelected(stage,queue,shape,tensors,weights,kv_layer,scratch,selection,scratch->records,0u,tensors->rows));
	else
		DL_OK(SparkDeviceLatentAttentionAttend(stage,queue,shape,tensors,weights,kv_layer,scratch,0u,tensors->rows));
	DL_OK(SparkDeviceLatentAttentionOutput(stage,queue,shape,tensors,weights,scratch,output));
	return status;
}
SparkStatus SparkDeviceLatentAttention(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceLatentAttentionRope *rope, const SparkDeviceStepTensors *tensors, const SparkDeviceLatentAttentionWeights *weights, uint32_t kv_layer,
	const SparkDeviceLatentAttentionScratch *scratch, SparkTensor normed, SparkTensor output)
{ return SparkDeviceLatentAttentionSelected(stage,queue,shape,rope,tensors,weights,kv_layer,scratch,0,normed,output); }
SparkStatus SparkDeviceLowRankGateBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer, const char *prefix,
	uint32_t rank, SparkDeviceLowRankGateWeights *bound)
{
	char name[48];
	SparkStatus status;
	snprintf(name,sizeof(name),"%s_down",prefix);
	status = SparkDeviceStageLayerWeight(stage,weights,layer,name,rank,stage->shape->hidden,&bound->down);
	snprintf(name,sizeof(name),"%s_up",prefix);
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,name,stage->shape->hidden,rank,&bound->up));
	return status;
}
SparkStatus SparkDeviceLowRankGate(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t rows, uint32_t rank, const SparkDeviceLowRankGateWeights *weights,
	const SparkDeviceLowRankGateScratch *scratch, SparkTensor values)
{
	const uint32_t hidden = stage->shape->hidden;
	SparkHeadGateParams gate = { .rows = rows, .heads = 1u, .head_dimension = rank, .gate_stride = rank, .gate_head_stride = rank, .activation = SPARK_HEAD_GATE_SIGMOID };
	SparkStatus status = SparkDeviceLinearWeight(stage,queue,values,hidden,&weights->down,scratch->bottleneck,rank,rows,hidden,rank);
	DL_OK(SparkOpsHeadGate(stage->ops,queue,scratch->bottleneck,scratch->bottleneck,&gate));
	DL_OK(SparkDeviceLinearWeight(stage,queue,scratch->bottleneck,rank,&weights->up,scratch->gate,hidden,rows,rank,hidden));
	gate.head_dimension = gate.gate_stride = gate.gate_head_stride = hidden;
	DL_OK(SparkOpsHeadGate(stage->ops,queue,values,scratch->gate,&gate));
	return status;
}
SparkStatus SparkDeviceFfnBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer, uint32_t ffn, SparkDeviceFfnWeights *bound)
{ return SparkDeviceFfnBindNamed(stage,weights,layer,"ffn_gate_up","ffn_down",ffn,bound); }
SparkStatus SparkDeviceFfnBindNamed(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer, const char *gate_up,
	const char *down, uint32_t ffn, SparkDeviceFfnWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden;
	SparkStatus status = SparkDeviceStageLayerWeight(stage,weights,layer,gate_up,2u * (uint64_t)ffn,hidden,&bound->gate_up);
	DL_OK(SparkDeviceStageLayerWeight(stage,weights,layer,down,hidden,ffn,&bound->down));
	return status;
}
static SparkStatus GatedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t ffn, uint32_t activation, float limit, float up_limit,
	const SparkDeviceStepTensors *tensors, const SparkDeviceFfnWeights *weights, const SparkDeviceFfnScratch *scratch, SparkTensor normed, SparkTensor output, uint32_t output_f32)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows;
	const SparkSiluMulParams silu = { .rows = rows, .dimension = ffn, .input_stride = 2u * ffn, .output_stride = ffn, .limit = limit, .up_limit = up_limit };
	SparkStatus status = SparkDeviceLinearWeight(stage,queue,normed,hidden,&weights->gate_up,scratch->gate_up,2u * ffn,rows,hidden,2u * ffn);
	DL_OK(SparkOpsGatedMul(stage->ops,queue,scratch->gate_up,scratch->act,&silu,activation));
	DL_OK(LinearOut(stage,queue,scratch->act,ffn,&weights->down,output,hidden,rows,ffn,hidden,output_f32));
	return status;
}
SparkStatus SparkDeviceGatedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t ffn, uint32_t activation, float limit, const SparkDeviceStepTensors *tensors,
	const SparkDeviceFfnWeights *weights, const SparkDeviceFfnScratch *scratch, SparkTensor normed, SparkTensor output)
{ return GatedFfn(stage,queue,ffn,activation,limit,0.0f,tensors,weights,scratch,normed,output,0u); }
SparkStatus SparkDeviceGatedFfnF32(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t ffn, uint32_t activation, float limit,
	const SparkDeviceStepTensors *tensors, const SparkDeviceFfnWeights *weights, const SparkDeviceFfnScratch *scratch, SparkTensor normed, SparkTensor output)
{ return GatedFfn(stage,queue,ffn,activation,limit,0.0f,tensors,weights,scratch,normed,output,1u); }
SparkStatus SparkDeviceGatedFfnLimits(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t ffn, uint32_t activation, float limit, float up_limit,
	const SparkDeviceStepTensors *tensors, const SparkDeviceFfnWeights *weights, const SparkDeviceFfnScratch *scratch, SparkTensor normed, SparkTensor output)
{ return GatedFfn(stage,queue,ffn,activation,limit,up_limit,tensors,weights,scratch,normed,output,0u); }
uint64_t SparkDeviceExpertsScratchBytes(const SparkDeviceStage *stage, const SparkDeviceExpertsShape *shape, uint32_t part)
{
	const uint64_t rows = stage->max_rows, routes = rows * shape->top_k, hidden = stage->shape->hidden;
	const uint64_t element = shape->output_f32 != 0u ? 4u : 2u;
	const uint64_t bytes[] = { rows * hidden * 2u, rows * shape->experts * 4u, routes * 4u,
		routes * 4u, rows * hidden * 2u, routes * 2u * shape->intermediate * 2u,
		routes * shape->intermediate * 2u, routes * hidden * element, (routes + 1u) * hidden * element };
	return part < sizeof(bytes) / sizeof(bytes[0]) ? bytes[part] : 0u;
}
static SparkStatus ExpertsBindMatrix(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer, const char *name,
	uint32_t local, uint32_t top_k, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *out) {
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], sc[SPARK_NAMED_PACK_MAX_NAME_BYTES]; SparkNamedPackEntry e;
	uint64_t vb = (uint64_t)local * rows * cols * sizeof(uint16_t), sb = 0u;
	const char *vk = "bf16", *sk = 0; SparkStatus status;
	memset(out, 0, sizeof(*out)); out->codec = SPARK_WEIGHT_CODEC_BF16;
	snprintf(key, sizeof(key), "layers.%u.%s", layer, name); snprintf(sc, sizeof(sc), "%s.scale", name);
	if ( SparkNamedPackEntryLoad(&stage->pack, key, &e) == SPARK_STATUS_OK && strcmp(e.kind, "fp8_e4m3") == 0 )
		{ vk = "fp8_e4m3"; sk = "f32"; out->codec = SPARK_WEIGHT_CODEC_FP8_E4M3; vb = (uint64_t)local * rows * cols; sb = (uint64_t)local * rows * ((cols + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K) * sizeof(float); }
	else if ( SparkNamedPackEntryLoad(&stage->pack, key, &e) == SPARK_STATUS_OK && strcmp(e.kind, "mxfp4_e2m1") == 0 )
		{ vk = "mxfp4_e2m1"; sk = "e8m0"; out->codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1; vb = (uint64_t)local * rows * (cols / 2u); sb = (uint64_t)local * rows * (cols / SPARK_MXFP4_GROUP); }
	status = SparkDeviceStageLayerTensor(stage, weights, layer, name, vk, vb, &out->values);
	if ( sk != 0 ) DL_OK(SparkDeviceStageLayerTensor(stage, weights, layer, sc, sk, sb, &out->scale));
	if ( status == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(stage, vb + sb, local, top_k);
	return status;
}
static SparkStatus ExpertsLocalBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceExpertsShape *shape, SparkDeviceExpertsWeights *bound) {
	const uint32_t local = shape->tensor_parallel != 0u ? shape->experts : shape->experts / stage->tp_degree;
	const uint64_t hidden = stage->shape->hidden;
	SparkStatus status = ExpertsBindMatrix(stage, weights, layer, "moe_w1", local, shape->top_k, shape->intermediate, hidden, &bound->gate);
	DL_OK(ExpertsBindMatrix(stage, weights, layer, "moe_w3", local, shape->top_k, shape->intermediate, hidden, &bound->up));
	DL_OK(ExpertsBindMatrix(stage, weights, layer, "moe_w2", local, shape->top_k, hidden, shape->intermediate, &bound->down));
	return status;
}
static SparkStatus ExpertsBoundsCheck(SparkDeviceStage *stage, uint32_t experts, uint32_t top_k, uint32_t intermediate, uint32_t check_tp)
{
	if ( experts == 0u || top_k == 0u || top_k > SPARK_ROUTE_MAX_TOP_K || experts > SPARK_ROUTE_MAX_EXPERTS || intermediate % 8u != 0u ||
		(check_tp != 0u && experts % stage->tp_degree != 0u) )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"device experts need at most 512 experts split evenly over the ranks, a top-k of at most 16 and an 8-aligned width");
	return SPARK_STATUS_OK;
}
static SparkStatus ExpertsShapeCheck(SparkDeviceStage *stage, const SparkDeviceExpertsShape *shape)
{ return ExpertsBoundsCheck(stage,shape->experts,shape->top_k,shape->intermediate,1u); }
SparkStatus SparkDeviceExpertsBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceExpertsShape *shape, SparkDeviceExpertsWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden;
	SparkStatus status = ExpertsShapeCheck(stage,shape);
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"router_proj","bf16",(uint64_t)shape->experts * hidden * sizeof(uint16_t),&bound->router));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"router_scale","f32",hidden * sizeof(float),&bound->router_scale));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"expert_scale","f32",(uint64_t)shape->experts * sizeof(float),&bound->expert_scale));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"pre_ff_norm_2","f32",hidden * sizeof(float),&bound->input_norm));
	DL_OK(ExpertsLocalBind(stage,weights,layer,shape,bound));
	return status;
}
static SparkGemvParams ExpertsRouted(uint32_t routes, uint32_t divisor, uint32_t input_dimension, uint32_t input_stride, uint32_t output_dimension, uint32_t output_stride)
{
	return (SparkGemvParams){ .rows = routes, .input_dimension = input_dimension, .output_dimension = output_dimension,
		.input_stride = input_stride, .output_stride = output_stride, .route_divisor = divisor };
}
static SparkStatus ExpertsOverride(SparkDeviceStage *stage, const SparkDeviceExpertsShape *shape, const SparkDeviceStepTensors *tensors, uint32_t layer, SparkTensor *pinned)
{
	const uint64_t count = (uint64_t)tensors->rows * shape->top_k, bytes = count * sizeof(uint32_t);
	const uint32_t *experts = 0;
	uint64_t index, other;
	SparkStatus status;
	if ( tensors->route_override_width != shape->top_k || layer >= stage->shape->layers )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,"a route override names top-k experts for every layer of the stage");
	*pinned = SparkTensorSlice(tensors->route_override,(uint64_t)layer * bytes,bytes);
	status = SparkDeviceHostOf(pinned->range,bytes,(void **)&experts);
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,status,"a route override must be host-visible device memory");
	for ( index = 0u; index < count; index++ )
	{
		if ( experts[index] >= shape->experts )
			return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,"a route override names an expert outside the layer");
		for ( other = index - index % shape->top_k; other < index; other++ )
			if ( experts[other] == experts[index] )
				return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,"a route override names an expert twice in one row");
	}
	return SPARK_STATUS_OK;
}
static uint64_t ExpertsZerosAt(const SparkDeviceStage *stage)
{ return (uint64_t)stage->max_rows * SPARK_ROUTE_MAX_TOP_K * 5u * sizeof(uint32_t) + (SPARK_ROUTE_MAX_EXPERTS + 1u) * sizeof(uint32_t); }
static SparkStatus ExpertsSort(SparkDeviceStage *stage, SparkDeviceQueue *queue, uint32_t rows, uint32_t top_k, uint32_t local, uint32_t width,
	const SparkDeviceExpertsScratch *scratch, SparkTensor input, uint32_t **offsets_out, uint32_t *total_out)
{
	const uint32_t routes = rows * top_k;
	const uint64_t table = (uint64_t)routes * sizeof(uint32_t), zeros = (uint64_t)stage->max_rows * SPARK_ROUTE_MAX_TOP_K * sizeof(uint32_t);
	uint32_t *experts, *ids, *inverse, *offsets, index, expert, total;
	float *weights_routed, *weights_sorted;
	SparkStatus status = SPARK_STATUS_OK;
	if ( stage->route_tables.handle == 0u )
	{
		status = SparkDeviceAllocate(&stage->route_tables,SPARK_DEVICE_SPACE_SHARED_COHERENT,ExpertsZerosAt(stage) + zeros,"grouped expert routes");
		if ( status == SPARK_STATUS_OK ) memset((uint8_t *)stage->route_tables.host + ExpertsZerosAt(stage),0,(size_t)zeros);
	}
	DL_OK(SparkDeviceCopy(queue,SparkTensorAt(&stage->route_tables,0u,table).range,scratch->experts.range,table));
	DL_OK(SparkDeviceCopy(queue,SparkTensorAt(&stage->route_tables,table,table).range,scratch->weights.range,table));
	DL_OK(SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER));
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,status,"cannot read the step's routes back for the grouped experts");
	experts = (uint32_t *)stage->route_tables.host; weights_routed = (float *)(experts + routes);
	ids = (uint32_t *)(weights_routed + routes); weights_sorted = (float *)(ids + routes);
	inverse = (uint32_t *)(weights_sorted + routes); offsets = inverse + routes;
	memset(offsets,0,(size_t)(local + 1u) * sizeof(uint32_t));
	for ( index = 0u; index < routes; index++ )
		if ( experts[index] < local ) offsets[experts[index] + 1u]++;
	for ( expert = 0u; expert < local; expert++ ) offsets[expert + 1u] += offsets[expert];
	total = offsets[local];
	for ( index = 0u; index < routes; index++ )
	{
		inverse[index] = total;
		if ( experts[index] < local )
		{
			const uint32_t slot = offsets[experts[index]]++;
			ids[slot] = index / top_k; weights_sorted[slot] = weights_routed[index]; inverse[index] = slot;
		}
	}
	for ( expert = local; expert > 0u; expert-- ) offsets[expert] = offsets[expert - 1u];
	offsets[0] = 0u;
	if ( total != 0u )
		status = SparkOpsGather(stage->ops,queue,input,SparkTensorAt(&stage->route_tables,2u * table,(uint64_t)total * sizeof(uint32_t)),scratch->sorted,total,width,rows);
	*offsets_out = offsets; *total_out = total;
	return status;
}
static SparkStatus RoutedLinear(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceExpertMatrix *matrix, SparkTensor x, SparkTensor y,
	SparkTensor experts, uint32_t count, const SparkGemvParams *params) {
	if ( matrix->codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 ) return SparkOpsLinearRoutedMxfp4(stage->ops,queue,x,matrix->values,matrix->scale,y,experts,count,params);
	if ( matrix->codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) return SparkOpsLinearRoutedNvfp4(stage->ops,queue,x,matrix->values,matrix->scale,matrix->global,y,experts,count,params);
	if ( matrix->codec == SPARK_WEIGHT_CODEC_BF16 ) return SparkOpsLinearRouted(stage->ops,queue,x,matrix->values,y,experts,count,params);
	if ( matrix->codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ) {
		SparkGemvParams launch = *params; launch.scale_group = matrix->scale_group;
		return SparkOpsLinearRoutedFp8(stage->ops,queue,x,matrix->values,matrix->scale,y,experts,count,&launch);
	}
	return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"routed experts take BF16, FP8, MXFP8, MXFP4 or NVFP4 weights");
}
static SparkTensor ExpertPart(SparkTensor tensor, uint32_t experts, uint32_t expert)
{ const uint64_t bytes = tensor.bytes / experts; return tensor.bytes != 0u ? SparkTensorSlice(tensor,(uint64_t)expert * bytes,bytes) : tensor; }
static SparkDeviceExpertMatrix ExpertMatrixPart(const SparkDeviceExpertMatrix *m, uint32_t experts, uint32_t expert) {
	SparkDeviceExpertMatrix part = *m;
	part.values = ExpertPart(m->values,experts,expert); part.scale = ExpertPart(m->scale,experts,expert); part.global = ExpertPart(m->global,experts,expert);
	return part;
}
static SparkStatus ExpertsGroupedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceExpertsShape *shape, uint32_t rows,
	const SparkDeviceExpertsWeights *weights, const SparkDeviceExpertsScratch *scratch, SparkTensor input, const SparkRouteParams *route) {
	const uint32_t hidden = stage->shape->hidden, routes = rows * shape->top_k, inter = shape->intermediate, local = route->local_experts;
	const uint64_t table = (uint64_t)routes * sizeof(uint32_t), element = shape->output_f32 != 0u ? sizeof(float) : sizeof(uint16_t);
	uint32_t *offsets, expert, total = 0u;
	SparkStatus status = ExpertsSort(stage,queue,rows,shape->top_k,local,hidden,scratch,input,&offsets,&total);
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t exact = rows <= SPARK_OPS_DECODE_MAX_ROWS || stage->step_exact != 0u ? 1u : 0u;
	SparkGemvParams projection = { .row_exact = exact, .projection = exact != 0u ? SPARK_PROJECTION_GEMV : stage->shape->projection, .route_divisor = 1u };
	for ( expert = 0u; status == SPARK_STATUS_OK && expert < local; expert++ ) {
		const uint32_t first = offsets[expert], count = offsets[expert + 1u] - first;
		if ( count == 0u ) continue;
		const SparkTensor zeros = SparkTensorAt(&stage->route_tables,ExpertsZerosAt(stage),(uint64_t)count * sizeof(uint32_t));
		const SparkTensor x = SparkTensorSlice(scratch->sorted,(uint64_t)first * hidden * sizeof(uint16_t),(uint64_t)count * hidden * sizeof(uint16_t));
		projection.rows = count; projection.input_dimension = projection.input_stride = hidden; projection.output_dimension = inter; projection.output_stride = 2u * inter;
		SparkDeviceExpertMatrix part = ExpertMatrixPart(&weights->gate,local,expert);
		status = RoutedLinear(stage,queue,&part,x,SparkTensorSlice(scratch->gate_up,(uint64_t)first * 2u * inter * sizeof(uint16_t),(uint64_t)count * 2u * inter * sizeof(uint16_t)),zeros,1u,&projection);
		part = ExpertMatrixPart(&weights->up,local,expert);
		DL_OK(RoutedLinear(stage,queue,&part,x,SparkTensorSlice(scratch->gate_up,((uint64_t)first * 2u + 1u) * inter * sizeof(uint16_t),((uint64_t)count * 2u - 1u) * inter * sizeof(uint16_t)),zeros,1u,&projection));
	}
	const SparkSiluMulParams gated = { .rows = total, .dimension = inter, .input_stride = 2u * inter, .output_stride = inter, .limit = shape->limit };
	if ( total != 0u )
		DL_OK(shape->weight_after_down != 0u ? SparkOpsGatedMul(stage->ops,queue,scratch->gate_up,scratch->act,&gated,shape->activation) :
			SparkOpsGatedMulRouted(stage->ops,queue,scratch->gate_up,SparkTensorAt(&stage->route_tables,3u * table,(uint64_t)total * sizeof(float)),scratch->act,&gated,shape->activation));
	DL_OK(SparkDeviceFill(queue,SparkTensorSlice(scratch->sorted,(uint64_t)total * hidden * element,(uint64_t)hidden * element).range,0u,(uint64_t)hidden * element));
	projection.output_f32 = shape->output_f32;
	for ( expert = 0u; status == SPARK_STATUS_OK && expert < local; expert++ ) {
		const uint32_t first = offsets[expert], count = offsets[expert + 1u] - first;
		if ( count == 0u ) continue;
		const SparkTensor zeros = SparkTensorAt(&stage->route_tables,ExpertsZerosAt(stage),(uint64_t)count * sizeof(uint32_t));
		projection.rows = count; projection.input_dimension = projection.input_stride = inter; projection.output_dimension = projection.output_stride = hidden;
		const SparkDeviceExpertMatrix part = ExpertMatrixPart(&weights->down,local,expert);
		status = RoutedLinear(stage,queue,&part,SparkTensorSlice(scratch->act,(uint64_t)first * inter * sizeof(uint16_t),(uint64_t)count * inter * sizeof(uint16_t)),
			SparkTensorSlice(scratch->sorted,(uint64_t)first * hidden * element,(uint64_t)count * hidden * element),zeros,1u,&projection);
	}
	DL_OK(SparkOpsGather(stage->ops,queue,scratch->sorted,SparkTensorAt(&stage->route_tables,4u * table,table),scratch->out,routes,hidden * (uint32_t)(element / sizeof(uint16_t)),total + 1u));
	return status;
}
static SparkStatus ExpertsRoutedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceExpertsShape *shape, uint32_t rows,
	const SparkDeviceExpertsWeights *weights, const SparkDeviceExpertsScratch *scratch, SparkTensor input, SparkRouteParams *route) {
	const uint32_t hidden = stage->shape->hidden, routes = rows * shape->top_k, inter = shape->intermediate;
	const SparkGemvParams gate = ExpertsRouted(routes,shape->top_k,hidden,hidden,inter,2u * inter);
	SparkGemvParams down = ExpertsRouted(routes,1u,inter,inter,hidden,hidden);
	down.output_f32 = shape->output_f32;
	const SparkSiluMulParams gated = { .rows = routes, .dimension = inter, .input_stride = 2u * inter, .output_stride = inter, .limit = shape->limit };
	SparkStatus status = SPARK_STATUS_OK;
	route->local_experts = shape->tensor_parallel != 0u ? shape->experts : shape->experts / stage->tp_degree;
	route->first_expert = shape->tensor_parallel != 0u ? 0u : stage->tp_rank * route->local_experts;
	if ( stage->tp_degree > 1u && shape->tensor_parallel == 0u ) status = SparkOpsRouteLocal(stage->ops,queue,scratch->experts,route);
	if ( status == SPARK_STATUS_OK && scratch->sorted.bytes != 0u && ((rows > SPARK_OPS_DECODE_MAX_ROWS && stage->step_exact == 0u) || SparkDeviceSegmented(weights->gate.values.range) != 0u) )
		return ExpertsGroupedFfn(stage,queue,shape,rows,weights,scratch,input,route);
	DL_OK(RoutedLinear(stage,queue,&weights->gate,input,scratch->gate_up,scratch->experts,route->local_experts,&gate));
	DL_OK(RoutedLinear(stage,queue,&weights->up,input,SparkTensorSlice(scratch->gate_up,(uint64_t)inter * sizeof(uint16_t),scratch->gate_up.bytes - (uint64_t)inter * sizeof(uint16_t)),scratch->experts,route->local_experts,&gate));
	DL_OK(shape->weight_after_down != 0u ? SparkOpsGatedMul(stage->ops,queue,scratch->gate_up,scratch->act,&gated,shape->activation) :
		SparkOpsGatedMulRouted(stage->ops,queue,scratch->gate_up,scratch->weights,scratch->act,&gated,shape->activation));
	DL_OK(RoutedLinear(stage,queue,&weights->down,scratch->act,scratch->out,scratch->experts,route->local_experts,&down));
	return status;
}
static uint32_t RoutedWidth(const SparkDeviceStage *stage, const SparkDeviceRoutedFfnShape *shape) { return shape->width != 0u ? shape->width : stage->shape->hidden; }
static SparkStatus RoutedGated(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t act_qdq,
	SparkTensor gate_up, SparkTensor weights, SparkTensor act, uint32_t rows)
{
	const SparkSiluMulParams gated = { .rows = rows, .dimension = shape->intermediate, .input_stride = 2u * shape->intermediate,
		.output_stride = shape->intermediate, .limit = shape->limit, .up_limit = shape->up_limit };
	const SparkStatus status = shape->weighted != 0u ? SparkOpsGatedMulRouted(stage->ops,queue,gate_up,weights,act,&gated,shape->activation) :
		SparkOpsGatedMul(stage->ops,queue,gate_up,act,&gated,shape->activation);
	if ( status != SPARK_STATUS_OK || act_qdq == 0u ) return status;
	const SparkQdqParams qdq = { .rows = rows, .width = shape->intermediate, .input_stride = shape->intermediate, .output_stride = shape->intermediate, .format = SPARK_QDQ_FP8 };
	return SparkOpsBlockQdq(stage->ops,queue,act,act,&qdq);
}

static SparkStatus RoutedPoly(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, const SparkDeviceRoutedPoly *config,
	SparkTensor params, const SparkTensor *param_of_row, uint32_t param_count, SparkTensor gate_up, SparkTensor act, uint32_t rows)
{
	const SparkPolyNormParams poly = { .rows = rows, .width = shape->intermediate, .input_stride = 2u * shape->intermediate, .output_stride = shape->intermediate,
		.param_count = param_count, .indexed = param_of_row != 0, .routed = 1u, .clamp = config->clamp, .bias_clamp = config->bias_clamp,
		.output_scale = config->scale, .epsilon = config->epsilon };
	return SparkOpsPolyNormMul(stage->ops,queue,gate_up,params,param_of_row,act,&poly);
}

static SparkStatus RoutedFfnGrouped(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t act_qdq, uint32_t rows,
	const SparkDeviceExpertMatrix *gate, const SparkDeviceExpertMatrix *up, const SparkDeviceExpertMatrix *down, const SparkDeviceRoutedPoly *poly,
	const SparkDeviceExpertsScratch *scratch, SparkTensor input)
{
	const uint32_t hidden = RoutedWidth(stage,shape), routes = rows * shape->top_k, inter = shape->intermediate, local = shape->experts;
	const uint64_t table = (uint64_t)routes * sizeof(uint32_t);
	uint32_t *offsets, expert, total = 0u;
	SparkStatus status = ExpertsSort(stage,queue,rows,shape->top_k,local,hidden,scratch,input,&offsets,&total);
	for ( expert = 0u; status == SPARK_STATUS_OK && expert < local; expert++ )
	{
		const uint32_t first = offsets[expert], count = offsets[expert + 1u] - first;
		if ( count == 0u ) continue;
		const SparkTensor zeros = SparkTensorAt(&stage->route_tables,ExpertsZerosAt(stage),(uint64_t)count * sizeof(uint32_t));
		const SparkTensor x = SparkTensorSlice(scratch->sorted,(uint64_t)first * hidden * sizeof(uint16_t),(uint64_t)count * hidden * sizeof(uint16_t));
		const SparkGemvParams params = ExpertsRouted(count,1u,hidden,hidden,up != 0 ? inter : 2u * inter,2u * inter);
		SparkDeviceExpertMatrix part = ExpertMatrixPart(gate,local,expert);
		status = RoutedLinear(stage,queue,&part,x,SparkTensorSlice(scratch->gate_up,(uint64_t)first * 2u * inter * sizeof(uint16_t),(uint64_t)count * 2u * inter * sizeof(uint16_t)),zeros,1u,&params);
		if ( up == 0 ) continue;
		part = ExpertMatrixPart(up,local,expert);
		DL_OK(RoutedLinear(stage,queue,&part,x,SparkTensorSlice(scratch->gate_up,((uint64_t)first * 2u + 1u) * inter * sizeof(uint16_t),((uint64_t)count * 2u - 1u) * inter * sizeof(uint16_t)),zeros,1u,&params));
	}
	if ( total != 0u && poly == 0 )
		DL_OK(RoutedGated(stage,queue,shape,act_qdq,scratch->gate_up,SparkTensorAt(&stage->route_tables,3u * table,(uint64_t)total * sizeof(float)),scratch->act,total));
	for ( expert = 0u; status == SPARK_STATUS_OK && poly != 0 && expert < local; expert++ )
	{
		const uint32_t first = offsets[expert], count = offsets[expert + 1u] - first;
		if ( count != 0u )
			status = RoutedPoly(stage,queue,shape,poly,ExpertPart(poly->params,local,expert),0,1u,
				SparkTensorSlice(scratch->gate_up,(uint64_t)first * 2u * inter * sizeof(uint16_t),(uint64_t)count * 2u * inter * sizeof(uint16_t)),
				SparkTensorSlice(scratch->act,(uint64_t)first * inter * sizeof(uint16_t),(uint64_t)count * inter * sizeof(uint16_t)),count);
	}
	DL_OK(SparkDeviceFill(queue,SparkTensorSlice(scratch->sorted,(uint64_t)total * hidden * sizeof(uint16_t),(uint64_t)hidden * sizeof(uint16_t)).range,0u,(uint64_t)hidden * sizeof(uint16_t)));
	for ( expert = 0u; status == SPARK_STATUS_OK && expert < local; expert++ )
	{
		const uint32_t first = offsets[expert], count = offsets[expert + 1u] - first;
		if ( count == 0u ) continue;
		const SparkGemvParams params = ExpertsRouted(count,1u,inter,inter,hidden,hidden);
		const SparkDeviceExpertMatrix part = ExpertMatrixPart(down,local,expert);
		status = RoutedLinear(stage,queue,&part,SparkTensorSlice(scratch->act,(uint64_t)first * inter * sizeof(uint16_t),(uint64_t)count * inter * sizeof(uint16_t)),
			SparkTensorSlice(scratch->sorted,(uint64_t)first * hidden * sizeof(uint16_t),(uint64_t)count * hidden * sizeof(uint16_t)),
			SparkTensorAt(&stage->route_tables,ExpertsZerosAt(stage),(uint64_t)count * sizeof(uint32_t)),1u,&params);
	}
	DL_OK(SparkOpsGather(stage->ops,queue,scratch->sorted,SparkTensorAt(&stage->route_tables,4u * table,table),scratch->out,routes,hidden,total + 1u));
	return status;
}
static SparkStatus RoutedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t act_qdq, uint32_t rows,
	const SparkDeviceExpertMatrix *gate, const SparkDeviceExpertMatrix *up, const SparkDeviceExpertMatrix *down, const SparkDeviceRoutedPoly *poly,
	const SparkDeviceExpertsScratch *scratch, SparkTensor input)
{
	const uint32_t hidden = RoutedWidth(stage,shape), routes = rows * shape->top_k, inter = shape->intermediate;
	const SparkGemvParams first = ExpertsRouted(routes,shape->top_k,hidden,hidden,up != 0 ? inter : 2u * inter,2u * inter);
	const SparkGemvParams second = ExpertsRouted(routes,1u,inter,inter,hidden,hidden);
	SparkStatus status = ExpertsBoundsCheck(stage,shape->experts,shape->top_k,shape->intermediate,0u);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( rows > stage->max_rows ) return SparkDeviceStageRefuse(stage,SPARK_STATUS_CAPACITY_EXCEEDED,"routed FFN rows exceed stage max_rows");
	if ( scratch->sorted.bytes != 0u && ((rows > SPARK_OPS_DECODE_MAX_ROWS && stage->step_exact == 0u) || SparkDeviceSegmented(gate->values.range) != 0u) )
		return RoutedFfnGrouped(stage,queue,shape,act_qdq,rows,gate,up,down,poly,scratch,input);
	status = RoutedLinear(stage,queue,gate,input,scratch->gate_up,scratch->experts,shape->experts,&first);
	if ( up != 0 )
		DL_OK(RoutedLinear(stage,queue,up,input,SparkTensorSlice(scratch->gate_up,(uint64_t)inter * sizeof(uint16_t),scratch->gate_up.bytes - (uint64_t)inter * sizeof(uint16_t)),scratch->experts,shape->experts,&first));
	DL_OK(poly != 0 ? RoutedPoly(stage,queue,shape,poly,poly->params,&scratch->experts,shape->experts,scratch->gate_up,scratch->act,routes) :
		RoutedGated(stage,queue,shape,act_qdq,scratch->gate_up,scratch->weights,scratch->act,routes));
	DL_OK(RoutedLinear(stage,queue,down,scratch->act,scratch->out,scratch->experts,shape->experts,&second));
	return status;
}
SparkStatus SparkDeviceRoutedFfn(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t rows,
	const SparkDeviceExpertMatrix *gate, const SparkDeviceExpertMatrix *up, const SparkDeviceExpertMatrix *down, const SparkDeviceExpertsScratch *scratch, SparkTensor input)
{ return RoutedFfn(stage,queue,shape,0u,rows,gate,up,down,0,scratch,input); }
SparkStatus SparkDeviceRoutedFfnPoly(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t rows,
	const SparkDeviceExpertMatrix *gate, const SparkDeviceExpertMatrix *up, const SparkDeviceExpertMatrix *down, const SparkDeviceRoutedPoly *poly,
	const SparkDeviceExpertsScratch *scratch, SparkTensor input)
{
	if ( poly == 0 || shape->weighted != 0u || poly->params.bytes < (uint64_t)shape->experts * 4u * sizeof(float) )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"device PolyNorm experts need four parameters per local expert and the route weight after the down projection");
	return RoutedFfn(stage,queue,shape,0u,rows,gate,up,down,poly,scratch,input);
}
SparkStatus SparkDeviceRoutedFfnQdq(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceRoutedFfnShape *shape, uint32_t rows,
	const SparkDeviceExpertMatrix *gate, const SparkDeviceExpertMatrix *up, const SparkDeviceExpertMatrix *down, const SparkDeviceExpertsScratch *scratch, SparkTensor input)
{ return RoutedFfn(stage,queue,shape,1u,rows,gate,up,down,0,scratch,input); }
SparkStatus SparkDeviceExperts(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceExpertsShape *shape, const SparkDeviceStepTensors *tensors,
	uint32_t layer, const SparkDeviceExpertsWeights *weights, const SparkDeviceExpertsScratch *scratch, SparkTensor output)
{
	SparkTensor pinned;
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows;
	if ( shape->output_f32 != 0u )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"softmax-routed experts combine BF16 outputs");
	const SparkBranchNormParams routed = { .rows = rows, .dimension = hidden, .branch_stride = hidden, .hidden_stride = hidden,
		.epsilon = shape->epsilon, .output_scale = (float)(1.0 / sqrt((double)hidden)) };
	SparkRouteParams route = { .rows = rows, .experts = shape->experts, .top_k = shape->top_k, .width = hidden, .logit_stride = shape->experts };
	const SparkNormParams norm = { .rows = rows, .dimension = hidden, .input_stride = hidden, .output_stride = hidden,
		.epsilon = shape->epsilon, .round_first = stage->shape->norm_round_first };
	SparkStatus status = SparkOpsRmsNormScaled(stage->ops,queue,tensors->hidden,weights->router_scale,scratch->routed,&routed);
	DL_OK(SparkDeviceLinear(stage,queue,scratch->routed,hidden,weights->router,scratch->logits,shape->experts,rows,hidden,shape->experts));
	if ( tensors->route_override_width != 0u ) DL_OK(ExpertsOverride(stage,shape,tensors,layer,&pinned));
	DL_OK(SparkOpsRouteTopk(stage->ops,queue,scratch->logits,weights->expert_scale,tensors->route_override_width != 0u ? &pinned : 0,scratch->experts,scratch->weights,&route));
	DL_OK(SparkOpsRmsNormResidual(stage->ops,queue,tensors->hidden,0,weights->input_norm,scratch->normed,&norm));
	DL_OK(ExpertsRoutedFfn(stage,queue,shape,rows,weights,scratch,scratch->normed,&route));
	DL_OK(shape->weight_after_down != 0u ? SparkOpsRouteCombineWeighted(stage->ops,queue,scratch->out,scratch->weights,output,&route) :
		SparkOpsRouteCombine(stage->ops,queue,scratch->out,output,&route));
	return status;
}
SparkStatus SparkDeviceSigmoidExpertsBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t layer,
	const SparkDeviceExpertsShape *shape, SparkDeviceExpertsWeights *bound)
{
	const uint64_t hidden = stage->shape->hidden;
	SparkStatus status = ExpertsShapeCheck(stage,shape);
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,shape->router != 0 ? shape->router : "router_proj","bf16",(uint64_t)shape->experts * hidden * sizeof(uint16_t),&bound->router));
	DL_OK(SparkDeviceStageLayerTensor(stage,weights,layer,"expert_bias","f32",(uint64_t)shape->experts * sizeof(float),&bound->bias));
	DL_OK(ExpertsLocalBind(stage,weights,layer,shape,bound));
	return status;
}
SparkStatus SparkDeviceSigmoidExperts(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceExpertsShape *shape,
	const SparkDeviceStepTensors *tensors, uint32_t layer, const SparkDeviceExpertsWeights *weights, const SparkDeviceExpertsScratch *scratch, SparkTensor normed,
	SparkTensor shared, SparkTensor output)
{
	const uint32_t hidden = stage->shape->hidden, rows = tensors->rows;
	SparkTensor pinned;
	const SparkGemvParams router = { .rows = rows, .input_dimension = hidden, .output_dimension = shape->experts, .input_stride = hidden,
		.output_stride = shape->experts, .output_f32 = 1u, .projection = stage->shape->projection, .row_exact = stage->step_exact };
	SparkRouteParams route = { .rows = rows, .experts = shape->experts, .top_k = shape->top_k, .width = hidden, .logit_stride = shape->experts,
		.scale = shape->routed_scale, .round_logits = shape->round_logits, .groups = shape->groups, .topk_groups = shape->topk_groups };
	SparkStatus status = SparkOpsLinear(stage->ops,queue,normed,weights->router,scratch->logits,&router);
	if ( tensors->route_override_width != 0u ) DL_OK(ExpertsOverride(stage,shape,tensors,layer,&pinned));
	DL_OK(tensors->route_override_width != 0u ? SparkOpsRouteSigmoidPinned(stage->ops,queue,scratch->logits,weights->bias,pinned,scratch->experts,scratch->weights,&route) :
		SparkOpsRouteSigmoid(stage->ops,queue,scratch->logits,weights->bias,scratch->experts,scratch->weights,&route));
	DL_OK(ExpertsRoutedFfn(stage,queue,shape,rows,weights,scratch,normed,&route));
	if ( status == SPARK_STATUS_OK && shape->output_f32 != 0u )
		return shape->weight_after_down != 0u ? SparkOpsRouteCombineWeightedSharedF32(stage->ops,queue,scratch->out,scratch->weights,shared,output,&route) :
			SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,"FP32 expert partials take the route weight after the down projection");
	DL_OK(shape->weight_after_down != 0u ? SparkOpsRouteCombineWeightedShared(stage->ops,queue,scratch->out,scratch->weights,shared,output,&route) :
		SparkOpsRouteCombineShared(stage->ops,queue,scratch->out,shared,output,&route));
	return status;
}
SparkStatus SparkDeviceBranchNorm(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceStepTensors *tensors, SparkTensor first,
	const SparkTensor *second, const SparkTensor *first_weight, const SparkTensor *second_weight, SparkTensor output_weight, const SparkTensor *scalar)
{
	const SparkBranchNormParams params = { .rows = tensors->rows, .dimension = stage->shape->hidden, .branch_stride = stage->shape->hidden,
		.hidden_stride = stage->shape->hidden, .branches = second != 0 ? 2u : 1u, .has_scalar = scalar != 0 ? 1u : 0u,
		.epsilon = stage->shape->post_epsilon != 0.0f ? stage->shape->post_epsilon : stage->shape->epsilon };
	return SparkOpsRmsNormBranches(stage->ops,queue,tensors->hidden,first,second,first_weight,second_weight,output_weight,scalar,&params);
}
SparkStatus SparkDeviceResidualNorm(SparkDeviceStage *stage, SparkDeviceQueue *queue, const SparkDeviceStepTensors *tensors,
	const SparkTensor *addend, SparkTensor weight, SparkTensor normed)
{
	const SparkNormParams params = { .rows = tensors->rows, .dimension = stage->shape->hidden, .input_stride = stage->shape->hidden,
		.output_stride = stage->shape->hidden, .has_addend = addend != 0 ? 1u : 0u, .write_sum = addend != 0 ? 1u : 0u,
		.epsilon = stage->shape->epsilon, .round_first = stage->shape->norm_round_first };
	return SparkOpsRmsNormResidual(stage->ops,queue,tensors->hidden,addend,weight,normed,&params);
}
SparkStatus SparkDeviceLinear(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor x, uint32_t x_stride, SparkTensor w, SparkTensor y,
	uint32_t y_stride, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension)
{
	const SparkGemvParams params = { .rows = rows, .input_dimension = input_dimension, .output_dimension = output_dimension,
		.input_stride = x_stride, .output_stride = y_stride, .projection = stage->shape->projection, .row_exact = stage->step_exact };
	return SparkOpsLinear(stage->ops,queue,x,w,y,&params);
}
SparkStatus SparkDeviceLinearWeight(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor x, uint32_t x_stride, const SparkDeviceWeight *w,
	SparkTensor y, uint32_t y_stride, uint32_t rows, uint32_t input_dimension, uint32_t output_dimension)
{
	if ( w->scale.bytes == 0u )
		return SparkDeviceLinear(stage,queue,x,x_stride,w->values,y,y_stride,rows,input_dimension,output_dimension);
	const SparkGemvParams params = { .rows = rows, .input_dimension = input_dimension, .output_dimension = output_dimension,
		.input_stride = x_stride, .output_stride = y_stride, .projection = stage->shape->projection, .row_exact = stage->step_exact,
		.scale_group = w->scale_group, .scale_stride = w->scale_group != 0u ? input_dimension / w->scale_group : (input_dimension + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K };
	return SparkOpsLinearFp8(stage->ops,queue,x,w->values,w->scale,stage->dequant,y,&params);
}

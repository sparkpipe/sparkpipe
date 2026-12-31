#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_weightd_manifest.h"

#define STAGE_SLICE_ALIGNMENT 256u

static uint64_t StagePageBytes(const SparkDeviceStageShape *shape)
{ return (uint64_t)SPARK_DEVICE_RUNNER_PAGE_SLOTS * 2u * shape->kv_heads * shape->kv_head_dimension * 2u; }

SparkStatus SparkDeviceStageRefuse(const SparkDeviceStage *stage, SparkStatus status, const char *what)
{
	fprintf(stderr,"%s: %s\n",stage && stage->shape ? stage->shape->tag : "device_stage",what);
	return status;
}

SparkStatus SparkDeviceStageOpen(SparkDeviceStage *stage, const SparkDeviceStageShape *shape, const
	SparkStageRunnerModelOpen *request)
{
	const SparkStageRunnerConfiguration *c = request->configuration;
	uint32_t degree = 0u, rank = 0u, alignment = 0u;
	SparkStatus status;
	stage->shape = shape;
	uint32_t bad_tp = c->stage_count != 1u || !c->tp_degree || c->tp_rank >= c->tp_degree;
	uint32_t bad_cap = !c->max_input_row_count || !c->state_budget_bytes;
	if ( bad_tp || bad_cap || !c->kv_pages_per_sequence || !c->resident_sequence_capacity )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"the device model runs one stage rank with rows, sequences, KV pages and a state budget"));
	if ( c->linear_weight_codec != SPARK_WEIGHT_CODEC_BF16 )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,
			"the device model reads the publisher's BF16 projections; this codec has no Metal kernels"));
	stage->services = request->services;
	stage->queue = (SparkDeviceQueue *)request->stream;
	stage->tp_degree = c->tp_degree;
	stage->tp_rank = c->tp_rank;
	stage->max_rows = c->max_input_row_count;
	stage->verify_rows = stage->max_rows < SPARK_DEVICE_STAGE_VERIFY_ROWS ? stage->max_rows :
		SPARK_DEVICE_STAGE_VERIFY_ROWS;
	stage->slots = c->resident_sequence_capacity;
	stage->pages_per_sequence = c->kv_pages_per_sequence;
	stage->max_positions = c->kv_pages_per_sequence * SPARK_DEVICE_RUNNER_PAGE_SLOTS;
	status = SparkNamedPackOpen(c->rank_pack_path,SPARK_NAMED_PACK_MAGIC,SPARK_NAMED_PACK_VERSION,
		shape->pack_alignment,&stage->pack);
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,status,"cannot open the rank pack");
	stage->pack_open = 1u;
	stage->pack_bytes = stage->pack.file_bytes;
	if ( SparkNamedPackFormatU32(&stage->pack,"alignment",&alignment) != SPARK_STATUS_OK || alignment !=
		shape->pack_alignment )
	{
		fprintf(stderr,"%s: the pack does not declare the model's %u-byte payload alignment\n",shape->tag,
			shape->pack_alignment);
		return SPARK_STATUS_TARGET_MISMATCH;
	}
	if ( SparkNamedPackConfigU32(&stage->pack,"tp_degree",&degree) != SPARK_STATUS_OK || SparkNamedPackConfigU32(
		&stage->pack,"tp_rank",&rank) != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_PARSE_ERROR,"the pack configuration lacks its topology");
	if ( degree != c->tp_degree || rank != c->tp_rank )
	{
		fprintf(stderr,"%s: pack is tp %u rank %u; the runner opened tp %u rank %u\n",shape->tag,degree,rank,
			c->tp_degree,c->tp_rank);
		return SPARK_STATUS_TARGET_MISMATCH;
	}
	status = SparkDeviceOpsAcquireLane(&stage->ops,c->tp_rank);
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,status,"the device kernel library is not available");
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageExpectConfig(SparkDeviceStage *stage, const SparkDeviceStageConfigValue *values,
	uint32_t count)
{
	uint32_t index, value;
	for ( index = 0u; index < count; index++ )
	{
		value = 0u;
		if ( SparkNamedPackConfigU32(&stage->pack,values[index].key,&value) != SPARK_STATUS_OK )
		{
			fprintf(stderr,"%s: the pack configuration lacks %s\n",stage->shape->tag,values[index].key);
			return SPARK_STATUS_PARSE_ERROR;
		}
		if ( value != values[index].value )
		{
			fprintf(stderr,"%s: the pack's %s is %u; the device model needs %u\n",stage->shape->tag,
				values[index].key,value,values[index].value);
			return SPARK_STATUS_TARGET_MISMATCH;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageReserve(SparkDeviceStage *stage, uint64_t scratch_bytes, const
	SparkDeviceStageRecurrentPlan *recurrent_pools,
	uint32_t recurrent_pool_count, uint64_t state_budget_bytes)
{
	uint32_t pool;
	if ( recurrent_pool_count > SPARK_DEVICE_STAGE_MAX_RECURRENT_POOLS )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"the recurrent state has at most eight pools"));
	for ( pool = 0u; pool < recurrent_pool_count; pool++ )
		if ( !recurrent_pools[pool].layers || !recurrent_pools[pool].width )
			return(SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
				"each recurrent pool needs layers and a width"));
	stage->scratch_bytes = scratch_bytes;
	stage->recurrent_pool_count = recurrent_pool_count;
	for ( pool = 0u; pool < recurrent_pool_count; pool++ )
	{
		stage->recurrent_pools[pool].layers = recurrent_pools[pool].layers;
		stage->recurrent_pools[pool].width = recurrent_pools[pool].width;
	}
	uint64_t rec_bytes = SparkDeviceStageRecurrentBytes(stage);
	uint64_t state_bytes = stage->slots && rec_bytes > UINT64_MAX / stage->slots ? UINT64_MAX : (
		uint64_t)stage->slots * rec_bytes;
	if ( scratch_bytes > state_budget_bytes || state_bytes > state_budget_bytes - scratch_bytes )
	{
		uint64_t total_req = scratch_bytes > UINT64_MAX - state_bytes ? UINT64_MAX : scratch_bytes +
			state_bytes;
		fprintf(stderr,"%s: state %" PRIu64 " bytes is over the %" PRIu64 "-byte budget (rows %u, slots %u)\n",
			stage->shape->tag,total_req,state_budget_bytes,stage->max_rows,stage->slots);
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageLoadEntry(
	SparkDeviceStage *stage, const char *name, const char *kind, SparkDeviceEntryOut out)
{
	SparkNamedPackEntry entry;
	if ( SparkNamedPackEntryLoad(&stage->pack,name,&entry) != SPARK_STATUS_OK || strcmp(entry.kind,kind) != 0 ||
		entry.shape_count < 1u || entry.payload_offset > UINT64_MAX - stage->pack.payload_base )
	{
		fprintf(stderr,"%s: pack tensor %s missing or not %s\n",stage->shape->tag,name,kind);
		return SPARK_STATUS_PARSE_ERROR;
	}
	*out.offset = stage->pack.payload_base + entry.payload_offset;
	*out.bytes = entry.bytes;
	if ( out.rows ) *out.rows = entry.shape[0];
	return SPARK_STATUS_OK;
}

static SparkStatus StageGeometryCheck(const SparkDeviceStage *stage, const SparkStageRunnerModelGeometry *geometry,
	uint32_t slice, uint64_t table_bytes);

SparkStatus SparkDeviceStageGeometry(SparkDeviceStage *stage, SparkStageRunnerModelGeometry *geometry)
{
	const SparkDeviceStageShape *shape = stage->shape;
	uint32_t slice = SparkCeilDivU32(shape->vocab,stage->tp_degree);
	uint64_t table_bytes = (uint64_t)slice * shape->hidden * 2u;
	uint32_t embed_rows = 0u, head_rows = 0u;
	SparkStatus status;
	*geometry = (SparkStageRunnerModelGeometry){ .hidden = shape->hidden, .vocab = shape->vocab, .total_layers =
		shape->layers, .layer_count = shape->layers,
		.rms_epsilon = shape->epsilon, .pack_bytes = stage->pack.file_bytes, .kv_layer_count = shape->kv_layers,
			.kv_layer_page_bytes = StagePageBytes(shape),
		.kv_second_layer_count = shape->index_layers, .kv_second_layer_page_bytes = shape->index_layers ?
			shape->index_page_bytes : 0u,
		.kv_shard = { 1u,0u,1u }, .recurrent_bytes = SparkDeviceStageRecurrentBytes(stage), .head_norm_f32 = 1u,
		.head_norm_round_first = shape->norm_round_first, .head_prenormed = shape->prenormed_head ? 1u : 0u,
		.logit_softcap = shape->logit_softcap, .logit_scale = shape->logit_scale, .embed_alias_first =
			shape->embed_alias_first,
		.embed_alias_count = shape->embed_alias_count, .embed_alias_row = shape->embed_alias_row };
	status = SparkDeviceStageEntry(stage,"embed","bf16",&geometry->embed_offset,&geometry->embed_bytes,&embed_rows);
	if ( status == SPARK_STATUS_OK && !shape->prenormed_head )
		status = SparkDeviceStageEntry(stage,"head_norm","f32",&geometry->head_norm_offset,
			&geometry->head_norm_bytes,0);
	if ( status == SPARK_STATUS_OK && shape->tied_head )
	{
		geometry->head_offset = geometry->embed_offset;
		geometry->head_bytes = geometry->embed_bytes;
		head_rows = embed_rows;
	}
	else if ( status == SPARK_STATUS_OK )
		status = SparkDeviceStageEntry(stage,"head","bf16",&geometry->head_offset,&geometry->head_bytes,&head_rows);
	if ( status != SPARK_STATUS_OK ) return status;
	geometry->embed_rows = embed_rows;
	geometry->head_rows = head_rows;
	return StageGeometryCheck(stage,geometry,slice,table_bytes);
}

static SparkStatus StageGeometryCheck(const SparkDeviceStage *stage, const SparkStageRunnerModelGeometry *geometry,
	uint32_t slice, uint64_t table_bytes)
{
	const SparkDeviceStageShape *shape = stage->shape;
	uint32_t bad_alias = shape->embed_alias_first >= shape->vocab ||
		shape->embed_alias_count > shape->vocab - shape->embed_alias_first;
	if ( !bad_alias )
		bad_alias = shape->embed_alias_row >= shape->vocab ||
			shape->embed_alias_row - shape->embed_alias_first < shape->embed_alias_count;
	if ( shape->embed_alias_count && bad_alias )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_SCHEMA_ERROR,
			"the embedding alias must name tokens and a row of the vocabulary, the row outside the aliased "
				"tokens"));
	uint64_t norm_b = shape->prenormed_head ? 0u : (uint64_t)shape->hidden * 4u;
	uint32_t bad_rows = !slice || geometry->embed_rows != slice || geometry->head_rows != slice;
	if ( bad_rows || geometry->embed_bytes != table_bytes || geometry->head_bytes != table_bytes ||
		geometry->head_norm_bytes != norm_b )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_SCHEMA_ERROR,
			"the pack's embedding, head or head norm has the wrong shape"));
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageBindTensor(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	const char *name, SparkDeviceTensorReq req)
{
	SparkDeviceRange range;
	uint64_t offset = 0u, bytes = 0u;
	SparkStatus status = SparkStageLoadEntry(stage,name,req.kind,(SparkDeviceEntryOut){&offset,&bytes,0});
	if ( status != SPARK_STATUS_OK ) return status;
	uint32_t bad = bytes != req.expected_bytes || offset > weights->pack_bytes || bytes > weights->pack_bytes - offset;
	if ( bad || offset % 16u != 0u || offset > UINT64_MAX - weights->pack_address ) {
		fprintf(stderr,"%s: pack tensor %s holds %" PRIu64 " bytes at %" PRIu64
			"; the model needs %" PRIu64 " aligned bytes inside the pack\n",
			stage->shape->tag,name,bytes,offset,req.expected_bytes);
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	status = SparkDeviceResolve(weights->pack_address + offset,bytes,&range);
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage,status,"the pack mapping does not hold a tensor's bytes");
	*req.tensor = (SparkTensor){range,bytes};
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageLayerWeight(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const char *name, SparkDeviceWeightReq req)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], sk[SPARK_NAMED_PACK_MAX_NAME_BYTES + 8u];
	SparkNamedPackEntry entry;
	const uint64_t elems = req.rows * req.columns;
	memset(req.weight,0,sizeof(*req.weight));
	snprintf(key,sizeof(key),"layers.%u.%s",layer,name);
	const uint32_t got = SparkNamedPackEntryLoad(&stage->pack,key,&entry) == SPARK_STATUS_OK;
	const uint32_t mxfp8 = got && !strcmp(entry.kind,"fp8");
	if ( !mxfp8 && (!got || strcmp(entry.kind,"fp8_e4m3") != 0) )
		return SparkStageBindTensor(stage,weights,key,(SparkDeviceTensorReq){"bf16",elems * 2u,&req.weight->values});
	snprintf(sk,sizeof(sk),mxfp8 ? "%s_scale" : "%s.scale",key);
	SparkStatus st = SparkStageBindTensor(stage,weights,key,
		(SparkDeviceTensorReq){mxfp8 ? "fp8" : "fp8_e4m3",elems,&req.weight->values});
	if ( st != SPARK_STATUS_OK ) return st;
	if ( mxfp8 || (SparkNamedPackEntryLoad(&stage->pack,sk,&entry) == SPARK_STATUS_OK && !strcmp(entry.kind,"u8")) ) {
		if ( req.columns % SPARK_MXFP8_GROUP )
			return SparkDeviceStageRefuse(stage,SPARK_STATUS_SCHEMA_ERROR,"an MXFP8 weight's inputs are whole groups of 32");
		req.weight->scale_group = SPARK_MXFP8_GROUP;
		return SparkStageBindTensor(stage,weights,sk,
			(SparkDeviceTensorReq){"u8",req.rows * (req.columns / SPARK_MXFP8_GROUP),&req.weight->scale});
	}
	const uint64_t groups = (req.columns + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K;
	return SparkStageBindTensor(stage,weights,sk,
		(SparkDeviceTensorReq){"f32",req.rows * groups * sizeof(float),&req.weight->scale});
}

SparkStatus SparkStageLayerTensor(
	SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const char *name, SparkDeviceTensorReq req)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(key,sizeof(key),"layers.%u.%s",layer,name);
	return SparkStageBindTensor(stage,weights,key,req);
}

uint64_t SparkDeviceStagePlan(const SparkDeviceBuffer *buffer, const SparkDeviceStageSlice *slices, uint32_t count)
{
	uint64_t cursor = 0u;
	uint32_t index;
	for ( index = 0u; index < count; index++ )
	{
		cursor = (cursor + STAGE_SLICE_ALIGNMENT - 1u) / STAGE_SLICE_ALIGNMENT * STAGE_SLICE_ALIGNMENT;
		if ( buffer ) *slices[index].target = SparkTensorAt(buffer,cursor,slices[index].bytes);
		cursor += slices[index].bytes;
	}
	return cursor;
}

static uint64_t StageMoveTableOffset(const SparkDeviceStage *stage, uint32_t table)
{ return ((uint64_t)(2u + table) * stage->verify_rows + stage->slots + 1u) * sizeof(uint32_t); }

static uint64_t StageUnitScaleOffset(const SparkDeviceStage *stage) { return StageMoveTableOffset(stage,2u); }

SparkTensor SparkDeviceStageUnitScale(const SparkDeviceStage *stage)
{ return SparkTensorAt(&stage->keep_tables,StageUnitScaleOffset(stage),SPARK_ROUTE_MAX_EXPERTS * sizeof(float)); }

SparkStatus SparkDeviceStageAllocate(SparkDeviceStage *stage, const SparkDeviceStageSlice *slices, uint32_t count)
{
	char label[96];
	uint32_t pool;
	SparkStatus status;
	if ( SparkDeviceStagePlan(0,slices,count) != stage->scratch_bytes )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_INTERNAL_ERROR,
			"the scratch plan changed after the budget was reserved"));
	snprintf(label,sizeof(label),"%s scratch",stage->shape->tag);
	status = SparkDeviceAllocate(&stage->scratch_buffer,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,stage->scratch_bytes,
		label);
	for ( pool = 0u; pool < stage->recurrent_pool_count && status == SPARK_STATUS_OK; pool++ )
	{
		snprintf(label,sizeof(label),"%s recurrent pool %u",stage->shape->tag,pool);
		status = SparkDeviceAllocate(&stage->recurrent_pools[pool].buffer,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			(uint64_t)stage->recurrent_pools[pool].layers * stage->slots * stage->recurrent_pools[pool].width,
				label);
	}
	if ( status == SPARK_STATUS_OK )
	{
		snprintf(label,sizeof(label),"%s keep tables",stage->shape->tag);
		status = SparkDeviceAllocate(&stage->keep_tables,SPARK_DEVICE_SPACE_SHARED_COHERENT,StageUnitScaleOffset(
			stage) + SPARK_ROUTE_MAX_EXPERTS * sizeof(float),label);
	}
	if ( status != SPARK_STATUS_OK ) return(SparkDeviceStageRefuse(stage,status,
		"cannot allocate the device scratch and recurrent state"));
	for ( pool = 0u; pool < stage->verify_rows; pool++ ) ((uint32_t *)stage->keep_tables.host)[pool] = pool;
	for ( pool = 0u; pool < SPARK_ROUTE_MAX_EXPERTS; pool++ ) ((float *)((uint8_t *)stage->keep_tables.host +
		StageUnitScaleOffset(stage)))[pool] = 1.0f;
	SparkDeviceStagePlan(&stage->scratch_buffer,slices,count);
	return SPARK_STATUS_OK;
}

SparkTensor SparkDeviceStageRecurrent(const SparkDeviceStage *stage, uint32_t pool, uint32_t layer)
{
	uint64_t bytes = (uint64_t)stage->slots * stage->recurrent_pools[pool].width;
	return SparkTensorAt(&stage->recurrent_pools[pool].buffer,(uint64_t)layer * bytes,bytes);
}

uint64_t SparkDeviceStageRecurrentBytes(const SparkDeviceStage *stage)
{
	uint64_t bytes = 0u;
	uint32_t pool;
	for ( pool = 0u; pool < stage->recurrent_pool_count; pool++ )
		bytes += (uint64_t)stage->recurrent_pools[pool].layers * stage->recurrent_pools[pool].width;
	return bytes;
}

static SparkStatus StageResolve(const SparkDeviceStage *stage, const void *address, uint64_t bytes, SparkTensor
	*tensor)
{
	SparkDeviceRange range;
	SparkStatus status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address,bytes,&range);
	if ( status != SPARK_STATUS_OK ) return(SparkDeviceStageRefuse(stage,status,
		"a step table is not device memory of the expected size"));
	tensor->range = range;
	tensor->bytes = bytes;
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageNoteKvRead(SparkDeviceStage *stage, uint32_t window, uint64_t position_bytes)
{
	uint32_t index;
	for ( index = 0u; index < stage->kv_read_count && stage->kv_reads[index].window != window; index++ ) continue;
	if ( index == SPARK_DEVICE_STAGE_KV_WINDOWS )
		return(SparkDeviceStageRefuse(stage,SPARK_STATUS_UNSUPPORTED,
			"a stage's attention layers use at most four distinct windows"));
	if ( index == stage->kv_read_count ) {
		stage->kv_reads[index].window = window;
		stage->kv_reads[index].position_bytes = 0u;
		stage->kv_read_count++;
	}
	stage->kv_reads[index].position_bytes += position_bytes;
	return SPARK_STATUS_OK;
}

uint64_t SparkDeviceStageStateBytes(const SparkDeviceStage *stage, uint32_t context)
{
	uint64_t bytes = 2u * SparkDeviceStageRecurrentBytes(stage);
	uint32_t index;
	for ( index = 0u; index < stage->kv_read_count; index++ )
	{
		uint32_t window = stage->kv_reads[index].window;
		bytes += (uint64_t)(window && window < context ? window : context) *
			stage->kv_reads[index].position_bytes;
	}
	return bytes;
}

static int32_t StageTreeTablesMissing(const SparkStageRunnerStep *step)
{
	if ( step->commit || step->sequences != 1u || !step->slots ) return 1;
	if ( !step->fork_positions || !step->slot_offsets || !step->parent_rows ) return 1;
	if ( !step->state_loads || !step->state_saves ) return 1;
	return !step->host_slots || !step->host_parent_rows;
}

static SparkStatus StageStepCheck(const SparkDeviceStage *stage, const SparkStageRunnerStep *step)
{
	uint32_t bad_sz = !step->rows || step->rows > stage->max_rows ||
		!step->sequences || step->sequences > stage->slots;
	uint32_t bad_ptrs = !stage->kv_attached || !step->host_positions ||
		!step->host_sequence_of_row || !step->recurrent_index;
	if ( bad_sz || bad_ptrs || !step->sequence_row_begin )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"a step needs rows and sequences within capacity, an attached KV pool and its row tables");
	uint32_t groups = 0u;
	for ( uint32_t ord = 0u; ord < step->rows; ord++ ) {
		if ( step->host_sequence_of_row[ord] >= stage->slots )
			return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
				"a row names a sequence outside the model's slots");
		if ( !ord || step->host_sequence_of_row[ord] != step->host_sequence_of_row[ord - 1u] )
			groups++;
	}
	if ( groups != step->sequences )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"each step sequence must own one contiguous run of rows");
	if ( !step->commit && step->rows > stage->verify_rows )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"a verify step holds more rows than the stage keeps for its replay");
	if ( step->tree && StageTreeTablesMissing(step) )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"a tree step verifies one sequence and carries its slot, fork, parent and state tables");
	return SPARK_STATUS_OK;
}

static SparkStatus StageStepResolve(const SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	SparkDeviceStepTensors *tensors);

SparkStatus SparkDeviceStageStepTables(SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	SparkDeviceStepTensors *tensors)
{
	SparkStatus status = StageStepCheck(stage,step);
	if ( status != SPARK_STATUS_OK ) return status;
	stage->step_exact = !step->commit ? 1u : 0u;
	*tensors = (SparkDeviceStepTensors){ .row_identity = SparkTensorAt(&stage->keep_tables,0u,(
		uint64_t)stage->verify_rows * sizeof(uint32_t)),
		.rows = step->rows, .host_positions = step->host_positions, .host_sequence_of_row =
			step->host_sequence_of_row,
		.tree = step->tree ? 1u : 0u, .host_slots = step->tree ? step->host_slots :
			step->host_positions,
		.host_parent_rows = step->tree ? step->host_parent_rows : 0,
		.sequences = { .sequences = step->sequences, .commit = step->commit, .tree = step->tree ? 1u : 0u } };
	return StageStepResolve(stage,step,tensors);
}

static SparkStatus StageStepResolve(const SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	SparkDeviceStepTensors *tensors)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t i;
	uint64_t rb = (uint64_t)step->rows * 4u, sb = (uint64_t)step->sequences * 4u;
	uint32_t tr = step->tree;
	const struct {
		uint32_t need;
		const void *addr;
		uint64_t bytes;
		SparkTensor *out;
	} items[] = {
		{ 1u,step->hidden_bf16,(uint64_t)step->rows * stage->shape->hidden * 2u,&tensors->hidden },
		{ 1u,step->positions,rb,&tensors->positions },
		{ tr,step->slots,rb,&tensors->slots }, { tr,step->fork_positions,rb,&tensors->fork_positions },
		{ tr,step->slot_offsets,rb,&tensors->slot_offsets }, { tr,step->parent_rows,rb,
			&tensors->sequences.parent_rows },
		{ tr,step->state_loads,rb,&tensors->sequences.state_loads }, { tr,step->state_saves,rb,
			&tensors->sequences.state_saves },
		{ 1u,step->sequence_of_row,rb,&tensors->sequence_of_row },
		{ step->token_ids != 0,step->token_ids,rb,&tensors->token_ids },
		{ 1u,step->recurrent_index,sb,&tensors->sequences.state_index },
		{ 1u,step->sequence_row_begin,sb + 4u,&tensors->sequences.row_begin }
	};
	for ( i = 0u; status == SPARK_STATUS_OK && i < 12u; i++ )
		if ( items[i].need ) status = StageResolve(stage,items[i].addr,items[i].bytes,items[i].out);
	if ( status == SPARK_STATUS_OK && !step->tree ) tensors->slots = tensors->positions;
	if ( status == SPARK_STATUS_OK && step->route_override )
	{
		if ( !step->route_override_width || step->route_override_width > SPARK_ROUTE_MAX_TOP_K )
			return(SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
				"a route override needs between 1 and 16 experts per row"));
		status = StageResolve(stage,step->route_override,(uint64_t)stage->shape->layers * step->rows *
			step->route_override_width * sizeof(uint32_t),&tensors->route_override);
		tensors->route_override_width = step->route_override_width;
	}
	return status;
}

static SparkStatus StageHostTable(const SparkDeviceStage *stage, const uint32_t *address, uint64_t count, const
	uint32_t **host)
{
	SparkDeviceRange range;
	SparkStatus status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address,count * sizeof(uint32_t),&range);
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceHostOf(range,count * sizeof(uint32_t),(void **)host);
	return(status == SPARK_STATUS_OK ? SPARK_STATUS_OK : SparkDeviceStageRefuse(stage,status,
		"keep_rows needs host-visible kept counts and row tables"));
}

static SparkStatus StageKeepPathWalk(SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	const uint32_t *path, uint32_t b1, SparkDeviceKeepTensors *keep)
{
	uint32_t *ids = (uint32_t *)stage->keep_tables.host + stage->verify_rows;
	uint32_t *sources = (uint32_t *)((uint8_t *)stage->keep_tables.host + StageMoveTableOffset(stage,0u));
	uint32_t *destinations = (uint32_t *)((uint8_t *)stage->keep_tables.host + StageMoveTableOffset(stage,1u));
	uint32_t moves = 0u;
	for ( uint32_t idx = 0u; idx < b1; idx++ ) {
		uint32_t row = path[idx], want_p = !idx ? SPARK_STAGE_RUNNER_NO_ROW : path[idx - 1u];
		uint32_t dst_slot = step->host_slots[path[0]] + idx;
		if ( row >= step->rows || step->host_parent_rows[row] != want_p )
			return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
				"a tree keep's path must run from the anchor along parent rows");
		if ( step->host_slots[row] != dst_slot ) {
			sources[moves] = step->host_slots[row];
			destinations[moves] = dst_slot;
			moves++;
		}
		ids[idx] = row;
	}
	keep->rows = b1;
	keep->moves = moves;
	return SPARK_STATUS_OK;
}

static SparkStatus StageKeepPath(SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	const uint32_t *host_kept, const uint32_t *host_begin, SparkDeviceKeepTensors *keep)
{
	uint32_t *begin = (uint32_t *)stage->keep_tables.host + 2u * stage->verify_rows;
	const uint32_t *path = 0;
	if ( step->sequences != 1u || !step->host_slots || !step->host_parent_rows || host_begin[1] > step->rows )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"a tree keep names one sequence's root path");
	if ( host_begin[0] != 0u || host_kept[0] != host_begin[1] || !host_kept[0] )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"a tree keep's path lengths must match its kept counts");
	SparkStatus status = StageHostTable(stage,step->sequence_row_indices,host_begin[1],&path);
	if ( status != SPARK_STATUS_OK ) return status;
	status = StageKeepPathWalk(stage,step,path,host_begin[1],keep);
	if ( status != SPARK_STATUS_OK ) return status;
	begin[0] = 0u;
	begin[1] = host_begin[1];
	uint64_t mv_b = (uint64_t)stage->verify_rows * sizeof(uint32_t);
	keep->move_sources = SparkTensorAt(&stage->keep_tables,StageMoveTableOffset(stage,0u),mv_b);
	keep->move_destinations = SparkTensorAt(&stage->keep_tables,StageMoveTableOffset(stage,1u),mv_b);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageKeepTables(SparkDeviceStage *stage, const SparkStageRunnerStep *step,
	const uint32_t *kept, SparkDeviceKeepTensors *keep)
{
	uint32_t *table = (uint32_t *)stage->keep_tables.host;
	uint32_t *ids = table + stage->verify_rows, *begin = ids + stage->verify_rows;
	const uint32_t *host_kept = 0, *host_begin = 0;
	if ( step->commit || step->rows > stage->verify_rows || step->sequences > stage->slots )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"keep_rows follows a verify step within the stage's verify rows");
	memset(keep,0,sizeof(*keep));
	SparkStatus status = StageHostTable(stage,kept,step->sequences,&host_kept);
	if ( status == SPARK_STATUS_OK )
		status = StageHostTable(stage,step->sequence_row_begin,(uint64_t)step->sequences + 1u,&host_begin);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( step->tree ) {
		status = StageKeepPath(stage,step,host_kept,host_begin,keep);
	} else {
		uint32_t count = 0u;
		for ( uint32_t seq = 0u; seq < step->sequences; seq++ ) {
			if ( host_kept[seq] > host_begin[seq + 1u] - host_begin[seq] )
				return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
					"a sequence keeps more rows than its verify step held");
			begin[seq] = count;
			for ( uint32_t r = 0u; r < host_kept[seq]; r++ ) ids[count++] = host_begin[seq] + r;
		}
		begin[step->sequences] = count;
		keep->rows = count;
	}
	if ( status != SPARK_STATUS_OK ) return status;
	uint64_t vr_b = (uint64_t)stage->verify_rows * sizeof(uint32_t);
	keep->frame_rows = step->rows;
	keep->kept_rows = SparkTensorAt(&stage->keep_tables,vr_b,vr_b);
	keep->sequences.row_begin = SparkTensorAt(&stage->keep_tables,2u * vr_b,((uint64_t)step->sequences + 1u) * 4u);
	keep->sequences.sequences = step->sequences;
	keep->sequences.commit = 1u;
	return StageResolve(stage,step->recurrent_index,(uint64_t)step->sequences * 4u,&keep->sequences.state_index);
}

SparkStatus SparkDeviceStageKeepRelocate(SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkStageRunnerStep *step, const SparkDeviceKeepTensors *keep)
{
	uint32_t slot_halfwords = stage->shape->kv_heads * 2u * stage->shape->kv_head_dimension;
	SparkDeviceStepTensors tensors;
	if ( !keep->moves ) return SPARK_STATUS_OK;
	if ( slot_halfwords % 2u != 0u || keep->moves > stage->verify_rows )
		return SparkDeviceStageRefuse(stage,SPARK_STATUS_INVALID_ARGUMENT,
			"the KV slot width must split in two for a tree relocation");
	memset(&tensors,0,sizeof(tensors));
	SparkStatus status = StageResolve(stage,step->sequence_of_row,(uint64_t)step->rows * 4u,&tensors.sequence_of_row);
	if ( status != SPARK_STATUS_OK ) return status;
	const SparkKvParams move = { .rows = keep->moves, .kv_heads = 1u, .head_dimension = slot_halfwords / 2u,
		.value_dimension = slot_halfwords / 2u, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.pages_per_sequence = stage->pages_per_sequence, .pool_pages = stage->pool_pages };
	for ( uint32_t layer = 0u; layer < stage->shape->kv_layers && status == SPARK_STATUS_OK; layer++ ) {
		SparkOpsPaged paged = SparkDeviceStagePaged(stage,&tensors,layer);
		paged.kv_heads = 1u;
		status = SparkOpsKvMove(stage->ops,queue,&paged,keep->move_sources,keep->move_destinations,&move);
	}
	return status;
}

SparkIndexerCache SparkDeviceStageIndexCache(const SparkDeviceStage *stage, uint32_t index_layer)
{
	if ( index_layer >= stage->shape->index_layers || !stage->kv_attached ) return (SparkIndexerCache){ 0 };
	return((SparkIndexerCache){ .pool = SparkTensorSlice(stage->index_pool,(uint64_t)index_layer *
		stage->index_layer_stride,stage->index_layer_stride),
		.page_table = stage->page_table, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence =
			stage->pages_per_sequence,
		.pool_pages = stage->pool_pages, .sequences = stage->slots });
}

SparkOpsPaged SparkDeviceStagePaged(const SparkDeviceStage *stage, const SparkDeviceStepTensors *tensors, uint32_t
	kv_layer)
{
	return((SparkOpsPaged){ .pool = SparkTensorSlice(stage->kv_pool,(uint64_t)kv_layer * stage->kv_layer_stride,
		stage->kv_layer_stride),
		.page_table = stage->page_table, .sequence_of_row = tensors->sequence_of_row, .positions =
			tensors->positions,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = stage->pages_per_sequence, .pool_pages
			= stage->pool_pages,
		.kv_heads = stage->shape->kv_heads, .tree = tensors->tree, .slots = tensors->tree ? tensors->slots :
			tensors->positions,
		.fork_positions = tensors->fork_positions, .slot_offsets = tensors->slot_offsets });
}

void SparkDeviceStageNoteRouted(SparkDeviceStage *stage, uint64_t bytes, uint32_t experts, uint32_t top_k)
{
	stage->routed_bytes += bytes;
	stage->routed_bytes_per_token += bytes / experts * top_k / stage->tp_degree;
}

void SparkDeviceStageLayerDone(const SparkDeviceStage *stage, uint32_t layer)
{ if ( stage->services && stage->services->layer_done ) stage->services->layer_done(
	stage->services->context,layer); }

typedef struct StageRoundSpec {
	uint32_t op, rows, width;
} StageRoundSpec;

static SparkStatus StageRound(SparkDeviceStage *stage, SparkDeviceQueue *queue,
	StageRoundSpec spec, SparkTensor local, SparkTensor full)
{
	SparkDeviceAddress src = 0u, dst = 0u;
	SparkStatus st;
	if ( !stage->services || !stage->services->round )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_UNSUPPORTED, "a TP stage needs the runner's collective round");
	st = SparkDeviceAddressOf(local.range, local.bytes, &src);
	if ( st == SPARK_STATUS_OK ) st = SparkDeviceAddressOf(full.range, full.bytes, &dst);
	if ( st != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(stage, st, "a collective tensor has no device address");
	return stage->services->round(stage->services->context, queue, spec.op, SPARK_STAGE_RUNNER_ROUND_ALL,
		spec.rows, spec.width, (const void *)(uintptr_t)src, (void *)(uintptr_t)dst);
}

SparkStatus SparkDeviceStageAllReduce(SparkDeviceStage *stage,
		SparkDeviceQueue *queue, SparkTensor rows, uint32_t count)
{ return SparkStageReduceWidth(stage, queue, rows, count, stage->shape->hidden); }

SparkStatus SparkStageReduceWidth(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor rows,
	uint32_t count, uint32_t width)
{
	if ( stage->tp_degree <= 1u ) return SPARK_STATUS_OK;
	if ( !width || rows.bytes < (uint64_t)count * width * sizeof(uint16_t) )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT,
			"an all-reduce covers whole rows of its width inside its tensor");
	return StageRound(stage, queue, (StageRoundSpec){ SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		count, width == stage->shape->hidden ? 0u : width }, rows, rows);
}

SparkStatus SparkStageReduceFp(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor partial,
	SparkTensor rows, uint32_t count)
{
	uint64_t elements = (uint64_t)count * stage->shape->hidden;
	if ( !count || partial.bytes < elements * sizeof(float) || rows.bytes < elements * sizeof(uint16_t) )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT,
			"an FP32 all-reduce reads whole FP32 rows and writes whole BF16 rows");
	if ( stage->tp_degree <= 1u ) return SparkOpsRankSumF32(stage->ops, queue, partial, rows, 1u, elements);
	return StageRound(stage, queue,
		(StageRoundSpec){ SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32, count, 0u }, partial, rows);
}

SparkStatus SparkStageGatherRows(
	SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkDeviceGatherReq req)
{
	uint64_t bytes = (uint64_t)req.count * req.width * sizeof(uint16_t), all = bytes * stage->tp_degree;
	if ( req.local.bytes < bytes || req.gathered.bytes < all || req.rows.bytes < all )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT,
			"a row gather needs each rank's rows and room for every rank's");
	SparkStatus st = StageRound(stage, queue,
		(StageRoundSpec){ SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, req.count, req.width },
		SparkTensorSlice(req.local, 0u, bytes), SparkTensorSlice(req.gathered, 0u, all));
	return st == SPARK_STATUS_OK ?
		SparkOpsRankRows(stage->ops, queue, req.gathered, req.rows, stage->tp_degree, req.count, req.width) : st;
}

static SparkStatus StageDumpOpen(SparkDeviceStage *stage)
{
#ifdef DEBUG
	if ( !stage->dump_checked && !stage->tp_rank )
	{
		const char *path = getenv("SPARK_DEVICE_LAYER_DUMP");
		stage->dump_checked = 1u;
		if ( path && path[0] != 0 )
		{
			stage->dump = fopen(path, "wb");
			if ( !stage->dump )
				return SparkDeviceStageRefuse(stage, SPARK_STATUS_IO_ERROR, "cannot open SPARK_DEVICE_LAYER_DUMP");
		}
	}
#else
	(void)stage;
#endif
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageDumpRows(
	SparkDeviceStage *stage, SparkDeviceQueue *queue,
	const SparkDeviceStepTensors *tensors, SparkDeviceDumpReq req)
{
	uint64_t bytes = (uint64_t)tensors->rows * req.width * sizeof(uint16_t);
	uint32_t header[4] = { 0x4c445344u, req.layer, tensors->rows, req.width };
	SparkStatus st = StageDumpOpen(stage);
	if ( st != SPARK_STATUS_OK || !stage->dump ) return st;
	if ( req.rows.bytes < bytes || !tensors->host_positions )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT,
			"a layer dump needs the step's rows and host positions");
	if ( stage->dump_buffer.bytes < bytes ) {
		if ( stage->dump_buffer.handle ) SparkDeviceFree(&stage->dump_buffer);
		st = SparkDeviceAllocate(&stage->dump_buffer, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes, "device layer dump");
		if ( st != SPARK_STATUS_OK ) return SparkDeviceStageRefuse(stage, st, "cannot allocate the layer dump buffer");
	}
	st = SparkDeviceCopy(queue, SparkTensorAt(&stage->dump_buffer, 0u, bytes).range, req.rows.range, bytes);
	if ( st == SPARK_STATUS_OK ) st = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	if ( st != SPARK_STATUS_OK ) return SparkDeviceStageRefuse(stage, st, "cannot read a layer back for the dump");
	FILE *fp = (FILE *)stage->dump;
	uint32_t ok = fwrite(header, sizeof(header), 1u, fp) == 1u &&
		fwrite(tensors->host_positions, sizeof(uint32_t), tensors->rows, fp) == tensors->rows;
	ok = ok && fwrite(stage->dump_buffer.host, 1u, (size_t)bytes, fp) == (size_t)bytes && !fflush(fp);
	return ok ? SPARK_STATUS_OK : SparkDeviceStageRefuse(stage, SPARK_STATUS_IO_ERROR, "cannot write the layer dump");
}

static void stage_model_free(void *model)
{
	free(model);
}

void SparkDeviceStageClose(void *model)
{
	SparkDeviceStage *stage = (SparkDeviceStage *)model;
	SparkDeviceBuffer *bufs[4];
	uint32_t i;
	if ( !stage ) return;
	if ( stage->dump ) fclose((FILE *)stage->dump);
	bufs[0] = &stage->dump_buffer;
	bufs[1] = &stage->scratch_buffer;
	bufs[2] = &stage->keep_tables;
	bufs[3] = &stage->route_tables;
	for ( i = 0u; i < 4u; i++ ) if ( bufs[i]->handle ) SparkDeviceFree(bufs[i]);
	for ( i = 0u; i < stage->recurrent_pool_count; i++ )
		if ( stage->recurrent_pools[i].buffer.handle ) SparkDeviceFree(&stage->recurrent_pools[i].buffer);
	if ( stage->ops ) SparkDeviceOpsRelease(stage->ops);
	if ( stage->pack_open ) SparkNamedPackClose(&stage->pack);
	stage_model_free(model);
}

SparkStatus SparkDeviceStageManifestCheck(void *model, const struct SparkWeightdManifest *manifest)
{
	return(!manifest || manifest->range_count ?
		SparkDeviceStageRefuse((const SparkDeviceStage *)model,SPARK_STATUS_SCHEMA_ERROR,
			"a dense pack's weightd manifest carries no expert ranges") : SPARK_STATUS_OK);
}

SparkStatus SparkDeviceStageBindWeightd(void *model, struct SparkWeightdLazyPack *lazy_pack,
	SparkStageRunnerModelGeometry *geometry)
{
	(void)lazy_pack;
	(void)geometry;
	return(SparkDeviceStageRefuse((const SparkDeviceStage *)model,SPARK_STATUS_UNSUPPORTED,
		"weightd lazy packs are CUDA arenas; the device model binds the device runner's mapping through "
			"bind_device"));
}

SparkStatus SparkDeviceStageSideband(DEVICE_STAGE_SIDEBAND_ARGS)
{
	(void)to_buffer;
	(void)hidden;
	(void)buffer;
	(void)bytes;
	(void)rows;
	(void)device_queue;
	return SparkDeviceStageRefuse((const SparkDeviceStage *)model, SPARK_STATUS_UNSUPPORTED,
		"the device model has no sideband");
}

static uint32_t StageKvPoolValid(const SparkDeviceStage *stage, const SparkStageRunnerKv *kv, uint64_t page_bytes)
{
	uint32_t idx = stage->shape->index_layers;
	uint64_t idx_bytes = stage->shape->index_page_bytes;
	if ( !kv || kv->layer_count != stage->shape->kv_layers || kv->layer_page_bytes != page_bytes ) return 0u;
	if ( kv->sequence_count > stage->slots || kv->page_table_stride != stage->pages_per_sequence ) return 0u;
	if ( !kv->pool_page_count || kv->layer_stride_bytes < (uint64_t)kv->pool_page_count * page_bytes ) return 0u;
	if ( kv->context_shard.degree != 1u ) return 0u;
	if ( !idx ) return kv->second_pool == 0;
	if ( !kv->second_pool || kv->second_layer_count != idx || kv->second_layer_page_bytes != idx_bytes ) return 0u;
	return kv->second_layer_stride_bytes >= (uint64_t)kv->pool_page_count * idx_bytes;
}

SparkStatus SparkDeviceStageAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	SparkDeviceStage *stage = (SparkDeviceStage *)model;
	uint64_t page_bytes = StagePageBytes(stage->shape);
	uint32_t index_layers = stage->shape->index_layers;
	SparkStatus st;
	if ( !StageKvPoolValid(stage, kv, page_bytes) )
	{
		fprintf(stderr,
			"%s: the KV pool must hold %u layers of %u-slot pages for the model's slots, unsharded, and its "
			"second pool %u index-key layers\n",
			stage->shape->tag, stage->shape->kv_layers, SPARK_DEVICE_RUNNER_PAGE_SLOTS, index_layers);
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	st = StageResolve(stage, kv->pool, (uint64_t)kv->layer_count * kv->layer_stride_bytes, &stage->kv_pool);
	if ( st == SPARK_STATUS_OK && index_layers )
		st = StageResolve(stage, kv->second_pool,
			(uint64_t)index_layers * kv->second_layer_stride_bytes, &stage->index_pool);
	if ( st == SPARK_STATUS_OK )
		st = StageResolve(stage, kv->page_table,
			(uint64_t)kv->sequence_count * kv->page_table_stride * 4u, &stage->page_table);
	if ( st != SPARK_STATUS_OK ) return st;
	stage->kv_layer_stride = kv->layer_stride_bytes;
	stage->index_layer_stride = index_layers ? kv->second_layer_stride_bytes : 0u;
	stage->pool_pages = kv->pool_page_count;
	stage->kv_attached = 1u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRecurrentCopy(DEVICE_STAGE_RECCOPY_ARGS)
{
	SparkDeviceStage *stage = (SparkDeviceStage *)model;
	SparkDeviceQueue *q = device_queue ? device_queue : stage->queue;
	SparkTensor packed;
	uint64_t cursor = 0u;
	uint32_t pool, layer;
	SparkStatus st;
	if ( slot >= stage->slots || bytes != SparkDeviceStageRecurrentBytes(stage) || !bytes || !q )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT,
			"recurrent copy needs a slot, the model's recurrent size and a queue");
	st = StageResolve(stage, buffer, bytes, &packed);
	for ( pool = 0u; pool < stage->recurrent_pool_count && st == SPARK_STATUS_OK; pool++ )
	{
		uint64_t width = stage->recurrent_pools[pool].width;
		for ( layer = 0u; layer < stage->recurrent_pools[pool].layers && st == SPARK_STATUS_OK; layer++ )
		{
			SparkDeviceRange res = { &stage->recurrent_pools[pool].buffer,
				((uint64_t)layer * stage->slots + slot) * width };
			SparkDeviceRange stg = { packed.range.buffer, packed.range.offset + cursor };
			st = to_buffer ? SparkDeviceCopy(q, stg, res, width) : SparkDeviceCopy(q, res, stg, width);
			cursor += width;
		}
	}
	if ( st == SPARK_STATUS_OK && !device_queue ) st = SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER);
	return st;
}

SparkStatus SparkDeviceStageResetSlot(void *model, uint32_t slot, SparkDeviceQueue *queue)
{
	SparkDeviceStage *stage = (SparkDeviceStage *)model;
	uint32_t pool, layer;
	SparkStatus st = SPARK_STATUS_OK;
	if ( slot >= stage->slots || !queue )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT, "reset needs a slot and a queue");
	for ( pool = 0u; pool < stage->recurrent_pool_count && st == SPARK_STATUS_OK; pool++ )
		for ( layer = 0u; layer < stage->recurrent_pools[pool].layers && st == SPARK_STATUS_OK; layer++ )
		{
			SparkDeviceRange res = { &stage->recurrent_pools[pool].buffer,
				((uint64_t)layer * stage->slots + slot) * stage->recurrent_pools[pool].width };
			st = SparkDeviceFill(queue, res, 0u, stage->recurrent_pools[pool].width);
		}
	return st;
}

const void *SparkDeviceStageProbeBuffers(void *model) { return model; }

void SparkDeviceStageReport(void *model, uint32_t rank)
{
	const SparkDeviceStage *stage = (const SparkDeviceStage *)model;
	uint64_t rec_bytes = (uint64_t)stage->slots * SparkDeviceStageRecurrentBytes(stage);
	fprintf(stderr,
		"DEVICE-STAGE tag=%s rank=%u scratch_bytes=%" PRIu64
		" recurrent_bytes=%" PRIu64 " slots=%u rows=%u positions=%u\n",
		stage->shape->tag, rank, stage->scratch_bytes, rec_bytes,
		stage->slots, stage->max_rows, stage->max_positions);
}

SparkStatus SparkDeviceStageLane(void *model, uint32_t lane, const SparkStageRunnerStep *step,
	const SparkStageRunnerServices *services, void **lane_model)
{
	(void)lane;
	(void)step;
	(void)services;
	(void)lane_model;
	return SparkDeviceStageRefuse((const SparkDeviceStage *)model, SPARK_STATUS_UNSUPPORTED,
		"the device runner has one execution lane");
}

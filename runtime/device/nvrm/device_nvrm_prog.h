#pragma once

static uint32_t NvrmSlotFree(const NvrmQueue *nvrm, uint64_t start, uint64_t end)
{
	uint64_t tail;
	if ( end <= start || start > nvrm->slots.bytes || end - start > nvrm->slots.bytes - start ) return 0u;
	if ( !nvrm->slot_count ) return 1u;
	if ( nvrm->slot_count == NVRM_SLOT_RECORDS ) return 0u;
	tail = nvrm->slot_records[nvrm->slot_first].start;
	if ( tail < nvrm->slot_head ) return start >= nvrm->slot_head || end <= tail ? 1u : 0u;
	if ( tail > nvrm->slot_head ) return start >= nvrm->slot_head && end <= tail ? 1u : 0u;
	return 0u;
}

static SparkStatus NvrmSlot(NvrmQueue *nvrm, uint32_t bytes, const char *owner, uint64_t *start)
{
	uint64_t completed;
	if ( !bytes || bytes > NVRM_SLOT_RING_BYTES )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_launch",owner,0,
			"launch slot exceeds 16 MiB ring");
	if ( !nvrm->slots.bytes )
		NVRM_TRY(SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_SLOT_RING_BYTES,
		SparkNvrmLaunchControlKind(&nvrm_gpu),&nvrm->slots,owner));
	*start = nvrm->slot_head + bytes <= nvrm->slots.bytes ? nvrm->slot_head : 0u;
	if ( NvrmSlotFree(nvrm,*start,*start + bytes) ) return SPARK_STATUS_OK;
	completed = SparkNvrmChannelCompleted(&nvrm->channel);
	while ( nvrm->slot_count && nvrm->slot_records[nvrm->slot_first].value <= completed ) {
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	while ( !NvrmSlotFree(nvrm,*start,*start + bytes) ) {
		NVRM_TRY(NvrmWaitChannel(nvrm->queue->id,&nvrm->channel,nvrm->slot_records[nvrm->slot_first].value,
		"kernel_launch"));
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	return SPARK_STATUS_OK;
}

static void NvrmSlotTaken(NvrmQueue *nvrm, uint64_t start, uint32_t bytes, uint64_t value)
{
	SparkNvrmSegment *record = &nvrm->slot_records[(nvrm->slot_first + nvrm->slot_count) % NVRM_SLOT_RECORDS];
	record->start = start;
	record->end = start + bytes;
	record->value = value;
	nvrm->slot_count++;
	nvrm->slot_head = start + bytes;
}

static void NvrmLaunchRequestFill(const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch,
		SparkNvrmLaunchRequest *request)
{
	NvrmKernel *compiled = (NvrmKernel *)kernel->backend;
	request->kernel = compiled->kernel;
	request->grid[0] = launch->groups.x;
	request->grid[1] = launch->groups.y;
	request->grid[2] = launch->groups.z;
	request->block[0] = launch->threads.x;
	request->block[1] = launch->threads.y;
	request->block[2] = launch->threads.z;
	request->dynamic_shared_bytes = launch->shared_bytes;
	request->arguments = launch->constants;
	request->argument_bytes = launch->constant_bytes;
	request->cluster[0] = launch->cluster.x;
	request->cluster[1] = launch->cluster.y;
	request->cluster[2] = launch->cluster.z;
	request->dependent = launch->dependent;
	request->qmd_cache = &compiled->qmd_cache;
}

static SparkStatus NvrmBindingsRefused(const SparkDeviceKernel *kernel, const char *operation)
{
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,operation,kernel->name,0,
		"nvrm kernels take every argument in their parameter block; pass it as the launch's constants");
}

static SparkStatus NvrmLaunchSubmit(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel,
		const SparkDeviceLaunch *launch, NvrmOperation op)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const NvrmKernel *compiled = (const NvrmKernel *)kernel->backend;
	SparkNvrmLaunchRequest request;
	uint32_t bytes = SparkNvrmLaunchSlotBytes(compiled->kernel);
	uint64_t value = 0u,start = 0u;
	memset(&request,0,sizeof(request));
	NVRM_TRY(NvrmSlot(nvrm,bytes,queue->owner,&start));
	request.slot = nvrm->slots.cpu + start;
	request.slot_address = nvrm->slots.address + start;
	request.slot_bytes = bytes;
	NvrmLaunchRequestFill(kernel,launch,&request);
	NVRM_TRY(SparkNvrmLaunch(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&compiled->library->program,&request,
		&value,queue->owner));
	if ( SparkNvrmOverlayStatsEnabled() &&
		compiled->overlay_index >= 0 ) SparkNvrmOverlayRecord((uint32_t)compiled->overlay_index,1u,0u);
	NvrmSlotTaken(nvrm,start,bytes,value);
	memcpy(nvrm->kernel,kernel->name,sizeof(nvrm->kernel));
	nvrm->kernel_sequence = queue->submitted;
	NvrmEnd(queue,op,kernel);
	return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceBackendKernelLaunch(SparkDeviceQueue *queue, const SparkDeviceKernel *kernel,
		const SparkDeviceLaunch *launch, SparkDeviceAllocation *const *allocations)
{
	(void)allocations;
	if ( launch->binding_count ) return NvrmBindingsRefused(kernel,"kernel_launch");
	NVRM_TRY(NvrmRoom(queue,"kernel_launch"));
	return NvrmLaunchSubmit(queue,kernel,launch,NVRM_OPERATION_LAUNCH);
}



#define NvrmProgLowers SparkDeviceBackendProgramLowersCopies
#define NvrmTmapOnDev SparkDeviceBackendTensorMapOnDevice
#define NvrmTmapEncode SparkDeviceBackendTensorMapEncode

uint32_t NvrmProgLowers(void) { return 1u; }
uint32_t SparkDeviceBackendProgramNative(void) { return 0u; }

SparkStatus SparkDeviceBackendProgramReplay(SparkDeviceQueue *queue)
{
	SparkStatus s = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, "program_run", queue->owner, 0,
		"the nvrm backend runs programs from their prebuilt segments, "
		"never by replaying their operations one by one");
	SPARK_FAIL(s);
}

SparkStatus SparkDeviceBackendProgramBegin(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	(void)queue;
	(void)program;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramPatch(SparkDeviceQueue *q, SparkDeviceProgram *p, SparkDevicePlace *pl)
{
	(void)q;
	(void)pl;
	return SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR, "program_patch", p->name, 0,
		"the nvrm backend records programs in the device layer");
}

SparkStatus SparkDeviceBackendProgramEnd(SparkDeviceQueue *q, SparkDeviceProgram *p)
{
	(void)q;
	return SparkDeviceRecordError(SPARK_STATUS_INTERNAL_ERROR, "program_finish", p->name, 0,
		"the nvrm backend records programs in the device layer");
}

static void NvrmImageFree(NvrmImage *image)
{
	SparkDeviceProgramOpRelease(image->ops[0]);
	SparkDeviceProgramOpRelease(image->ops[1]);
	SparkNvrmLatchRangeGive(image->latch, image->latch_count);
	if ( image->memory.bytes )
		SparkNvrmMemoryRelease(&nvrm_gpu, &image->memory);
	RegArenaClear(&image->arena);
	NvrmPoolRecycle(&nvrm_image_pool, &image->free_link);
}

static SparkStatus NvrmImageDescribe(NvrmImage *image, uint32_t ring,
		const SparkDeviceProgram *program, uint32_t node, const SparkDeviceLaunch *launch)
{
	const SparkDeviceKernel *kernel = image->kernels[node];
	const NvrmKernel *compiled = (const NvrmKernel *)kernel->backend;
	const SparkNvrmStep *step = &image->steps[node];
	uint64_t base = (uint64_t)ring * image->ring_stride;
	uint32_t latch_base = image->latch + ring * image->step_count;
	SparkNvrmLaunchRequest request;
	memset(&request,0,sizeof(request));
	NvrmLaunchRequestFill(kernel,launch,&request);
	request.dependent = 0u;
	request.slot = image->memory.cpu + base + image->slots + step->slot;
	request.slot_address = image->memory.address + base + image->slots + step->slot;
	request.slot_bytes = step->slot_bytes;
	uint32_t need_release = (node + 1u == image->step_count ||
		image->steps[node + 1u].kind != SPARK_NVRM_STEP_LAUNCH) ? 1u : 0u;
	uint32_t next_latched = (node + 1u < image->step_count &&
		image->steps[node + 1u].chained == SPARK_NVRM_CHAIN_LATCH) ? 1u : 0u;
	if ( need_release ) {
		request.release_address = image->memory.address + base;
		request.release_payload = (uint64_t)node + 1u;
	}
	request.latch_arrive = next_latched ? latch_base + node : 0u;
	request.latch_wait = step->chained == SPARK_NVRM_CHAIN_LATCH ? latch_base + node - 1u : 0u;
	if ( node + 1u < image->step_count && image->steps[node + 1u].chained == SPARK_NVRM_CHAIN_QMD )
		request.next_qmd_address = image->memory.address + base + image->slots + image->steps[node + 1u].slot;
	return SparkNvrmLaunchDescribe(&nvrm_gpu,&compiled->library->program,&request,program->name);
}

static SparkStatus NvrmImageRefuse(const SparkDeviceProgram *program, const char *text)
{
	SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"program_finish",
		program->name,0,text);
	SPARK_FAIL(status);
}

static uint32_t NvrmOpAddressable(const SparkDeviceBuffer *buffer)
{
	return buffer->device && buffer->space != SPARK_DEVICE_SPACE_HOST_PAGEABLE ? 1u : 0u;
}

static SparkStatus NvrmOpRefuse(const SparkDeviceProgram *program, uint32_t index, const char *problem)
{
	const SparkDeviceNode *node = &program->nodes[index];
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
	const char *after = "no kernel";
	uint32_t back;
	for ( back = index; back > 0u; back-- )
		if ( program->nodes[back - 1u].kind == SPARK_DEVICE_NODE_LAUNCH ) {
			after = program->nodes[back - 1u].kernel->name;
			break;
		}
	snprintf(text,sizeof(text),"node %u of %u, a %s of %" PRIu64 " bytes after kernel %.60s: %s", index,
		program->node_count,
		node->kind == SPARK_DEVICE_NODE_COPY ? "copy" : "fill", (uint64_t)node->bytes,after,problem);
	return NvrmImageRefuse(program,text);
}


static SparkStatus NvrmOpLaunchValues(const uint64_t values[3], const SparkDeviceKernel *kernel,
	SparkDeviceLaunch *launch, uint8_t *block)
{
	uint64_t groups = (values[2] + NVRM_OP_BLOCK_BYTES - 1u) / NVRM_OP_BLOCK_BYTES;
	if ( !kernel->info.parameters || kernel->info.parameter_count != 3u ||
		kernel->info.parameter_bytes > NVRM_OP_PARAMETER_BYTES )
		return SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH, "program_finish", kernel->name, 0,
			"the program copy kernel takes other parameters");
	memset(block, 0, NVRM_OP_PARAMETER_BYTES);
	for ( uint32_t i = 0u; i < 3u; i++ ) {
		const SparkDeviceParameter *p = &kernel->info.parameters[i];
		if ( p->bytes > sizeof(values[i]) || p->offset + p->bytes > kernel->info.parameter_bytes )
			return SparkDeviceRecordError(SPARK_STATUS_TARGET_MISMATCH, "program_finish", kernel->name, 0,
				"the program copy kernel takes other parameters");
		memcpy(block + p->offset, &values[i], p->bytes);
	}
	memset(launch, 0, sizeof(*launch));
	launch->groups.x = (uint32_t)(!groups ? 1u : groups < NVRM_OP_GROUPS_MAX ? groups : NVRM_OP_GROUPS_MAX);
	launch->groups.y = 1u;
	launch->groups.z = 1u;
	launch->threads.x = NVRM_OP_THREADS;
	launch->threads.y = 1u;
	launch->threads.z = 1u;
	launch->dependent = 1u;
	launch->constants = block;
	launch->constant_bytes = kernel->info.parameter_bytes;
	return SPARK_STATUS_OK;
}


static SparkStatus NvrmOpLaunch(const SparkDeviceNode *node, const SparkDeviceKernel *kernel,
	SparkDeviceLaunch *launch, uint8_t *block)
{
	const uint64_t vals[3] = {
		node->buffers[0].device + node->offsets[0],
		node->kind == SPARK_DEVICE_NODE_COPY ? node->buffers[1].device + node->offsets[1] : node->value,
		node->bytes
	};
	return NvrmOpLaunchValues(vals, kernel, launch, block);
}

static SparkStatus NvrmDeviceMemOp(SparkDeviceQueue *queue, uint32_t op, uint64_t dst, uint64_t src_or_val,
	uint64_t bytes)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkDeviceKernel *kernel = (nvrm_gpu.integrated && bytes) ? SparkDeviceProgramOpHold(op, 0) : 0;
	SparkStatus status = SPARK_STATUS_UNSUPPORTED;
	if ( kernel ) {
		SparkDeviceLaunch launch;
		uint8_t block[NVRM_OP_PARAMETER_BYTES];
		const uint64_t vals[3] = { dst, src_or_val, bytes };
		status = NvrmOpLaunchValues(vals, kernel, &launch, block);
		if ( !status )
			status = NvrmLaunchSubmit(queue, kernel, &launch,
				op == SPARK_DEVICE_PROGRAM_OP_COPY ? NVRM_OPERATION_COPY : NVRM_OPERATION_FILL);
		SparkDeviceProgramOpRelease(kernel);
		if ( !status ) return SPARK_STATUS_OK;
		if ( status != SPARK_STATUS_UNSUPPORTED ) SPARK_FAIL(status);
	}
	status = op == SPARK_DEVICE_PROGRAM_OP_COPY
		? SparkNvrmCopy(&nvrm_gpu, NvrmOn(nvrm, &nvrm->copy), dst, src_or_val, bytes, 0, queue->owner)
		: SparkNvrmFill(&nvrm_gpu, NvrmOn(nvrm, &nvrm->copy), dst, (uint8_t)src_or_val, bytes, 0, queue->owner);
	if ( status ) SPARK_FAIL(status);
	NvrmEnd(queue, op == SPARK_DEVICE_PROGRAM_OP_COPY ? NVRM_OPERATION_COPY : NVRM_OPERATION_FILL, 0);
	return SPARK_STATUS_OK;
}

static void NvrmImageOverlayAdd(NvrmImage *image, uint32_t overlay_index)
{
	for ( uint32_t i = 0u; i < image->overlay_count; i++ )
		if ( image->overlay_counts[i].index == overlay_index ) {
			image->overlay_counts[i].count++;
			return;
		}
	if ( !RegArenaGrow(&image->arena, &image->overlay_counts, &image->overlay_cap,
		image->overlay_count, sizeof(*image->overlay_counts)) )
		return;
	image->overlay_counts[image->overlay_count++] = (NvrmOverlayCount){ overlay_index, 1u };
}

static SparkStatus NvrmImageCopyStep(NvrmImage *image, const SparkDeviceProgram *program,
		uint32_t idx, uint64_t *slots)
{
	const SparkDeviceNode *node = &program->nodes[idx];
	SparkNvrmStep *step = &image->steps[idx];
	uint32_t op = node->kind == SPARK_DEVICE_NODE_COPY ? SPARK_DEVICE_PROGRAM_OP_COPY :
		SPARK_DEVICE_PROGRAM_OP_FILL;
	const char *failure = 0;
	char problem[SPARK_DEVICE_ERROR_TEXT_BYTES];
	if ( !NvrmOpAddressable(&node->buffers[0]) || (op == SPARK_DEVICE_PROGRAM_OP_COPY &&
		!NvrmOpAddressable(&node->buffers[1])) )
		return NvrmOpRefuse(program, idx,
			"a program on nvrm copies and fills only memory the GPU addresses, not pageable host memory");
	if ( !image->ops[op] ) image->ops[op] = SparkDeviceProgramOpHold(op, &failure);
	if ( !image->ops[op] ) {
		snprintf(problem, sizeof(problem),
			"a program on nvrm runs its copies and fills with the program copy kernels: %.120s", failure);
		return NvrmOpRefuse(program, idx, problem);
	}
	image->kernels[idx] = image->ops[op];
	step->kind = SPARK_NVRM_STEP_LAUNCH;
	step->dependent = 1u;
	step->slot = *slots;
	step->slot_bytes = SparkNvrmLaunchSlotBytes(((const NvrmKernel *)image->ops[op]->backend)->kernel);
	step->name = image->ops[op]->name;
	if ( !step->slot_bytes || step->slot_bytes > NVRM_SLOT_RING_BYTES ||
		__builtin_add_overflow(*slots, (uint64_t)step->slot_bytes, slots) )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"program_finish","",0,
			"launch slot exceeds 16 MiB ring");
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmImageMarkStep(NvrmImage *image, const SparkDeviceNode *node, SparkNvrmStep *step)
{
	image->per_run = 1u;
	if ( node->kind != SPARK_DEVICE_NODE_RECORD && node->kind != SPARK_DEVICE_NODE_AWAIT ) {
		step->kind = SPARK_NVRM_STEP_HOST;
		step->name = "a host callback";
		image->has_hosts = 1u;
		return SPARK_STATUS_OK;
	}
	const NvrmEvent *ev = (const NvrmEvent *)node->event->backend;
	uint32_t rec = node->kind == SPARK_DEVICE_NODE_RECORD ? 1u : 0u;
	step->kind = rec ? SPARK_NVRM_STEP_RECORD : SPARK_NVRM_STEP_AWAIT;
	step->address = rec ? ev->address + SPARK_NVRM_MARK_TIME_OFFSET : ev->address;
	step->second_address = ev->address;
	step->name = rec ? "an event record" : "an event wait";
	image->has_events = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmImageNodeStep(NvrmImage *image, const SparkDeviceProgram *program,
		uint32_t idx, uint64_t *slots)
{
	const SparkDeviceNode *node = &program->nodes[idx];
	SparkNvrmStep *step = &image->steps[idx];
	step->node = idx;
	if ( node->kind == SPARK_DEVICE_NODE_COPY || node->kind == SPARK_DEVICE_NODE_FILL )
		return NvrmImageCopyStep(image, program, idx, slots);
	if ( node->kind == SPARK_DEVICE_NODE_LAUNCH ) {
		const NvrmKernel *c = (const NvrmKernel *)node->kernel->backend;
		if ( node->launch.binding_count ) return NvrmBindingsRefused(node->kernel, "program_finish");
		image->kernels[idx] = node->kernel;
		if ( SparkNvrmOverlayStatsEnabled() && c->overlay_index >= 0 )
			NvrmImageOverlayAdd(image, (uint32_t)c->overlay_index);
		step->kind = SPARK_NVRM_STEP_LAUNCH;
		step->dependent = node->launch.dependent ? 1u : 0u;
		step->slot = *slots;
		step->slot_bytes = SparkNvrmLaunchSlotBytes(c->kernel);
		step->name = node->kernel->name;
		if ( !step->slot_bytes || step->slot_bytes > NVRM_SLOT_RING_BYTES ||
			__builtin_add_overflow(*slots, (uint64_t)step->slot_bytes, slots) )
			return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"program_finish","",0,
				"launch slot exceeds 16 MiB ring");
		return SPARK_STATUS_OK;
	}
	return NvrmImageMarkStep(image, node, step);
}


static SparkStatus NvrmImageLayout(NvrmImage *image, const SparkDeviceProgram *program)
{
	uint64_t slots = 0u;
	for ( uint32_t i = 0u; i < program->node_count; i++ )
		NVRM_TRY(NvrmImageNodeStep(image, program, i, &slots));
	SparkNvrmImageChain(image->steps, program->node_count, SparkNvrmLatchSegment());
	for ( uint32_t pl = 0u; pl < program->place_count; pl++ ) {
		const SparkDevicePlace *it = &program->places[pl];
		uint32_t is_g = (it->target >= SPARK_DEVICE_PROGRAM_TARGET_GRID_X &&
			it->target <= SPARK_DEVICE_PROGRAM_TARGET_GRID_Z) ? 1u : 0u;
		if ( !image->patched_count || image->patched[image->patched_count - 1u].node != it->node ) {
			image->patched[image->patched_count++] = (NvrmPatchedNode){ it->node, pl, 1u, is_g };
		} else {
			NvrmPatchedNode *pn = &image->patched[image->patched_count - 1u];
			pn->place_count++;
			pn->has_grid |= is_g;
		}
		image->place_order[pl] = pl;
	}
	if ( image->patched_count ) image->per_run = 1u;
	image->slots = SPARK_NVRM_IMAGE_SEMAPHORE_BYTES;
	image->segment = (image->slots + slots +
		SPARK_NVRM_QMD_ALIGN - 1u) / SPARK_NVRM_QMD_ALIGN * SPARK_NVRM_QMD_ALIGN;
	image->words = SparkNvrmImageWords(image->steps, image->step_count);
	return SPARK_STATUS_OK;
}

static void *NvrmImageZeros(NvrmImage *im, size_t count, size_t item_bytes)
{
	void *ptr;
	if ( !count || !item_bytes || count > SIZE_MAX / item_bytes ) return 0;
	ptr = RegArenaAlloc(&im->arena, count * item_bytes);
	if ( ptr )
		memset(ptr, 0, count * item_bytes);
	return ptr;
}

static NvrmImage *NvrmImageAlloc(const SparkDeviceProgram *p)
{
	NvrmImage *im = (NvrmImage *)NvrmPoolAcquire(&nvrm_image_pool, NVRM_IMAGE_POOL_MAX, sizeof(*im));
	if ( !im ) return 0;
	if ( p->node_count ) {
		im->steps = (SparkNvrmStep *)NvrmImageZeros(im, p->node_count, sizeof(*im->steps));
		im->kernels = (const SparkDeviceKernel **)NvrmImageZeros(im, p->node_count, sizeof(*im->kernels));
		if ( !im->steps || !im->kernels ) {
			NvrmImageFree(im);
			return 0;
		}
	}
	if ( p->place_count ) {
		im->patched = (NvrmPatchedNode *)NvrmImageZeros(im, p->place_count, sizeof(*im->patched));
		im->place_order = (uint32_t *)NvrmImageZeros(im, p->place_count, sizeof(*im->place_order));
		if ( !im->patched || !im->place_order ) {
			NvrmImageFree(im);
			return 0;
		}
	}
	if ( p->scratch_bytes ) {
		im->scratch = (uint8_t *)NvrmImageZeros(im, 1u, p->scratch_bytes);
		if ( !im->scratch ) {
			NvrmImageFree(im);
			return 0;
		}
	}
	return im;
}

static SparkStatus NvrmImageWriteRing(NvrmImage *image, uint32_t ring, const SparkDeviceProgram *program)
{
	uint64_t base = (uint64_t)ring * image->ring_stride;
	for ( uint32_t idx = 0u; idx < image->step_count; idx++ ) {
		uint8_t block[NVRM_OP_PARAMETER_BYTES];
		SparkDeviceLaunch launch;
		if ( image->steps[idx].kind != SPARK_NVRM_STEP_LAUNCH ) continue;
		if ( program->nodes[idx].kind == SPARK_DEVICE_NODE_LAUNCH ) {
			NVRM_TRY(NvrmImageDescribe(image, ring, program, idx, &program->nodes[idx].launch));
		} else {
			NVRM_TRY(NvrmOpLaunch(&program->nodes[idx], image->kernels[idx], &launch, block));
			NVRM_TRY(NvrmImageDescribe(image, ring, program, idx, &launch));
		}
	}
	__atomic_store_n((volatile uint64_t *)(void *)(image->memory.cpu + base), 0u, __ATOMIC_RELEASE);
	SparkNvrmImageWrite((uint32_t *)(void *)(image->memory.cpu + base + image->segment),
		image->memory.address + base,
		image->memory.address + base + image->slots, image->steps, image->step_count);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendProgramCompile(SparkDeviceQueue *queue, SparkDeviceProgram *program)
{
	NvrmImage *image = NvrmImageAlloc(program);
	SparkStatus st;
	(void)queue;
	if ( !image )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "program_finish", program->name, 0,
			"out of host memory for the program's image");
	image->step_count = program->node_count;
	image->name = program->name;
	st = NvrmImageLayout(image, program);
	uint64_t sb = image->segment + (uint64_t)image->words * sizeof(uint32_t);
	image->ring_stride = (sb + SPARK_NVRM_QMD_ALIGN - 1u) / SPARK_NVRM_QMD_ALIGN * SPARK_NVRM_QMD_ALIGN;
	image->ring_count = image->per_run && image->ring_stride <= NVRM_IMAGE_DOUBLE_LIMIT ?
		NVRM_IMAGE_RINGS_MAX : 1u;
	if ( !st && image->words > SPARK_NVRM_SEGMENT_WORDS_MAX )
		st = NvrmImageRefuse(program, "the program's segment is over the 2^21 - 1 words one submission holds");
	if ( !st ) {
		st = SparkNvrmMemoryAllocate(&nvrm_gpu, (uint64_t)image->ring_count * image->ring_stride,
			SparkNvrmLaunchControlKind(&nvrm_gpu), &image->memory, program->name);
		if ( st && image->ring_count > 1u ) {
			image->ring_count = 1u;
			st = SparkNvrmMemoryAllocate(&nvrm_gpu, image->ring_stride, SparkNvrmLaunchControlKind(&nvrm_gpu),
				&image->memory, program->name);
		}
	}
	if ( !st ) {
		st = SparkNvrmLatchRangeTake(image->ring_count * image->step_count, &image->latch, program->name);
		if ( !st ) image->latch_count = image->ring_count * image->step_count;
	}
	for ( uint32_t r = 0u; !st && r < image->ring_count; r++ )
		st = NvrmImageWriteRing(image, r, program);
	if ( st ) {
		NvrmImageFree(image);
		SPARK_FAIL(st);
	}
	program->backend = image;
	program->compiled = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmImageSettle(const NvrmImage *image, uint32_t ring, SparkDeviceQueue *current)
{
	NvrmQueue *last;
	if ( !image->last_queue[ring] ) return SPARK_STATUS_OK;
	if ( current && image->last_queue[ring] == current->id ) {
		last = (NvrmQueue *)current->backend;
		if ( NvrmCompletedSequence(last) >= image->last_sequence[ring] ) return SPARK_STATUS_OK;
		return SparkDeviceBackendQueueWait(current,image->last_sequence[ring],SPARK_DEVICE_WAIT_FOREVER);
	}
	pthread_mutex_lock(&nvrm_queues_lock);
	last = NvrmListedLocked(image->last_queue[ring]);
	pthread_mutex_unlock(&nvrm_queues_lock);
	if ( !last || NvrmCompletedSequence(last) >= image->last_sequence[ring] ) return SPARK_STATUS_OK;
	return SparkDeviceBackendQueueWait(last->queue,image->last_sequence[ring],SPARK_DEVICE_WAIT_FOREVER);
}

static void NvrmImagePatchConstants(NvrmImage *image, uint32_t ring,
		const SparkDeviceProgram *program, const NvrmPatchedNode *patched, const uint64_t *values)
{
	const SparkNvrmStep *step = &image->steps[patched->node];
	const NvrmKernel *compiled = (const NvrmKernel *)image->kernels[patched->node]->backend;
	uint8_t *params = image->memory.cpu + (uint64_t)ring * image->ring_stride + image->slots +
		step->slot + SPARK_NVRM_LAUNCH_QMD_BYTES +
		compiled->kernel->parameter_offset;
	uint32_t index;
	for ( index = 0u; index < patched->place_count; index++ ) {
		uint32_t place_index = image->place_order[patched->place_begin + index];
		const SparkDevicePlace *place = &program->places[place_index];
		memcpy(params + place->offset,&values[place_index],place->bytes);
	}
}

static void NvrmImageEvents(const SparkDeviceProgram *program, NvrmImage *image, uint32_t ring)
{
	uint32_t *words = (uint32_t *)(void *)(image->memory.cpu + (uint64_t)ring * image->ring_stride +
		image->segment);
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_RECORD ) {
			NvrmEvent *event = (NvrmEvent *)program->nodes[index].event->backend;
			pthread_mutex_lock(&event->lock);
			event->generation++;
			SparkNvrmImagePatch(words,image->steps[index].payload,event->generation);
			SparkNvrmImagePatch(words,image->steps[index].second,event->generation);
			pthread_mutex_unlock(&event->lock);
		} else if ( image->steps[index].kind == SPARK_NVRM_STEP_AWAIT )
			SparkNvrmImagePatch(words,image->steps[index].payload,
		((const NvrmEvent *)program->nodes[index].event->backend)->generation);
}

static void NvrmImageEventsUndo(const SparkDeviceProgram *program, const NvrmImage *image)
{
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_RECORD ) {
			NvrmEvent *event = (NvrmEvent *)program->nodes[index].event->backend;
			pthread_mutex_lock(&event->lock);
			event->generation--;
			pthread_mutex_unlock(&event->lock);
		}
}

static void NvrmImageHosts(NvrmImage *image, uint32_t ring, const SparkNvrmHostWorker *worker)
{
	uint32_t *words = (uint32_t *)(void *)(image->memory.cpu + (uint64_t)ring * image->ring_stride +
		image->segment);
	uint64_t ticket = worker->ticket;
	uint32_t index;
	for ( index = 0u; index < image->step_count; index++ )
		if ( image->steps[index].kind == SPARK_NVRM_STEP_HOST ) {
			ticket++;
			SparkNvrmImagePatchAddress(words,image->steps[index].payload,SparkNvrmHostGate(worker,0u));
			SparkNvrmImagePatch(words,image->steps[index].payload,ticket);
			SparkNvrmImagePatchAddress(words,image->steps[index].second,SparkNvrmHostGate(worker,1u));
			SparkNvrmImagePatch(words,image->steps[index].second,ticket);
		}
}


static SparkStatus NvrmImagePrepRun(NvrmImage *im, uint32_t ring, const SparkDeviceProgram *p, SparkDeviceQueue *q,
	const uint64_t *vals)
{
	if ( im->per_run || im->last_queue[ring] != q->id )
		NVRM_TRY(NvrmImageSettle(im, ring, q));
	for ( uint32_t i = 0u; i < im->patched_count; i++ ) {
		const NvrmPatchedNode *pn = &im->patched[i];
		if ( !pn->has_grid ) {
			NvrmImagePatchConstants(im, ring, p, pn, vals);
		} else {
			SparkDeviceLaunch launch = p->nodes[pn->node].launch;
			SparkDeviceProgramPatchLaunch(p, pn->node, vals, &launch, im->scratch);
			NVRM_TRY(NvrmImageDescribe(im, ring, p, pn->node, &launch));
		}
	}
	if ( im->has_events ) NvrmImageEvents(p, im, ring);
	if ( im->has_hosts ) NvrmImageHosts(im, ring, &((NvrmQueue *)q->backend)->worker);
	return SPARK_STATUS_OK;
}

static void NvrmImagePostRun(const SparkDeviceProgram *p, NvrmImage *im, SparkDeviceQueue *q, uint32_t ring)
{
	NvrmQueue *nvrm = (NvrmQueue *)q->backend;
	if ( im->has_hosts || im->has_events ) {
		for ( uint32_t i = 0u; i < im->step_count; i++ )
			if ( im->steps[i].kind == SPARK_NVRM_STEP_HOST ) {
				SparkNvrmHostItem it = { .kind = SPARK_NVRM_HOST_CALL, .function = p->nodes[i].function,
					.context = p->nodes[i].context };
				SparkNvrmHostQueue(&nvrm->worker, &it);
			} else if ( im->steps[i].kind == SPARK_NVRM_STEP_RECORD ) {
				NvrmEvent *ev = (NvrmEvent *)p->nodes[i].event->backend;
				pthread_mutex_lock(&ev->lock);
				ev->queue_id = q->id;
				pthread_mutex_unlock(&ev->lock);
			}
	}
	for ( uint32_t i = 0u; i < im->overlay_count; i++ )
		SparkNvrmOverlayRecord(im->overlay_counts[i].index, im->overlay_counts[i].count, 1u);
	im->last_queue[ring] = q->id;
	im->last_sequence[ring] = q->submitted;
	im->ring_next = (ring + 1u) % im->ring_count;
	nvrm->images[q->submitted % NVRM_SEQUENCES] = im;
	nvrm->image_rings[q->submitted % NVRM_SEQUENCES] = (uint8_t)ring;
	NvrmEnd(q, NVRM_OPERATION_PROGRAM, 0);
}

SparkStatus SparkDeviceBackendProgramRun(SparkDeviceProgram *program, SparkDeviceQueue *queue,
		const uint64_t *values)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	NvrmImage *im = (NvrmImage *)program->backend;
	uint32_t ring = im->ring_next;
	uint64_t base = (uint64_t)ring * im->ring_stride;
	NVRM_TRY(NvrmRoom(queue, "program_run"));
	NVRM_TRY(NvrmImagePrepRun(im, ring, program, queue, values));
	SparkNvrmChannel *ch = NvrmOn(nvrm, &nvrm->channel);
	uint64_t bound = ch->local_address;
	SparkStatus st = SparkNvrmOpBegin(ch, SPARK_NVRM_ENGINE_COMPUTE, queue->owner);
	if ( !st ) st = SparkNvrmBindLocalMemory(&nvrm_gpu, ch, queue->owner);
	if ( !st )
		st = SparkNvrmSubmitSegment(&nvrm_gpu, ch, im->memory.address + base + im->segment, im->words,
			im->memory.address + base, im->step_count, queue->owner);
	if ( st ) {
		SparkNvrmOpAbandon(ch);
		ch->local_address = bound;
		if ( im->has_events ) NvrmImageEventsUndo(program, im);
		SPARK_FAIL(st);
	}
	NvrmImagePostRun(program, im, queue, ring);
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendProgramRelease(SparkDeviceProgram *program)
{
	if ( program->backend ) NvrmImageFree((NvrmImage *)program->backend);
	program->backend = 0;
	program->compiled = 0u;
}

uint32_t NvrmTmapOnDev(void) { return 1u; }
SparkStatus NvrmTmapEncode(const SparkDeviceTensorMapRequest *r, uint32_t c, SparkDeviceTensorMap *m,
		const char *o)
{
	(void)r;
	(void)c;
	(void)m;
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, "tensor_map", o, 0,
		"the nvrm backend builds tensor maps on the device");
}

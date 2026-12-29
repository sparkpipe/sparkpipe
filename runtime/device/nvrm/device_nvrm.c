#include "runtime/device/nvrm/device_nvrm_vmm.h"

#define NvrmQueueNeedsDrain SparkDeviceBackendQueueNeedsDrain
#define NvrmQueueHostCb SparkDeviceBackendQueueHostCallback
#define NvrmQueueWaitEv SparkDeviceBackendQueueWaitEvent
#define NvrmKernelShort SparkDeviceBackendKernelShortName
#define NvrmSetOverlay SparkNvrmKernelSetOverlayIndex

static void NvrmName(SparkDeviceProperties *properties)
{
	NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS name;
	memset(&name,0,sizeof(name));
	name.gpuNameStringFlags = NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII;
	if ( SparkNvrmRmControl(&nvrm_gpu.rm,nvrm_gpu.subdevice,NV2080_CTRL_CMD_GPU_GET_NAME_STRING,&name,
		(uint32_t)sizeof(name),"initialize") == SPARK_STATUS_OK )
		snprintf(properties->name,sizeof(properties->name),"%s",(const char *)name.gpuNameString.ascii);
}

SparkStatus SparkDeviceBackendInitialize(const SparkDeviceConfiguration *configuration,
		SparkDeviceProperties *properties)
{
	const int64_t pages = (int64_t)sysconf(_SC_PHYS_PAGES), page = (int64_t)sysconf(_SC_PAGESIZE);
	uint64_t memory = pages > 0 && page > 0 ? (uint64_t)pages * (uint64_t)page : 0u,video_free = 0u;
	uint32_t copy_engine = 0u;
	NVRM_TRY(SparkNvrmGpuOpen(&nvrm_gpu,configuration->ordinal,SPARK_NVRM_MEMORY_HOST,"initialize"));
	if ( SparkNvrmModuleZeroesMemory(SPARK_NVRM_MODULE_PARAMETERS) == 0 ) {
		SparkNvrmGpuClose(&nvrm_gpu);
		return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"initialize","",0,
			"the open kernel module does not zero the system memory it allocates"
		" (InitializeSystemMemoryAllocations is not 1 in "
			SPARK_NVRM_MODULE_PARAMETERS "); load it with NVreg_InitializeSystemMemoryAllocations=1");
	}
	{
		SparkStatus copies = SparkNvrmCopyEngineAsync(&nvrm_gpu,&copy_engine,"initialize");
		if ( copies == SPARK_STATUS_OK )
			copies = SparkNvrmCopyGroupOpen(&nvrm_gpu,copy_engine,"initialize");
		if ( copies == SPARK_STATUS_OK && nvrm_gpu.integrated == 0u )
			copies = SparkNvrmVideoBytes(&nvrm_gpu,&memory,&video_free,"initialize");
		if ( copies != SPARK_STATUS_OK ) {
			SparkNvrmCopyGroupClose(&nvrm_gpu);
			SparkNvrmGpuClose(&nvrm_gpu);
			SPARK_FAIL(copies);
		}
	}
	snprintf(properties->backend,sizeof(properties->backend),"%s","nvrm");
	snprintf(properties->target,sizeof(properties->target),"nvrm.arch%03x.impl%x.sm%03x",
		nvrm_gpu.architecture,nvrm_gpu.implementation,nvrm_gpu.sm_version);
	NvrmName(properties);
	properties->page_bytes = page > 0 ? (uint32_t)page : SPARK_NVRM_PAGE_BYTES;
	properties->compute_units = nvrm_gpu.sm_count;
	properties->simd_width = NVRM_WARP_THREADS;
	properties->memory_budget_bytes = configuration->memory_budget_bytes != 0u ?
		configuration->memory_budget_bytes : memory;
	properties->max_buffer_bytes = memory;
	properties->max_group_threads = NVRM_GROUP_THREADS;
	properties->max_shared_bytes = NVRM_GROUP_SHARED_BYTES;
	properties->max_constant_bytes = NVRM_PARAMETER_BYTES;
	properties->properties = SPARK_DEVICE_PROPERTY_SHARED_ADDRESS |
		SPARK_DEVICE_PROPERTY_KERNEL_LIBRARIES | SPARK_DEVICE_PROPERTY_PARAMETER_BLOCKS |
		SPARK_DEVICE_PROPERTY_HOST_MEMORY_SHARE | SPARK_DEVICE_PROPERTY_CLUSTERS | SPARK_DEVICE_PROPERTY_PROGRAMS |
		SPARK_DEVICE_PROPERTY_TENSOR_MAPS | (nvrm_gpu.integrated != 0u ?
		SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY : 0u);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendShutdown(void)
{
	uint32_t chunk;
	for (chunk = 0u; chunk < nvrm_events.chunk_count; chunk++)
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm_events.chunks[chunk]);
	memset(&nvrm_events,0,sizeof(nvrm_events));
	SparkNvrmCopyGroupClose(&nvrm_gpu);
	SparkNvrmGpuClose(&nvrm_gpu);
	NvrmSharedClose();
	NvrmPoolsReset();
	return SPARK_STATUS_OK;
}

static NvrmAllocation *NvrmNew(SparkDeviceAllocation *allocation, const char *operation)
{
	NvrmAllocation *nvrm = (NvrmAllocation *)NvrmPoolAcquire(&nvrm_alloc_pool,NVRM_ALLOC_POOL_MAX,sizeof(*nvrm));
	if ( nvrm == 0 ) {
		SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,operation,allocation->owner,ENOMEM,
		"out of host memory");
		return 0;
	}
	nvrm->memory.map_fd = -1;
	return nvrm;
}

static SparkNvrmMemoryKind NvrmSpaceKind(SparkDeviceSpace space)
{
	if ( space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE )
		return nvrm_gpu.integrated != 0u ? SPARK_NVRM_MEMORY_SYSTEM : SPARK_NVRM_MEMORY_VIDEO;
	return nvrm_gpu.integrated != 0u ? SPARK_NVRM_MEMORY_HOST : SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK;
}

SparkStatus SparkDeviceBackendAllocate(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"allocate");
	const uint32_t private_space = allocation->space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE;
	SparkStatus status;
	if ( nvrm == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( allocation->space == SPARK_DEVICE_SPACE_HOST_PAGEABLE ) {
		nvrm->heap = NvrmPageableAlloc(nvrm,allocation->bytes);
		if ( nvrm->heap == 0 ) {
			NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
			return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",allocation->owner,ENOMEM,
		"out of host memory");
		}
		allocation->host = nvrm->heap;
		allocation->device = 0u;
		allocation->backend = nvrm;
		return SPARK_STATUS_OK;
	}
	status = SparkNvrmMemoryAllocate(&nvrm_gpu,allocation->bytes,NvrmSpaceKind(allocation->space),
		&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->memory);
		NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	allocation->host = private_space != 0u ? 0 : nvrm->memory.cpu;
	allocation->device = nvrm->memory.address;
	allocation->backend = nvrm;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendRegister(SparkDeviceAllocation *allocation, void *host)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"register");
	const SparkNvrmMemoryKind kind = (allocation->access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u ?
		SPARK_NVRM_MEMORY_USER_READ_ONLY : SPARK_NVRM_MEMORY_USER;
	SparkStatus status;
	if ( nvrm == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = SparkNvrmMemoryAttach(&nvrm_gpu,host,allocation->bytes,kind,&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	allocation->host = host;
	allocation->device = nvrm->memory.address + (uint64_t)((uint8_t *)host - nvrm->memory.cpu);
	allocation->backend = nvrm;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendAdopt(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm;
	if ( allocation->host != 0 || allocation->space != SPARK_DEVICE_SPACE_DEVICE_PRIVATE ||
		(NvrmMappingsSpan(allocation->device,allocation->bytes,0u) == 0u &&
		NvrmReservationHolds(allocation->device,allocation->bytes) == 0u) )
		return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"adopt",allocation->owner,0,
			"the nvrm backend adopts only device-private ranges inside one of its reservations or across its"
		" mappings");
	nvrm = NvrmNew(allocation,"adopt");
	if ( nvrm == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	allocation->backend = nvrm;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendMapFile(SparkDeviceAllocation *allocation, int32_t fd, uint64_t offset)
{
	NvrmAllocation *nvrm = NvrmNew(allocation,"map_file");
	const uint64_t aligned = offset / SPARK_NVRM_PAGE_BYTES * SPARK_NVRM_PAGE_BYTES,lead = offset - aligned;
	SparkStatus status;
	if ( nvrm == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( allocation->bytes > UINT64_MAX - lead ||
		lead + allocation->bytes > UINT64_MAX - (SPARK_NVRM_PAGE_BYTES - 1u) ) {
		NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
		return NvrmBadArg("map_file", allocation->owner,
		"the mapped file range overflows");
	}
	nvrm->mapping_bytes = (lead + allocation->bytes +
		SPARK_NVRM_PAGE_BYTES - 1u) / SPARK_NVRM_PAGE_BYTES * SPARK_NVRM_PAGE_BYTES;
	nvrm->mapping = mmap(0,(size_t)nvrm->mapping_bytes,PROT_READ,MAP_SHARED,fd,(off_t)aligned);
	if ( nvrm->mapping == MAP_FAILED ) {
		const int32_t error = (int32_t)errno;
		NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
		return SparkDeviceRecordError(error == ENOMEM ? SPARK_STATUS_CAPACITY_EXCEEDED :
		SPARK_STATUS_INVALID_ARGUMENT,"map_file",allocation->owner,error,
			"cannot map the file range");
	}
	status = SparkNvrmMemoryAttach(&nvrm_gpu,nvrm->mapping,nvrm->mapping_bytes,
		SPARK_NVRM_MEMORY_USER_READ_ONLY,&nvrm->memory,allocation->owner);
	if ( status != SPARK_STATUS_OK ) {
		munmap(nvrm->mapping,(size_t)nvrm->mapping_bytes);
		NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	allocation->host = (uint8_t *)nvrm->mapping + (offset - aligned);
	allocation->device = nvrm->memory.address + (offset - aligned);
	allocation->backend = nvrm;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendRelease(SparkDeviceAllocation *allocation)
{
	NvrmAllocation *nvrm = (NvrmAllocation *)allocation->backend;
	if ( nvrm == 0 ) return;
	if ( nvrm->memory.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->memory);
	if ( nvrm->mapping != 0 )
		munmap(nvrm->mapping,(size_t)nvrm->mapping_bytes);
	NvrmPageableFree(nvrm);
	NvrmPoolRecycle(&nvrm_alloc_pool,&nvrm->free_link);
	allocation->backend = 0;
}

static SparkNvrmChannel *NvrmOn(NvrmQueue *nvrm, SparkNvrmChannel *target)
{
	if ( nvrm->last != 0 && nvrm->last != target )
		SparkNvrmChannelAfter(target,nvrm->last);
	nvrm->last = target;
	return target;
}

static SparkNvrmChannel *NvrmEndChannel(NvrmQueue *nvrm, uint64_t end)
{
	return (end & NVRM_END_COPY) != 0u ? &nvrm->copy : &nvrm->channel;
}

static uint64_t NvrmCompletedSequence(NvrmQueue *nvrm)
{
	const uint64_t reached = SparkNvrmChannelCompleted(&nvrm->channel),
		copied = SparkNvrmChannelCompleted(&nvrm->copy);
	const uint64_t recorded = __atomic_load_n(&nvrm->recorded,__ATOMIC_ACQUIRE);
	uint64_t done = __atomic_load_n(&nvrm->completed,__ATOMIC_ACQUIRE),known = done;
	while ( done < recorded ) {
		const uint64_t end = __atomic_load_n(&nvrm->ends[(done + 1u) % NVRM_SEQUENCES],__ATOMIC_RELAXED);
		if ( (end & ~NVRM_END_COPY) > ((end & NVRM_END_COPY) != 0u ? copied : reached) ) break;
		done++;
	}
	while ( known < done && !__atomic_compare_exchange_n(&nvrm->completed,&known,done,0,__ATOMIC_ACQ_REL,
		__ATOMIC_ACQUIRE) ) {
	}
	return done;
}

static const char *NvrmOperationName(uint8_t operation)
{
	switch ( operation ) {
	case NVRM_OPERATION_COPY: return "a copy";
	case NVRM_OPERATION_FILL: return "a fill";
	case NVRM_OPERATION_HOST: return "host work";
	case NVRM_OPERATION_RECORD: return "an event record";
	case NVRM_OPERATION_AWAIT: return "an event wait";
	case NVRM_OPERATION_PROGRAM: return "a program";
	default: return "an operation";
	}
}

static uint64_t NvrmProgressLocked(void)
{
	uint64_t progress = SparkNvrmChannelCompleted(&nvrm_gpu.compute) + SparkNvrmChannelCompleted(&nvrm_gpu.copy);
	const NvrmQueue *queue;
	for (queue = nvrm_queues; queue != 0; queue = queue->next)
		progress += SparkNvrmChannelCompleted(&queue->channel) + SparkNvrmChannelCompleted(&queue->copy);
	return progress;
}

static const SparkNvrmChannel *NvrmFaulted(const NvrmQueue *nvrm, SparkNvrmFault *fault)
{
	const SparkNvrmChannel *channels[4];
	uint32_t count = 0u,index;
	if ( nvrm != 0 ) {
		channels[count++] = &nvrm->channel;
		channels[count++] = &nvrm->copy;
	}
	channels[count++] = &nvrm_gpu.compute;
	channels[count++] = &nvrm_gpu.copy;
	for (index = 0u; index < count; index++)
		if ( SparkNvrmChannelFault(channels[index],fault) != 0u ) return channels[index];
	return 0;
}

static void NvrmLocateLocked(const NvrmQueue *nvrm, const SparkNvrmChannel *faulted, SparkNvrmFault *fault)
{
	const NvrmQueue *other;
	if ( nvrm != 0 ) {
		SparkNvrmFaultLocate(&nvrm_gpu,&nvrm->channel,fault);
		SparkNvrmFaultLocate(&nvrm_gpu,&nvrm->copy,fault);
	}
	SparkNvrmFaultLocate(&nvrm_gpu,faulted,fault);
	for (other = nvrm_queues; other != 0; other = other->next) {
		SparkNvrmFaultLocate(&nvrm_gpu,&other->channel,fault);
		SparkNvrmFaultLocate(&nvrm_gpu,&other->copy,fault);
	}
}

static void NvrmPosition(NvrmQueue *nvrm, char *text, size_t capacity)
{
	const uint64_t done = NvrmCompletedSequence(nvrm),recorded = __atomic_load_n(&nvrm->recorded,__ATOMIC_ACQUIRE);
	const uint32_t at = (uint32_t)((done + 1u) % NVRM_SEQUENCES);
	const char *last = nvrm->kernel[0] != '\0' ? nvrm->kernel : "none";
	if ( done >= recorded )
		snprintf(text,capacity,"; nothing pending; last kernel launched %s",last);
	else if ( nvrm->operations[at] == NVRM_OPERATION_PROGRAM && nvrm->images[at] != 0 ) {
		const NvrmImage *image = nvrm->images[at];
		const uint64_t offset = (uint64_t)nvrm->image_rings[at] * image->ring_stride;
		const volatile uint64_t *sem = (const volatile uint64_t *)(const void *)(image->memory.cpu + offset);
		const uint64_t reached = __atomic_load_n(sem, __ATOMIC_ACQUIRE);
		if ( reached < image->step_count )
			snprintf(text,capacity,"; in program %s at step %" PRIu64 " of %u, %s", image->name,
		(uint64_t)reached + 1u,image->step_count,
				image->steps[reached].name);
		else
			snprintf(text,capacity,"; in program %s after its %u steps",image->name,image->step_count);
	} else if ( nvrm->operations[at] != NVRM_OPERATION_LAUNCH || nvrm->kernels[at] == 0 )
		snprintf(text,capacity,"; at %s; last kernel launched %s",NvrmOperationName(nvrm->operations[at]),last);
	else if ( done + 1u == nvrm->kernel_sequence )
		snprintf(text,capacity,"; at kernel %s, the last one launched",nvrm->kernels[at]->name);
	else
		snprintf(text,capacity,"; at kernel %s; last launched %s",nvrm->kernels[at]->name,last);
}

static NvrmQueue *NvrmListedLocked(uint64_t queue_id)
{
	NvrmQueue *listed;
	for (listed = nvrm_queues; listed != 0 && queue_id != 0u; listed = listed->next)
		if ( listed->queue->id == queue_id ) return listed;
	return 0;
}

static SparkStatus NvrmReportLocked(NvrmQueue *nvrm, const SparkNvrmFault *fault, const char *operation)
{
	char head[NVRM_REPORT_HEAD_BYTES],where[NVRM_REPORT_WHERE_BYTES],text[SPARK_DEVICE_ERROR_TEXT_BYTES],
		name[SPARK_DEVICE_OWNER_BYTES];
	if ( fault != 0 )
		SparkNvrmFaultText(fault,head,sizeof(head));
	else
		snprintf(head,sizeof(head),"no GPU progress for %" PRIu64 " s",
		(uint64_t)(SPARK_NVRM_WAIT_STALL_NS / 1000000000ull));
	where[0] = '\0';
	name[0] = '\0';
	if ( nvrm != 0 ) {
		NvrmPosition(nvrm,where,sizeof(where));
		snprintf(name,sizeof(name),"%.26s %" PRIu64, nvrm->queue->owner, (uint64_t)nvrm->queue->id);
	}
	snprintf(text,sizeof(text),"%.96s%.159s",head,where);
	{
		const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR,operation,name,fault != 0 ?
		(int32_t)fault->code : 0,text);
		fprintf(stderr,"NVRM-ERROR op=%s owner=%s code=%d %s\n",operation,name,fault != 0 ?
		(int32_t)fault->code : 0,text);
		SPARK_FAIL(status);
	}
}

static SparkStatus NvrmWatch(uint64_t queue_id, SparkNvrmWait *wait, const char *operation)
{
	SparkNvrmFault fault;
	const SparkNvrmChannel *faulted;
	NvrmQueue *nvrm;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&nvrm_queues_lock);
	nvrm = NvrmListedLocked(queue_id);
	faulted = NvrmFaulted(nvrm,&fault);
	if ( faulted != 0 ) {
		NvrmLocateLocked(nvrm,faulted,&fault);
		status = NvrmReportLocked(nvrm,&fault,operation);
	} else if ( wait != 0 && SparkNvrmWaitStalled(wait,NvrmProgressLocked(),SPARK_NVRM_WAIT_STALL_NS) != 0 )
		status = NvrmReportLocked(nvrm,0,operation);
	pthread_mutex_unlock(&nvrm_queues_lock);
	return status;
}

static SparkStatus NvrmWaitChannel(uint64_t queue_id, const SparkNvrmChannel *channel, uint64_t value,
		const char *operation)
{
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	SparkNvrmWaitBegin(&wait);
	while ( SparkNvrmChannelCompleted(channel) < value && SparkNvrmWaitPace(&wait,SPARK_DEVICE_WAIT_FOREVER) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue_id,&wait,
		operation)) != SPARK_STATUS_OK )
			break;
	SparkNvrmWaitEnd(&wait);
	return status;
}

static SparkStatus NvrmRoom(SparkDeviceQueue *queue, const char *operation)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	while ( queue->submitted - NvrmCompletedSequence(nvrm) >= NVRM_SEQUENCES ) {
		const uint64_t oldest = __atomic_load_n(&nvrm->completed,__ATOMIC_ACQUIRE) + 1u;
		const uint64_t end = nvrm->ends[oldest % NVRM_SEQUENCES];
		NVRM_TRY(NvrmWaitChannel(queue->id,NvrmEndChannel(nvrm,end),end & ~NVRM_END_COPY,operation));
	}
	return SPARK_STATUS_OK;
}

static void NvrmEnd(SparkDeviceQueue *queue, NvrmOperation operation, const SparkDeviceKernel *kernel)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint32_t at = (uint32_t)(queue->submitted % NVRM_SEQUENCES);
	const uint64_t end = nvrm->last == &nvrm->copy ? nvrm->copy.fence_value | NVRM_END_COPY :
		nvrm->channel.fence_value;
	nvrm->operations[at] = (uint8_t)operation;
	nvrm->kernels[at] = kernel;
	__atomic_store_n(&nvrm->ends[at],end,__ATOMIC_RELAXED);
	__atomic_store_n(&nvrm->recorded,queue->submitted,__ATOMIC_RELEASE);
}

static SparkStatus NvrmHost(SparkDeviceQueue *queue, SparkNvrmHostKind kind, uint8_t *destination,
		const uint8_t *source, uint64_t bytes, uint8_t byte, const char *operation)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmHostItem item = { .kind = kind, .destination = destination, .source = source,
		.bytes = bytes, .byte = byte };
	(void)operation;
	return SparkNvrmHostWork(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&nvrm->worker,&item,0,queue->owner);
}
static SparkStatus NvrmBounce(NvrmQueue *nvrm, const char *owner) { return nvrm->bounce.bytes != 0u ?
		SPARK_STATUS_OK : SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_BOUNCE_BYTES,SPARK_NVRM_MEMORY_HOST,
		&nvrm->bounce,owner);
}

static SparkStatus NvrmStaged(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination,
		uint64_t destination_offset,
	const SparkDeviceAllocation *source, uint64_t source_offset, uint64_t bytes)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint32_t upload = source->device == 0u;
	uint64_t done;
	NVRM_TRY(NvrmBounce(nvrm,queue->owner));
	for (done = 0u; done < bytes; done += NVRM_BOUNCE_BYTES) {
		const uint64_t chunk = bytes - done < NVRM_BOUNCE_BYTES ? bytes - done : NVRM_BOUNCE_BYTES;
		if ( upload != 0u ) {
			NVRM_TRY(NvrmHost(queue,SPARK_NVRM_HOST_COPY,nvrm->bounce.cpu,
		(const uint8_t *)source->host + source_offset + done,chunk,0u,"copy"));
			NVRM_TRY(SparkNvrmCopy(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),
		destination->device + destination_offset + done,nvrm->bounce.address,chunk,0,queue->owner));
		} else {
			NVRM_TRY(SparkNvrmCopy(&nvrm_gpu,NvrmOn(nvrm,&nvrm->copy),nvrm->bounce.address,
		source->device + source_offset + done,chunk,0,queue->owner));
			NVRM_TRY(NvrmHost(queue,SPARK_NVRM_HOST_COPY,
		(uint8_t *)destination->host + destination_offset + done,nvrm->bounce.cpu,chunk,0u,"copy"));
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmDeviceMemOp(SparkDeviceQueue *queue, uint32_t op, uint64_t dst,
		uint64_t src_or_val, uint64_t bytes);

SparkStatus SparkDeviceBackendCopy(SparkDeviceQueue *queue, SparkDeviceDirection direction,
	const SparkDeviceAllocation *destination, uint64_t destination_offset,
	const SparkDeviceAllocation *source, uint64_t source_offset, uint64_t bytes)
{
	SparkStatus status;
	(void)direction;
	NVRM_TRY(NvrmRoom(queue,"copy"));
	if ( destination->device != 0u && source->device != 0u )
		return NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_COPY,destination->device + destination_offset,
		source->device + source_offset,bytes);
	if ( destination->host != 0 && source->host != 0 )
		status = NvrmHost(queue,SPARK_NVRM_HOST_COPY,(uint8_t *)destination->host + destination_offset,
		(const uint8_t *)source->host + source_offset,bytes,0u,"copy");
	else
		status = NvrmStaged(queue,destination,destination_offset,source,source_offset,bytes);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	NvrmEnd(queue,NVRM_OPERATION_COPY,0);
	return SPARK_STATUS_OK;
}
uint32_t SparkDeviceBackendAddressMapped(SparkDeviceAddress address, uint64_t bytes,
		uint32_t write) { return NvrmMappingsSpan(address,bytes,write);
}
uint32_t SparkDeviceBackendAddressOwned(SparkDeviceAddress address, uint64_t bytes)
{
	return nvrm_gpu.reserved_bytes != 0u &&
		address < nvrm_gpu.reserved_base + nvrm_gpu.reserved_bytes &&
		nvrm_gpu.reserved_base < address + bytes ? 1u : 0u;
}
SparkStatus SparkDeviceBackendCopyMapped(SparkDeviceQueue *queue,
		const SparkDeviceAllocation *destination, uint64_t destination_at,
	const SparkDeviceAllocation *source, uint64_t source_at, uint64_t bytes)
{
	NVRM_TRY(NvrmRoom(queue,"copy_addresses"));
	return NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_COPY,destination != 0 ?
		destination->device + destination_at : destination_at,source != 0 ? source->device + source_at :
		source_at,bytes);
}
SparkStatus SparkDeviceBackendFill(SparkDeviceQueue *queue, const SparkDeviceAllocation *destination,
		uint64_t offset, uint8_t value, uint64_t bytes)
{
	SparkStatus status;
	NVRM_TRY(NvrmRoom(queue,"fill"));
	if ( destination->device != 0u ) return NvrmDeviceMemOp(queue,SPARK_DEVICE_PROGRAM_OP_FILL,
		destination->device + offset,value,bytes);
	status = NvrmHost(queue,SPARK_NVRM_HOST_FILL,(uint8_t *)destination->host + offset,0,bytes,value,"fill");
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	NvrmEnd(queue,NVRM_OPERATION_FILL,0);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueCreate(SparkDeviceQueue *queue)
{
	NvrmQueue *nvrm = (NvrmQueue *)NvrmPoolAcquire(&nvrm_queue_pool,NVRM_QUEUE_POOL_MAX,sizeof(*nvrm));
	SparkStatus status;
	if ( nvrm == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"queue_create",queue->owner,ENOMEM,
		"out of host memory");
	nvrm->bounce.map_fd = -1;
	nvrm->slots.map_fd = -1;
	status = SparkNvrmChannelCreate(&nvrm_gpu,&nvrm->channel,SPARK_NVRM_MEMORY_HOST,queue->owner);
	if ( status == SPARK_STATUS_OK ) {
		status = SparkNvrmCopyChannelCreate(&nvrm_gpu,&nvrm->copy,queue->owner);
		if ( status != SPARK_STATUS_OK )
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = SparkNvrmHostOpen(&nvrm_gpu,&nvrm->worker,queue->owner);
		if ( status != SPARK_STATUS_OK ) {
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->copy);
			SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
		}
	}
	if ( status != SPARK_STATUS_OK ) {
		NvrmPoolRecycle(&nvrm_queue_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	nvrm->ends[0] = nvrm->channel.fence_value;
	nvrm->queue = queue;
	pthread_mutex_init(&nvrm->history_lock,0);
	queue->backend = nvrm;
	pthread_mutex_lock(&nvrm_queues_lock);
	nvrm->next = nvrm_queues;
	nvrm_queues = nvrm;
	pthread_mutex_unlock(&nvrm_queues_lock);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendQueueAdopt(SparkDeviceQueue *queue, void *native)
{
	(void)native;
	{
		const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_adopt",queue->owner,0,
			"the nvrm backend adopts only its own live queues, and this handle is not one");
		SPARK_FAIL(status);
	}
}

void SparkDeviceBackendQueueDestroy(SparkDeviceQueue *queue)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	NvrmQueue **link;
	if ( nvrm == 0 ) return;
	pthread_mutex_lock(&nvrm_queues_lock);
	for (link = &nvrm_queues; *link != 0; link = &(*link)->next)
		if ( *link == nvrm ) {
			*link = nvrm->next;
			break;
		}
	pthread_mutex_unlock(&nvrm_queues_lock);
	SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->copy);
	SparkNvrmChannelDestroy(&nvrm_gpu,&nvrm->channel);
	SparkNvrmHostClose(&nvrm_gpu,&nvrm->worker);
	if ( nvrm->bounce.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->bounce);
	if ( nvrm->slots.bytes != 0u )
		SparkNvrmMemoryRelease(&nvrm_gpu,&nvrm->slots);
	pthread_mutex_destroy(&nvrm->history_lock);
	NvrmPoolRecycle(&nvrm_queue_pool,&nvrm->free_link);
	queue->backend = 0;
}

SparkStatus SparkDeviceBackendQueueWait(SparkDeviceQueue *queue, uint64_t sequence, uint64_t timeout_ns)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	int32_t expired = 0;
	SparkNvrmWaitBegin(&wait);
	if ( NvrmCompletedSequence(nvrm) >= sequence ) return SPARK_STATUS_OK;
	wait.start = SparkMonotonicNs();
	pthread_mutex_lock(&nvrm->history_lock);
	wait.predicted_ns = SparkNvrmWaitPredict(&nvrm->history);
	pthread_mutex_unlock(&nvrm->history_lock);
	while ( NvrmCompletedSequence(nvrm) < sequence && (expired = SparkNvrmWaitPace(&wait,timeout_ns)) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue->id,&wait,
		"queue_wait")) != SPARK_STATUS_OK )
			break;
	if ( status == SPARK_STATUS_OK && expired == 0 ) {
		pthread_mutex_lock(&nvrm->history_lock);
		SparkNvrmWaitLearn(&nvrm->history,&wait);
		pthread_mutex_unlock(&nvrm->history_lock);
	}
	SparkNvrmWaitEnd(&wait);
	if ( status == SPARK_STATUS_OK && expired != 0 )
		status = NvrmWatch(queue->id,0,"queue_wait");
	if ( status != SPARK_STATUS_OK ) return status;
	return expired != 0 ? SPARK_STATUS_PENDING : SPARK_STATUS_OK;
}

static uint32_t NvrmSlotFree(const NvrmQueue *nvrm, uint64_t start, uint64_t end);

static void NvrmRetireChannelSegments(SparkNvrmChannel *channel)
{
	const uint64_t completed = SparkNvrmChannelCompleted(channel);
	while ( channel->segment_count != 0u && channel->segments[channel->segment_head].value <= completed ) {
		channel->segment_head = (channel->segment_head + 1u) % SPARK_NVRM_CHANNEL_ENTRIES;
		channel->segment_count--;
	}
}

static uint32_t NvrmChannelPushFits(const SparkNvrmChannel *channel, uint64_t start, uint64_t end)
{
	uint64_t tail;
	if ( channel->segment_count == 0u ) return 1u;
	tail = channel->segments[channel->segment_head].start;
	if ( tail < channel->push_submitted ) return start >= channel->push_submitted || end <= tail ? 1u : 0u;
	if ( tail > channel->push_submitted ) return start >= channel->push_submitted && end <= tail ? 1u : 0u;
	return 0u;
}

static uint32_t NvrmChannelLowRoom(SparkNvrmChannel *channel)
{
	uint64_t start,end;
	if ( channel->entries == 0u || channel->push.bytes == 0u ) return 0u;
	if ( channel->segment_count + NVRM_DRAIN_HEADROOM >= channel->entries ||
		channel->segment_count + NVRM_DRAIN_HEADROOM >= SPARK_NVRM_CHANNEL_ENTRIES ) {
		NvrmRetireChannelSegments(channel);
		if ( channel->segment_count + NVRM_DRAIN_HEADROOM >= channel->entries ||
		channel->segment_count + NVRM_DRAIN_HEADROOM >= SPARK_NVRM_CHANNEL_ENTRIES )
			return 1u;
	}
	start = channel->push_used + NVRM_DRAIN_PUSH_RESERVE <= channel->push.bytes ? channel->push_used : 0u;
	end = start + NVRM_DRAIN_PUSH_RESERVE;
	if ( NvrmChannelPushFits(channel,start,end) != 0u ) return 0u;
	NvrmRetireChannelSegments(channel);
	return NvrmChannelPushFits(channel,start,end) == 0u ? 1u : 0u;
}

static uint32_t NvrmSlotsLowRoom(NvrmQueue *nvrm)
{
	uint64_t start,completed;
	if ( nvrm->slots.bytes == 0u ) return 0u;
	start = nvrm->slot_head + NVRM_DRAIN_SLOT_RESERVE <= nvrm->slots.bytes ? nvrm->slot_head : 0u;
	if ( nvrm->slot_count + NVRM_DRAIN_HEADROOM < NVRM_SLOT_RECORDS && NvrmSlotFree(nvrm,start,
		start + NVRM_DRAIN_SLOT_RESERVE) != 0u )
		return 0u;
	completed = SparkNvrmChannelCompleted(&nvrm->channel);
	while ( nvrm->slot_count != 0u && nvrm->slot_records[nvrm->slot_first].value <= completed ) {
		nvrm->slot_first = (nvrm->slot_first + 1u) % NVRM_SLOT_RECORDS;
		nvrm->slot_count--;
	}
	if ( nvrm->slot_count + NVRM_DRAIN_HEADROOM >= NVRM_SLOT_RECORDS ) return 1u;
	return NvrmSlotFree(nvrm,start,start + NVRM_DRAIN_SLOT_RESERVE) == 0u ? 1u : 0u;
}

uint32_t NvrmQueueNeedsDrain(SparkDeviceQueue *queue, uint64_t *target_sequence)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	const uint64_t done = NvrmCompletedSequence(nvrm);
	uint32_t need = 0u;
	if ( done >= queue->submitted ) return 0u;
	if ( queue->submitted - done >= NVRM_SEQUENCES - NVRM_DRAIN_HEADROOM ) need = 1u;
	else if ( NvrmSlotsLowRoom(nvrm) != 0u ) need = 1u;
	else if ( NvrmChannelLowRoom(&nvrm->channel) != 0u || NvrmChannelLowRoom(&nvrm->copy) != 0u ) need = 1u;
	if ( need == 0u ) return 0u;
	*target_sequence = queue->submitted - done > NVRM_DRAIN_STEP ? done + NVRM_DRAIN_STEP : queue->submitted;
	return 1u;
}

uint64_t SparkDeviceBackendQueueCompleted(SparkDeviceQueue *queue)
{
	return NvrmCompletedSequence((NvrmQueue *)queue->backend);
}

SparkStatus SparkDeviceBackendQueueCapture(SparkDeviceQueue *queue, uint32_t capturing)
{
	(void)capturing;
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"queue_capture",queue->owner,0,
		"only the owner of an adopted queue records it into a graph");
}

SparkStatus NvrmQueueHostCb(SparkDeviceQueue *queue, SparkDeviceHostFunction function, void *context)
{
	NvrmQueue *nvrm = (NvrmQueue *)queue->backend;
	SparkNvrmHostItem item;
	NVRM_TRY(NvrmRoom(queue,"host_callback"));
	memset(&item,0,sizeof(item));
	item.kind = SPARK_NVRM_HOST_CALL;
	item.function = function;
	item.context = context;
	NVRM_TRY(SparkNvrmHostWork(&nvrm_gpu,NvrmOn(nvrm,&nvrm->channel),&nvrm->worker,&item,0,queue->owner));
	NvrmEnd(queue,NVRM_OPERATION_HOST,0);
	return SPARK_STATUS_OK;
}

static SparkStatus NvrmEventGrow(void)
{
	SparkNvrmMemory *chunk;
	uint32_t slot;
	if ( nvrm_events.chunk_count == NVRM_EVENT_CHUNKS )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",0,
		"every event slot the backend keeps is in use");
	chunk = &nvrm_events.chunks[nvrm_events.chunk_count];
	NVRM_TRY(SparkNvrmMemoryAllocate(&nvrm_gpu,NVRM_EVENT_CHUNK_BYTES,SPARK_NVRM_MEMORY_HOST,chunk,"event"));
	for (slot = NVRM_EVENT_SLOTS_PER_CHUNK; slot > 0u; slot--)
		nvrm_events.free_slots[nvrm_events.free_count++] =
			nvrm_events.chunk_count * NVRM_EVENT_SLOTS_PER_CHUNK + slot - 1u;
	nvrm_events.chunk_count++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendEventCreate(SparkDeviceEvent *event)
{
	NvrmEvent *nvrm = (NvrmEvent *)NvrmPoolAcquire(&nvrm_event_pool,NVRM_EVENT_POOL_MAX,sizeof(*nvrm));
	const SparkNvrmMemory *chunk;
	SparkStatus status = SPARK_STATUS_OK;
	if ( nvrm == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"event_create","",ENOMEM,
		"out of host memory");
	if ( nvrm_events.free_count == 0u )
		status = NvrmEventGrow();
	if ( status != SPARK_STATUS_OK ) {
		NvrmPoolRecycle(&nvrm_event_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	nvrm->slot = nvrm_events.free_slots[--nvrm_events.free_count];
	chunk = &nvrm_events.chunks[nvrm->slot / NVRM_EVENT_SLOTS_PER_CHUNK];
	nvrm->address = chunk->address + (uint64_t)(nvrm->slot % NVRM_EVENT_SLOTS_PER_CHUNK) * SPARK_NVRM_MARK_BYTES;
	nvrm->cpu = chunk->cpu + (uint64_t)(nvrm->slot % NVRM_EVENT_SLOTS_PER_CHUNK) * SPARK_NVRM_MARK_BYTES;
	memset(nvrm->cpu,0,SPARK_NVRM_MARK_BYTES);
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	pthread_mutex_init(&nvrm->lock,0);
	event->backend = nvrm;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendEventDestroy(SparkDeviceEvent *event)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	if ( nvrm != 0 ) {
		nvrm_events.free_slots[nvrm_events.free_count++] = nvrm->slot;
		pthread_mutex_destroy(&nvrm->lock);
		NvrmPoolRecycle(&nvrm_event_pool,&nvrm->free_link);
	}
	event->backend = 0;
}

SparkStatus SparkDeviceBackendEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	NvrmQueue *owner = (NvrmQueue *)queue->backend;
	NVRM_TRY(NvrmRoom(queue,"event_record"));
	NVRM_TRY(SparkNvrmMark(&nvrm_gpu,NvrmOn(owner,&owner->channel),nvrm->address,nvrm->generation + 1u,0,
		queue->owner));
	pthread_mutex_lock(&nvrm->lock);
	nvrm->generation++;
	nvrm->queue_id = queue->id;
	pthread_mutex_unlock(&nvrm->lock);
	NvrmEnd(queue,NVRM_OPERATION_RECORD,0);
	return SPARK_STATUS_OK;
}

SparkStatus NvrmQueueWaitEv(SparkDeviceQueue *queue, SparkDeviceEvent *event)
{
	const NvrmEvent *nvrm = (const NvrmEvent *)event->backend;
	NvrmQueue *waiter = (NvrmQueue *)queue->backend;
	NVRM_TRY(NvrmRoom(queue,"queue_wait_event"));
	NVRM_TRY(SparkNvrmAwait(&nvrm_gpu,NvrmOn(waiter,&waiter->channel),nvrm->address,nvrm->generation,0,
		queue->owner));
	NvrmEnd(queue,NVRM_OPERATION_AWAIT,0);
	return SPARK_STATUS_OK;
}

static uint64_t NvrmEventReached(const NvrmEvent *nvrm)
{
	return __atomic_load_n((const volatile uint64_t *)(const void *)nvrm->cpu,__ATOMIC_ACQUIRE);
}

SparkStatus SparkDeviceBackendEventWait(SparkDeviceEvent *event, uint64_t timeout_ns)
{
	NvrmEvent *nvrm = (NvrmEvent *)event->backend;
	uint64_t generation,queue_id;
	SparkNvrmWait wait;
	SparkStatus status = SPARK_STATUS_OK;
	int32_t expired = 0;
	pthread_mutex_lock(&nvrm->lock);
	generation = nvrm->generation;
	queue_id = nvrm->queue_id;
	pthread_mutex_unlock(&nvrm->lock);
	SparkNvrmWaitBegin(&wait);
	while ( NvrmEventReached(nvrm) < generation && (expired = SparkNvrmWaitPace(&wait,timeout_ns)) == 0 )
		if ( SparkNvrmWaitDue(&wait,SPARK_NVRM_WAIT_WATCH_NS) != 0 && (status = NvrmWatch(queue_id,&wait,
		"event_wait")) != SPARK_STATUS_OK )
			break;
	SparkNvrmWaitEnd(&wait);
	if ( status == SPARK_STATUS_OK && expired != 0 )
		status = NvrmWatch(queue_id,0,"event_wait");
	if ( status != SPARK_STATUS_OK ) return status;
	return expired != 0 ? SPARK_STATUS_PENDING : SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendEventElapsed(SparkDeviceEvent *start, SparkDeviceEvent *stop, uint64_t *nanoseconds)
{
	const NvrmEvent *first = (const NvrmEvent *)start->backend,*last = (const NvrmEvent *)stop->backend;
	const uint64_t begun = __atomic_load_n((const volatile uint64_t *)(const void *)(first->cpu +
		SPARK_NVRM_MARK_TIME_OFFSET + sizeof(uint64_t)),__ATOMIC_ACQUIRE);
	const uint64_t ended = __atomic_load_n((const volatile uint64_t *)(const void *)(last->cpu +
		SPARK_NVRM_MARK_TIME_OFFSET + sizeof(uint64_t)),__ATOMIC_ACQUIRE);
	if ( ended < begun )
		return NvrmBadArg("event_elapsed", "",
		"the stop event's GPU time is before the start event's");
	*nanoseconds = ended - begun;
	return SPARK_STATUS_OK;
}

static _Thread_local const SparkNvrmMemoryImage *nvrm_memory_image;

void SparkNvrmMemoryLibrarySet(const SparkNvrmMemoryImage *image)
{
	nvrm_memory_image = image;
}

SparkStatus SparkDeviceBackendLibraryLoad(SparkDeviceLibrary *library, const char *path)
{
	NvrmLibrary *nvrm = (NvrmLibrary *)NvrmPoolAcquire(&nvrm_library_pool,NVRM_LIBRARY_POOL_MAX,sizeof(*nvrm));
	SparkStatus status;
	if ( nvrm == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"library_load",library->owner,ENOMEM,
		"out of host memory");
	status = nvrm_memory_image != 0 ?
		SparkNvrmProgramLoad(&nvrm_gpu,nvrm_memory_image->cubin,nvrm_memory_image->cubin_bytes,
			nvrm_memory_image->manifest,nvrm_memory_image->manifest_bytes,&nvrm->program,library->owner) :
		SparkNvrmProgramLoadFile(&nvrm_gpu,path,&nvrm->program,library->owner);
	if ( status != SPARK_STATUS_OK ) {
		NvrmPoolRecycle(&nvrm_library_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	library->backend = nvrm;
	return SPARK_STATUS_OK;
}

void SparkDeviceBackendLibraryUnload(SparkDeviceLibrary *library)
{
	NvrmLibrary *nvrm = (NvrmLibrary *)library->backend;
	if ( nvrm != 0 ) {
		SparkNvrmProgramRelease(&nvrm_gpu,&nvrm->program);
		RegArenaClear(&nvrm->arena);
		NvrmPoolRecycle(&nvrm_library_pool,&nvrm->free_link);
	}
	library->backend = 0;
}

static SparkStatus NvrmKernelLayout(NvrmLibrary *library, NvrmKernel *nvrm,
		SparkDeviceKernel *kernel, const SparkNvrmManifestKernel *reported)
{
	const size_t bytes = (size_t)(reported->parameter_count != 0u ?
		reported->parameter_count : 1u) * sizeof(*nvrm->parameters);
	uint32_t index;
	pthread_mutex_lock(&nvrm_pool_lock);
	nvrm->parameters = (SparkDeviceParameter *)RegArenaAlloc(&library->arena,bytes);
	if ( nvrm->parameters != 0 ) library->parameter_bytes += (uint64_t)bytes;
	pthread_mutex_unlock(&nvrm_pool_lock);
	if ( nvrm->parameters != 0 )
		memset(nvrm->parameters,0,bytes);
	if ( nvrm->parameters == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",kernel->name,ENOMEM,
		"out of host memory for the parameter table");
	for (index = 0u; index < reported->parameter_count; index++) {
		nvrm->parameters[index].offset = reported->parameters[index].offset;
		nvrm->parameters[index].bytes = reported->parameters[index].bytes;
		nvrm->parameters[index].align = reported->parameters[index].align;
	}
	kernel->info.parameter_count = reported->parameter_count;
	kernel->info.parameter_bytes = nvrm->kernel->parameter_bytes;
	kernel->info.parameters = nvrm->parameters;
	return SPARK_STATUS_OK;
}

SparkStatus NvrmKernelShort(SparkDeviceLibrary *library, const char *name,
		char short_name[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	const NvrmLibrary *nvrm = (const NvrmLibrary *)library->backend;
	SparkNvrmShortName(name,short_name);
	if ( nvrm == 0 || SparkNvrmCubinKernelNamed(&nvrm->program.cubin,short_name) == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"kernel_create",short_name,0,
		"the kernel library has no kernel with that symbol");
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendKernelCreate(SparkDeviceKernel *kernel, const char *name)
{
	NvrmLibrary *library = (NvrmLibrary *)kernel->library->backend;
	const SparkNvrmCubinKernel *found = SparkNvrmCubinKernelNamed(&library->program.cubin,name);
	const SparkNvrmManifestKernel *reported = SparkNvrmManifestKernelNamed(&library->program.manifest,name);
	NvrmKernel *nvrm;
	SparkStatus status;
	if ( found == 0 || reported == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND,"kernel_create",name,0,
		"the kernel library has no kernel by that name");
	if ( SparkNvrmKernelRunnable(found,name) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	nvrm = (NvrmKernel *)NvrmPoolAcquire(&nvrm_kernel_pool,NVRM_KERNEL_POOL_MAX,sizeof(*nvrm));
	if ( nvrm == 0 )
		return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"kernel_create",name,ENOMEM,
		"out of host memory");
	nvrm->library = library;
	nvrm->kernel = found;
	nvrm->overlay_index = -1;
	status = NvrmKernelLayout(library,nvrm,kernel,reported);
	if ( status != SPARK_STATUS_OK ) {
		NvrmPoolRecycle(&nvrm_kernel_pool,&nvrm->free_link);
		SPARK_FAIL(status);
	}
	kernel->info.max_threads = reported->max_threads != 0u ? reported->max_threads : NVRM_DEFAULT_THREADS;
	kernel->info.simd_width = NVRM_WARP_THREADS;
	kernel->info.static_shared_bytes = reported->shared_bytes;
	kernel->backend = nvrm;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmKernelResources(const SparkDeviceKernel *kernel, uint32_t *registers,
		uint32_t *stack_bytes, uint32_t *shared_bytes)
{
	const NvrmKernel *nvrm = kernel != 0 ? (const NvrmKernel *)kernel->backend : 0;
	if ( nvrm == 0 || registers == 0 || stack_bytes == 0 || shared_bytes == 0 )
		return NvrmBadArg("kernel_info", 0,
		"needs a live nvrm kernel and every output");
	*registers = nvrm->kernel->registers;
	*stack_bytes = nvrm->kernel->stack_bytes;
	*shared_bytes = nvrm->kernel->shared_bytes;
	return SPARK_STATUS_OK;
}

void NvrmSetOverlay(SparkDeviceKernel *kernel, int32_t overlay_index)
{
	NvrmKernel *nvrm = kernel != 0 ? (NvrmKernel *)kernel->backend : 0;
	if ( nvrm != 0 )
		nvrm->overlay_index = overlay_index;
}

int32_t SparkNvrmKernelOverlayIndex(const SparkDeviceKernel *kernel)
{
	const NvrmKernel *nvrm = kernel != 0 ? (const NvrmKernel *)kernel->backend : 0;
	return nvrm != 0 ? nvrm->overlay_index : -1;
}

int32_t SparkNvrmOccupancyLimitsOf(SparkNvrmOccupancyLimits *limits)
{
	if ( limits == 0 || nvrm_gpu.warps_per_sm == 0u ) return 0;
	limits->warps_per_sm = nvrm_gpu.warps_per_sm;
	limits->registers_per_sm = SPARK_NVRM_OCCUPANCY_REGISTERS_PER_SM;
	limits->blocks_per_sm = SPARK_NVRM_OCCUPANCY_BLOCKS_PER_SM;
	limits->shared_per_sm = SPARK_NVRM_OCCUPANCY_SHARED_PER_SM;
	limits->register_unit = SPARK_NVRM_OCCUPANCY_REGISTER_UNIT;
	limits->shared_unit = SPARK_NVRM_OCCUPANCY_SHARED_UNIT;
	return 1;
}

SparkStatus SparkNvrmVideoMemoryInfo(uint64_t *free_bytes, uint64_t *total_bytes)
{
	if ( nvrm_gpu.integrated != 0u )
		return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED,"memory_info",0,0,
		"an integrated GPU has no video memory");
	return SparkNvrmVideoBytes(&nvrm_gpu,total_bytes,free_bytes,"memory_info");
}

void SparkDeviceBackendKernelDestroy(SparkDeviceKernel *kernel)
{
	NvrmKernel *nvrm = (NvrmKernel *)kernel->backend;
	if ( nvrm != 0 ) {
		nvrm->parameters = 0;
		NvrmPoolRecycle(&nvrm_kernel_pool,&nvrm->free_link);
	}
	kernel->info.parameters = 0;
	kernel->backend = 0;
}


SparkStatus SparkDeviceBackendThreadInstance(SparkDeviceInstance *instance)
{
	*instance = NVRM_INSTANCE;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceBackendThreadBind(SparkDeviceInstance instance)
{
	if ( instance != NVRM_INSTANCE )
		return NvrmBadArg("thread_bind", "",
		"not the instance this device layer returned");
	return SPARK_STATUS_OK;
}

#include "runtime/device/nvrm/device_nvrm_prog.h"

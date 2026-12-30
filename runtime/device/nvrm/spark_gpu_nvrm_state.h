#pragma once
struct SparkNvrmGpuGraph {
	struct SparkNvrmGpuGraph *next_free;
	SparkDeviceProgram *program;
	uint32_t refs;
};
struct SparkNvrmGpuGraphExec {
	struct SparkNvrmGpuGraphExec *next_free;
	struct SparkNvrmGpuGraph *graph;
};
#define GPU_GRAPH_MAX 4096u
static struct SparkNvrmGpuGraph gpu_gpool[GPU_GRAPH_MAX], *gpu_gfree;
static struct SparkNvrmGpuGraphExec gpu_epool[GPU_GRAPH_MAX], *gpu_efree;
static uint32_t gpu_gused, gpu_eused;

static SparkGpuError GpuGraphRelease(struct SparkNvrmGpuGraph *graph, const char *operation)
{
	uint32_t drop;
	SparkStatus status;
	GPU_LOCK();
	if ( graph->refs ) graph->refs--;
	drop = !graph->refs ? 1u : 0u;
	GPU_UNLOCK();
	if ( !drop ) return SPARK_GPU_SUCCESS;
	status = SparkDeviceProgramDestroy(graph->program);
	if ( status == SPARK_STATUS_BUSY ) {
		GPU_TRY(SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER));
		status = SparkDeviceProgramDestroy(graph->program);
	}
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	graph->program = 0;
	GpuPoolPut(&gpu_gfree,graph);
	(void)operation;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamIsCapturing(SparkGpuStream stream, SparkGpuCaptureStatus *status)
{
	if ( !status )
		GPU_ARG("queue_capture","a capture query needs an output");
	if ( !stream || !stream->recording )
		*status = SPARK_GPU_CAPTURE_STATUS_NONE;
	else
		*status = stream->recording->broken ? SPARK_GPU_CAPTURE_STATUS_INVALIDATED : SPARK_GPU_CAPTURE_STATUS_ACTIVE;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamBeginCapture(SparkGpuStream stream, SparkGpuCaptureMode mode)
{
	if ( !stream )
		GPU_UNSUP("capture_begin","the legacy default stream cannot be captured; pass an explicit stream");
	if ( mode < SPARK_GPU_CAPTURE_MODE_GLOBAL || mode > SPARK_GPU_CAPTURE_MODE_RELAXED )
		GPU_ARG("capture_begin","stream capture needs a known capture mode");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceProgramRecord(stream,"gpu graph"));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuStreamEndCapture(SparkGpuStream stream, SparkGpuGraph *graph)
{
	struct SparkNvrmGpuGraph *created;
	SparkStatus status;
	if ( !stream || !graph )
		GPU_ARG("capture_end","ending stream capture needs a stream and a graph output");
	*graph = 0;
	created = (struct SparkNvrmGpuGraph *)GpuPoolTake(&gpu_gfree,gpu_gpool,&gpu_gused,GPU_GRAPH_MAX,sizeof(
		*created));
	if ( !created )
		GPU_REFUSE_IN("capture_end",SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the captured graph");
	status = SparkDeviceProgramFinish(stream,&created->program);
	if ( status != SPARK_STATUS_OK ) {
		GpuPoolPut(&gpu_gfree,created);
		GPU_FAIL(status);
	}
	created->refs = 1u;
	*graph = created;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphInstantiate(SparkGpuGraphExec *exec, SparkGpuGraph graph, uint64_t flags)
{
	struct SparkNvrmGpuGraphExec *created;
	if ( !exec || !graph || !graph->program || flags )
		GPU_ARG("graph_instantiate","graph instantiation needs a live graph, an output and no flags");
	*exec = 0;
	created = (struct SparkNvrmGpuGraphExec *)GpuPoolTake(&gpu_efree,gpu_epool,&gpu_eused,GPU_GRAPH_MAX,
		sizeof(*created));
	if ( !created )
		GPU_REFUSE_IN("graph_instantiate",SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the executable graph");
	GPU_LOCK();
	graph->refs++;
	GPU_UNLOCK();
	created->graph = graph;
	*exec = created;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphUpload(SparkGpuGraphExec exec, SparkGpuStream stream)
{
	if ( !exec || !exec->graph || !exec->graph->program )
		GPU_ARG("graph_upload","graph upload needs a live executable graph");
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphLaunch(SparkGpuGraphExec exec, SparkGpuStream stream)
{
	if ( !exec || !exec->graph || !exec->graph->program )
		GPU_ARG("graph_launch","graph launch needs a live executable graph");
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceProgramRun(exec->graph->program,stream,0,0u));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphGetNodes(SparkGpuGraph graph, SparkGpuGraphNode *nodes, size_t *count)
{
	SparkDeviceProgramInfo info;
	size_t index,fill;
	if ( !graph || !graph->program || !count )
		GPU_ARG("graph_nodes","a graph node query needs a live graph and a count output");
	GPU_TRY(SparkDeviceProgramGetInfo(graph->program,&info));
	if ( !nodes ) {
		*count = info.nodes;
		return SPARK_GPU_SUCCESS;
	}
	fill = *count < info.nodes ? *count : info.nodes;
	for (index = 0u; index < fill; index++)
		nodes[index] = (SparkGpuGraphNode)(uintptr_t)(index + 1u);
	*count = fill;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGraphExecDestroy(SparkGpuGraphExec exec)
{
	struct SparkNvrmGpuGraph *graph;
	if ( !exec || !exec->graph )
		GPU_ARG("graph_exec_destroy","destroying an executable graph needs a live handle");
	graph = exec->graph;
	exec->graph = 0;
	GpuPoolPut(&gpu_efree,exec);
	return GpuGraphRelease(graph,"graph_exec_destroy");
}

SparkGpuError SparkGpuGraphDestroy(SparkGpuGraph graph)
{
	if ( !graph || !graph->program )
		GPU_ARG("graph_destroy","destroying a graph needs a live handle");
	return GpuGraphRelease(graph,"graph_destroy");
}

SparkGpuError SparkGpuLaunchHostFunc(SparkGpuStream stream, SparkGpuHostFunction function, void *context)
{
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceQueueHostCallback(stream,function,context));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventCreate(SparkGpuEvent *event)
{
	return SparkGpuEventCreateWithFlags(event,0u);
}

SparkGpuError SparkGpuEventDestroy(SparkGpuEvent event)
{
	SparkStatus status = SparkDeviceEventDestroy(event);
	if ( status == SPARK_STATUS_BUSY ) {
		GPU_TRY(SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER));
		status = SparkDeviceEventDestroy(event);
	}
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventRecord(SparkGpuEvent event, SparkGpuStream stream)
{
	if ( GpuStream(&stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(g_err);
	GPU_TRY(SparkDeviceEventRecord(event,stream));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventQuery(SparkGpuEvent event)
{
	SparkStatus status = SparkDeviceEventQuery(event);
	if ( status == SPARK_STATUS_PENDING ) return SPARK_GPU_ERROR_NOT_READY;
	if ( status != SPARK_STATUS_OK )
		GPU_FAIL(status);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventSynchronize(SparkGpuEvent event)
{
	GPU_TRY(SparkDeviceEventWait(event,SPARK_DEVICE_WAIT_FOREVER));
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuEventElapsedTime(float *milliseconds, SparkGpuEvent start, SparkGpuEvent stop)
{
	uint64_t nanoseconds = 0u;
	if ( !milliseconds )
		GPU_ARG("event_elapsed","an elapsed time needs an output");
	GPU_TRY(SparkDeviceEventElapsed(start,stop,&nanoseconds));
	*milliseconds = (float)((double)nanoseconds / 1.0e6);
	return SPARK_GPU_SUCCESS;
}

static void GpuParseComputeCapability(const char *target, int32_t *major, int32_t *minor)
{
	uint32_t code = 0u;
	const char *sm;
	*major = 0;
	*minor = 0;
	if ( !target ) return;
	sm = strstr(target,".sm");
	if ( sm && sscanf(sm,".sm%" SCNx32,&code) == 1 && code >= 0x100u ) {
		*major = (int32_t)((code >> 8u) & 0xffu);
		*minor = (int32_t)(code & 0xfu);
		return;
	}
	if ( sscanf(target,"sm_%" SCNu32,&code) == 1 && code >= 10u ) {
		*major = (int32_t)(code / 10u);
		*minor = (int32_t)(code % 10u);
	}
}

SparkGpuError SparkGpuGetDeviceCount(int32_t *count)
{
	if ( !count )
		GPU_ARG("device_count","a device count query needs an output");
	GPU_TRY(GpuReady());
	*count = 1;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGetDevice(int32_t *device)
{
	if ( !device )
		GPU_ARG("device","a device query needs an output");
	*device = gpu_ordinal;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuSetDevice(int32_t device)
{
	if ( device < 0 || (SparkDeviceGetProperties() != 0 && device != gpu_ordinal) ) GPU_BAD_DEV("device",device,
		"one device per process, chosen before its first use");
	gpu_ordinal = device;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuGetDeviceProperties(SparkGpuDeviceProperties *properties, int32_t device)
{
	const SparkDeviceProperties *info;
	if ( !properties )
		GPU_ARG("device_properties","a device properties query needs an output");
	if ( device != gpu_ordinal ) GPU_BAD_DEV("device_properties",device,
		"properties are available only for this process's device");
	GPU_TRY(GpuReady());
	info = SparkDeviceGetProperties();
	*properties = (SparkGpuDeviceProperties){
		.totalGlobalMem = info->memory_budget_bytes,
		.sharedMemPerBlock = info->max_shared_bytes,
		.sharedMemPerMultiprocessor = info->max_shared_bytes,
		.regsPerBlock = 65536, .warpSize = (int32_t)info->simd_width,
		.maxThreadsPerBlock = (int32_t)info->max_group_threads,
		.multiProcessorCount = (int32_t)info->compute_units,
		.unifiedAddressing = (info->properties & SPARK_DEVICE_PROPERTY_SHARED_ADDRESS) ? 1 : 0,
		.integrated = (info->properties & SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY) ? 1 : 0,
		.canMapHostMemory = 1
	};
	snprintf(properties->name,sizeof(properties->name),"%s",info->name);
	GpuParseComputeCapability(info->target,&properties->major,&properties->minor);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuDeviceGetAttribute(int32_t *value, SparkGpuDeviceAttribute attribute, int32_t device)
{
	const SparkDeviceProperties *properties;
	if ( !value || device != gpu_ordinal )
		GPU_ARG("device_attribute","an attribute query needs an output and this process's device");
	GPU_TRY(GpuReady());
	properties = SparkDeviceGetProperties();
	switch ( attribute ) {
	case SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT:
		*value = (int32_t)properties->compute_units;
		return SPARK_GPU_SUCCESS;
	case SPARK_GPU_ATTRIBUTE_HOST_POINTER_FOR_REGISTERED_MEMORY:
		*value = 1;
		return SPARK_GPU_SUCCESS;
	case SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS:
	case SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES:
		*value = 0;
		return SPARK_GPU_SUCCESS;
	default:
		GPU_UNSUP("device_attribute","the backend does not support this device attribute");
	}
}

SparkGpuError SparkGpuDeviceSynchronize(void)
{
	GPU_TRY(GpuReady());
	GPU_TRY(SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER));
	return SPARK_GPU_SUCCESS;
}

static uint64_t GpuMemInfoField(const char *text, const char *field)
{
	const char *at = strstr(text,field);
	uint64_t kib = 0u;
	if ( !at || sscanf(at + strlen(field)," %" SCNu64 " kB",&kib) != 1 ) return 0u;
	return (uint64_t)kib * 1024u;
}

SparkGpuError SparkGpuMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
	const SparkDeviceProperties *properties;
	char text[4096];
	uint64_t total,available;
	size_t length;
	FILE *file;
	if ( !free_bytes || !total_bytes )
		GPU_ARG("memory_info","a memory query needs both outputs");
	GPU_TRY(GpuReady());
	properties = SparkDeviceGetProperties();
	if ( (properties->properties & SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY) == 0u )
		GPU_TRY(SparkNvrmVideoMemoryInfo(&available,&total));
	else {
		file = fopen(GPU_MEMINFO_PATH,"r");
		if ( !file )
			GPU_REFUSE_IN("memory_info",SPARK_STATUS_IO_ERROR,"cannot read " GPU_MEMINFO_PATH
				" for the unified GPU's free memory");
		length = fread(text,1u,sizeof(text) - 1u,file);
		fclose(file);
		text[length] = '\0';
		total = GpuMemInfoField(text,"MemTotal:");
		available = GpuMemInfoField(text,"MemFree:");
		if ( !total || !available )
			GPU_REFUSE_IN("memory_info",SPARK_STATUS_PARSE_ERROR,GPU_MEMINFO_PATH " names no MemTotal or MemFree");
	}
	total = total < properties->memory_budget_bytes ? total : properties->memory_budget_bytes;
	*total_bytes = total;
	*free_bytes = (size_t)(available < total ? available : total);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuFuncSetAttribute(const void *function, SparkGpuFunctionAttribute attribute, int32_t value)
{
	if ( attribute == SPARK_GPU_FUNCTION_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT && value >= -1 && value <= 100 ) {
		GPU_TRY(GpuReady());
		return SPARK_GPU_SUCCESS;
	}
	if ( attribute != SPARK_GPU_FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_BYTES || value < 0 )
		GPU_UNSUP("function_attribute","the backend sets only a kernel's dynamic shared memory");
	GPU_TRY(GpuReady());
	return SparkNvrmSharedMemoryOptIn(function,(uint32_t)value);
}

SparkGpuError SparkGpuFuncGetAttributes(SparkGpuFunctionAttributes *attributes, const void *function)
{
	SparkDeviceKernel *kernel = 0;
	SparkDeviceKernelInfo info;
	uint32_t registers = 0u,stack = 0u,shared = 0u;
	if ( !attributes )
		GPU_ARG("function_attributes","a function query needs an output");
	GPU_TRY(GpuReady());
	GPU_TRY(SparkNvrmRegisteredKernel(function,&kernel));
	GPU_TRY(SparkDeviceKernelGetInfo(kernel,&info));
	GPU_TRY(SparkNvrmKernelResources(kernel,&registers,&stack,&shared));
	*attributes = (SparkGpuFunctionAttributes){
		.maxThreadsPerBlock = (int32_t)info.max_threads, .numRegs = (int32_t)registers,
		.sharedSizeBytes = info.static_shared_bytes, .localSizeBytes = stack,
		.maxDynamicSharedSizeBytes = SparkDeviceGetProperties()->max_shared_bytes > info.static_shared_bytes ?
			(int32_t)(SparkDeviceGetProperties()->max_shared_bytes - info.static_shared_bytes) : 0
	};
	return SPARK_GPU_SUCCESS;
}


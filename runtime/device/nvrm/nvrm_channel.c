#include <stddef.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"
#include "nvos.h"
#include "nvrm_release.h"
#include "class/cl2080_notification.h"
#include "class/cl9067.h"
#include "class/cla06c.h"
#include "class/clc96f.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080ce.h"
#include "ctrl/ctrlc36f.h"
#include "classes/compute/clcec0.h"

#define CHANNEL_USERD_BYTES 4096u
#define CHANNEL_NOTIFIER_BYTES (2u << 20)
#define CHANNEL_FENCE_BYTES 4096u
#define CHANNEL_UVM_BYTES 0x4000000ull
#define CHANNEL_COMPUTE_SUBCHANNEL 1u
#define CHANNEL_COPY_SUBCHANNEL 4u
#define CHANNEL_LOCAL_THREAD_ALIGN 32u
#define CHANNEL_LOCAL_WARP_ALIGN 0x200u
#define CHANNEL_LOCAL_TPC_ALIGN 0x8000u
#define CHANNEL_LOCAL_TOTAL_ALIGN 0x20000u
#define CHANNEL_LOCAL_SM_MASK 0xffu

#define CHANNEL_TRY(call) \
	do { \
		SparkStatus channel_status = (call); \
		if (channel_status != SPARK_STATUS_OK) \
			SPARK_FAIL(channel_status); \
	} while (0)

typedef struct ChannelTarget {
	uint32_t group;
	uint32_t share;
	uint32_t compute;
} ChannelTarget;

static int32_t ChannelMulRound(uint64_t a, uint64_t b, uint64_t unit, uint64_t *out)
{
	uint64_t prod = 0u;
	uint64_t sum = 0u;
	if (__builtin_mul_overflow(a, b, &prod) || __builtin_add_overflow(prod, unit - 1u, &sum))
		return 0;
	*out = (sum / unit) * unit;
	return 1;
}

static SparkStatus ChannelObjects(
	SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const ChannelTarget *target, const char *owner)
{
	NV_CHANNEL_ALLOC_PARAMS made = {0};
	NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token = {0};
	UVM_REGISTER_CHANNEL_PARAMS reg = {0};
	made.hObjectError = channel->notifier.handle;
	made.hObjectBuffer = channel->control.handle;
	made.gpFifoOffset = channel->control.address;
	made.gpFifoEntries = channel->entries;
	made.hContextShare = target->share;
	made.hUserdMemory[0] = channel->control.handle;
	made.userdOffset[0] = (uint64_t)channel->entries * NVC96F_GP_ENTRY__SIZE;
	CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, target->group, gpu->gpfifo_class, &made, sizeof(made),
		&channel->handle, owner));
	channel->group = target->group;
	if (target->compute)
		CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, channel->handle, gpu->compute_class, 0, 0u,
			&channel->compute_object, owner));
	CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, channel->handle, gpu->copy_class, 0, 0u, &channel->copy_object, owner));
	token.workSubmitToken = UINT32_MAX;
	CHANNEL_TRY(SparkNvrmRmControl(
		&gpu->rm, channel->handle, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &token, sizeof(token), owner));
	channel->token = token.workSubmitToken;
	memcpy(reg.gpuUuid.uuid, gpu->uuid, sizeof(gpu->uuid));
	reg.rmCtrlFd = gpu->rm.control;
	reg.hClient = gpu->rm.client;
	reg.hChannel = channel->handle;
	reg.length = CHANNEL_UVM_BYTES;
	CHANNEL_TRY(SparkNvrmVirtual(gpu, CHANNEL_UVM_BYTES, SPARK_NVRM_HUGE_PAGE_BYTES, &channel->uvm_base, owner));
	reg.base = channel->uvm_base;
	CHANNEL_TRY(SparkNvrmRmUvm(
		&gpu->rm, -1, UVM_REGISTER_CHANNEL, &reg, sizeof(reg), &reg.rmStatus, "initialize", owner));
	channel->uvm_registered = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus ChannelCopyBind(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner)
{
	uint32_t words[1] = {gpu->copy_class};
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COPY_SUBCHANNEL, NVCEC0_SET_OBJECT, words, 1u, owner));
	return SparkNvrmChannelSync(gpu, channel, SPARK_NVRM_WAIT_TIMEOUT_NS, owner);
}

static SparkStatus ChannelBind(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner)
{
	uint32_t words[2] = {gpu->compute_class, 0u};
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COMPUTE_SUBCHANNEL, NVCEC0_SET_OBJECT, words, 1u, owner));
	words[0] = gpu->copy_class;
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COPY_SUBCHANNEL, NVCEC0_SET_OBJECT, words, 1u, owner));
	words[0] = (uint32_t)(gpu->local_window >> 32);
	words[1] = (uint32_t)gpu->local_window;
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COMPUTE_SUBCHANNEL, NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
		words, 2u, owner));
	words[0] = (uint32_t)(gpu->shared_window >> 32);
	words[1] = (uint32_t)gpu->shared_window;
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COMPUTE_SUBCHANNEL, NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
		words, 2u, owner));
	return SparkNvrmChannelSync(gpu, channel, SPARK_NVRM_WAIT_TIMEOUT_NS, owner);
}

static SparkStatus ChannelCreateIn(
	SparkNvrmGpu *gpu, SparkNvrmChannel *channel, SparkNvrmMemoryKind control_kind, uint32_t compute, const char *owner)
{
	memset(channel, 0, sizeof(*channel));
	channel->control.map_fd = channel->notifier.map_fd = channel->push.map_fd = channel->fence.map_fd = -1;
	channel->entries = SPARK_NVRM_CHANNEL_ENTRIES;
	uint64_t control_bytes = (uint64_t)channel->entries * NVC96F_GP_ENTRY__SIZE + CHANNEL_USERD_BYTES;
	SparkStatus st = SparkNvrmMemoryAllocate(gpu, control_bytes, control_kind, &channel->control, owner);
	if (st == SPARK_STATUS_OK)
		st = SparkNvrmMemoryAllocate(gpu, CHANNEL_NOTIFIER_BYTES, SPARK_NVRM_MEMORY_SYSTEM_UNCACHED,
			&channel->notifier, owner);
	if (st == SPARK_STATUS_OK)
		st = SparkNvrmMemoryAllocate(gpu, SPARK_NVRM_PUSH_BYTES, SPARK_NVRM_MEMORY_HOST, &channel->push, owner);
	if (st == SPARK_STATUS_OK)
		st = SparkNvrmMemoryAllocate(gpu, CHANNEL_FENCE_BYTES, SPARK_NVRM_MEMORY_HOST, &channel->fence, owner);
	if (st == SPARK_STATUS_OK) {
		ChannelTarget t = {compute ? gpu->channel_group : gpu->copy_group, compute ? gpu->context_share
			: gpu->copy_share, compute};
		st = ChannelObjects(gpu, channel, &t, owner);
	}
	if (st == SPARK_STATUS_OK && compute && gpu->channel_group_scheduled)
		st = ChannelBind(gpu, channel, owner);
	if (st == SPARK_STATUS_OK && !compute && gpu->copy_group_scheduled)
		st = ChannelCopyBind(gpu, channel, owner);
	if (st != SPARK_STATUS_OK) {
		SparkNvrmChannelDestroy(gpu, channel);
		SPARK_FAIL(st);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmChannelCreate(
	SparkNvrmGpu *gpu, SparkNvrmChannel *channel, SparkNvrmMemoryKind control_kind, const char *owner)
{
	return ChannelCreateIn(gpu, channel, control_kind, 1u, owner);
}

SparkStatus SparkNvrmCopyEngines(
	SparkNvrmGpu *gpu, uint32_t *engines, uint32_t capacity, uint32_t *count, const char *owner)
{
	NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS list = {0};
	CHANNEL_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice, NV2080_CTRL_CMD_GPU_GET_ENGINES_V2, &list,
		sizeof(list), owner));
	*count = 0u;
	for (uint32_t i = 0u; i < list.engineCount && i < NV2080_GPU_MAX_ENGINES_LIST_SIZE; i++) {
		if (NV2080_ENGINE_TYPE_IS_COPY(list.engineList[i]) && *count < capacity)
			engines[(*count)++] = list.engineList[i];
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmCopyEngineAsync(SparkNvrmGpu *gpu, uint32_t *engine, const char *owner)
{
	uint32_t engines[NV2080_ENGINE_TYPE_COPY_SIZE];
	uint32_t count = 0u;
	CHANNEL_TRY(SparkNvrmCopyEngines(gpu, engines, NV2080_ENGINE_TYPE_COPY_SIZE, &count, owner));
	for (uint32_t i = 0u; i < count; i++) {
		NV2080_CTRL_CE_GET_CAPS_V2_PARAMS caps = {0};
		caps.ceEngineType = engines[i];
		CHANNEL_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice, NV2080_CTRL_CMD_CE_GET_CAPS_V2, &caps,
			sizeof(caps), owner));
		if (!NV2080_CTRL_CE_GET_CAP(caps.capsTbl, NV2080_CTRL_CE_CAPS_CE_GRCE)) {
			*engine = engines[i];
			return SPARK_STATUS_OK;
		}
	}
	SparkStatus st = SparkDeviceRecordError(
		SPARK_STATUS_UNSUPPORTED, "initialize", owner, 0,
		"the GPU has no copy engine outside the graphics engine, so copies would wait behind other processes' grids");
	SPARK_FAIL(st);
}

SparkStatus SparkNvrmCopyGroupOpen(SparkNvrmGpu *gpu, uint32_t engine, const char *owner)
{
	NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group = {0};
	group.engineType = engine;
	group.hVASpace = gpu->vaspace;
	CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->device, KEPLER_CHANNEL_GROUP_A, &group, sizeof(group),
		&gpu->copy_group, owner));
	gpu->copy_engine = engine;
	return SparkNvrmCopyChannelCreate(gpu, &gpu->copy, owner);
}

SparkStatus SparkNvrmCopyChannelCreate(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner)
{
	NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule = {0};
	CHANNEL_TRY(ChannelCreateIn(gpu, channel, SPARK_NVRM_MEMORY_HOST, 0u, owner));
	if (gpu->copy_group_scheduled)
		return SPARK_STATUS_OK;
	schedule.bEnable = 1u;
	CHANNEL_TRY(SparkNvrmRmControl(&gpu->rm, gpu->copy_group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &schedule,
		sizeof(schedule), owner));
	gpu->copy_group_scheduled = 1u;
	return ChannelCopyBind(gpu, channel, owner);
}

void SparkNvrmCopyGroupClose(SparkNvrmGpu *gpu)
{
	if (gpu->copy.handle || gpu->copy.control.bytes)
		SparkNvrmChannelDestroy(gpu, &gpu->copy);
	if (gpu->copy_share)
		SparkNvrmRmFree(&gpu->rm, gpu->copy_group, gpu->copy_share, "free");
	if (gpu->copy_group)
		SparkNvrmRmFree(&gpu->rm, gpu->device, gpu->copy_group, "free");
	gpu->copy_share = gpu->copy_group = gpu->copy_group_scheduled = gpu->copy_engine = 0u;
}

void SparkNvrmChannelDestroy(SparkNvrmGpu *gpu, SparkNvrmChannel *channel)
{
	if (channel->fence.cpu && channel->handle)
		SparkNvrmWaitFence(channel, channel->fence_value, SPARK_NVRM_WAIT_TIMEOUT_NS, "queue_destroy", "free");
	if (channel->uvm_registered) {
		UVM_UNREGISTER_CHANNEL_PARAMS reg = {0};
		SPARK_NVRM_UVM_UNREGISTER_GPU(reg, gpu->uuid);
		reg.hClient = gpu->rm.client;
		reg.hChannel = channel->handle;
		SparkNvrmRmUvm(&gpu->rm, -1, UVM_UNREGISTER_CHANNEL, &reg, sizeof(reg), &reg.rmStatus, "free", "free");
	}
	if (channel->copy_object)
		SparkNvrmRmFree(&gpu->rm, channel->handle, channel->copy_object, "free");
	if (channel->compute_object)
		SparkNvrmRmFree(&gpu->rm, channel->handle, channel->compute_object, "free");
	if (channel->handle)
		SparkNvrmRmFree(&gpu->rm, channel->group, channel->handle, "free");
	if (channel->uvm_base)
		SparkNvrmVirtualRelease(gpu, channel->uvm_base, CHANNEL_UVM_BYTES);
	if (channel->fence.bytes)
		SparkNvrmMemoryRelease(gpu, &channel->fence);
	if (channel->push.bytes)
		SparkNvrmMemoryRelease(gpu, &channel->push);
	if (channel->notifier.bytes)
		SparkNvrmMemoryRelease(gpu, &channel->notifier);
	if (channel->control.bytes)
		SparkNvrmMemoryRelease(gpu, &channel->control);
	memset(channel, 0, sizeof(*channel));
}

SparkStatus SparkNvrmChannelOpen(SparkNvrmGpu *gpu, SparkNvrmMemoryKind control_kind, const char *owner)
{
	NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group = {0};
	NV_CTXSHARE_ALLOCATION_PARAMETERS share = {0};
	NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule = {0};
	group.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
	CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->device, KEPLER_CHANNEL_GROUP_A, &group, sizeof(group),
		&gpu->channel_group, owner));
	share.hVASpace = gpu->vaspace;
	share.flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;
	CHANNEL_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->channel_group, FERMI_CONTEXT_SHARE_A, &share, sizeof(share),
		&gpu->context_share, owner));
	CHANNEL_TRY(SparkNvrmChannelCreate(gpu, &gpu->compute, control_kind, owner));
	schedule.bEnable = 1u;
	CHANNEL_TRY(SparkNvrmRmControl(&gpu->rm, gpu->channel_group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &schedule,
		sizeof(schedule), owner));
	gpu->channel_group_scheduled = 1u;
	return ChannelBind(gpu, &gpu->compute, owner);
}

void SparkNvrmChannelClose(SparkNvrmGpu *gpu)
{
	SparkNvrmChannelDestroy(gpu, &gpu->compute);
	if (gpu->context_share)
		SparkNvrmRmFree(&gpu->rm, gpu->channel_group, gpu->context_share, "free");
	if (gpu->channel_group)
		SparkNvrmRmFree(&gpu->rm, gpu->device, gpu->channel_group, "free");
	gpu->context_share = gpu->channel_group = gpu->channel_group_scheduled = 0u;
}

static int32_t ChannelLocalGeometry(
	const SparkNvrmGpu *gpu, uint64_t wanted, uint64_t *per_thread_out, uint64_t *per_tpc_out, uint64_t *total_out)
{
	uint64_t pt = 0u;
	uint64_t w = 0u;
	uint64_t sm = 0u;
	uint64_t gpc = 0u;
	if (!ChannelMulRound(wanted, 1u, CHANNEL_LOCAL_THREAD_ALIGN, &pt) || pt > UINT32_MAX)
		return -1;
	if (!ChannelMulRound(pt, 32u, CHANNEL_LOCAL_WARP_ALIGN, &w)
		|| !ChannelMulRound(w, gpu->warps_per_sm, 1u, &sm)
		|| !ChannelMulRound(sm, gpu->sms_per_tpc, CHANNEL_LOCAL_TPC_ALIGN, per_tpc_out))
		return 0;
	if (!ChannelMulRound(*per_tpc_out, gpu->tpcs_per_gpc, 1u, &gpc)
		|| !ChannelMulRound(gpc, gpu->gpcs, CHANNEL_LOCAL_TOTAL_ALIGN, total_out))
		return 0;
	*per_thread_out = pt;
	return 1;
}

SparkStatus SparkNvrmEnsureLocalMemory(SparkNvrmGpu *gpu, uint32_t bytes_per_thread, const char *owner)
{
	SparkNvrmMemory grown;
	uint64_t doubled = 2ull * gpu->local_bytes_per_thread;
	uint64_t wanted = bytes_per_thread > doubled ? bytes_per_thread : doubled;
	uint64_t per_thread = 0u;
	uint64_t per_tpc = 0u;
	uint64_t total = 0u;
	if (gpu->local_bytes_per_thread >= bytes_per_thread && gpu->local_memory.bytes)
		return SPARK_STATUS_OK;
	if (gpu->local_memory.bytes && gpu->local_retired_count == SPARK_NVRM_LOCAL_RETIRED) {
		SparkStatus st = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "library_load", owner, 0,
			"per-thread local memory grew more times than the device keeps retired allocations for");
		SPARK_FAIL(st);
	}
	int32_t geom = ChannelLocalGeometry(gpu, wanted, &per_thread, &per_tpc, &total);
	if (geom <= 0) {
		SparkStatus st = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "library_load", owner, 0,
			geom < 0 ? "per-thread local memory overflows 32 bits" : "shader local memory geometry overflows 64 bits");
		SPARK_FAIL(st);
	}
	CHANNEL_TRY(SparkNvrmMemoryAllocate(gpu, total, SPARK_NVRM_MEMORY_SYSTEM, &grown, owner));
	if (gpu->local_memory.bytes)
		gpu->local_retired[gpu->local_retired_count++] = gpu->local_memory;
	gpu->local_memory = grown;
	gpu->local_bytes_per_tpc = per_tpc;
	gpu->local_bytes_per_thread = (uint32_t)per_thread;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmBindLocalMemory(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, const char *owner)
{
	uint32_t words[3] = {(uint32_t)(gpu->local_memory.address >> 32), (uint32_t)gpu->local_memory.address,
		CHANNEL_LOCAL_SM_MASK};
	if (!gpu->local_memory.bytes || channel->local_address == gpu->local_memory.address)
		return SPARK_STATUS_OK;
	CHANNEL_TRY(SparkNvrmPush(channel, CHANNEL_COMPUTE_SUBCHANNEL, NVCEC0_SET_SHADER_LOCAL_MEMORY_A, words, 2u, owner));
	words[0] = (uint32_t)(gpu->local_bytes_per_tpc >> 32);
	words[1] = (uint32_t)gpu->local_bytes_per_tpc;
	CHANNEL_TRY(SparkNvrmPush(
		channel, CHANNEL_COMPUTE_SUBCHANNEL, NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, words, 3u, owner));
	channel->local_address = gpu->local_memory.address;
	return SPARK_STATUS_OK;
}

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"
#include "nvmisc.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "nvos.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "nvrm_release.h"
#include "class/cl003e.h"
#include "class/cl0040.h"
#include "class/cl0070.h"
#include "class/cl0071.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl90f1.h"
#include "class/clc661.h"
#include "class/clc361.h"
#include "class/clc96f.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080gr.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"
#include "classes/compute/clcec0.h"
#include "classes/dma-copy/clcab5.h"
#define GPU_CARDS 64u
#if defined(__SANITIZE_ADDRESS__)
#define GPU_LOW_BASE UINT64_C(0x10000000)
#define GPU_LOW_BYTES UINT64_C(0x60000000)
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define GPU_LOW_BASE UINT64_C(0x10000000)
#define GPU_LOW_BYTES UINT64_C(0x60000000)
#else
#define GPU_LOW_BASE UINT64_C(0x1000000000)
#define GPU_LOW_BYTES UINT64_C(0xf000000000)
#endif
#else
#define GPU_LOW_BASE UINT64_C(0x1000000000)
#define GPU_LOW_BYTES UINT64_C(0xf000000000)
#endif
#define GPU_VASPACE_BASE UINT64_C(0x1000)
#define GPU_VASPACE_BYTES UINT64_C(0x1fffffb000000)
#define GPU_HOST_HANDLE_BASE 0x1000u
#define GPU_SHARED_WINDOW UINT64_C(0x729400000000)
#define GPU_LOCAL_WINDOW UINT64_C(0x729300000000)
#define GPU_MEMORY_FORMAT 6u
#define GPU_REFUSE(code, operation, owner, text) \
	do { \
		const SparkStatus gpu_status = SparkDeviceRecordError((code), \
			(operation), (owner), 0, (text)); \
		SPARK_FAIL(gpu_status); \
	} while (0)
#define GPU_TRY(call) \
	do { \
		const SparkStatus gpu_status = (call); \
		if (gpu_status != SPARK_STATUS_OK) \
			SPARK_FAIL(gpu_status); \
	} while (0)
typedef struct GpuMapSpec {
	uint32_t handle;
	uint64_t offset;
	uint64_t bytes;
	uint32_t flags;
	uint32_t system;
	void *target;
	int32_t *fd;
	uint8_t **cpu;
} GpuMapSpec;
typedef struct GpuSysAllocSpec {
	uint64_t bytes;
	uint64_t page_bytes;
	uint32_t force_4k;
	SparkNvrmMemoryKind kind;
	uint32_t *handle;
} GpuSysAllocSpec;
static int32_t gpu_round_up(uint64_t value, uint64_t unit, uint64_t *out)
{
	if (unit == 0u || value > UINT64_MAX - (unit - 1u))
		return 0;
	*out = (value + unit - 1u) / unit * unit;
	return 1;
}
static int32_t gpu_ioctl_retry(int32_t fd, uint64_t request, void *params)
{
	int32_t result;
	do
		result = ioctl(fd, request, params);
	while (result != 0 && errno == EINTR);
	return result;
}
static nv_ioctl_card_info_t *gpu_alloc_cards(void)
{
	return (nv_ioctl_card_info_t *)calloc(GPU_CARDS,
		sizeof(nv_ioctl_card_info_t));
}
static uint32_t *gpu_alloc_classes(uint32_t count)
{
	return (uint32_t *)calloc(count != 0u ? count : 1u, sizeof(uint32_t));
}
static UVM_MAP_EXTERNAL_ALLOCATION_PARAMS *gpu_alloc_ext_map(void)
{
	return (UVM_MAP_EXTERNAL_ALLOCATION_PARAMS *)calloc(1u,
		sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS));
}
static void gpu_free_buf(void *ptr)
{
	free(ptr);
}
static SparkStatus gpu_select_card(SparkNvrmGpu *gpu, uint32_t ordinal,
	const char *owner)
{
	nv_ioctl_card_info_t *cards = gpu_alloc_cards();
	uint32_t i, seen = 0u, found = 0u;
	SparkStatus status;
	if (cards == 0)
		GPU_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, "initialize", owner,
			"out of host memory for the card table");
	status = SparkNvrmRmIoctl(gpu->rm.control, NV_ESC_CARD_INFO, cards,
		(uint32_t)(GPU_CARDS * sizeof(nv_ioctl_card_info_t)),
		"initialize", owner);
	for (i = 0u; status == SPARK_STATUS_OK && i < GPU_CARDS && found == 0u;
		i++) {
		if (cards[i].valid == 0u || seen++ != ordinal)
			continue;
		gpu->gpu_id = cards[i].gpu_id;
		gpu->minor = cards[i].minor_number;
		found = 1u;
	}
	gpu_free_buf(cards);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	if (found == 0u)
		GPU_REFUSE(SPARK_STATUS_NOT_FOUND, "initialize", owner,
			"the open kernel module lists no GPU with that ordinal");
	return SPARK_STATUS_OK;
}
uint32_t SparkNvrmGpuIntegrated(uint32_t gpu_flags)
{
	uint32_t soc = DRF_VAL(0000_CTRL_GPU, _ID_INFO, _SOC, gpu_flags);
	return soc == NV0000_CTRL_GPU_ID_INFO_SOC_TRUE ? 1u : 0u;
}
static SparkStatus gpu_identify(SparkNvrmGpu *gpu, const char *owner)
{
	NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS id;
	NV0080_ALLOC_PARAMETERS dev;
	NV2080_ALLOC_PARAMETERS sub;
	GPU_TRY(SparkNvrmRmOpenDevice(&gpu->rm, gpu->minor, &gpu->device_fd,
		owner));
	memset(&id, 0, sizeof(id));
	id.gpuId = gpu->gpu_id;
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->rm.client,
		NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &id, (uint32_t)sizeof(id), owner));
	gpu->instance = id.deviceInstance;
	gpu->integrated = SparkNvrmGpuIntegrated(id.gpuFlags);
	memset(&dev, 0, sizeof(dev));
	dev.deviceId = gpu->instance;
	dev.hClientShare = gpu->rm.client;
	dev.vaMode = NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES;
	GPU_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->rm.client, NV01_DEVICE_0, &dev,
		(uint32_t)sizeof(dev), &gpu->device, owner));
	memset(&sub, 0, sizeof(sub));
	GPU_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->device, NV20_SUBDEVICE_0, &sub,
		(uint32_t)sizeof(sub), &gpu->subdevice, owner));
	return SPARK_STATUS_OK;
}
static uint32_t gpu_pick_class(const uint32_t *classes, uint32_t count,
	const uint32_t *wanted, uint32_t choices)
{
	uint32_t choice, i;
	for (choice = 0u; choice < choices; choice++) {
		for (i = 0u; i < count; i++) {
			if (classes[i] == wanted[choice])
				return wanted[choice];
		}
	}
	return 0u;
}
static int32_t gpu_classes_complete(const SparkNvrmGpu *gpu)
{
	if (gpu->compute_class == 0u || gpu->gpfifo_class == 0u)
		return 0;
	return gpu->copy_class != 0u && gpu->usermode_class != 0u;
}
static SparkStatus gpu_load_classes(SparkNvrmGpu *gpu, const char *owner)
{
	static const uint32_t compute[] = { BLACKWELL_COMPUTE_B };
	static const uint32_t gpfifo[] = { BLACKWELL_CHANNEL_GPFIFO_A };
	static const uint32_t copy[] = { BLACKWELL_DMA_COPY_B };
	static const uint32_t usermode[] = { HOPPER_USERMODE_A };
	NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS list;
	uint32_t *classes;
	SparkStatus status;
	memset(&list, 0, sizeof(list));
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->device,
		NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &list, (uint32_t)sizeof(list),
		owner));
	classes = gpu_alloc_classes(list.numClasses);
	if (classes == 0)
		GPU_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, "initialize", owner,
			"out of host memory for the class list");
	list.classList = (NvP64)(uintptr_t)classes;
	status = SparkNvrmRmControl(&gpu->rm, gpu->device,
		NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &list, (uint32_t)sizeof(list),
		owner);
	if (status == SPARK_STATUS_OK) {
		gpu->compute_class = gpu_pick_class(classes, list.numClasses, compute, 1u);
		gpu->gpfifo_class = gpu_pick_class(classes, list.numClasses, gpfifo, 1u);
		gpu->copy_class = gpu_pick_class(classes, list.numClasses, copy, 1u);
		gpu->usermode_class = gpu_pick_class(classes, list.numClasses,
			usermode, 1u);
	}
	gpu_free_buf(classes);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	if (gpu_classes_complete(gpu) == 0)
		GPU_REFUSE(SPARK_STATUS_TARGET_MISMATCH, "initialize", owner,
			"the GPU lacks the Blackwell compute, channel, copy or usermode "
			"class");
	return SPARK_STATUS_OK;
}
static int32_t gpu_clusters_valid(const SparkNvrmGpu *gpu)
{
	if (gpu->gpcs == 0u || gpu->tpcs_per_gpc == 0u)
		return 0;
	return gpu->sms_per_tpc != 0u && gpu->warps_per_sm != 0u;
}
static SparkStatus gpu_graphics_info(SparkNvrmGpu *gpu, const char *owner)
{
	NV2080_CTRL_GR_INFO info[5];
	NV2080_CTRL_GR_GET_INFO_PARAMS req;
	NV2080_CTRL_GR_GET_SM_TO_GPC_TPC_MAPPINGS_PARAMS map;
	NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS arch;
	memset(info, 0, sizeof(info));
	info[0].index = NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS;
	info[1].index = NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC;
	info[2].index = NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC;
	info[3].index = NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM;
	info[4].index = NV2080_CTRL_GR_INFO_INDEX_SM_VERSION;
	memset(&req, 0, sizeof(req));
	req.grInfoListSize = 5u;
	req.grInfoList = (NvP64)(uintptr_t)info;
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice,
		NV2080_CTRL_CMD_GR_GET_INFO, &req, (uint32_t)sizeof(req), owner));
	gpu->gpcs = info[0].data;
	gpu->tpcs_per_gpc = info[1].data;
	gpu->sms_per_tpc = info[2].data;
	gpu->warps_per_sm = info[3].data;
	gpu->sm_version = info[4].data;
	gpu->sass_version = ((gpu->sm_version & 0xf00u) >> 4) |
		(gpu->sm_version & 0xfu);
	memset(&map, 0, sizeof(map));
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice,
		NV2080_CTRL_CMD_GR_GET_SM_TO_GPC_TPC_MAPPINGS, &map,
		(uint32_t)sizeof(map), owner));
	gpu->sm_count = map.smCount;
	memset(&arch, 0, sizeof(arch));
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice,
		NV2080_CTRL_CMD_MC_GET_ARCH_INFO, &arch, (uint32_t)sizeof(arch),
		owner));
	gpu->architecture = arch.architecture;
	gpu->implementation = arch.implementation;
	if (gpu_clusters_valid(gpu) == 0)
		GPU_REFUSE(SPARK_STATUS_TARGET_MISMATCH, "initialize", owner,
			"the GPU reported no graphics processing clusters");
	{
		uint64_t max_tpc = 0u;
		uint64_t max_sm = 0u;
		if (__builtin_mul_overflow((uint64_t)gpu->gpcs, (uint64_t)gpu->tpcs_per_gpc, &max_tpc) ||
			__builtin_mul_overflow(max_tpc, (uint64_t)gpu->sms_per_tpc, &max_sm) ||
			gpu->sm_count == 0u || (uint64_t)gpu->sm_count > max_sm)
			GPU_REFUSE(SPARK_STATUS_TARGET_MISMATCH, "initialize", owner,
				"the GPU reported an SM count outside its GPC, TPC and SM limits");
	}
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_map_cpu(SparkNvrmGpu *gpu, const GpuMapSpec *spec,
	const char *owner)
{
	nv_ioctl_nvos33_parameters_with_fd map;
	void *mapped;
	int32_t map_fd = -1, prot, mflags;
	SparkStatus status;
	if (spec->system != 0u) {
		map_fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
		status = map_fd >= 0 ? SPARK_STATUS_OK :
			SparkDeviceRecordError(SPARK_STATUS_IO_ERROR, "map", owner, errno,
				"cannot open /dev/nvidiactl for a mapping");
	} else
		status = SparkNvrmRmOpenDevice(&gpu->rm, gpu->minor, &map_fd, owner);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	memset(&map, 0, sizeof(map));
	map.fd = map_fd;
	map.params.hClient = gpu->rm.client;
	map.params.hDevice = gpu->device;
	map.params.hMemory = spec->handle;
	map.params.offset = spec->offset;
	map.params.length = spec->bytes;
	map.params.flags = spec->flags;
	status = SparkNvrmRmIoctl(gpu->rm.control, NV_ESC_RM_MAP_MEMORY, &map,
		(uint32_t)sizeof(map), "map", owner);
	if (status == SPARK_STATUS_OK)
		status = SparkNvrmRmStatus(map.params.status, "map", owner);
	if (status == SPARK_STATUS_OK) {
		int32_t ro = SPARK_NVRM_FIELD(spec->flags, NVOS33_FLAGS_ACCESS) ==
			NVOS33_FLAGS_ACCESS_READ_ONLY;
		prot = PROT_READ | (ro != 0 ? 0 : PROT_WRITE);
		mflags = MAP_SHARED | (spec->target != 0 ? MAP_FIXED : 0);
		mapped = mmap(spec->target, (size_t)spec->bytes, prot, mflags,
			map_fd, 0);
		if (mapped == MAP_FAILED)
			status = SparkDeviceRecordError(SPARK_STATUS_IO_ERROR, "map", owner,
				errno, "cannot map device memory into the process");
		else
			*spec->cpu = (uint8_t *)mapped;
	}
	if (status != SPARK_STATUS_OK) {
		close(map_fd);
		SPARK_FAIL(status);
	}
	*spec->fd = map_fd;
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_open_uvm_space(SparkNvrmGpu *gpu, const char *owner)
{
	UVM_INITIALIZE_PARAMS init;
	UVM_MM_INITIALIZE_PARAMS mm;
	memset(&init, 0, sizeof(init));
	GPU_TRY(SparkNvrmRmUvm(&gpu->rm, -1, UVM_INITIALIZE, &init,
		(uint32_t)sizeof(init), &init.rmStatus, "initialize", owner));
	gpu->uvm_mm_fd = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
	if (gpu->uvm_mm_fd < 0)
		GPU_REFUSE(SPARK_STATUS_IO_ERROR, "initialize", owner,
			"cannot open a second /dev/nvidia-uvm for the address space");
	memset(&mm, 0, sizeof(mm));
	mm.uvmFd = gpu->rm.uvm;
	if (gpu_ioctl_retry(gpu->uvm_mm_fd, UVM_MM_INITIALIZE, &mm) != 0)
		GPU_REFUSE(SPARK_STATUS_IO_ERROR, "initialize", owner,
			"the unified memory address space did not initialize");
	if (mm.rmStatus == NV_WARN_NOTHING_TO_DO) {
		close(gpu->uvm_mm_fd);
		gpu->uvm_mm_fd = -1;
	} else if (mm.rmStatus != NV_OK)
		GPU_TRY(SparkNvrmRmStatus(mm.rmStatus, "initialize", owner));
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_init_uvm(SparkNvrmGpu *gpu, const char *owner)
{
	NV2080_CTRL_GPU_GET_GID_INFO_PARAMS gid;
	UVM_REGISTER_GPU_PARAMS reg;
	UVM_REGISTER_GPU_VASPACE_PARAMS va;
	GPU_TRY(gpu_open_uvm_space(gpu, owner));
	memset(&gid, 0, sizeof(gid));
	gid.flags = NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY;
	gid.length = 16u;
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice,
		NV2080_CTRL_CMD_GPU_GET_GID_INFO, &gid, (uint32_t)sizeof(gid), owner));
	memcpy(gpu->uuid, gid.data, sizeof(gpu->uuid));
	memset(&reg, 0, sizeof(reg));
	memcpy(reg.gpu_uuid.uuid, gpu->uuid, sizeof(gpu->uuid));
	reg.rmCtrlFd = -1;
	GPU_TRY(SparkNvrmRmUvm(&gpu->rm, -1, UVM_REGISTER_GPU, &reg,
		(uint32_t)sizeof(reg), &reg.rmStatus, "initialize", owner));
	gpu->uvm_registered = 1u;
	memset(&va, 0, sizeof(va));
	memcpy(va.gpuUuid.uuid, gpu->uuid, sizeof(gpu->uuid));
	va.rmCtrlFd = gpu->rm.control;
	va.hClient = gpu->rm.client;
	va.hVaSpace = gpu->vaspace;
	GPU_TRY(SparkNvrmRmUvm(&gpu->rm, -1, UVM_REGISTER_GPU_VASPACE, &va,
		(uint32_t)sizeof(va), &va.rmStatus, "initialize", owner));
	gpu->vaspace_registered = 1u;
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_init_vaspace(SparkNvrmGpu *gpu, const char *owner)
{
	NV_VASPACE_ALLOCATION_PARAMETERS va;
	uint8_t *page = 0;
	GpuMapSpec spec;
	GPU_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->subdevice, gpu->usermode_class,
		0, 0u, &gpu->usermode, owner));
	spec = (GpuMapSpec){
		gpu->usermode, 0u, NVC361_NV_USERMODE__SIZE, 0u, 0u, 0,
		&gpu->usermode_fd, &page
	};
	GPU_TRY(gpu_map_cpu(gpu, &spec, owner));
	gpu->usermode_page = (volatile uint32_t *)(void *)page;
	memset(&va, 0, sizeof(va));
	va.vaBase = GPU_VASPACE_BASE;
	va.vaSize = GPU_VASPACE_BYTES;
	va.flags = NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING |
		NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED;
	GPU_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->device, FERMI_VASPACE_A, &va,
		(uint32_t)sizeof(va), &gpu->vaspace, owner));
	return gpu_init_uvm(gpu, owner);
}
static uint32_t gpu_is_readonly(const SparkNvrmMemory *mem)
{
	return mem->kind == SPARK_NVRM_MEMORY_USER_READ_ONLY ? 1u : 0u;
}
static int32_t gpu_free_range(SparkNvrmGpu *gpu, uint64_t addr, uint64_t bytes)
{
	UVM_FREE_PARAMS rel;
	int32_t ret;
	memset(&rel, 0, sizeof(rel));
	rel.base = addr;
	SPARK_NVRM_UVM_FREE_LENGTH(rel, bytes);
	ret = gpu_ioctl_retry(gpu->rm.uvm, UVM_FREE, &rel);
	if (ret != 0 || rel.rmStatus != NV_OK) {
		fprintf(stderr,
			"nvrm: UVM_FREE failed for [0x%" PRIx64 ", 0x%" PRIx64
			"): ret=%" PRId32 " rmStatus=%#" PRIx32 "\n",
			addr, addr + bytes, ret, (uint32_t)rel.rmStatus);
		return 0;
	}
	return 1;
}
static SparkStatus gpu_ext_map(SparkNvrmGpu *gpu, const SparkNvrmGpuMapReq *spec, const char *owner)
{
	UVM_MAP_EXTERNAL_ALLOCATION_PARAMS *map = gpu_alloc_ext_map();
	SparkStatus status;
	if (map == 0)
		GPU_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", owner,
			"out of host memory for the mapping request");
	map->base = spec->address;
	map->length = spec->bytes;
	map->offset = spec->offset;
	map->rmCtrlFd = gpu->rm.control;
	map->hClient = gpu->rm.client;
	map->hMemory = spec->handle;
	map->gpuAttributesCount = 1u;
	memcpy(map->perGpuAttributes[0].gpuUuid.uuid, gpu->uuid,
		sizeof(gpu->uuid));
	map->perGpuAttributes[0].gpuMappingType = spec->read_only != 0u ?
		UvmGpuMappingTypeReadOnly : UvmGpuMappingTypeReadWriteAtomic;
	status = SparkNvrmRmUvm(&gpu->rm, -1, UVM_MAP_EXTERNAL_ALLOCATION, map,
		(uint32_t)sizeof(*map), &map->rmStatus, "allocate", owner);
	gpu_free_buf(map);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmMapGpuRange(SparkNvrmGpu *gpu,
	const SparkNvrmGpuMapReq *req, const char *owner)
{
	UVM_CREATE_EXTERNAL_RANGE_PARAMS range;
	SparkStatus status;
	memset(&range, 0, sizeof(range));
	range.base = req->address;
	range.length = req->bytes;
	GPU_TRY(SparkNvrmRmUvm(&gpu->rm, -1, UVM_CREATE_EXTERNAL_RANGE, &range,
		(uint32_t)sizeof(range), &range.rmStatus, "allocate", owner));
	status = gpu_ext_map(gpu, req, owner);
	if (status != SPARK_STATUS_OK) {
		gpu_free_range(gpu, req->address, req->bytes);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}
void SparkNvrmGpuUnmap(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes,
	uint32_t handle)
{
	(void)handle;
	gpu_free_range(gpu, address, bytes);
}
static SparkStatus gpu_uvm_map(SparkNvrmGpu *gpu, SparkNvrmMemory *mem,
	const char *owner)
{
	GPU_TRY(SparkNvrmGpuMap(gpu, mem->address, mem->bytes, mem->handle, 0u,
		gpu_is_readonly(mem), owner));
	mem->uvm_range = 1u;
	mem->dma_mapped = 1u;
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_os_desc(SparkNvrmGpu *gpu, SparkNvrmMemory *mem,
	const char *owner)
{
	nv_ioctl_nvos02_parameters_with_fd made;
	uint32_t ro_flag = gpu_is_readonly(mem) != 0u ?
		NVOS02_FLAGS_ALLOC_USER_READ_ONLY_YES :
		NVOS02_FLAGS_ALLOC_USER_READ_ONLY_NO;
	memset(&made, 0, sizeof(made));
	made.fd = -1;
	made.params.hRoot = gpu->rm.client;
	made.params.hObjectParent = gpu->device;
	made.params.hObjectNew = 0u;
	made.params.hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR;
	made.params.flags = (NvV32)(
		SPARK_NVRM_VALUE(NVOS02_FLAGS_PHYSICALITY,
			NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS) |
		SPARK_NVRM_VALUE(NVOS02_FLAGS_COHERENCY, NVOS02_FLAGS_COHERENCY_CACHED) |
		SPARK_NVRM_VALUE(NVOS02_FLAGS_MAPPING, NVOS02_FLAGS_MAPPING_NO_MAP) |
		SPARK_NVRM_VALUE(NVOS02_FLAGS_ALLOC_USER_READ_ONLY, ro_flag));
	made.params.pMemory = (NvP64)(uintptr_t)mem->cpu;
	made.params.limit = mem->bytes - 1u;
	GPU_TRY(SparkNvrmRmIoctl(gpu->device_fd, NV_ESC_RM_ALLOC_MEMORY, &made,
		(uint32_t)sizeof(made), "allocate", owner));
	GPU_TRY(SparkNvrmRmStatus(made.params.status, "allocate", owner));
	__atomic_add_fetch(&gpu->rm.objects, 1u, __ATOMIC_ACQ_REL);
	mem->handle = made.params.hObjectNew;
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_host_mem(SparkNvrmGpu *gpu, SparkNvrmMemory *mem,
	const char *owner)
{
	void *cpu = mmap((void *)(uintptr_t)mem->address, (size_t)mem->bytes,
		PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	if (cpu == MAP_FAILED)
		GPU_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", owner,
			"cannot back the device address range with host memory");
	mem->cpu = (uint8_t *)cpu;
	mem->host_mapped = 1u;
	return gpu_os_desc(gpu, mem, owner);
}
int32_t SparkNvrmModuleZeroesMemory(const char *parameters_path)
{
	char line[160];
	uint32_t value = 0u;
	int32_t found = 0;
	FILE *params = parameters_path != 0 ? fopen(parameters_path, "r") : 0;
	if (params == 0)
		return 0;
	while (fgets(line, sizeof(line), params) != 0) {
		if (sscanf(line, "InitializeSystemMemoryAllocations: %" SCNu32,
			&value) == 1) {
			found = 1;
			break;
		}
	}
	fclose(params);
	return found != 0 && value == 1u ? 1 : 0;
}
uint32_t SparkNvrmSystemPageBytes(uint64_t bytes)
{
	if (bytes >= SPARK_NVRM_HUGE_OBJECT_LIMIT)
		return SPARK_NVRM_BIG_PAGE_BYTES;
	return bytes >= 4u * SPARK_NVRM_HUGE_PAGE_BYTES ?
		SPARK_NVRM_HUGE_PAGE_BYTES : SPARK_NVRM_PAGE_BYTES;
}
uint32_t SparkNvrmWbPageBytes(uint64_t bytes)
{
	if (bytes >= SPARK_NVRM_HUGE_PAGE_BYTES &&
		bytes < SPARK_NVRM_HUGE_OBJECT_LIMIT)
		return SPARK_NVRM_HUGE_PAGE_BYTES;
	return SPARK_NVRM_PAGE_BYTES;
}
static uint32_t gpu_page_attr(uint64_t page_bytes, uint32_t force_4k)
{
	if (page_bytes == SPARK_NVRM_HUGE_PAGE_BYTES)
		return NVOS32_ATTR_PAGE_SIZE_HUGE;
	if (page_bytes == SPARK_NVRM_BIG_PAGE_BYTES)
		return NVOS32_ATTR_PAGE_SIZE_BIG;
	return force_4k != 0u ? NVOS32_ATTR_PAGE_SIZE_4KB : 0u;
}
static SparkStatus gpu_sys_alloc_page(SparkNvrmGpu *gpu,
	const GpuSysAllocSpec *s, const char *owner)
{
	NV_MEMORY_ALLOCATION_PARAMS made;
	const uint32_t huge = s->page_bytes == SPARK_NVRM_HUGE_PAGE_BYTES;
	const uint32_t coherency = s->kind == SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK ?
		NVOS32_ATTR_COHERENCY_WRITE_BACK : NVOS32_ATTR_COHERENCY_UNCACHED;
	const uint32_t cacheable = s->kind == SPARK_NVRM_MEMORY_SYSTEM ?
		NVOS32_ATTR2_GPU_CACHEABLE_YES : NVOS32_ATTR2_GPU_CACHEABLE_NO;
	memset(&made, 0, sizeof(made));
	made.owner = gpu->rm.client;
	made.type = s->kind == SPARK_NVRM_MEMORY_SYSTEM_UNCACHED ?
		NVOS32_TYPE_NOTIFIER : NVOS32_TYPE_IMAGE;
	made.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED |
		NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
		NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
		NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
	made.attr = (NvU32)(
		SPARK_NVRM_VALUE(NVOS32_ATTR_PHYSICALITY,
			NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS) |
		SPARK_NVRM_VALUE(NVOS32_ATTR_LOCATION, NVOS32_ATTR_LOCATION_PCI) |
		SPARK_NVRM_VALUE(NVOS32_ATTR_COHERENCY, coherency) |
		SPARK_NVRM_VALUE(NVOS32_ATTR_PAGE_SIZE,
			gpu_page_attr(s->page_bytes, s->force_4k)));
	made.attr2 = (NvU32)(
		SPARK_NVRM_VALUE(NVOS32_ATTR2_GPU_CACHEABLE, cacheable) |
		SPARK_NVRM_VALUE(NVOS32_ATTR2_ZBC, NVOS32_ATTR2_ZBC_PREFER_NO_ZBC) |
		(huge != 0u ? SPARK_NVRM_VALUE(NVOS32_ATTR2_PAGE_SIZE_HUGE,
			NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB) : 0u));
	made.format = GPU_MEMORY_FORMAT;
	made.size = s->bytes;
	made.alignment = s->page_bytes;
	made.limit = s->bytes - 1u;
	return SparkNvrmRmAlloc(&gpu->rm, gpu->device, NV01_MEMORY_SYSTEM, &made,
		(uint32_t)sizeof(made), s->handle, owner);
}
static int32_t gpu_sys_kind_valid(SparkNvrmMemoryKind kind)
{
	if (kind == SPARK_NVRM_MEMORY_SYSTEM ||
		kind == SPARK_NVRM_MEMORY_SYSTEM_UNCACHED)
		return 1;
	return kind == SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK;
}
static SparkStatus gpu_try_sys_step(SparkNvrmGpu *gpu,
	const GpuSysAllocSpec *spec, const char *owner)
{
	if (gpu->integrated != 0u &&
		spec->page_bytes == SPARK_NVRM_HUGE_PAGE_BYTES &&
		SparkNvrmHugePagesAvailable(spec->bytes) == 0u)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return gpu_sys_alloc_page(gpu, spec, owner);
}
SparkStatus SparkNvrmSysAlloc(SparkNvrmGpu *gpu, const SparkNvrmSysAllocReq *req, const char *owner)
{
	uint32_t *handle = req->handle;
	const uint64_t bytes = req->bytes;
	const uint64_t page_bytes = req->page_bytes;
	const SparkNvrmMemoryKind kind = req->kind;
	const uint32_t huge = page_bytes == SPARK_NVRM_HUGE_PAGE_BYTES;
	const uint64_t mid = huge != 0u &&
		kind != SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK ?
		SPARK_NVRM_BIG_PAGE_BYTES : SPARK_NVRM_PAGE_BYTES;
	const uint64_t fallbacks[3] = { page_bytes, mid, SPARK_NVRM_PAGE_BYTES };
	uint32_t step;
	if (gpu_sys_kind_valid(kind) == 0)
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "allocate", owner,
			"module system memory is GPU-cached, uncached or CPU write-back");
	if (huge != 0u && bytes >= SPARK_NVRM_HUGE_OBJECT_LIMIT)
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "allocate", owner,
			"an object of 2 MiB pages stays below 4 GiB: at 4 GiB or more "
			"its mapping misses the 64 KiB at 4 GiB - 64 KiB");
	if (page_bytes == SPARK_NVRM_PAGE_BYTES) {
		GpuSysAllocSpec spec = { bytes, page_bytes, 0u, kind, handle };
		GPU_TRY(gpu_sys_alloc_page(gpu, &spec, owner));
		return SPARK_STATUS_OK;
	}
	for (step = 0u; step < 3u; step++) {
		uint64_t sz = fallbacks[step];
		uint32_t f4k = step > 0u && sz == SPARK_NVRM_PAGE_BYTES ? 1u : 0u;
		GpuSysAllocSpec spec = { bytes, sz, f4k, kind, handle };
		SparkStatus status = gpu_try_sys_step(gpu, &spec, owner);
		if (status == SPARK_STATUS_OK)
			return SPARK_STATUS_OK;
		if (status != SPARK_STATUS_CAPACITY_EXCEEDED ||
			sz == SPARK_NVRM_PAGE_BYTES)
			SPARK_FAIL(status);
	}
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}
SparkStatus SparkNvrmMapSysCpu(SparkNvrmGpu *gpu, const SparkNvrmCpuMapReq *req, const char *owner)
{
	int32_t *fd = req->fd;
	uint8_t *cpu = 0;
	uint32_t flags = req->read_only != 0u ?
		SPARK_NVRM_VALUE(NVOS33_FLAGS_ACCESS, NVOS33_FLAGS_ACCESS_READ_ONLY) :
		0u;
	GpuMapSpec spec = {
		req->handle, req->offset, req->bytes, flags, 1u, req->target, fd, &cpu
	};
	return gpu_map_cpu(gpu, &spec, owner);
}
SparkStatus SparkNvrmVideoAllocate(SparkNvrmGpu *gpu, uint64_t bytes,
	uint64_t page_bytes, uint32_t *handle, const char *owner)
{
	NV_MEMORY_ALLOCATION_PARAMS made;
	const uint32_t huge = page_bytes == SPARK_NVRM_HUGE_PAGE_BYTES;
	const uint32_t psize = huge != 0u ?
		NVOS32_ATTR_PAGE_SIZE_HUGE : NVOS32_ATTR_PAGE_SIZE_4KB;
	if (gpu->integrated != 0u)
		GPU_REFUSE(SPARK_STATUS_UNSUPPORTED, "allocate", owner,
			"an integrated GPU has no video memory");
	memset(&made, 0, sizeof(made));
	made.owner = gpu->rm.client;
	made.type = NVOS32_TYPE_IMAGE;
	made.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED |
		NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
		NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
		NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
	made.attr = (NvU32)(
		SPARK_NVRM_VALUE(NVOS32_ATTR_PHYSICALITY,
			NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS) |
		SPARK_NVRM_VALUE(NVOS32_ATTR_LOCATION, NVOS32_ATTR_LOCATION_VIDMEM) |
		SPARK_NVRM_VALUE(NVOS32_ATTR_PAGE_SIZE, psize));
	made.attr2 = (NvU32)(
		SPARK_NVRM_VALUE(NVOS32_ATTR2_GPU_CACHEABLE,
			NVOS32_ATTR2_GPU_CACHEABLE_YES) |
		SPARK_NVRM_VALUE(NVOS32_ATTR2_ZBC, NVOS32_ATTR2_ZBC_PREFER_NO_ZBC) |
		(huge != 0u ? SPARK_NVRM_VALUE(NVOS32_ATTR2_PAGE_SIZE_HUGE,
			NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB) : 0u));
	made.format = GPU_MEMORY_FORMAT;
	made.size = bytes;
	made.alignment = page_bytes;
	made.limit = bytes - 1u;
	GPU_TRY(SparkNvrmRmAlloc(&gpu->rm, gpu->device, NV01_MEMORY_LOCAL_USER,
		&made, (uint32_t)sizeof(made), handle, owner));
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmVideoBytes(SparkNvrmGpu *gpu, uint64_t *heap_bytes,
	uint64_t *free_bytes, const char *owner)
{
	NV2080_CTRL_FB_GET_INFO_V2_PARAMS info;
	memset(&info, 0, sizeof(info));
	info.fbInfoListSize = 2u;
	info.fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE;
	info.fbInfoList[1].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE;
	GPU_TRY(SparkNvrmRmControl(&gpu->rm, gpu->subdevice,
		NV2080_CTRL_CMD_FB_GET_INFO_V2, &info, (uint32_t)sizeof(info), owner));
	if (info.fbInfoList[0].data == 0u)
		GPU_REFUSE(SPARK_STATUS_TARGET_MISMATCH, "memory_info", owner,
			"the GPU reported no video memory heap");
	*heap_bytes = (uint64_t)info.fbInfoList[0].data * 1024u;
	*free_bytes = (uint64_t)info.fbInfoList[1].data * 1024u;
	return SPARK_STATUS_OK;
}
static SparkStatus gpu_sys_mem(SparkNvrmGpu *gpu, SparkNvrmMemory *mem,
	const char *owner)
{
	GpuMapSpec spec;
	GPU_TRY(SparkNvrmSystemAllocate(gpu, mem->bytes, mem->page_bytes,
		mem->kind, &mem->handle, owner));
	spec = (GpuMapSpec){
		mem->handle, 0u, mem->bytes, 0u, 1u,
		(void *)(uintptr_t)mem->address, &mem->map_fd, &mem->cpu
	};
	GPU_TRY(gpu_map_cpu(gpu, &spec, owner));
	mem->host_mapped = 1u;
	return SPARK_STATUS_OK;
}
SparkNvrmMemoryKind SparkNvrmLaunchControlKind(const SparkNvrmGpu *gpu)
{
	return gpu->integrated != 0u ?
		SPARK_NVRM_MEMORY_HOST : SPARK_NVRM_MEMORY_VIDEO_MAPPED;
}
static SparkStatus gpu_video_cpu(SparkNvrmGpu *gpu, SparkNvrmMemory *mem,
	const char *owner)
{
	uint32_t flags = SPARK_NVRM_VALUE(NVOS33_FLAGS_CACHING_TYPE,
		NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED);
	GpuMapSpec spec = {
		mem->handle, 0u, mem->bytes, flags, 0u,
		(void *)(uintptr_t)mem->address, &mem->map_fd, &mem->cpu
	};
	GPU_TRY(gpu_map_cpu(gpu, &spec, owner));
	mem->host_mapped = 1u;
	memset(mem->cpu, 0, (size_t)mem->bytes);
	return SPARK_STATUS_OK;
}
static uint32_t gpu_page_bytes(SparkNvrmMemoryKind kind, uint64_t bytes)
{
	if (kind == SPARK_NVRM_MEMORY_HOST ||
		kind == SPARK_NVRM_MEMORY_VIDEO_MAPPED)
		return SPARK_NVRM_PAGE_BYTES;
	if (kind == SPARK_NVRM_MEMORY_VIDEO) {
		return bytes >= 4u * SPARK_NVRM_HUGE_PAGE_BYTES ?
			SPARK_NVRM_HUGE_PAGE_BYTES : SPARK_NVRM_PAGE_BYTES;
	}
	if (kind == SPARK_NVRM_MEMORY_SYSTEM_WRITE_BACK)
		return SparkNvrmWriteBackPageBytes(bytes);
	return SparkNvrmSystemPageBytes(bytes);
}
static int32_t gpu_mem_kind_valid(SparkNvrmMemoryKind kind)
{
	if (kind == SPARK_NVRM_MEMORY_HOST || gpu_sys_kind_valid(kind) != 0)
		return 1;
	return kind == SPARK_NVRM_MEMORY_VIDEO ||
		kind == SPARK_NVRM_MEMORY_VIDEO_MAPPED;
}
SparkStatus SparkNvrmMemoryAllocate(SparkNvrmGpu *gpu, uint64_t bytes,
	SparkNvrmMemoryKind kind, SparkNvrmMemory *mem, const char *owner)
{
	SparkStatus status;
	memset(mem, 0, sizeof(*mem));
	mem->kind = kind;
	mem->map_fd = -1;
	mem->page_bytes = gpu_page_bytes(kind, bytes);
	if (gpu_round_up(bytes != 0u ? bytes : 1u, mem->page_bytes,
		&mem->bytes) == 0)
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "allocate", owner,
			"the allocation size overflows page rounding");
	if (gpu_mem_kind_valid(kind) == 0)
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "allocate", owner,
			"the module allocates host, system, uncached system, write-back "
			"system or video memory");
	status = SparkNvrmVirtual(gpu, mem->bytes, mem->page_bytes, &mem->address,
		owner);
	mem->virtual_reserved = status == SPARK_STATUS_OK ? 1u : 0u;
	if (status == SPARK_STATUS_OK && (kind == SPARK_NVRM_MEMORY_VIDEO ||
		kind == SPARK_NVRM_MEMORY_VIDEO_MAPPED)) {
		status = SparkNvrmVideoAllocate(gpu, mem->bytes, mem->page_bytes,
			&mem->handle, owner);
		if (status == SPARK_STATUS_OK &&
			kind == SPARK_NVRM_MEMORY_VIDEO_MAPPED)
			status = gpu_video_cpu(gpu, mem, owner);
	} else if (status == SPARK_STATUS_OK) {
		status = kind == SPARK_NVRM_MEMORY_HOST ?
			gpu_host_mem(gpu, mem, owner) : gpu_sys_mem(gpu, mem, owner);
	}
	if (status == SPARK_STATUS_OK)
		status = gpu_uvm_map(gpu, mem, owner);
	if (status != SPARK_STATUS_OK) {
		SparkNvrmMemoryRelease(gpu, mem);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}
SparkStatus SparkNvrmAttachMem(SparkNvrmGpu *gpu, const SparkNvrmMemoryAttachSpec *spec, const char *owner)
{
	SparkNvrmMemory *mem = spec->memory;
	const uintptr_t first = (uintptr_t)spec->host &
		~(uintptr_t)(SPARK_NVRM_PAGE_BYTES - 1u);
	const uint64_t lead = (uint64_t)((uintptr_t)spec->host - first);
	SparkStatus status;
	memset(mem, 0, sizeof(*mem));
	mem->kind = spec->kind;
	mem->map_fd = -1;
	if (spec->host == 0 || spec->bytes == 0u ||
		(spec->kind != SPARK_NVRM_MEMORY_USER &&
		spec->kind != SPARK_NVRM_MEMORY_USER_READ_ONLY))
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "register", owner,
			"attaching needs host memory, a size and a user memory kind");
	mem->cpu = (uint8_t *)first;
	mem->page_bytes = SPARK_NVRM_PAGE_BYTES;
	if (spec->bytes > UINT64_MAX - lead ||
		gpu_round_up(lead + spec->bytes, SPARK_NVRM_PAGE_BYTES, &mem->bytes) == 0)
		GPU_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, "register", owner,
			"the attached range overflows page rounding");
	mem->address = (uint64_t)first;
	status = SparkNvrmIdentityTake(gpu, mem->address, mem->bytes, owner);
	mem->identity = status == SPARK_STATUS_OK ? 1u : 0u;
	if (status == SPARK_STATUS_OK)
		status = gpu_os_desc(gpu, mem, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_uvm_map(gpu, mem, owner);
	if (status != SPARK_STATUS_OK) {
		SparkNvrmMemoryRelease(gpu, mem);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}
void SparkNvrmMemoryRelease(SparkNvrmGpu *gpu, SparkNvrmMemory *mem)
{
	int32_t uvm_freed = 1;
	if (mem->uvm_range != 0u)
		uvm_freed = gpu_free_range(gpu, mem->address, mem->bytes);
	if (mem->host_mapped != 0u)
		SparkNvrmReserveCpu(gpu, (uint64_t)(uintptr_t)mem->cpu, mem->bytes);
	if (mem->map_fd >= 0)
		close(mem->map_fd);
	if (mem->handle != 0u)
		(void)SparkNvrmRmFree(&gpu->rm, gpu->device, mem->handle, "free");
	if (uvm_freed != 0) {
		if (mem->virtual_reserved != 0u)
			SparkNvrmVirtualRelease(gpu, mem->address, mem->bytes);
		if (mem->identity != 0u)
			SparkNvrmIdentityGive(gpu, mem->address, mem->bytes);
	}
	memset(mem, 0, sizeof(*mem));
	mem->map_fd = -1;
}
SparkStatus SparkNvrmGpuOpen(SparkNvrmGpu *gpu, uint32_t ordinal,
	SparkNvrmMemoryKind control_kind, const char *owner)
{
	SparkStatus status;
	memset(gpu, 0, sizeof(*gpu));
	gpu->device_fd = -1;
	gpu->uvm_mm_fd = -1;
	gpu->usermode_fd = -1;
	gpu->host_handle_next = GPU_HOST_HANDLE_BASE;
	gpu->shared_window = GPU_SHARED_WINDOW;
	gpu->local_window = GPU_LOCAL_WINDOW;
	gpu->compute.control.map_fd = -1;
	gpu->compute.notifier.map_fd = -1;
	gpu->compute.push.map_fd = -1;
	gpu->local_memory.map_fd = -1;
	status = SparkNvrmRmOpen(&gpu->rm, owner);
	if (status == SPARK_STATUS_OK)
		status = SparkNvrmAddressOpen(gpu, GPU_LOW_BASE, GPU_LOW_BYTES, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_select_card(gpu, ordinal, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_identify(gpu, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_load_classes(gpu, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_graphics_info(gpu, owner);
	if (status == SPARK_STATUS_OK)
		status = gpu_init_vaspace(gpu, owner);
	if (status == SPARK_STATUS_OK)
		status = SparkNvrmChannelOpen(gpu, control_kind, owner);
	if (status != SPARK_STATUS_OK) {
		SparkNvrmGpuClose(gpu);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}
static void gpu_close_uvm(SparkNvrmGpu *gpu)
{
	if (gpu->rm.uvm < 0)
		return;
	if (gpu->vaspace_registered != 0u) {
		UVM_UNREGISTER_GPU_VASPACE_PARAMS va;
		memset(&va, 0, sizeof(va));
		memcpy(va.gpuUuid.uuid, gpu->uuid, sizeof(gpu->uuid));
		(void)gpu_ioctl_retry(gpu->rm.uvm, UVM_UNREGISTER_GPU_VASPACE, &va);
		gpu->vaspace_registered = 0u;
	}
	if (gpu->uvm_registered != 0u) {
		UVM_UNREGISTER_GPU_PARAMS unreg;
		memset(&unreg, 0, sizeof(unreg));
		memcpy(unreg.gpu_uuid.uuid, gpu->uuid, sizeof(gpu->uuid));
		(void)gpu_ioctl_retry(gpu->rm.uvm, UVM_UNREGISTER_GPU, &unreg);
		gpu->uvm_registered = 0u;
	}
}
void SparkNvrmGpuClose(SparkNvrmGpu *gpu)
{
	uint32_t i;
	SparkNvrmChannelClose(gpu);
	if (gpu->local_memory.bytes != 0u)
		SparkNvrmMemoryRelease(gpu, &gpu->local_memory);
	for (i = 0u; i < gpu->local_retired_count; i++)
		SparkNvrmMemoryRelease(gpu, &gpu->local_retired[i]);
	if (gpu->usermode_page != 0)
		munmap((void *)gpu->usermode_page, NVC361_NV_USERMODE__SIZE);
	if (gpu->usermode_fd >= 0)
		close(gpu->usermode_fd);
	gpu_close_uvm(gpu);
	if (gpu->uvm_mm_fd >= 0)
		close(gpu->uvm_mm_fd);
	if (gpu->device_fd >= 0)
		close(gpu->device_fd);
	SparkNvrmRmClose(&gpu->rm);
	SparkNvrmAddressClose(gpu);
	memset(gpu, 0, sizeof(*gpu));
	gpu->device_fd = -1;
	gpu->uvm_mm_fd = -1;
	gpu->usermode_fd = -1;
}

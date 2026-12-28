#ifndef SPARKPIPE_DEVICE_KERNEL_H
#define SPARKPIPE_DEVICE_KERNEL_H

#include "runtime/device/device_copy.h"

static inline SparkDeviceLibrary *DeviceLibraryLive(const SparkDeviceLibrary *library)
{
	for (SparkDeviceLibrary *e = device_libraries; e != 0; e = e->next) {
		if (e == library && e->id != 0u)
			return e;
	}
	return 0;
}

static inline SparkDeviceKernel *DeviceKernelLive(const SparkDeviceKernel *kernel)
{
	for (SparkDeviceKernel *e = device_kernels; e != 0; e = e->next) {
		if (e == kernel && e->id != 0u)
			return e;
	}
	return 0;
}

SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **library, const char *path, const char *owner)
{
	if (library == 0 || path == 0 || path[0] == '\0')
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "library_load", owner, 0, "needs an output and a library path");
	*library = 0;
	DeviceLock();
	SparkStatus status = DeviceReady("library_load", owner);
	SparkDeviceLibrary *created = status == SPARK_STATUS_OK ? DevicePoolTakeLib() : 0;
	if (status == SPARK_STATUS_OK && created == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "library_load", owner, 0, "out of host memory for the library record");
	if (status == SPARK_STATUS_OK) {
		created->id = device_next_library_id++;
		DeviceCopyText(created->owner, sizeof(created->owner), owner);
		status = SparkDeviceBackendLibraryLoad(created, path);
		if (status != SPARK_STATUS_OK)
			created->id = 0u;
		else {
			created->next = device_libraries;
			device_libraries = created;
			*library = created;
		}
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *library)
{
	DeviceLock();
	SparkStatus status = DeviceReady("library_unload", 0);
	if (status == SPARK_STATUS_OK && DeviceLibraryLive(library) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "library_unload", 0, 0, "not a loaded library");
	if (status == SPARK_STATUS_OK && library->kernels != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "library_unload", library->owner, 0, "kernels from the library are still live");
	if (status == SPARK_STATUS_OK) {
		for (SparkDeviceLibrary **link = &device_libraries; *link != 0; link = &(*link)->next) {
			if (*link == library) {
				*link = library->next;
				break;
			}
		}
		SparkDeviceBackendLibraryUnload(library);
		memset(library, 0, sizeof(*library));
	}
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceKernelName(
	SparkDeviceLibrary *library, const char *name, char stored[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u])
{
	const size_t len = strlen(name);
	if (len <= SPARK_DEVICE_KERNEL_NAME_LIMIT) {
		memcpy(stored, name, len + 1u);
		return SPARK_STATUS_OK;
	}
	if (DeviceLibraryLive(library) != 0 && SparkDeviceBackendKernelShortName(library, name, stored) == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	char text[256];
	snprintf(
		text,
		sizeof(text),
		"a kernel name of %zu bytes is over %u and names no kernel of the library: %.40s",
		len,
		SPARK_DEVICE_KERNEL_NAME_LIMIT,
		name);
	const SparkStatus refused = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_create", 0, 0, text);
	SPARK_FAIL(refused);
}

static inline SparkStatus DeviceInstantiateKernel(
	SparkDeviceKernel *created, SparkDeviceLibrary *library, const char *stored, SparkDeviceKernel **out)
{
	created->id = device_next_kernel_id++;
	created->library = library;
	memcpy(created->name, stored, sizeof(created->name));
	SparkStatus status = SparkDeviceBackendKernelCreate(created, stored);
	if (status == SPARK_STATUS_OK && (created->info.max_threads == 0u || created->info.simd_width == 0u)) {
		SparkDeviceBackendKernelDestroy(created);
		status = SparkDeviceRecordError(
			SPARK_STATUS_TARGET_MISMATCH,
			"kernel_create",
			stored,
			0,
			"the backend reported no thread limit for the kernel");
	}
	if (status != SPARK_STATUS_OK) {
		created->id = 0u;
		return status;
	}
	library->kernels++;
	created->next = device_kernels;
	device_kernels = created;
	*out = created;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **kernel, SparkDeviceLibrary *library, const char *name)
{
	char stored[SPARK_DEVICE_KERNEL_NAME_LIMIT + 1u];
	if (kernel != 0)
		*kernel = 0;
	if (kernel == 0 || name == 0 || name[0] == '\0') {
		const SparkStatus refused = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_create", name, 0, "needs an output and a kernel name");
		SPARK_FAIL(refused);
	}
	DeviceLock();
	SparkStatus status = DeviceReady("kernel_create", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceKernelName(library, name, stored);
	if (status == SPARK_STATUS_OK && DeviceLibraryLive(library) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_create", stored, 0, "not a loaded library");
	SparkDeviceKernel *created = status == SPARK_STATUS_OK ? DevicePoolTakeKernel() : 0;
	if (status == SPARK_STATUS_OK && created == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "kernel_create", stored, 0, "out of host memory for the kernel record");
	if (status == SPARK_STATUS_OK)
		status = DeviceInstantiateKernel(created, library, stored, kernel);
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *kernel)
{
	DeviceLock();
	SparkStatus status = DeviceReady("kernel_destroy", 0);
	if (status == SPARK_STATUS_OK && DeviceKernelLive(kernel) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_destroy", 0, 0, "not a live kernel");
	if (status == SPARK_STATUS_OK && DeviceStampsBusy(kernel->stamps) != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "kernel_destroy", kernel->name, 0, "a queued launch still uses the kernel");
	if (status == SPARK_STATUS_OK && kernel->programs != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "kernel_destroy", kernel->name, 0, "a program launches the kernel; destroy the program first");
	if (status == SPARK_STATUS_OK) {
		for (SparkDeviceKernel **link = &device_kernels; *link != 0; link = &(*link)->next) {
			if (*link == kernel) {
				*link = kernel->next;
				break;
			}
		}
		SparkDeviceBackendKernelDestroy(kernel);
		kernel->library->kernels--;
		memset(kernel, 0, sizeof(*kernel));
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceKernelGetInfo(const SparkDeviceKernel *kernel, SparkDeviceKernelInfo *info)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (info == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_info", 0, 0, "needs an output");
	DeviceReadLock();
	if (DeviceKernelLive(kernel) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_info", 0, 0, "not a live kernel");
	else
		*info = kernel->info;
	DeviceReadUnlock();
	return status;
}

static inline SparkStatus DeviceClusterShape(const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch)
{
	if (launch->cluster.x == 0u && launch->cluster.y == 0u && launch->cluster.z == 0u)
		return SPARK_STATUS_OK;
	if ((device_properties.properties & SPARK_DEVICE_PROPERTY_CLUSTERS) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "kernel_launch", kernel->name, 0, "the backend runs no thread-block clusters");
	if (launch->cluster.x == 0u || launch->cluster.y == 0u || launch->cluster.z == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"kernel_launch",
			kernel->name,
			0,
			"a cluster has three nonzero sizes and the grid is a whole number of clusters on every axis");
	if (launch->groups.x % launch->cluster.x != 0u || launch->groups.y % launch->cluster.y != 0u ||
		launch->groups.z % launch->cluster.z != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"kernel_launch",
			kernel->name,
			0,
			"a cluster has three nonzero sizes and the grid is a whole number of clusters on every axis");
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceLaunchShape(const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch)
{
	const uint64_t threads = (uint64_t)launch->threads.x * launch->threads.y * launch->threads.z;
	if (launch->groups.x == 0u || launch->groups.y == 0u || launch->groups.z == 0u || threads == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"kernel_launch",
			kernel->name,
			0,
			"a launch needs at least one group of one thread");
	if (threads > kernel->info.max_threads)
		return SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "kernel_launch", kernel->name, 0, "more threads per group than the kernel allows");
	if ((uint64_t)launch->shared_bytes + kernel->info.static_shared_bytes > device_properties.max_shared_bytes)
		return SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "kernel_launch", kernel->name, 0, "more group-shared memory than the device has");
	if (launch->constant_bytes > device_properties.max_constant_bytes ||
		(launch->constant_bytes != 0u) != (launch->constants != 0)) {
		char text[128];
		snprintf(
			text,
			sizeof(text),
			"constants need a pointer and at most the backend's %u bytes",
			device_properties.max_constant_bytes);
		const SparkStatus refused =
			SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", kernel->name, 0, text);
		SPARK_FAIL(refused);
	}
	if (launch->binding_count > SPARK_DEVICE_MAX_BINDINGS || (launch->binding_count != 0u && launch->bindings == 0))
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"kernel_launch",
			kernel->name,
			0,
			"more than 30 bindings or a missing binding table");
	return DeviceClusterShape(kernel, launch);
}

static inline SparkStatus DeviceBind(
	const SparkDeviceKernel *kernel, const SparkDeviceBinding *binding, SparkDeviceAllocation **out)
{
	SparkDeviceAllocation *a = 0;
	const uint32_t acc = binding->access;
	SparkStatus status = DeviceRange("kernel_launch", binding->range, binding->bytes, &a);
	if (status != SPARK_STATUS_OK)
		return status;
	if (a->device == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", kernel->name, 0, "a binding names memory the device cannot see");
	if (acc == 0u || (acc & ~(SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE)) != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", kernel->name, 0, "a binding reads, writes or both");
	const uint32_t bad_r = (acc & SPARK_DEVICE_BIND_READ) != 0u && (a->access & SPARK_DEVICE_ACCESS_DEVICE_READ) == 0u;
	const uint32_t bad_w = (acc & SPARK_DEVICE_BIND_WRITE) != 0u && (a->access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) == 0u;
	if (bad_r != 0u || bad_w != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"kernel_launch",
			a->owner,
			0,
			"a binding asks for access the buffer does not grant");
	*out = a;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceLaunchStamps(
	SparkDeviceKernel *kernel, SparkDeviceAllocation *const *allocs, uint32_t count, uint64_t queue_id, int32_t *slots)
{
	slots[count] = DeviceStampsSlot(kernel->stamps, queue_id);
	for (uint32_t i = 0u; i < count; i++)
		slots[i] = DeviceStampSlot(allocs[i], queue_id);
	for (uint32_t i = 0u; i <= count; i++) {
		if (slots[i] < 0)
			return SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED,
				"kernel_launch",
				kernel->name,
				0,
				"a binding is in flight on too many queues");
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceDispatchKernelLaunch(
	SparkDeviceQueue *queue, SparkDeviceKernel *live, const SparkDeviceLaunch *launch,
	SparkDeviceAllocation *const *allocs, const int32_t *slots)
{
	if (queue->recording != 0) {
		SparkDeviceNode node;
		memset(&node, 0, sizeof(node));
		node.kind = SPARK_DEVICE_NODE_LAUNCH;
		node.kernel = live;
		node.launch = *launch;
		SparkStatus status = DeviceRecorded(queue, &node, "kernel_launch");
		if (status == SPARK_STATUS_OK && queue->recording->native != 0u)
			status = DeviceCaptured(queue, SparkDeviceBackendKernelLaunch(queue, live, launch, allocs));
		return status;
	}
	queue->submitted++;
	SparkStatus status = SparkDeviceBackendKernelLaunch(queue, live, launch, allocs);
	if (status != SPARK_STATUS_OK) {
		queue->submitted--;
		return status;
	}
	for (uint32_t i = 0u; i < launch->binding_count; i++)
		DeviceStamp(allocs[i], slots[i], queue->id, queue->submitted);
	DeviceStampAt(live->stamps, slots[launch->binding_count], queue->id, queue->submitted);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelLaunch(
	SparkDeviceQueue *queue, const SparkDeviceKernel *kernel, const SparkDeviceLaunch *launch)
{
	SparkDeviceAllocation *allocs[SPARK_DEVICE_MAX_BINDINGS];
	int32_t slots[SPARK_DEVICE_MAX_BINDINGS + 1u];
	DeviceLock();
	SparkStatus status = DeviceReady("kernel_launch", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "kernel_launch");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "kernel_launch");
	SparkDeviceKernel *live = status == SPARK_STATUS_OK ? DeviceKernelLive(kernel) : 0;
	if (status == SPARK_STATUS_OK && (live == 0 || launch == 0))
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", 0, 0, "needs a live kernel and a launch");
	if (status == SPARK_STATUS_OK)
		status = DeviceLaunchShape(live, launch);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < launch->binding_count; i++)
		status = DeviceBind(live, &launch->bindings[i], &allocs[i]);
	if (status == SPARK_STATUS_OK)
		status = DeviceLaunchStamps(live, allocs, launch->binding_count, queue->id, slots);
	if (status == SPARK_STATUS_OK)
		status = DeviceDispatchKernelLaunch(queue, live, launch, allocs, slots);
	DeviceUnlock();
	return status;
}

static inline SparkDeviceProgram *DeviceProgramLive(const SparkDeviceProgram *program)
{
	for (SparkDeviceProgram *e = device_programs; e != 0; e = e->next) {
		if (e == program && e->id != 0u)
			return e;
	}
	return 0;
}

SparkStatus SparkDeviceProgramRecord(SparkDeviceQueue *queue, const char *name)
{
	DeviceLock();
	SparkStatus status = DeviceReady("program_record", name);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueSettled(queue, "program_record");
	SparkDeviceProgram *prog = status == SPARK_STATUS_OK ? DevicePoolTakeProg() : 0;
	if (status == SPARK_STATUS_OK && prog == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_record", name, 0, "out of host memory for the program");
	if (status == SPARK_STATUS_OK) {
		prog->id = device_next_program_id++;
		prog->queue_id = queue->id;
		prog->native = SparkDeviceBackendProgramNative();
		prog->thread = pthread_self();
		DeviceCopyText(prog->name, sizeof(prog->name), name);
		status = SparkDeviceBackendProgramBegin(queue, prog);
	}
	if (status == SPARK_STATUS_OK)
		queue->recording = prog;
	else if (prog != 0)
		SparkDeviceProgramFree(prog);
	DeviceUnlock();
	return status;
}

static inline SparkStatus DevicePatchValid(const SparkDevicePatch *patch, const char *owner)
{
	if (patch == 0 || patch->value >= SPARK_DEVICE_PROGRAM_MAX_PATCHES)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"program_patch",
			owner,
			0,
			"a patch names one of 64 values and an argument, constant or grid target");
	if (patch->target < SPARK_DEVICE_PROGRAM_TARGET_ARGUMENT || patch->target > SPARK_DEVICE_PROGRAM_TARGET_GRID_Z)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"program_patch",
			owner,
			0,
			"a patch names one of 64 values and an argument, constant or grid target");
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceProgramPatch(SparkDeviceQueue *queue, const SparkDevicePatch *patch)
{
	SparkDevicePlace place;
	DeviceLock();
	SparkStatus status = DeviceReady("program_patch", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "program_patch");
	SparkDeviceProgram *prog = status == SPARK_STATUS_OK ? queue->recording : 0;
	if (status == SPARK_STATUS_OK && prog == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "program_patch", queue->owner, 0, "the queue is not recording a program");
	if (status == SPARK_STATUS_OK)
		status = DevicePatchValid(patch, prog->name);
	if (status == SPARK_STATUS_OK) {
		memset(&place, 0, sizeof(place));
		place.node = UINT32_MAX;
		place.value = patch->value;
		place.target = patch->target;
		place.argument = patch->argument;
		place.offset = patch->offset;
		place.bytes = patch->bytes;
		place.transform = patch->transform;
		status = prog->native != 0u
			? SparkDeviceBackendProgramPatch(queue, prog, &place)
			: SparkDeviceProgramPlace(prog, patch, &place, prog->name);
	}
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceProgramAddPlace(prog, &place);
	if (status == SPARK_STATUS_OK) {
		if (patch->value + 1u > prog->values)
			prog->values = patch->value + 1u;
	} else if (prog != 0)
		prog->broken = 1u;
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceFinalizeRecorded(SparkDeviceQueue *queue, SparkDeviceProgram *prog)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (prog->native != 0u)
		status = SparkDeviceBackendProgramEnd(queue, prog);
	if (status == SPARK_STATUS_OK && prog->broken != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"program_finish",
			prog->name,
			0,
			"an operation recorded into the program failed, so the program is incomplete");
	if (status == SPARK_STATUS_OK && prog->native == 0u)
		status = SparkDeviceBackendProgramCompile(queue, prog);
	return status;
}

SparkStatus SparkDeviceProgramFinish(SparkDeviceQueue *queue, SparkDeviceProgram **out)
{
	if (out == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_finish", 0, 0, "needs an output");
	*out = 0;
	DeviceProgramOpsEnsure();
	DeviceLock();
	SparkStatus status = DeviceReady("program_finish", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueValid(queue, "program_finish");
	SparkDeviceProgram *prog = status == SPARK_STATUS_OK ? queue->recording : 0;
	if (status == SPARK_STATUS_OK && prog == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "program_finish", queue->owner, 0, "the queue is not recording a program");
	if (status == SPARK_STATUS_OK) {
		queue->recording = 0;
		status = DeviceFinalizeRecorded(queue, prog);
		if (status != SPARK_STATUS_OK) {
			if (prog->native != 0u || prog->compiled != 0u)
				SparkDeviceBackendProgramRelease(prog);
			DeviceProgramRelease(prog);
		} else {
			if (prog->native == 0u)
				prog->digest = SparkDeviceProgramDigest(prog);
			prog->finished = 1u;
			prog->next = device_programs;
			device_programs = prog;
			*out = prog;
		}
	}
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceProgramSlots(SparkDeviceProgram *program, SparkDeviceQueue *queue, int32_t *slot)
{
	*slot = DeviceStampsSlot(program->stamps, queue->id);
	if (*slot < 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_run", program->name, 0, "the program is in flight on too many queues");
	for (uint32_t i = 0u; i < program->record_count; i++) {
		if (DeviceStampsSlot(program->nodes[program->records[i]].event->stamps, queue->id) < 0)
			return SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED,
				"program_run",
				program->name,
				0,
				"an event the program records is in flight on too many queues");
	}
	return SPARK_STATUS_OK;
}

static inline void DeviceProgramRan(SparkDeviceProgram *program, SparkDeviceQueue *queue, int32_t slot)
{
	DeviceStampAt(program->stamps, slot, queue->id, queue->submitted);
	for (uint32_t i = 0u; i < program->record_count; i++) {
		SparkDeviceEvent *ev = program->nodes[program->records[i]].event;
		DeviceStampAt(ev->stamps, DeviceStampsSlot(ev->stamps, queue->id), queue->id, queue->submitted);
		ev->queue_id = queue->id;
		ev->sequence = queue->submitted;
		ev->recorded = 1u;
	}
}

static inline SparkStatus DeviceValidateProgramRun(
	SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values, uint32_t count, uint64_t *placed)
{
	SparkStatus status = DeviceReady("program_run", 0);
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueSettled(queue, "program_run");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueEnsureRoom(queue, "program_run");
	if (status == SPARK_STATUS_OK)
		status = DeviceQueueSettled(queue, "program_run");
	if (status == SPARK_STATUS_OK && DeviceProgramLive(program) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_run", 0, 0, "not a live program");
	if (status == SPARK_STATUS_OK && (count != program->values || (count != 0u && values == 0)))
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "program_run", program->name, 0, "a run passes exactly the program's patch values");
	if (status == SPARK_STATUS_OK && program->place_count > SPARK_DEVICE_PROGRAM_MAX_PLACES)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "program_run", program->name, 0, "out of host memory for the patch values");
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceProgramValues(program, values, placed, program->name);
	return status;
}

static inline SparkStatus DeviceProgramRunReplay(
	SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *placed)
{
	int32_t slot = -1;
	SparkStatus status = DeviceProgramSlots(program, queue, &slot);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceBackendProgramReplay(queue);
	if (status != SPARK_STATUS_OK) {
		DeviceUnlock();
		return status;
	}
	program->replaying++;
	DeviceStampAt(program->stamps, slot, queue->id, queue->submitted);
	DeviceUnlock();
	status = SparkDeviceProgramReplay(program, queue, placed);
	DeviceLock();
	if (DeviceQueueById(queue->id) == queue) {
		const int32_t end_slot = DeviceStampsSlot(program->stamps, queue->id);
		if (end_slot >= 0)
			DeviceStampAt(program->stamps, end_slot, queue->id, queue->submitted);
	}
	program->replaying--;
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceProgramRun(
	SparkDeviceProgram *program, SparkDeviceQueue *queue, const uint64_t *values, uint32_t count)
{
	uint64_t placed[SPARK_DEVICE_PROGRAM_MAX_PLACES];
	DeviceLock();
	SparkStatus status = DeviceValidateProgramRun(program, queue, values, count, placed);
	if (status != SPARK_STATUS_OK) {
		DeviceUnlock();
		return status;
	}
	if (program->native != 0u || program->compiled != 0u) {
		int32_t slot = -1;
		status = DeviceProgramSlots(program, queue, &slot);
		if (status == SPARK_STATUS_OK) {
			queue->submitted++;
			status = SparkDeviceBackendProgramRun(program, queue, placed);
			if (status != SPARK_STATUS_OK)
				queue->submitted--;
			else
				DeviceProgramRan(program, queue, slot);
		}
		DeviceUnlock();
		return status;
	}
	return DeviceProgramRunReplay(program, queue, placed);
}

SparkStatus SparkDeviceProgramGetInfo(const SparkDeviceProgram *program, SparkDeviceProgramInfo *info)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (info == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_info", 0, 0, "needs an output");
	DeviceReadLock();
	if (DeviceProgramLive(program) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_info", 0, 0, "not a live program");
	else {
		memset(info, 0, sizeof(*info));
		info->nodes = program->native != 0u ? program->native_nodes : program->node_count;
		info->kernels = program->kernels;
		info->values = program->values;
		info->places = program->place_count;
		info->digest = program->digest;
	}
	DeviceReadUnlock();
	return status;
}

SparkStatus SparkDeviceProgramDestroy(SparkDeviceProgram *program)
{
	SparkStatus status = SPARK_STATUS_OK;
	DeviceLock();
	if (DeviceProgramLive(program) == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "program_destroy", 0, 0, "not a live program");
	else if (program->replaying != 0u || DeviceStampsBusy(program->stamps) != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "program_destroy", program->name, 0, "a queued run still uses the program");
	else {
		for (SparkDeviceProgram **link = &device_programs; *link != 0; link = &(*link)->next) {
			if (*link == program) {
				*link = program->next;
				break;
			}
		}
		if (program->native != 0u || program->compiled != 0u)
			SparkDeviceBackendProgramRelease(program);
		DeviceProgramRelease(program);
	}
	DeviceUnlock();
	return status;
}

#endif

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pwd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_kv_snapshot.h"

uint64_t SparkKvLedgerProcessStart(uint32_t pid)
{
#if defined(__linux__)
	char path[64],line[1024],*cursor;
	uint64_t start = 0u;
	uint32_t field;
	FILE *file;
	snprintf(path,sizeof(path),"/proc/%u/stat",pid);
	file = fopen(path,"r");
	if ( !file ) return 0u;
	cursor = fgets(line,sizeof(line),file);
	fclose(file);
	cursor = cursor ? strrchr(line,')') : 0;
	for (field=2u; field<22u && cursor; field++)
		cursor = strchr(cursor + 1,' ');
	if ( !cursor || sscanf(cursor + 1,"%" SCNu64,&start) != 1 ) return 0u;
	return start + 1u;
#else
	if ( !pid || pid > (uint32_t)INT_MAX ) return 0u;
	return !kill((pid_t)pid,0) || errno == EPERM ? 1u : 0u;
#endif
}

static uint32_t SparkKvLedgerSlotLive(const SparkKvLedgerSlot *slot)
{
	if ( !slot->pid || !slot->pid_start ) return 0u;
	return SparkKvLedgerProcessStart(slot->pid) == slot->pid_start;
}

static uint32_t SparkKvLedgerSlotCounted(const SparkKvLedgerSlot *slot)
{
	if ( slot->kind == SPARK_KV_LEDGER_KIND_SNAPSHOT ) return 1u;
	return slot->kind == SPARK_KV_LEDGER_KIND_BACKING && SparkKvLedgerSlotLive(slot);
}

static void SparkKvLedgerLock(SparkKvLedger *ledger)
{
	pthread_mutex_lock(&ledger->mutex);
	while ( flock(ledger->descriptor,LOCK_EX) && errno == EINTR )
		;
}

static void SparkKvLedgerUnlock(SparkKvLedger *ledger)
{
	flock(ledger->descriptor,LOCK_UN);
	pthread_mutex_unlock(&ledger->mutex);
}

static uint32_t SparkKvLedgerValid(const SparkKvLedger *ledger,uint32_t slot)
{
	return ledger && ledger->open && slot < SPARK_KV_LEDGER_SLOTS;
}

SparkStatus SparkKvNodeRoot(char *path,uint32_t capacity)
{
	const char *root = getenv(SPARK_KV_NODE_ROOT_VARIABLE);
	const struct passwd *owner;
	struct stat info;
	size_t len;
	if ( !path || !capacity ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( root ) {
		if ( root[0] != '/' || lstat(root,&info) || !S_ISDIR(info.st_mode) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	} else {
		owner = getpwuid(geteuid());
		root = owner ? owner->pw_dir : 0;
		if ( !root || root[0] != '/' ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	len = strlen(root);
	if ( len >= capacity ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(path,root,len + 1u);
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvLedgerDefaultPath(char *path,uint32_t capacity)
{
	char root[SPARK_KV_LEDGER_DIRECTORY_BYTES];
	SparkStatus status;
	if ( !path ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	status = SparkKvNodeRoot(root,sizeof(root));
	if ( status ) SPARK_RETURN(status);
	if ( (size_t)snprintf(path,capacity,"%s/%s",root,SPARK_KV_LEDGER_NAME) >= capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus SparkKvLedgerInitFile(SparkKvLedger *ledger,uint64_t quota_bytes)
{
	struct stat info;
	SparkKvLedgerFile *file;
	uint32_t fresh = !fstat(ledger->descriptor,&info) && !info.st_size;
	if ( fresh && ftruncate(ledger->descriptor,(off_t)sizeof(*file)) )
		return SPARK_STATUS_IO_ERROR;
	if ( !fresh && (fstat(ledger->descriptor,&info) || (size_t)info.st_size != sizeof(*file)) )
		return SPARK_STATUS_SCHEMA_ERROR;
	file = mmap(0,sizeof(*file),PROT_READ | PROT_WRITE,MAP_SHARED,ledger->descriptor,0);
	if ( file == MAP_FAILED ) return SPARK_STATUS_IO_ERROR;
	if ( fresh ) {
		memset(file,0,sizeof(*file));
		file->magic = SPARK_KV_LEDGER_MAGIC;
		file->version = SPARK_KV_LEDGER_VERSION;
		file->slot_count = SPARK_KV_LEDGER_SLOTS;
		file->quota_bytes = SPARK_KV_NODE_QUOTA_BYTES;
	}
	if ( file->magic != SPARK_KV_LEDGER_MAGIC || file->version != SPARK_KV_LEDGER_VERSION ||
	    file->slot_count != SPARK_KV_LEDGER_SLOTS ) {
		munmap(file,sizeof(*file));
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if ( quota_bytes ) file->quota_bytes = quota_bytes;
	ledger->file = file;
	return SPARK_STATUS_OK;
}

SparkStatus SparkKvLedgerOpen(SparkKvLedger *ledger,const char *path,uint64_t quota_bytes)
{
	SparkStatus status;
	size_t len = path ? strlen(path) : 0u;
	if ( !ledger || !path || path[0] != '/' || len >= sizeof(ledger->path) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(ledger,0,sizeof(*ledger));
	ledger->descriptor = open(path,O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW,0600);
	if ( ledger->descriptor < 0 ) {
		fprintf(stderr,"kv ledger %s cannot be opened: %s\n",path,strerror(errno));
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	while ( flock(ledger->descriptor,LOCK_EX) && errno == EINTR )
		;
	status = SparkKvLedgerInitFile(ledger,quota_bytes);
	flock(ledger->descriptor,LOCK_UN);
	if ( !status && pthread_mutex_init(&ledger->mutex,0) )
		status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status ) {
		fprintf(stderr,
		    "kv ledger %s refused: status=%s (a ledger is %" PRIu64 " bytes of version %u)\n",
		    path,SparkStatusToString(status),(uint64_t)sizeof(SparkKvLedgerFile),
		    SPARK_KV_LEDGER_VERSION);
		if ( ledger->file ) munmap(ledger->file,sizeof(*ledger->file));
		close(ledger->descriptor);
		memset(ledger,0,sizeof(*ledger));
		ledger->descriptor = -1;
		SPARK_RETURN(status);
	}
	ledger->open = 1u;
	memcpy(ledger->path,path,len + 1u);
	return SPARK_STATUS_OK;
}

void SparkKvLedgerClose(SparkKvLedger *ledger)
{
	if ( !ledger || !ledger->open ) return;
	munmap(ledger->file,sizeof(*ledger->file));
	close(ledger->descriptor);
	pthread_mutex_destroy(&ledger->mutex);
	memset(ledger,0,sizeof(*ledger));
	ledger->descriptor = -1;
}

static uint32_t SparkKvLedgerReusable(const SparkKvLedgerSlot *slot)
{
	struct stat info;
	if ( !slot->kind ) return 1u;
	if ( SparkKvLedgerSlotLive(slot) ) return 0u;
	return slot->kind == SPARK_KV_LEDGER_KIND_BACKING || stat(slot->directory,&info) != 0;
}

static uint32_t SparkKvLedgerFind(const SparkKvLedgerFile *file,uint32_t kind,const char *directory)
{
	uint32_t index;
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++)
		if ( file->slots[index].kind == kind && !strcmp(file->slots[index].directory,directory) )
			return index;
	return SPARK_KV_LEDGER_NO_SLOT;
}

static uint32_t SparkKvLedgerAllocate(SparkKvLedgerFile *file,uint32_t kind,const char *directory)
{
	SparkKvLedgerSlot *item;
	uint32_t index;
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++) {
		item = &file->slots[index];
		if ( !SparkKvLedgerReusable(item) ) continue;
		memset(item,0,sizeof(*item));
		item->kind = kind;
		item->oldest_used_seconds = SPARK_KV_LEDGER_NO_OLDEST;
		memcpy(item->directory,directory,strlen(directory) + 1u);
		return index;
	}
	return SPARK_KV_LEDGER_NO_SLOT;
}

static uint32_t SparkKvLedgerDirOk(const SparkKvLedger *ledger,const char *directory)
{
	if ( !ledger || !ledger->open || !directory || directory[0] != '/' ) return 0u;
	return strlen(directory) < SPARK_KV_LEDGER_DIRECTORY_BYTES;
}

SparkStatus SparkKvLedgerJoin(SparkKvLedger *ledger,uint32_t kind,const char *directory,
    uint32_t *slot_out)
{
	SparkKvLedgerSlot *slot;
	uint32_t index;
	if ( !SparkKvLedgerDirOk(ledger,directory) || !slot_out )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( kind != SPARK_KV_LEDGER_KIND_SNAPSHOT && kind != SPARK_KV_LEDGER_KIND_BACKING )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvLedgerLock(ledger);
	index = SparkKvLedgerFind(ledger->file,kind,directory);
	if ( index != SPARK_KV_LEDGER_NO_SLOT && SparkKvLedgerSlotLive(&ledger->file->slots[index]) ) {
		SparkKvLedgerUnlock(ledger);
		fprintf(stderr,"kv ledger %s: %s is held by live process %u\n",
		    ledger->path,directory,ledger->file->slots[index].pid);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if ( index == SPARK_KV_LEDGER_NO_SLOT )
		index = SparkKvLedgerAllocate(ledger->file,kind,directory);
	if ( index == SPARK_KV_LEDGER_NO_SLOT ) {
		SparkKvLedgerUnlock(ledger);
		fprintf(stderr,"kv ledger %s: all %u slots hold live or present stores; %s cannot join\n",
		    ledger->path,SPARK_KV_LEDGER_SLOTS,directory);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	slot = &ledger->file->slots[index];
	slot->pid = (uint32_t)getpid();
	slot->pid_start = SparkKvLedgerProcessStart(slot->pid);
	slot->evict_request_bytes = 0u;
	if ( kind == SPARK_KV_LEDGER_KIND_BACKING ) {
		slot->bytes = 0u;
		slot->oldest_used_seconds = SPARK_KV_LEDGER_NO_OLDEST;
	}
	SparkKvLedgerUnlock(ledger);
	*slot_out = index;
	return SPARK_STATUS_OK;
}

void SparkKvLedgerLeave(SparkKvLedger *ledger,uint32_t slot)
{
	if ( !SparkKvLedgerValid(ledger,slot) ) return;
	SparkKvLedgerLock(ledger);
	if ( ledger->file->slots[slot].kind == SPARK_KV_LEDGER_KIND_BACKING )
		memset(&ledger->file->slots[slot],0,sizeof(ledger->file->slots[slot]));
	else {
		ledger->file->slots[slot].pid = 0u;
		ledger->file->slots[slot].pid_start = 0u;
	}
	SparkKvLedgerUnlock(ledger);
}

void SparkKvLedgerPublish(SparkKvLedger *ledger,uint32_t slot,uint64_t bytes,
    uint64_t oldest_used_seconds)
{
	if ( !SparkKvLedgerValid(ledger,slot) ) return;
	SparkKvLedgerLock(ledger);
	ledger->file->slots[slot].bytes = bytes;
	ledger->file->slots[slot].oldest_used_seconds = oldest_used_seconds;
	SparkKvLedgerUnlock(ledger);
}

SparkStatus SparkKvLedgerRecord(SparkKvLedger *ledger,const char *directory,uint64_t bytes,
    uint64_t oldest_used_seconds)
{
	SparkKvLedgerSlot *item;
	uint32_t index;
	if ( !SparkKvLedgerDirOk(ledger,directory) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvLedgerLock(ledger);
	index = SparkKvLedgerFind(ledger->file,SPARK_KV_LEDGER_KIND_SNAPSHOT,directory);
	if ( index == SPARK_KV_LEDGER_NO_SLOT && bytes )
		index = SparkKvLedgerAllocate(ledger->file,SPARK_KV_LEDGER_KIND_SNAPSHOT,directory);
	if ( index != SPARK_KV_LEDGER_NO_SLOT && !SparkKvLedgerSlotLive(&ledger->file->slots[index]) ) {
		item = &ledger->file->slots[index];
		item->pid = 0u;
		item->pid_start = 0u;
		item->bytes = bytes;
		item->oldest_used_seconds = bytes ? oldest_used_seconds : SPARK_KV_LEDGER_NO_OLDEST;
		item->evict_request_bytes = 0u;
	}
	SparkKvLedgerUnlock(ledger);
	if ( index == SPARK_KV_LEDGER_NO_SLOT && bytes ) {
		fprintf(stderr,"kv ledger %s: all %u slots hold live or present stores; "
		    "%s holds %" PRIu64 " uncounted bytes\n",
		    ledger->path,SPARK_KV_LEDGER_SLOTS,directory,bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static uint64_t SparkKvLedgerSatAdd(uint64_t left,uint64_t right)
{
	return right > UINT64_MAX - left ? UINT64_MAX : left + right;
}

static uint64_t SparkKvLedgerUsedLocked(const SparkKvLedgerFile *file,SparkKvLedgerUsage *usage)
{
	const SparkKvLedgerSlot *item;
	uint32_t index;
	memset(usage,0,sizeof(*usage));
	usage->quota_bytes = file->quota_bytes;
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++) {
		item = &file->slots[index];
		if ( !SparkKvLedgerSlotCounted(item) ) continue;
		if ( item->kind == SPARK_KV_LEDGER_KIND_SNAPSHOT ) {
			usage->snapshot_bytes = SparkKvLedgerSatAdd(usage->snapshot_bytes,item->bytes);
			usage->snapshot_slots++;
		} else {
			usage->backing_bytes = SparkKvLedgerSatAdd(usage->backing_bytes,item->bytes);
			usage->backing_slots++;
		}
	}
	usage->used_bytes = SparkKvLedgerSatAdd(usage->snapshot_bytes,usage->backing_bytes);
	return usage->used_bytes;
}

static uint32_t SparkKvLedgerOldestSnapshot(const SparkKvLedgerFile *file)
{
	const SparkKvLedgerSlot *candidate;
	uint32_t index,chosen = SPARK_KV_LEDGER_NO_SLOT;
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++) {
		candidate = &file->slots[index];
		if ( candidate->kind != SPARK_KV_LEDGER_KIND_SNAPSHOT || !candidate->bytes ||
		    candidate->oldest_used_seconds == SPARK_KV_LEDGER_NO_OLDEST )
			continue;
		if ( chosen == SPARK_KV_LEDGER_NO_SLOT ||
		    candidate->oldest_used_seconds < file->slots[chosen].oldest_used_seconds )
			chosen = index;
	}
	return chosen;
}

SparkStatus SparkKvLedgerReserveVec(SparkKvLedger *ledger,uint32_t slot,
    const uint64_t amounts[3],SparkKvLedgerVictim *victim)
{
	SparkKvLedgerUsage usage;
	uint64_t own_b,inc_b;
	uint32_t chosen;
	if ( !SparkKvLedgerValid(ledger,slot) || !amounts || !victim )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	own_b = amounts[0];
	inc_b = amounts[1];
	memset(victim,0,sizeof(*victim));
	victim->slot = SPARK_KV_LEDGER_NO_SLOT;
	SparkKvLedgerLock(ledger);
	ledger->file->slots[slot].bytes = own_b;
	ledger->file->slots[slot].oldest_used_seconds = amounts[2];
	SparkKvLedgerUsedLocked(ledger->file,&usage);
	if ( inc_b <= usage.quota_bytes && usage.used_bytes <= usage.quota_bytes - inc_b ) {
		ledger->file->slots[slot].bytes = own_b + inc_b;
		SparkKvLedgerUnlock(ledger);
		return SPARK_STATUS_OK;
	}
	chosen = SparkKvLedgerOldestSnapshot(ledger->file);
	victim->shortfall_bytes = inc_b > usage.quota_bytes ? inc_b :
	    usage.used_bytes + inc_b - usage.quota_bytes;
	if ( inc_b <= usage.quota_bytes && chosen != SPARK_KV_LEDGER_NO_SLOT ) {
		victim->slot = chosen;
		victim->live = chosen == slot ? 1u : SparkKvLedgerSlotLive(&ledger->file->slots[chosen]);
		victim->oldest_used_seconds = ledger->file->slots[chosen].oldest_used_seconds;
		memcpy(victim->directory,ledger->file->slots[chosen].directory,sizeof(victim->directory));
	}
	SparkKvLedgerUnlock(ledger);
	return SPARK_STATUS_CAPACITY_EXCEEDED;
}

void SparkKvLedgerRequest(SparkKvLedger *ledger,const SparkKvLedgerVictim *victim)
{
	SparkKvLedgerSlot *slot;
	if ( !victim || !SparkKvLedgerValid(ledger,victim->slot) ) return;
	SparkKvLedgerLock(ledger);
	slot = &ledger->file->slots[victim->slot];
	if ( slot->kind == SPARK_KV_LEDGER_KIND_SNAPSHOT && !strcmp(slot->directory,victim->directory) &&
	    slot->evict_request_bytes < victim->shortfall_bytes )
		slot->evict_request_bytes = victim->shortfall_bytes;
	SparkKvLedgerUnlock(ledger);
}

uint64_t SparkKvLedgerTakeRequest(SparkKvLedger *ledger,uint32_t slot,
    uint64_t *others_oldest_seconds)
{
	uint64_t request,oldest = SPARK_KV_LEDGER_NO_OLDEST;
	const SparkKvLedgerSlot *item;
	uint32_t index;
	if ( !SparkKvLedgerValid(ledger,slot) ) return 0u;
	SparkKvLedgerLock(ledger);
	request = ledger->file->slots[slot].evict_request_bytes;
	ledger->file->slots[slot].evict_request_bytes = 0u;
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++) {
		item = &ledger->file->slots[index];
		if ( index == slot || item->kind != SPARK_KV_LEDGER_KIND_SNAPSHOT || !item->bytes )
			continue;
		if ( item->oldest_used_seconds < oldest )
			oldest = item->oldest_used_seconds;
	}
	SparkKvLedgerUnlock(ledger);
	if ( others_oldest_seconds ) *others_oldest_seconds = oldest;
	return request;
}

SparkStatus SparkKvLedgerSample(SparkKvLedger *ledger,SparkKvLedgerUsage *usage)
{
	if ( !ledger || !ledger->open || !usage ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkKvLedgerLock(ledger);
	SparkKvLedgerUsedLocked(ledger->file,usage);
	SparkKvLedgerUnlock(ledger);
	return SPARK_STATUS_OK;
}

void SparkKvLedgerForgetMissing(SparkKvLedger *ledger)
{
	struct stat info;
	SparkKvLedgerSlot *item;
	uint32_t index;
	if ( !ledger || !ledger->open ) return;
	SparkKvLedgerLock(ledger);
	for (index=0u; index<SPARK_KV_LEDGER_SLOTS; index++) {
		item = &ledger->file->slots[index];
		if ( !item->kind || SparkKvLedgerSlotLive(item) ) continue;
		if ( item->kind == SPARK_KV_LEDGER_KIND_BACKING || stat(item->directory,&info) )
			memset(item,0,sizeof(*item));
	}
	SparkKvLedgerUnlock(ledger);
}

static SparkStatus SparkKvLedgerStepVictim(SparkKvLedger *ledger,const SparkKvRoomSpec *spec,
    uint64_t before,uint64_t deadline,const SparkKvLedgerVictim *victim)
{
	uint64_t freed = 0u;
	SparkStatus status;
	if ( victim->slot == spec->slot ) {
		if ( !spec->evict_own || !spec->evict_own(spec->context,SPARK_KV_LEDGER_NO_OLDEST) )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( spec->own_bytes(spec->context) >= before && SparkMonotonicNs() >= deadline )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		return SPARK_STATUS_BUSY;
	}
	if ( victim->live ) {
		SparkKvLedgerRequest(ledger,victim);
		return SPARK_STATUS_OK;
	}
	status = SparkKvSnapshotPurgeOldest(ledger,victim->directory,victim->shortfall_bytes,&freed);
	if ( !status || status == SPARK_STATUS_NOT_FOUND )
		return freed ? SPARK_STATUS_BUSY : SPARK_STATUS_OK;
	return status == SPARK_STATUS_BUSY ? SPARK_STATUS_OK : status;
}

SparkStatus SparkKvLedgerRoom(SparkKvLedger *ledger,const SparkKvRoomSpec *spec)
{
	const struct timespec pause = {0,5000000L};
	uint64_t now = SparkMonotonicNs(),deadline,amounts[3];
	SparkKvLedgerVictim victim;
	SparkStatus status;
	if ( !spec ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	deadline = spec->wait_ns > UINT64_MAX - now ? UINT64_MAX : now + spec->wait_ns;
	amounts[1] = spec->incoming_bytes;
	for (;;) {
		amounts[0] = spec->own_bytes(spec->context);
		amounts[2] = spec->own_oldest(spec->context);
		status = SparkKvLedgerReserveVec(ledger,spec->slot,amounts,&victim);
		if ( status != SPARK_STATUS_CAPACITY_EXCEEDED || victim.slot == SPARK_KV_LEDGER_NO_SLOT )
			SPARK_RETURN(status);
		status = SparkKvLedgerStepVictim(ledger,spec,amounts[0],deadline,&victim);
		if ( status == SPARK_STATUS_BUSY ) continue;
		if ( status ) SPARK_RETURN(status);
		if ( SparkMonotonicNs() >= deadline ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		nanosleep(&pause,0);
	}
}

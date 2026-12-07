#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_device.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"

#define PAGES_TEXT_BYTES 16384u
#define PAGES_ORDERS_MAX 32u
#define PAGES_ZONE "Normal"

static uint64_t PagesCeilBlocks(uint64_t bytes, uint64_t unit) { return(bytes == 0u ? 0u : ((bytes - 1u) / unit) + 1u); }
static int PagesParseU64(const char *text, const char **after, uint64_t *value)
{
	char *end = 0;
	unsigned long long parsed;
	while ( *text == ' ' || *text == '\t' ) text++;
	if ( !isdigit((unsigned char)*text) ) return(0);
	errno = 0; parsed = strtoull(text,&end,10);
	if ( end == text ) return(0);
	*value = (errno == ERANGE || parsed > (unsigned long long)UINT64_MAX) ? UINT64_MAX : (uint64_t)parsed;
	if ( after != 0 ) *after = end;
	return(1);
}
static uint32_t PagesOrder(uint64_t page_bytes, uint64_t huge_bytes)
{
	uint32_t order = 0u;
	while ( order < PAGES_ORDERS_MAX && page_bytes <= (UINT64_MAX >> order) && (page_bytes << order) < huge_bytes ) order++;
	return(order);
}

static uint32_t PagesLine(const char *line, uint32_t order, uint64_t *blocks)
{
	const char *zone = strstr(line,"zone");
	char name[32];
	uint64_t sum = 0u,count = 0u;
	uint32_t index = 0u;
	int used = 0;
	if ( zone == 0 || sscanf(zone,"zone %31s%n",name,&used) != 1 || strcmp(name,PAGES_ZONE) != 0 ) return(0u);
	zone += used;
	while ( index < PAGES_ORDERS_MAX ) {
		while ( *zone == ' ' || *zone == '\t' ) zone++;
		if ( *zone == '\0' ) break;
		if ( !PagesParseU64(zone,&zone,&count) ) return(0u);
		if ( index >= order ) {
			const uint32_t shift = index - order;
			const uint64_t term = count > (UINT64_MAX >> shift) ? UINT64_MAX : (count << shift);
			sum = sum > UINT64_MAX - term ? UINT64_MAX : sum + term;
		}
		index++;
	}
	if ( index <= order ) return(0u);
	*blocks = *blocks > UINT64_MAX - sum ? UINT64_MAX : *blocks + sum;
	return(1u);
}

uint32_t SparkNvrmFreeHugeBlocks(const char *buddyinfo, uint64_t page_bytes, uint64_t huge_bytes, uint64_t *blocks)
{
	const uint32_t order = PagesOrder(page_bytes,huge_bytes);
	const char *line = buddyinfo;
	uint32_t zones = 0u;
	*blocks = 0u;
	if ( buddyinfo == 0 || page_bytes == 0u || huge_bytes == 0u || order >= PAGES_ORDERS_MAX || page_bytes > (UINT64_MAX >> order) || (page_bytes << order) != huge_bytes )
		return(0u);
	while ( line != 0 && *line != '\0' ) {
		const char *next = strchr(line,'\n');
		char copy[512];
		const size_t length = next != 0 ? (size_t)(next - line) : strlen(line);
		if ( length < sizeof(copy) ) { memcpy(copy,line,length); copy[length] = '\0'; zones += PagesLine(copy,order,blocks); }
		line = next != 0 ? next + 1 : 0;
	}
	if ( zones == 0u ) *blocks = 0u;
	return(zones);
}

static int PagesRead(const char *path, char *text, size_t capacity)
{
	int fd;
	size_t done = 0u;
	if ( path == 0 || text == 0 || capacity < 2u ) { return(0); }
	do { fd = open(path,O_RDONLY | O_CLOEXEC); } while ( fd < 0 && errno == EINTR );
	if ( fd < 0 ) { return(0); }
	while ( done + 1u < capacity ) {
		const ssize_t got = read(fd,text + done,capacity - 1u - done);
		if ( got < 0 ) {
			if ( errno == EINTR ) { continue; }
			(void)close(fd); text[0] = '\0'; return(0);
		}
		if ( got == 0 ) { break; }
		done += (size_t)got;
	}
	(void)close(fd); text[done] = '\0';
	return(done != 0u);
}

static uint64_t PagesReserve(const char *path, char *text)
{
	const char *tail = 0;
	uint64_t kbytes = 0u;
	if ( !PagesRead(path,text,PAGES_TEXT_BYTES) || !PagesParseU64(text,&tail,&kbytes) ) return(0u);
	while ( *tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n' ) tail++;
	if ( *tail != '\0' ) return(0u);
	return(PagesCeilBlocks(kbytes > UINT64_MAX / 1024u ? UINT64_MAX : kbytes * 1024u,SPARK_NVRM_HUGE_PAGE_BYTES));
}

uint64_t SparkNvrmHugePagesPull(uint64_t blocks)
{
#if defined(MADV_HUGEPAGE)
	const uint64_t huge = SPARK_NVRM_HUGE_PAGE_BYTES;
	size_t bytes;
	volatile uint8_t *base;
	uint8_t *raw;
	uint64_t index;
	if ( blocks == 0u || blocks > (SIZE_MAX / huge) - 1u ) return(0u);
	bytes = (size_t)(blocks + 1u) * (size_t)huge;
	raw = (uint8_t *)mmap(0,bytes,PROT_READ | PROT_WRITE,MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,-1,0);
	if ( raw == MAP_FAILED ) return(0u);
	base = (volatile uint8_t *)(((uintptr_t)raw + huge - 1u) & ~(uintptr_t)(huge - 1u));
	if ( madvise((void *)(uintptr_t)base,(size_t)blocks * (size_t)huge,MADV_HUGEPAGE) != 0 ) blocks = 0u;
	for (index = 0u; index < blocks; index++) base[index * huge] = 1u;
	(void)munmap(raw,bytes);
	return(blocks);
#else
	(void)blocks; return(0u);
#endif
}

static int PagesCheck(const SparkNvrmHugeSource *source, uint64_t page, uint64_t needed, char *text, uint64_t *blocks, uint64_t *reserve)
{
	if ( page == 0u || !PagesRead(source->buddyinfo,text,PAGES_TEXT_BYTES) || SparkNvrmFreeHugeBlocks(text,page,SPARK_NVRM_HUGE_PAGE_BYTES,blocks) == 0u ) return(1);
	*reserve = PagesReserve(source->min_free_kbytes,text);
	return(*blocks >= *reserve && *blocks - *reserve >= needed);
}

SparkStatus SparkNvrmHugePagesWait(const SparkNvrmHugeSource *source, uint64_t bytes, const char *owner)
{
	const long system_page = sysconf(_SC_PAGESIZE);
	const uint64_t page = source->page_bytes != 0u ? source->page_bytes : system_page > 0 ? (uint64_t)system_page : 0u;
	const uint64_t needed = PagesCeilBlocks(bytes,SPARK_NVRM_HUGE_PAGE_BYTES);
	const struct timespec step = { (time_t)(source->poll_ns / 1000000000u), (long)(source->poll_ns % 1000000000u) };
	const uint64_t start = SparkMonotonicNs();
	char *text = (char *)malloc(PAGES_TEXT_BYTES),reason[256];
	uint64_t blocks = 0u,reserve = 0u;
	uint32_t pulled = 0u;
	if ( text == 0 ) return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",owner,0,"out of host memory to read the free page lists"));
	for (;;) {
		if ( PagesCheck(source,page,needed,text,&blocks,&reserve) ) { free(text); return(SPARK_STATUS_OK); }
		if ( SparkMonotonicNs() - start >= source->wait_ns ) break;
		if ( source->pull != 0u && pulled == 0u ) { (void)SparkNvrmHugePagesPull(needed <= UINT64_MAX - reserve ? needed + reserve : UINT64_MAX); pulled = 1u; continue; }
		pulled = 0u; (void)nanosleep(&step,0);
	}
	free(text);
	snprintf(reason,sizeof(reason),"a %llu MiB object of 2 MiB pages needs %llu free 2 MiB blocks above the %llu-block min_free reserve; %llu were free after %llu s",
		(unsigned long long)PagesCeilBlocks(bytes,1ull << 20),(unsigned long long)needed,(unsigned long long)reserve,(unsigned long long)blocks,(unsigned long long)(source->wait_ns / 1000000000u));
	return(SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED,"allocate",owner,0,reason));
}

uint32_t SparkNvrmHugePagesAvailable(uint64_t bytes)
{
	static const SparkNvrmHugeSource kernel = { "/proc/buddyinfo","/proc/sys/vm/min_free_kbytes",0u,0u,0u,0u };
	const long system_page = sysconf(_SC_PAGESIZE);
	char *text = (char *)malloc(PAGES_TEXT_BYTES);
	uint64_t blocks = 0u,reserve = 0u;
	const uint32_t ok = text != 0 && PagesCheck(&kernel,system_page > 0 ? (uint64_t)system_page : 0u,PagesCeilBlocks(bytes,SPARK_NVRM_HUGE_PAGE_BYTES),text,&blocks,&reserve) ? 1u : 0u;
	free(text); return(ok);
}

SparkStatus SparkNvrmHugePagesReady(uint64_t bytes, const char *owner)
{
	static const SparkNvrmHugeSource kernel = { "/proc/buddyinfo","/proc/sys/vm/min_free_kbytes",0u,SPARK_NVRM_HUGE_WAIT_NS,SPARK_NVRM_HUGE_POLL_NS,1u };
	return(SparkNvrmHugePagesWait(&kernel,bytes,owner));
}

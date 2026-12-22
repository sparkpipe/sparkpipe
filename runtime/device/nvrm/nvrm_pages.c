#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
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

typedef struct PagesCounts {
	uint64_t blocks;
	uint64_t reserve;
} PagesCounts;

static uint64_t PagesCeilBlocks(uint64_t bytes, uint64_t unit)
{
	return bytes == 0u ? 0u : ((bytes - 1u) / unit) + 1u;
}

static uint64_t PagesSatAdd(uint64_t a, uint64_t b)
{
	return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

static int32_t PagesParseU64(const char *text, const char **after, uint64_t *value)
{
	uint64_t accum = 0u;
	uint32_t digits = 0u;
	while (*text == ' ' || *text == '\t') {
		text++;
	}
	if (!isdigit((uint8_t)*text)) {
		return 0;
	}
	while (isdigit((uint8_t)*text)) {
		const uint64_t digit = (uint64_t)(*text - '0');
		if (accum > (UINT64_MAX - digit) / 10u) {
			accum = UINT64_MAX;
		} else {
			accum = accum * 10u + digit;
		}
		text++;
		digits++;
	}
	if (digits == 0u) {
		return 0;
	}
	*value = accum;
	if (after != 0) {
		*after = text;
	}
	return 1;
}

static uint32_t PagesOrder(uint64_t page_bytes, uint64_t huge_bytes)
{
	uint32_t order = 0u;
	while (order < PAGES_ORDERS_MAX && page_bytes <= (UINT64_MAX >> order)) {
		if ((page_bytes << order) >= huge_bytes) {
			break;
		}
		order++;
	}
	return order;
}

static uint64_t PagesOrderTerm(uint64_t count, uint32_t shift)
{
	return count > (UINT64_MAX >> shift) ? UINT64_MAX : (count << shift);
}

static uint32_t PagesLine(const char *line, uint32_t order, uint64_t *blocks)
{
	const char *zone = strstr(line, "zone");
	char name[32];
	uint64_t sum = 0u;
	uint64_t count = 0u;
	uint32_t index = 0u;
	int32_t used = 0;
	if (zone == 0 || sscanf(zone, "zone %31s%n", name, &used) != 1 || strcmp(name, PAGES_ZONE) != 0) {
		return 0u;
	}
	zone += used;
	while (index < PAGES_ORDERS_MAX) {
		while (*zone == ' ' || *zone == '\t') {
			zone++;
		}
		if (*zone == '\0') {
			break;
		}
		if (!PagesParseU64(zone, &zone, &count)) {
			return 0u;
		}
		if (index >= order) {
			sum = PagesSatAdd(sum, PagesOrderTerm(count, index - order));
		}
		index++;
	}
	if (index <= order) {
		return 0u;
	}
	*blocks = PagesSatAdd(*blocks, sum);
	return 1u;
}

static int32_t PagesOrderValid(uint64_t page_bytes, uint64_t huge_bytes, uint32_t order)
{
	if (page_bytes == 0u || huge_bytes == 0u || order >= PAGES_ORDERS_MAX) {
		return 0;
	}
	if (page_bytes > (UINT64_MAX >> order) || (page_bytes << order) != huge_bytes) {
		return 0;
	}
	return 1;
}

uint32_t SparkNvrmFreeHugeBlocks(const char *buddyinfo, uint64_t page_bytes, uint64_t huge_bytes, uint64_t *blocks)
{
	const uint32_t order = PagesOrder(page_bytes, huge_bytes);
	const char *line = buddyinfo;
	uint32_t zones = 0u;
	*blocks = 0u;
	if (buddyinfo == 0 || !PagesOrderValid(page_bytes, huge_bytes, order)) {
		return 0u;
	}
	while (line != 0 && *line != '\0') {
		const char *next = strchr(line, '\n');
		char copy[512];
		const size_t length = next != 0 ? (size_t)(next - line) : strlen(line);
		if (length < sizeof(copy)) {
			memcpy(copy, line, length);
			copy[length] = '\0';
			zones += PagesLine(copy, order, blocks);
		}
		line = next != 0 ? next + 1 : 0;
	}
	if (zones == 0u) {
		*blocks = 0u;
	}
	return zones;
}

static int32_t PagesOpenRead(const char *path)
{
	int32_t fd;
	do {
		fd = open(path, O_RDONLY | O_CLOEXEC);
	} while (fd < 0 && errno == EINTR);
	return fd;
}

static int32_t PagesRead(const char *path, char *text, size_t capacity)
{
	int32_t fd;
	size_t done = 0u;
	if (path == 0 || text == 0 || capacity < 2u) {
		return 0;
	}
	fd = PagesOpenRead(path);
	if (fd < 0) {
		return 0;
	}
	while (done + 1u < capacity) {
		const ssize_t got = read(fd, text + done, capacity - 1u - done);
		if (got < 0) {
			if (errno == EINTR) {
				continue;
			}
			(void)close(fd);
			text[0] = '\0';
			return 0;
		}
		if (got == 0) {
			break;
		}
		done += (size_t)got;
	}
	(void)close(fd);
	text[done] = '\0';
	return done != 0u ? 1 : 0;
}

static uint64_t PagesReserve(const char *path, char *text)
{
	const char *tail = 0;
	uint64_t kbytes = 0u;
	uint64_t bytes;
	if (!PagesRead(path, text, PAGES_TEXT_BYTES) || !PagesParseU64(text, &tail, &kbytes)) {
		return 0u;
	}
	while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') {
		tail++;
	}
	if (*tail != '\0') {
		return 0u;
	}
	bytes = kbytes > UINT64_MAX / 1024u ? UINT64_MAX : kbytes * 1024u;
	return PagesCeilBlocks(bytes, SPARK_NVRM_HUGE_PAGE_BYTES);
}

uint64_t SparkNvrmHugePagesPull(uint64_t blocks)
{
#if defined(MADV_HUGEPAGE)
	const uint64_t huge = SPARK_NVRM_HUGE_PAGE_BYTES;
	size_t bytes;
	volatile uint8_t *base;
	uint8_t *raw;
	uint64_t index;
	if (blocks == 0u || blocks > (SIZE_MAX / huge) - 1u) {
		return 0u;
	}
	bytes = (size_t)(blocks + 1u) * (size_t)huge;
	raw = (uint8_t *)mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (raw == MAP_FAILED) {
		return 0u;
	}
	base = (volatile uint8_t *)(((uintptr_t)raw + huge - 1u) & ~(uintptr_t)(huge - 1u));
	if (madvise((void *)(uintptr_t)base, (size_t)blocks * (size_t)huge, MADV_HUGEPAGE) != 0) {
		blocks = 0u;
	}
	for (index = 0u; index < blocks; index++) {
		base[index * huge] = 1u;
	}
	(void)munmap(raw, bytes);
	return blocks;
#else
	(void)blocks;
	return 0u;
#endif
}

static int32_t PagesCheck(
	const SparkNvrmHugeSource *source,
	uint64_t page,
	uint64_t needed,
	char *text,
	PagesCounts *counts)
{
	if (page == 0u || !PagesRead(source->buddyinfo, text, PAGES_TEXT_BYTES)) {
		return 1;
	}
	if (SparkNvrmFreeHugeBlocks(text, page, SPARK_NVRM_HUGE_PAGE_BYTES, &counts->blocks) == 0u) {
		return 1;
	}
	counts->reserve = PagesReserve(source->min_free_kbytes, text);
	return counts->blocks >= counts->reserve && counts->blocks - counts->reserve >= needed ? 1 : 0;
}

static uint64_t PagesResolvePageBytes(const SparkNvrmHugeSource *source)
{
	int64_t system_page;
	if (source->page_bytes != 0u) {
		return source->page_bytes;
	}
	system_page = (int64_t)sysconf(_SC_PAGESIZE);
	return system_page > 0 ? (uint64_t)system_page : 0u;
}

SparkStatus SparkNvrmHugePagesWait(const SparkNvrmHugeSource *source, uint64_t bytes, const char *owner)
{
	const uint64_t page = PagesResolvePageBytes(source);
	const uint64_t needed = PagesCeilBlocks(bytes, SPARK_NVRM_HUGE_PAGE_BYTES);
	const struct timespec step = {
		(time_t)(source->poll_ns / 1000000000u),
		(int64_t)(source->poll_ns % 1000000000u)
	};
	const uint64_t start = SparkMonotonicNs();
	char text[PAGES_TEXT_BYTES];
	char reason[256];
	PagesCounts counts = {0u, 0u};
	uint32_t pulled = 0u;
	for (;;) {
		if (PagesCheck(source, page, needed, text, &counts)) {
			return SPARK_STATUS_OK;
		}
		if (SparkMonotonicNs() - start >= source->wait_ns) {
			break;
		}
		if (source->pull != 0u && pulled == 0u) {
			(void)SparkNvrmHugePagesPull(PagesSatAdd(needed, counts.reserve));
			pulled = 1u;
			continue;
		}
		pulled = 0u;
		(void)nanosleep(&step, 0);
	}
	snprintf(
		reason,
		sizeof(reason),
		"a %" PRIu64 " MiB object of 2 MiB pages needs %" PRIu64
		" free 2 MiB blocks above the %" PRIu64 "-block min_free reserve; %" PRIu64
		" were free after %" PRIu64 " s",
		PagesCeilBlocks(bytes, 1ull << 20),
		needed,
		counts.reserve,
		counts.blocks,
		source->wait_ns / 1000000000u);
	return SparkDeviceRecordError(SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", owner, 0, reason);
}

uint32_t SparkNvrmHugePagesAvailable(uint64_t bytes)
{
	static const SparkNvrmHugeSource kernel = {
		"/proc/buddyinfo",
		"/proc/sys/vm/min_free_kbytes",
		0u,
		0u,
		0u,
		0u
	};
	char text[PAGES_TEXT_BYTES];
	PagesCounts counts = {0u, 0u};
	const uint64_t page = PagesResolvePageBytes(&kernel);
	const uint64_t needed = PagesCeilBlocks(bytes, SPARK_NVRM_HUGE_PAGE_BYTES);
	return PagesCheck(&kernel, page, needed, text, &counts) ? 1u : 0u;
}

SparkStatus SparkNvrmHugePagesReady(uint64_t bytes, const char *owner)
{
	static const SparkNvrmHugeSource kernel = {
		"/proc/buddyinfo",
		"/proc/sys/vm/min_free_kbytes",
		0u,
		SPARK_NVRM_HUGE_WAIT_NS,
		SPARK_NVRM_HUGE_POLL_NS,
		1u
	};
	return SparkNvrmHugePagesWait(&kernel, bytes, owner);
}

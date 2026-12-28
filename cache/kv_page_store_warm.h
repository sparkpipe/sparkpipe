#ifndef SPARKPIPE_KV_PAGE_STORE_WARM_H
#define SPARKPIPE_KV_PAGE_STORE_WARM_H

#include <stdint.h>
#include <sys/mman.h>

static inline void KvPageWarmSlot(uint8_t *slot_base, uint64_t page_bytes)
{
	(void)slot_base;
	(void)page_bytes;
#ifdef MADV_POPULATE_WRITE
	if (slot_base != 0 && page_bytes != 0u && page_bytes <= SIZE_MAX)
		(void)madvise(slot_base, (size_t)page_bytes, MADV_POPULATE_WRITE);
#endif
}

static inline uint8_t *KvPageMapWarm(
	int32_t fd, uint64_t mapped_bytes, uint64_t page_bytes)
{
	void *mapped;
	(void)page_bytes;
	if (mapped_bytes == 0u || mapped_bytes > SIZE_MAX)
		return 0;
	mapped = mmap(0, (size_t)mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (mapped == MAP_FAILED)
		return 0;
#ifdef MADV_HUGEPAGE
	(void)madvise(mapped, (size_t)mapped_bytes, MADV_HUGEPAGE);
#endif
	return (uint8_t *)mapped;
}

#endif

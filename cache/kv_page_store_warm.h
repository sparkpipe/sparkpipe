#ifndef SPARKPIPE_KV_PAGE_STORE_WARM_H
#define SPARKPIPE_KV_PAGE_STORE_WARM_H

#include <stdint.h>
#include <sys/mman.h>

static inline void KvPageWarmMem(uint8_t *base, uint64_t mapped, uint64_t page_bytes)
{
	const uint64_t cap = 256ull * 1024ull * 1024ull;
	uint64_t warm = page_bytes * 4ull;
	if ( warm > mapped ) warm = mapped;
	if ( warm > cap ) warm = cap;
#ifdef MADV_HUGEPAGE
	(void)madvise(base, (size_t)mapped, MADV_HUGEPAGE);
#endif
#ifdef MADV_POPULATE_WRITE
	if ( warm != 0u && madvise(base, (size_t)warm, MADV_POPULATE_WRITE) != 0 ) {
		for ( uint64_t off = 0u; off < warm; off += 4096u ) base[off] = 0u;
	}
#else
	for ( uint64_t off = 0u; off < warm; off += 4096u ) base[off] = 0u;
#endif
}

static inline uint8_t *KvPageMapWarm(int32_t fd, uint64_t mapped_bytes, uint64_t page_bytes)
{
	void *mapped;
	if ( mapped_bytes == 0u || mapped_bytes > SIZE_MAX ) return 0;
	mapped = mmap(0, (size_t)mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if ( mapped == MAP_FAILED ) return 0;
	KvPageWarmMem((uint8_t *)mapped, mapped_bytes, page_bytes);
	return (uint8_t *)mapped;
}

#endif

#include <stdint.h>
#define __host__
#define __device__
#define __forceinline__ inline
#include "inference/kernels/kv.h"
#define LM_LEGACY_CPP_SHIMS_KV_ONLY 1
#include "tests/cuda/legacy_cpp_shims.cuh"

template<class Geometry>
static inline const uint8_t *LmKvSlot(const LmKvView &view, uint32_t sequence, uint32_t position)
{
	if ( view.pool == 0 || view.page_table == 0 || sequence >= view.sequence_count ) return(0);
	const uint32_t logical_page = position / Geometry::kPageSlots;
	if ( logical_page >= view.page_table_stride ) return(0);
	const uint32_t physical_page = view.page_table[((uint64_t)sequence * view.page_table_stride) + logical_page];
	if ( physical_page == LM_KV_PAGE_UNMAPPED || physical_page >= view.pool_page_count ) return(0);
	return(view.pool + ((uint64_t)physical_page * Geometry::kPageBytes) + ((uint64_t)(position % Geometry::kPageSlots) * Geometry::kSlotBytes));
}

#define GLM_KV_BITS 16u
#define GLM_LATENT 512u
#define GLM_ROPE_DIM 64u
#define GLM_KV_PAGE_SLOTS 64u

using GlmKv      = LmKvLatent<GLM_KV_BITS, GLM_LATENT, GLM_ROPE_DIM, GLM_KV_PAGE_SLOTS>;
using Mimo25Full = LmKvHeads<16u, 4u, 128u, 64u>;
using Qwen36Gdn  = LmKvState<131072u>;

static_assert(GlmKv::kSlotBytes == 1152u, "MLA latent slot: (512+64) x bf16");
static_assert(GlmKv::kPageBytes == 73728u, "64-slot page is 72 KB");
static_assert(GlmKv::PageOf(129u) == 2u, "position 129 is in page 2");
static_assert(GlmKv::SlotInPage(129u) == 1u, "position 129 is slot 1 of it");
static_assert(GlmKv::PagesForTokens(1048576u) == 16384u, "1M context is 16384 pages");
static_assert(Mimo25Full::kSlotBytes == 2048u, "4 KV heads x 128 dim x (k+v) x bf16");
static_assert(Qwen36Gdn::kGrows == false, "recurrent state does not grow");
static_assert(Qwen36Gdn::kPageSlots == 1u, "state is one slot per sequence");

using GlmKvFp8 = LmKvLatent<8u, GLM_LATENT, GLM_ROPE_DIM, GLM_KV_PAGE_SLOTS>;
static_assert(GlmKvFp8::kSlotBytes == 576u, "FP8 cache halves the slot");
static_assert(GlmKvFp8::kSlotBytes * 2u == GlmKv::kSlotBytes, "exactly half of BF16");
static_assert(GlmKvFp8::PagesForTokens(1048576u) == GlmKv::PagesForTokens(1048576u),
	"page count is a function of slots, not bytes, so it is unchanged");

void probe(void)
{
	LmKvView view = {};
	view.pool = 0;
	view.page_table = 0;
	view.page_table_stride = 0;
	view.sequence_count = 0;
	(void)LmKvSlot<GlmKv>(view, 0u, 0u);
	(void)LmKvSlot<Qwen36Gdn>(view, 0u, 0u);
	(void)LmKvBytesForSequence<GlmKv>(1024u);
}

int main(void)
{
	return 0;
}

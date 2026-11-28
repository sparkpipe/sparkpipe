#include "model-families/k3/source/layer.cuh"
#include "sparkpipe/spark_gpu.h"

using K3LinearState = LmKvState<K3_KDA_STATE_SLOT_BYTES>;

static_assert(K3LinearState::kGrows == false, "a delta-rule state does not grow with context");
static_assert(K3LinearState::kPageSlots == 1u, "one slot per sequence");
static_assert(K3GlobalKv::kGrows == true, "the global layers still page");
static_assert(K3_KDA_STATE_SLOT_BYTES >=
	(K3_KDA_HEADS * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM * sizeof(uint16_t)),
	"a slot must hold the state it addresses");
static_assert(K3_KDA_STATE_ELEMENT_BYTES == sizeof(float),
	"the kernel addresses the pool as float; the slot must agree");
static_assert(K3_KDA_STATE_SLOT_BYTES == 2u * K3_KDA_STATE_SLOT_BYTES_BF16,
	"the bf16 option halves the slot, no more and no less");

extern "C" int32_t K3HeadFullVocab(const K3LayerBuffers *b, const void *norm_weight, const void *head_weight, uint32_t rows, SparkGpuStream s)
{
	return(K3Head(b,norm_weight,head_weight,0,K3_VOCAB,rows,s));
}

extern "C" int32_t K3HeadRestricted(const K3LayerBuffers *b, const void *norm_weight, const void *head_weight, const uint32_t *token_ids, uint32_t count, uint32_t rows, SparkGpuStream s)
{
	return(K3Head(b,norm_weight,head_weight,token_ids,count,rows,s));
}

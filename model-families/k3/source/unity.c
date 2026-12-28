#include "model-families/k3/source/layer.h"
#include "sparkpipe/spark_gpu.h"

_Static_assert(K3_KDA_STATE_SLOT_BYTES >=
	(K3_KDA_HEADS * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM * sizeof(uint16_t)),
	"a slot must hold the state it addresses");
_Static_assert(K3_KDA_STATE_ELEMENT_BYTES == sizeof(float),
	"the kernel addresses the pool as float; the slot must agree");
_Static_assert(K3_KDA_STATE_SLOT_BYTES == 2u * K3_KDA_STATE_SLOT_BYTES_BF16,
	"the bf16 option halves the slot, no more and no less");

typedef struct K3HeadSlice
{
	const uint32_t *token_ids;
	uint32_t count;
	uint32_t rows;
} K3HeadSlice;

int32_t K3HeadFullVocab(
	const K3LayerBuffers *b, const void *norm_weight,
	const void *head_weight, uint32_t rows, SparkGpuStream s)
{
	return K3Head(b, norm_weight, head_weight, 0, K3_VOCAB, rows, s);
}

int32_t K3HeadRestrictedRun(
	const K3LayerBuffers *b, const void *norm_weight,
	const void *head_weight, K3HeadSlice slice, SparkGpuStream s)
{
	return K3Head(b, norm_weight, head_weight, slice.token_ids, slice.count, slice.rows, s);
}

#define K3HeadRestricted(b, nw, hw, ids, cnt, rw, st) \
	K3HeadRestrictedRun((b), (nw), (hw), (K3HeadSlice){ (ids), (cnt), (rw) }, (st))

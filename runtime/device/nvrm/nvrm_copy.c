#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"
#include "classes/dma-copy/clcab5.h"

#define COPY_SUBCHANNEL 4u
#define COPY_LINE_BYTES (1ull << 31)
#define COPY_WORD_BYTES 4u
#define COPY_BYTE_PATTERN 0x01010101u

_Static_assert(COPY_LINE_BYTES <= 0xffffffffull && COPY_LINE_BYTES % COPY_WORD_BYTES == 0u,
	"a line's bytes stay below 2^32 and whole four-byte elements");

#define COPY_TRY(call) \
	do { \
		const SparkStatus copy_status = (call); \
		if ( copy_status != SPARK_STATUS_OK ) \
			SPARK_FAIL(copy_status); \
	} while (0)

typedef struct CopyLineSpec {
	uint64_t destination;
	uint64_t source;
	uint64_t elements;
	uint32_t element_bytes;
	uint32_t remap;
} CopyLineSpec;

static uint32_t CopyLaunch(uint32_t remap)
{
	const uint32_t xfer = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE,
		NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED);
	const uint32_t src = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT,
		NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH);
	const uint32_t dst = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT,
		NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH);
	const uint32_t rm_val = remap != 0u
		? NVCAB5_LAUNCH_DMA_REMAP_ENABLE_TRUE : NVCAB5_LAUNCH_DMA_REMAP_ENABLE_FALSE;
	const uint32_t rm = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_REMAP_ENABLE,rm_val);
	return(xfer | src | dst | rm);
}

static SparkStatus CopyRelease(SparkNvrmChannel *channel, const char *owner)
{
	const uint64_t address = channel->fence.address;
	const uint64_t value = channel->fence_value + 1u;
	uint32_t words[4];
	const uint32_t xfer = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE,
		NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NONE);
	const uint32_t flush = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_FLUSH_ENABLE,
		NVCAB5_LAUNCH_DMA_FLUSH_ENABLE_TRUE);
	const uint32_t sem = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE,
		NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE);
	const uint32_t sz = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_LAUNCH_DMA_SEMAPHORE_PAYLOAD_SIZE,
		NVCAB5_LAUNCH_DMA_SEMAPHORE_PAYLOAD_SIZE_TWO_WORD);
	words[0] = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_SET_SEMAPHORE_A_UPPER,address >> 32);
	words[1] = (uint32_t)address;
	words[2] = (uint32_t)value;
	words[3] = (uint32_t)(value >> 32);
	COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_SET_SEMAPHORE_A,words,4u,owner));
	words[0] = xfer | flush | sem | sz;
	return(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_LAUNCH_DMA,words,1u,owner));
}

static SparkStatus CopyFinish(SparkNvrmGpu *gpu, SparkNvrmChannel *channel, SparkStatus status,
	uint64_t *value, const char *owner)
{
	if ( status == SPARK_STATUS_OK )
		status = CopyRelease(channel,owner);
	if ( status == SPARK_STATUS_OK )
		status = SparkNvrmOpEnd(gpu,channel,SPARK_NVRM_ENGINE_COPY,value,owner);
	if ( status != SPARK_STATUS_OK ) {
		SparkNvrmOpAbandon(channel);
		SPARK_FAIL(status);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus CopyLines(SparkNvrmChannel *channel, const CopyLineSpec *spec, const char *owner)
{
	const uint64_t line_elements = COPY_LINE_BYTES / spec->element_bytes;
	uint64_t done;
	for (done = 0u; done < spec->elements; done += line_elements) {
		const uint64_t rem = spec->elements - done;
		const uint64_t count = rem < line_elements ? rem : line_elements;
		const uint64_t from = spec->source + done * spec->element_bytes;
		const uint64_t to = spec->destination + done * spec->element_bytes;
		uint32_t words[4];
		words[0] = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_OFFSET_IN_UPPER_UPPER,from >> 32);
		words[1] = (uint32_t)from;
		words[2] = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_OFFSET_OUT_UPPER_UPPER,to >> 32);
		words[3] = (uint32_t)to;
		if ( spec->remap != 0u )
			COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_OFFSET_OUT_UPPER,words + 2,2u,owner));
		else
			COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_OFFSET_IN_UPPER,words,4u,owner));
		words[0] = (uint32_t)count;
		COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_LINE_LENGTH_IN,words,1u,owner));
		words[0] = CopyLaunch(spec->remap);
		COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_LAUNCH_DMA,words,1u,owner));
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkNvrmCopyRange(SparkNvrmGpu *gpu, SparkNvrmChannel *channel,
	const SparkNvrmCopyOp *op, const char *owner)
{
	const CopyLineSpec spec = { op->destination, op->source, op->bytes, 1u, 0u };
	COPY_TRY(SparkNvrmOpBegin(channel,SPARK_NVRM_ENGINE_COPY,owner));
	return(CopyFinish(gpu,channel,CopyLines(channel,&spec,owner),op->value,owner));
}

static SparkStatus CopyFillPart(SparkNvrmChannel *channel, const CopyLineSpec *spec, uint32_t pattern,
	const char *owner)
{
	uint32_t words[3];
	const uint32_t comp_sz = spec->element_bytes == COPY_WORD_BYTES
		? NVCAB5_SET_REMAP_COMPONENTS_COMPONENT_SIZE_FOUR
		: NVCAB5_SET_REMAP_COMPONENTS_COMPONENT_SIZE_ONE;
	const uint32_t dst_x = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_SET_REMAP_COMPONENTS_DST_X,
		NVCAB5_SET_REMAP_COMPONENTS_DST_X_CONST_A);
	const uint32_t sz = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_SET_REMAP_COMPONENTS_COMPONENT_SIZE,comp_sz);
	const uint32_t src_n = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_SET_REMAP_COMPONENTS_NUM_SRC_COMPONENTS,
		NVCAB5_SET_REMAP_COMPONENTS_NUM_SRC_COMPONENTS_ONE);
	const uint32_t dst_n = (uint32_t)SPARK_NVRM_VALUE(NVCAB5_SET_REMAP_COMPONENTS_NUM_DST_COMPONENTS,
		NVCAB5_SET_REMAP_COMPONENTS_NUM_DST_COMPONENTS_ONE);
	words[0] = pattern;
	words[1] = 0u;
	words[2] = dst_x | sz | src_n | dst_n;
	COPY_TRY(SparkNvrmPush(channel,COPY_SUBCHANNEL,NVCAB5_SET_REMAP_CONST_A,words,3u,owner));
	return(CopyLines(channel,spec,owner));
}

SparkStatus SparkNvrmFillRange(SparkNvrmGpu *gpu, SparkNvrmChannel *channel,
	const SparkNvrmFillOp *op, const char *owner)
{
	const uint64_t dst = op->destination;
	const uint64_t bytes = op->bytes;
	const uint8_t byte = op->byte;
	const uint64_t misalign = dst % COPY_WORD_BYTES;
	const uint64_t pad = misalign == 0u ? 0u : COPY_WORD_BYTES - misalign;
	const uint64_t head = pad < bytes ? pad : bytes;
	const uint64_t body = (bytes - head) / COPY_WORD_BYTES * COPY_WORD_BYTES;
	const uint64_t tail = bytes - head - body;
	SparkStatus status = SPARK_STATUS_OK;
	COPY_TRY(SparkNvrmOpBegin(channel,SPARK_NVRM_ENGINE_COPY,owner));
	if ( head != 0u ) {
		const CopyLineSpec spec = { dst, 0u, head, 1u, 1u };
		status = CopyFillPart(channel,&spec,byte,owner);
	}
	if ( status == SPARK_STATUS_OK && body != 0u ) {
		const CopyLineSpec spec = { dst + head, 0u, body / COPY_WORD_BYTES, COPY_WORD_BYTES, 1u };
		status = CopyFillPart(channel,&spec,byte * COPY_BYTE_PATTERN,owner);
	}
	if ( status == SPARK_STATUS_OK && tail != 0u ) {
		const CopyLineSpec spec = { dst + head + body, 0u, tail, 1u, 1u };
		status = CopyFillPart(channel,&spec,byte,owner);
	}
	return(CopyFinish(gpu,channel,status,op->value,owner));
}

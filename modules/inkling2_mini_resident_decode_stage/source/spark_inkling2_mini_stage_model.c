#include "sparkpipe/spark_inkling2_mini_stage_model.h"

#define INK2_TP SPARK_INKLING2_MINI_STAGE_TP_DEGREE
#define INK2_HIDDEN SPARK_INKLING2_MINI_STAGE_HIDDEN
#define INK2_LAYERS SPARK_INKLING2_MINI_STAGE_LAYERS
#define INK2_LOOP_START 6u
#define INK2_LOOP_END 18u
#define INK2_LOOP_PASSES 3u
#define INK2_MAX_BLOCKS 4u
#define INK2_HEADS 24u
#define INK2_KV_HEADS SPARK_INKLING2_MINI_STAGE_KV_HEADS
#define INK2_LOCAL_HEADS 24u
#define INK2_LOCAL_KV_HEADS SPARK_INKLING2_MINI_STAGE_KV_HEADS
#define INK2_HEAD_DIM SPARK_INKLING2_MINI_STAGE_HEAD_DIM
#define INK2_EXPERTS 128u
#define INK2_INTER 1152u
#define INK2_PAGE_SLOTS SPARK_INKLING2_MINI_STAGE_PAGE_SLOTS
#define INK2_QK_CLIP 20.0f
#define INK2_REL_CLIP 5.0f
#define INK2_LOGN_FLOOR 8192.0f
#define INK2_TAG "sparkpipe_inkling2_mini"
#define INK2_NAME "inkling2-mini"
#define INK2_REPORT_TAG "INKLING2_MINI-STATE"

#include "inkling2_stage.h"

_Static_assert(INK2_KV_SLOT_BYTES == SPARK_INKLING2_MINI_STAGE_SLOT_BYTES,
	"KV slot is [K: 8 x 128][V: 8 x 128] bf16");
_Static_assert(INK2_LOGICAL_LAYERS == SPARK_INKLING2_MINI_STAGE_LOGICAL_LAYERS,
	"looped core uses 48 logical KV and conv layers");

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkInkling2MiniStageModel, INK2_TAG, INK2_NAME, "official", Ink2Open, Ink2Step,
	Ink2StepBegin,
	Ink2StepLayer, Ink2StepEnd, Inkling2Frame, .lane = 0, .keep_rows = Ink2KeepRows, .tap_plan = Ink2TapPlan)

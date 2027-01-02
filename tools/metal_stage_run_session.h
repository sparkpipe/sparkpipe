#pragma once

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_beam_device_stage.h"
#include "sparkpipe/spark_dsv41_flash_device_stage.h"
#include "sparkpipe/spark_ergo_device_stage.h"
#include "sparkpipe/spark_ernie55_device_stage.h"
#include "sparkpipe/spark_gemma4_device_stage.h"
#include "sparkpipe/spark_gigachat4_device_stage.h"
#include "sparkpipe/spark_glm52_device_stage.h"
#include "sparkpipe/spark_glm5_next_device_stage.h"
#include "sparkpipe/spark_hy4_device_stage.h"
#include "sparkpipe/spark_inkling2_device_stage.h"
#include "sparkpipe/spark_k3_device_stage.h"
#include "sparkpipe/spark_keye_vl_device_stage.h"
#include "sparkpipe/spark_ling_device_stage.h"
#include "sparkpipe/spark_longcat_device_stage.h"
#include "sparkpipe/spark_mimo26_device_stage.h"
#include "sparkpipe/spark_minimax_m3_device_stage.h"
#include "sparkpipe/spark_mistral4_device_stage.h"
#include "sparkpipe/spark_motif_device_stage.h"
#include "sparkpipe/spark_muse_spark_device_stage.h"
#include "sparkpipe/spark_nemotron_h_device_stage.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#include "sparkpipe/spark_raon1_device_stage.h"
#include "sparkpipe/spark_river1_device_stage.h"
#include "sparkpipe/spark_speculation_frame.h"
#include "sparkpipe/spark_speculation_lookup_draft.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#include "sparkpipe/spark_step5_device_stage.h"
#include "sparkpipe/spark_weight_codec.h"
#include "tools/token_prompts.h"

#define RUN_MAX_CONTEXT 9216u
#define RUN_STATE_BUDGET (16ull << 30)
#define RUN_LADDER_STATE_BUDGET (96ull << 30)
#define RUN_LADDER_MAX 16u
#define RUN_PROMPT_STRIDE 331u
#define RUN_LOOKUP_GRAM 3u
#define RUN_LOOKUP_MAX_MATCH 64u
#define RUN_LOOKUP_BUCKETS 4096u
#define RUN_LOOKUP_CANDIDATES 64u
#define RUN_TREE_MATCHES 8u
#define RUN_FRAME_SIZES 7u
#define RUN_WEIGHT_SEGMENT_BYTES (1ull << 30)
#define MSR_ARENA_DEFAULT_CAP (512ull << 20)

typedef struct MsrArena
{
	uint8_t *base;
	size_t cap;
	size_t used;
	size_t peak;
	int32_t flags;
} MsrArena;

static inline int32_t msr_arena_init(MsrArena *ar, size_t cap_bytes)
{
	const size_t cap = cap_bytes == 0u ? (size_t)MSR_ARENA_DEFAULT_CAP : cap_bytes;
	int32_t flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
	flags |= MAP_NORESERVE;
#endif
	void *buf = mmap(0, cap, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (buf == MAP_FAILED)
		return -1;
	*ar = (MsrArena){ (uint8_t *)buf, cap, 0u, 0u, flags };
	return 0;
}

static inline void msr_arena_destroy(MsrArena *ar)
{
	if (ar != 0 && ar->base != 0 && ar->cap > 0u)
		(void)munmap(ar->base, ar->cap);
	if (ar != 0)
		*ar = (MsrArena){ 0, 0u, 0u, 0u, 0 };
}

static inline void *msr_arena_take(MsrArena *ar, size_t count, size_t elem_bytes)
{
	const size_t n = count == 0u ? 1u : count;
	if (ar == 0 || elem_bytes == 0u || n > SIZE_MAX / elem_bytes)
		return 0;
	if (ar->base == 0 && msr_arena_init(ar, 0u) != 0)
		return 0;
	const size_t bytes = n * elem_bytes;
	const size_t aligned = (ar->used + 63u) & ~(size_t)63u;
	if (aligned > ar->cap || bytes > ar->cap - aligned)
		return 0;
	ar->used = aligned + bytes;
	if (ar->used > ar->peak)
		ar->peak = ar->used;
	memset(ar->base + aligned, 0, bytes);
	return ar->base + aligned;
}

typedef struct RunOptions
{
	const char *pack;
	const char *prompts;
	const char *mode;
	const char *out;
	const char *bench_prompt;
	uint32_t prefill_rows;
	uint32_t new_tokens;
	uint32_t repeats;
	uint32_t verify;
	uint32_t prompt_tokens;
	uint32_t batches[RUN_LADDER_MAX];
	uint32_t batch_count;
	uint32_t max_batch;
	const char *spec_prompts;
	const char *model;
	uint32_t draft_max;
	uint32_t tree_branches;
	const char *pin_routes;
	uint32_t exact_rows;
	uint32_t tp_degree;
	uint32_t tp_rank;
	uint32_t tp_process;
	const char *tp_hosts;
	uint32_t tp_port;
	uint32_t stream_weights;
	uint32_t bench_long_tokens;
	uint32_t decode_positions;
} RunOptions;

static const uint32_t run_frame_sizes[RUN_FRAME_SIZES] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u };

static uint64_t NowNs(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC,&now);
	return((uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec);
}

typedef const SparkStageRunnerModelInterface *(*RunModelGetter)(void);
typedef const SparkStageRunnerModelInterface *(*RunModelAt)(uint32_t tp_degree);

	static const RunModelGetter run_models[] = { SparkQwen38_27bDeviceStageModel,
	SparkDaisyrose27bDeviceStageModel, SparkMimo26DistillQwen9bDeviceStageModel,
	SparkGemma4_26bDeviceStageModel, SparkGemma4_31bDeviceStageModel,
	SparkMuseGlimmerDeviceStageModel, SparkQwen38FlashDeviceStageModel, SparkQwen35_4bDeviceStageModel,
	SparkQwen35_2bDeviceStageModel };
	static const RunModelAt run_models_at[] = { SparkQwen38_27bDeviceStageModelAt,
	SparkDaisyrose27bDeviceStageModelAt,
	SparkMimo26DistillQwen9bDeviceStageModelAt, SparkQwen38FlashDeviceStageModelAt,
	SparkGemma4_26bDeviceStageModelAt, SparkGemma4_31bDeviceStageModelAt, SparkGemma4_12bDeviceStageModelAt,
	SparkGemma4_E4bDeviceStageModelAt, SparkMuseGlimmerDeviceStageModelAt, SparkLagunaDeviceStageModelAt,
	SparkKexaone2DeviceStageModelAt, SparkDeepSeekProverV2_7bDeviceStageModelAt,
	SparkJoyAiVlInteractionDeviceStageModelAt, SparkAion10Instruct23bDeviceStageModelAt,
	SparkLing3FlashDeviceStageModelAt, SparkLing3FinDeviceStageModelAt,
	SparkLing31FlashDeviceStageModelAt, SparkLing32FlashDeviceStageModelAt, SparkLing33FlashDeviceStageModelAt,
	SparkLingSante31FlashDeviceStageModelAt,
	SparkLing32AirDeviceStageModelAt, SparkLingSante31AirVlDeviceStageModelAt,
	SparkSolarOpen2DeviceStageModelAt,
	SparkGlm53FlashDeviceStageModelAt, SparkSage21FlashDeviceStageModelAt,
	SparkHy4DeviceStageModelAt, SparkHy4FlashDeviceStageModelAt,
	SparkMimo26FlashDeviceStageModelAt, SparkMimo26ProDeviceStageModelAt,
	SparkGlm53FullDeviceStageModelAt, SparkAxk2DeviceStageModelAt,
	SparkDsv41FlashDeviceStageModelAt, SparkDeepSeekV4ProDeviceStageModelAt,
	SparkK3DeviceStageModelAt, SparkK31ProDeviceStageModelAt, SparkMotif3DeviceStageModelAt,
	SparkQwen38MaxDeviceStageModelAt, SparkInternS2_397bDeviceStageModelAt, SparkQwen4_35bDeviceStageModelAt,
	SparkKeyeVl671bDeviceStageModelAt, SparkDeepSeekProverV2_671bDeviceStageModelAt,
	SparkGigaChat4_708bDeviceStageModelAt, SparkGigaChat4_37bDeviceStageModelAt,
	SparkBeamDeviceStageModelAt, SparkMistral4DeviceStageModelAt, SparkErgoDeviceStageModelAt,
	SparkMuseSparkDeviceStageModelAt, SparkMinimaxM31FlashDeviceStageModelAt,
	SparkStep5PreviewDeviceStageModelAt,
	SparkErnie55FlashDeviceStageModelAt, SparkRaon1MiniDeviceStageModelAt, SparkRaon1NanoDeviceStageModelAt,
	SparkNemotron35SuperVlDeviceStageModelAt, SparkNemotron3NanoOmniDeviceStageModelAt,
	SparkInkling2SmallDeviceStageModelAt, SparkInkling2MiniDeviceStageModelAt,
	SparkLongcatFlashOmniDeviceStageModelAt, SparkRiverDeviceStageModelAt,
	SparkRiver27bDeviceStageModelAt };

typedef struct RunOutputVocabulary
{
	const char *model;
	uint32_t vocabulary;
} RunOutputVocabulary;

	static const RunOutputVocabulary run_output_vocabularies[] = { { "qwen3.8-27b", 248077u },
	{ "daisyrose-27b", 248077u },
	{ "mimo-v2.6-distill-qwen-9b", 248077u },
	{ "qwen3.8-flash", 248077u }, { "qwen4-35b-a3b", 248077u }, { "qwen3.8-max", 248077u },
	{ "intern-s2-397b", 251392u },
	{ "qwen3.5-4b", 248070u }, { "qwen3.5-2b", 248070u }, { "gemma4-26b-a4b", 262144u },
	{ "gemma4-31b", 262144u }, { "gemma-4-12b", 262144u }, { "gemma-4-e4b", 262144u },
	{ "deepseek-prover-v2-7b", 102400u }, { "joyai-vl-interaction", 151936u },
	{ "aion-1.0-instruct-2.3b", 200029u },
	{ "muse-glimmer-30b", 202048u }, { "mimo-v2.6-flash", 151675u }, { "mimo-v2.6-pro", 151675u },
	{ "laguna-s-2.1", 100352u }, { "k-exaone-2.0", 153600u }, { "ling-3.0-flash", 157153u },
	{ "ling-3.0-flash-fin", 157153u }, { "ling-3.1-flash", 157153u },
	{ "ling-3.2-flash", 157153u }, { "ling-3.3-flash", 157153u }, { "lingsante-3.1-flash", 157153u },
	{ "ling-3.2-air", 157153u }, { "lingsante-3.1-air-vl", 157153u },
	{ "solar-open-2", 196608u }, { "hy4-preview", 120832u }, { "hy4-flash", 120832u },
	{ "glm-5.3-flash", 154856u }, { "sage-s2.1-flash", 154856u }, { "glm-5.3-full", 154856u }, { "ax-k2",
	163840u },
	{ "deepseek-v4.1-flash", 129280u }, { "deepseek-v4-pro", 129280u },
	{ "kimi-k3", 163840u }, { "kimi-k3.1-pro", 163840u }, { "motif-3", 220160u },
	{ "keye-vl-671b", 129280u }, { "deepseek-prover-v2-671b", 129280u },
	{ "gigachat4-708b-a41b", 128256u }, { "gigachat4-37b-a4b", 128256u },
	{ "beam-1.0-501b", 151936u }, { "mistral-large-4", 204800u }, { "amazon-ergo", 262144u },
	{ "muse-spark", 202048u }, { "minimax-m3.1-flash", 200064u }, { "step-5-preview", 128896u },
	{ "ernie-5.5-flash", 201216u }, { "raon-1-mini", 259840u }, { "raon-1-nano", 259840u },
	{ "nemotron-3.5-super-vl", 131072u }, { "nemotron-3-nano-omni", 131072u },
	{ "inkling-2-small", 201024u }, { "inkling-2-mini", 201024u },
	{ "longcat-flash-omni", 131072u }, { "river-decider-v0", 248077u } };

static const char *RunModelCanonical(const char *name)
{
	if ( name == 0 )
		return(0);
	if ( strcmp(name,"glm-5.3") == 0 )
		return("glm-5.3-full");
	if ( strcmp(name,"a.x-k2") == 0 )
		return("ax-k2");
	if ( strcmp(name,"gemma-4-31b") == 0 )
		return("gemma4-31b");
	if ( strcmp(name,"gemma-4-26b-a4b") == 0 )
		return("gemma4-26b-a4b");
	if ( strcmp(name,"gigachat4_708b") == 0 )
		return("gigachat4-708b-a41b");
	if ( strcmp(name,"gigachat4_37b") == 0 )
		return("gigachat4-37b-a4b");
	return(name);
}

static const SparkStageRunnerModelInterface *RunModel(const char *name, uint32_t tp_degree)
{
	uint32_t index;
	name = RunModelCanonical(name);
	for ( index = 0u; name != 0 && index < sizeof(run_models_at) / sizeof(run_models_at[0]); index++ )
		if ( strcmp(name,run_models_at[index](1u)->weightd_model) == 0 )
			return(run_models_at[index](tp_degree > 1u ? tp_degree : 1u));
	if ( tp_degree > 1u )
		return(0);
	if ( name == 0 )
		return(run_models[0]());
	for ( index = 0u; index < sizeof(run_models) / sizeof(run_models[0]); index++ )
		if ( strcmp(name,run_models[index]()->weightd_model) == 0 )
			return(run_models[index]());
	return(0);
}

static uint32_t RunModelOutputVocabulary(const SparkStageRunnerModelInterface *model)
{
	uint32_t index;
	for ( index = 0u; index < sizeof(run_output_vocabularies) / sizeof(run_output_vocabularies[0]); index++ )
		if ( strcmp(model->weightd_model,run_output_vocabularies[index].model) == 0 )
			return(run_output_vocabularies[index].vocabulary);
	return(0u);
}

static int32_t Usage(const char *program)
{
	fprintf(stderr,
		"usage: %s --pack PACK --prompts PROMPTS.json "
		"--mode teacher|greedy|pairs|bench|ladder|spec --out DIR "
		"[--prefill-rows N] [--new-tokens N] [--repeats N] "
		"[--bench-prompt NAME] [--verify-pack] [--batches 1,2,4,...] "
		"[--prompt-tokens N] [--spec-prompts PROMPTS.json] [--draft-max N] "
		"[--tree-branches N] [--model MODEL] [--pin-routes DIR] "
		"[--exact-rows] [--tp 2|4|8] [--rank R [--tp-hosts H0,H1,...] "
		"[--tp-port P]] [--stream-weights] [--bench-long-tokens N] "
		"[--decode-positions N]\n", program);
	return 2;
}

static int32_t ParseU32Flag(const char *text, uint32_t *out)
{
	char *end = 0;
	if (text == 0 || text[0] < '0' || text[0] > '9')
		return -1;
	errno = 0;
	const uint64_t val = strtoull(text, &end, 10);
	if (errno != 0 || end == text || *end != 0 || val > UINT32_MAX)
		return -1;
	*out = (uint32_t)val;
	return 0;
}

static int32_t ParseBatchesFlag(const char *value, RunOptions *opt)
{
	const char *cursor = value;
	if (value == 0 || *value == 0)
		return -1;
	while (*cursor != 0 && opt->batch_count < RUN_LADDER_MAX) {
		char *end = 0;
		if (*cursor < '0' || *cursor > '9')
			return -1;
		errno = 0;
		const uint64_t bv = strtoull(cursor, &end, 10);
		const bool bad_val = errno != 0 || bv == 0u || bv > UINT32_MAX;
		const bool bad_sep = (*end != 0 && *end != ',') || (*end == ',' && end[1] == 0);
		if (bad_val || bad_sep)
			return -1;
		opt->batches[opt->batch_count++] = (uint32_t)bv;
		if ((uint32_t)bv > opt->max_batch)
			opt->max_batch = (uint32_t)bv;
		cursor = *end == ',' ? end + 1 : end;
	}
	return *cursor == 0 ? 0 : -1;
}

static int32_t ApplyKeyValueOption(const char *flag, const char *val, RunOptions *o)
{
	const struct {
		const char *k;
		const char **dst;
	} str_map[] = {
		{ "--pack", &o->pack }, { "--prompts", &o->prompts },
		{ "--mode", &o->mode }, { "--out", &o->out },
		{ "--bench-prompt", &o->bench_prompt }, { "--model", &o->model },
		{ "--spec-prompts", &o->spec_prompts }, { "--pin-routes", &o->pin_routes },
		{ "--tp-hosts", &o->tp_hosts },
	};
	const struct {
		const char *k;
		uint32_t *dst;
	} u32_map[] = {
		{ "--prefill-rows", &o->prefill_rows }, { "--new-tokens", &o->new_tokens },
		{ "--repeats", &o->repeats }, { "--draft-max", &o->draft_max },
		{ "--tree-branches", &o->tree_branches }, { "--tp", &o->tp_degree },
		{ "--bench-long-tokens", &o->bench_long_tokens },
		{ "--decode-positions", &o->decode_positions },
		{ "--prompt-tokens", &o->prompt_tokens },
	};
	for (uint32_t i = 0u; i < sizeof(str_map) / sizeof(str_map[0]); i++)
		if (strcmp(flag, str_map[i].k) == 0) {
			*str_map[i].dst = val;
			return 0;
		}
	for (uint32_t i = 0u; i < sizeof(u32_map) / sizeof(u32_map[0]); i++)
		if (strcmp(flag, u32_map[i].k) == 0)
			return ParseU32Flag(val, u32_map[i].dst);
	if (strcmp(flag, "--rank") == 0 && ParseU32Flag(val, &o->tp_rank) == 0) {
		o->tp_process = 1u;
		return 0;
	}
	if (strcmp(flag, "--tp-port") == 0)
		return (ParseU32Flag(val, &o->tp_port) == 0 && o->tp_port <= 65535u) ? 0 : -1;
	if (strcmp(flag, "--batches") == 0)
		return ParseBatchesFlag(val, o);
	return -1;
}

static int32_t ValidateOptions(RunOptions *o)
{
	const bool has_req = o->pack != 0 && o->prompts != 0 && o->mode != 0 && o->out != 0;
	const bool rows_ok = o->prefill_rows > 0u && o->prefill_rows <= 2048u && o->repeats > 0u;
	const bool len_ok = o->prompt_tokens > 0u && o->bench_long_tokens > 0u &&
		o->bench_long_tokens < RUN_MAX_CONTEXT;
	if (!has_req || !rows_ok || !len_ok)
		return -1;
	if (o->batch_count == 0u) {
		o->batches[0] = 1u;
		o->max_batch = 1u;
		o->batch_count = 1u;
	}
	if (o->max_batch > o->prefill_rows || o->draft_max == 0u ||
		o->draft_max >= SPARK_DEVICE_STAGE_VERIFY_ROWS)
		return -1;
	const uint32_t min_spec = run_frame_sizes[RUN_FRAME_SIZES - 1u];
	if (strcmp(o->mode, "spec") == 0 && o->prefill_rows < min_spec) {
		fprintf(stderr,
			"metal_stage_run: spec mode times verify frames of up to %u rows, "
			"so --prefill-rows must be at least %u (it is %u)\n",
			min_spec, min_spec, o->prefill_rows);
		return -1;
	}
	return 0;
}

static int32_t ParseOptions(int32_t argc, char **argv, RunOptions *o)
{
	memset(o, 0, sizeof(*o));
	o->prefill_rows = 1024u;
	o->bench_long_tokens = 8192u;
	o->new_tokens = 128u;
	o->repeats = 3u;
	o->prompt_tokens = 1024u;
	o->draft_max = 15u;
	o->tree_branches = 2u;
	for (int32_t i = 1; i < argc; i++) {
		const char *flag = argv[i];
		if (strcmp(flag, "--verify-pack") == 0) {
			o->verify = 1u;
			continue;
		}
		if (strcmp(flag, "--exact-rows") == 0) {
			o->exact_rows = 1u;
			continue;
		}
		if (strcmp(flag, "--stream-weights") == 0) {
			o->stream_weights = 1u;
			continue;
		}
		if (i + 1 >= argc || ApplyKeyValueOption(flag, argv[i + 1], o) != 0)
			return -1;
		i++;
	}
	return ValidateOptions(o);
}

typedef struct Session
{
	SparkDeviceStageRunner *runner;
	MsrArena arena;
	MsrArena route_arena;
	uint32_t *rows;
	uint32_t *positions;
	uint32_t *sequence;
	uint32_t *targets;
	uint32_t *kept;
	uint32_t *parents;
	uint32_t capacity;
	uint32_t layers;
	uint32_t tree_verify;
	SparkDeviceBuffer routes;
	uint16_t *pinned;
	uint32_t pinned_positions;
	uint32_t pinned_width;
} Session;

typedef struct SessionStepReq
{
	uint32_t sequence;
	const uint32_t *tokens;
	uint32_t first;
	uint32_t count;
	uint32_t head_all;
	const uint32_t *targets;
} SessionStepReq;

static SparkStatus SessionFillPinned(Session *s, uint32_t first, uint32_t count,
	SparkDeviceStageRunnerBatch *batch)
{
	uint32_t *routes = (uint32_t *)s->routes.host;
	if (first + count > s->pinned_positions)
		return SPARK_STATUS_INVALID_ARGUMENT;
	for (uint32_t layer = 0u; layer < s->layers; layer++)
		for (uint32_t row = 0u; row < count; row++)
			for (uint32_t k = 0u; k < s->pinned_width; k++) {
				const uint64_t dst = ((uint64_t)layer * count + row) * s->pinned_width + k;
				const uint64_t src = ((uint64_t)layer * s->pinned_positions + first + row) *
					s->pinned_width + k;
				routes[dst] = s->pinned[src];
			}
	batch->route_override = (const uint32_t *)(uintptr_t)s->routes.device;
	batch->route_override_width = s->pinned_width;
	return SPARK_STATUS_OK;
}

static SparkStatus SessionStepReqRun(Session *s, const SessionStepReq *req,
	SparkDeviceStageRunnerResult *result)
{
	SparkDeviceStageRunnerBatch batch;
	for (uint32_t row = 0u; row < req->count; row++) {
		s->positions[row] = req->first + row;
		s->sequence[row] = req->sequence;
		s->rows[row] = row;
		s->targets[row] = req->targets != 0 ? req->targets[row] : 0u;
	}
	memset(&batch, 0, sizeof(batch));
	batch.rows = req->count;
	batch.token_ids = req->tokens;
	batch.positions = s->positions;
	batch.sequence_of_row = s->sequence;
	batch.head_rows = req->head_all != 0u ? req->count : 1u;
	batch.head_row_index = req->head_all != 0u ? s->rows : s->rows + (req->count - 1u);
	batch.targets = req->targets != 0 ? s->targets : 0;
	if (s->pinned != 0) {
		SparkStatus pin_st = SessionFillPinned(s, req->first, req->count, &batch);
		if (pin_st != SPARK_STATUS_OK)
			return pin_st;
	}
	return SparkDeviceStageRunnerStep(s->runner, &batch, result);
}

static SparkStatus SessionStepOne(Session *s, const uint32_t *token, uint32_t pos,
	SparkDeviceStageRunnerResult *result)
{
	const SessionStepReq req = { 0u, token, pos, 1u, 0u, 0 };
	return SessionStepReqRun(s, &req, result);
}

static SparkStatus SessionPrefillSeq(Session *s, uint32_t seq, const uint32_t *tokens,
	uint32_t count, uint32_t chunk)
{
	SparkDeviceStageRunnerResult result;
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t first = 0u; status == SPARK_STATUS_OK && first < count; first += chunk) {
		const uint32_t rows = count - first < chunk ? count - first : chunk;
		const SessionStepReq req = { seq, tokens + first, first, rows, 0u, 0 };
		status = SessionStepReqRun(s, &req, &result);
		if (status == SPARK_STATUS_OK)
			s->targets[0] = result.argmax[0];
	}
	return status;
}

static SparkStatus SessionPrefillTimed(Session *s, const uint32_t *tokens, uint32_t count,
	uint32_t chunk, uint64_t *ns)
{
	const uint64_t start = NowNs();
	SparkStatus status = SessionPrefillSeq(s, 0u, tokens, count, chunk);
	if (ns != 0)
		*ns = NowNs() - start;
	return status;
}

static FILE *OpenOut(const RunOptions *opt, const char *name, const char *suffix, const char *mode)
{
	char path[4096];
	snprintf(path, sizeof(path), "%s/%s%s", opt->out, name, suffix);
	FILE *file = fopen(opt->tp_rank != 0u ? "/dev/null" : path, mode);
	if (file == 0)
		fprintf(stderr, "cannot write %s: %s\n", path, strerror(errno));
	return file;
}

static int32_t LoadPinnedRoutes(Session *s, const RunOptions *opt, const SparkTokenPrompt *prompt)
{
	char path[4096];
	struct stat st;
	s->pinned = 0;
	s->route_arena.used = 0u;
	if (opt->pin_routes == 0)
		return 0;
	snprintf(path, sizeof(path), "%s/%s.ref_a.routes", opt->pin_routes, prompt->name);
	FILE *file = fopen(path, "rb");
	if (file == 0 || fstat(fileno(file), &st) != 0 || st.st_size <= 0) {
		fprintf(stderr, "cannot read routes %s\n", path);
		if (file != 0)
			fclose(file);
		return 1;
	}
	const uint64_t bytes = (uint64_t)st.st_size;
	const uint64_t per_width = (uint64_t)s->layers * prompt->count * sizeof(uint16_t);
	s->pinned_width = per_width != 0u ? (uint32_t)(bytes / per_width) : 0u;
	s->pinned_positions = prompt->count;
	s->pinned = (uint16_t *)msr_arena_take(&s->route_arena, (size_t)bytes, 1u);
	const bool shape_ok = per_width != 0u && bytes % per_width == 0u &&
		s->pinned_width > 0u && s->pinned_width <= SPARK_ROUTE_MAX_TOP_K;
	if (!shape_ok || s->pinned == 0 || fread(s->pinned, 1u, (size_t)bytes, file) != (size_t)bytes) {
		fprintf(stderr, "routes %s: %" PRIu64 " bytes is not %u layers x %u positions x top-k uint16\n",
			path, bytes, s->layers, prompt->count);
		fclose(file);
		s->pinned = 0;
		return 1;
	}
	fclose(file);
	const uint64_t route_bytes = (uint64_t)s->layers * s->capacity *
		SPARK_ROUTE_MAX_TOP_K * sizeof(uint32_t);
	if (s->routes.host == 0 && SparkDeviceAllocate(&s->routes, SPARK_DEVICE_SPACE_SHARED_COHERENT,
		route_bytes, "pinned routes") != SPARK_STATUS_OK)
		return 1;
	printf("teacher %s: experts pinned from %s (top %u)\n", prompt->name, path, s->pinned_width);
	return 0;
}

#define _POSIX_C_SOURCE 200809L
#include "sparkpipe_pack_slice.h"
static bool SpNemIsNemotronConfig(const char *source_dir);
static int32_t SpPackNemotronRun(const char *s, const char *o, const char *n, uint32_t tp, int32_t rk);
#include "sparkpipe_pack_nemotron_sigma.h"
typedef struct SpStep5Rule
{
    const char *src_suffix;
    const char *dst_suffix;
    SpShardMode mode;
    bool cast_f32_to_bf16;
} SpStep5Rule;

static const SpStep5Rule kSpStep5LayerRules[] = {
    { "input_layernorm.weight", "attn_norm", SP_SHARD_REPLICATED, false },
    { "post_attention_layernorm.weight", "mlp_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.q_proj.weight", "attn.q_proj", SP_SHARD_ROW, false },
    { "self_attn.k_proj.weight", "attn.k_proj", SP_SHARD_GROUP_ROW, false },
    { "self_attn.v_proj.weight", "attn.v_proj", SP_SHARD_GROUP_ROW, false },
    { "self_attn.g_proj.weight", "attn.g_proj", SP_SHARD_ROW, false },
    { "self_attn.o_proj.weight", "attn.o_proj", SP_SHARD_COL, false },
    { "self_attn.q_norm.weight", "attn.q_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.k_norm.weight", "attn.k_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.ssmax_s", "attn.ssmax_s", SP_SHARD_ROW, false },
    { "self_attn.sparse_indexer_q.weight", "attn.indexer_q", SP_SHARD_GROUP_ROW, false },
    { "self_attn.sparse_indexer_q_norm.weight", "attn.indexer_q_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k.weight", "attn.indexer_k", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k_norm.weight", "attn.indexer_k_norm_w", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k_norm.bias", "attn.indexer_k_norm_b", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_z.weight", "attn.indexer_z", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_w.weight", "attn.indexer_w", SP_SHARD_GROUP_ROW, true },
    { "mlp.gate_proj.weight", "mlp.gate_proj", SP_SHARD_ROW, false },
    { "mlp.up_proj.weight", "mlp.up_proj", SP_SHARD_ROW, false },
    { "mlp.down_proj.weight", "mlp.down_proj", SP_SHARD_COL, false },
    { "moe.gate.weight", "moe.gate", SP_SHARD_REPLICATED, false },
    { "moe.router_bias", "moe.router_bias", SP_SHARD_REPLICATED, false },
    { "moe.gate_proj.weight", "moe.w1", SP_SHARD_AXIS0_3D, false },
    { "moe.gate_proj.weight_scale_inv", "moe.w1.scale", SP_SHARD_AXIS0_3D, false },
    { "moe.up_proj.weight", "moe.w3", SP_SHARD_AXIS0_3D, false },
    { "moe.up_proj.weight_scale_inv", "moe.w3.scale", SP_SHARD_AXIS0_3D, false },
    { "moe.down_proj.weight", "moe.w2", SP_SHARD_AXIS0_3D, false },
    { "moe.down_proj.weight_scale_inv", "moe.w2.scale", SP_SHARD_AXIS0_3D, false },
    { "share_expert.gate_proj.weight", "share.gate_proj", SP_SHARD_ROW, false },
    { "share_expert.up_proj.weight", "share.up_proj", SP_SHARD_ROW, false },
    { "share_expert.down_proj.weight", "share.down_proj", SP_SHARD_COL, false },
    { "enorm.weight", "mtp.enorm", SP_SHARD_REPLICATED, false },
    { "hnorm.weight", "mtp.hnorm", SP_SHARD_REPLICATED, false },
    { "eh_proj.weight", "mtp.eh_proj", SP_SHARD_REPLICATED, false },
    { "shared_head.norm.weight", "mtp.head_norm", SP_SHARD_REPLICATED, false },
    { "shared_head.output.weight", "mtp.head_output", SP_SHARD_ROW, false }
};

static const char *SpStepKindDtype(SpSrcDtype dtype)
{
    if (dtype == SP_DTYPE_F32) return "f32";
    if (dtype == SP_DTYPE_BF16) return "bf16";
    if (dtype == SP_DTYPE_F8_E4M3) return "fp8_e4m3";
    return "u8";
}


static bool SpStepMap(const char *src_name, char *dst_name, size_t dst_cap,
	SpShardMode *mode, bool *cast_bf16)
{
	*cast_bf16 = false;
	if (strcmp(src_name, "model.embed_tokens.weight") == 0) {
		(void)snprintf(dst_name, dst_cap, "embed");
		*mode = SP_SHARD_ROW;
		return true;
	}
	if (strcmp(src_name, "model.norm.weight") == 0) {
		(void)snprintf(dst_name, dst_cap, "head_norm");
		*mode = SP_SHARD_REPLICATED;
		return true;
	}
	if (strcmp(src_name, "lm_head.weight") == 0) {
		(void)snprintf(dst_name, dst_cap, "head");
		*mode = SP_SHARD_ROW;
		return true;
	}
	const size_t pfx = sizeof("model.layers.") - 1u;
	if (strncmp(src_name, "model.layers.", pfx) != 0)
		return false;
	char *endp = 0;
	const uint64_t layer = strtoull(src_name + pfx, &endp, 10);
	if (endp == src_name + pfx || *endp != '.')
		return false;
	const char *rest = endp + 1u;
	if (strncmp(rest, "transformer.", sizeof("transformer.") - 1u) == 0)
		rest += sizeof("transformer.") - 1u;
	for (size_t i = 0u; i < sizeof(kSpStep5LayerRules) / sizeof(kSpStep5LayerRules[0]); ++i)
		if (strcmp(rest, kSpStep5LayerRules[i].src_suffix) == 0) {
			(void)snprintf(dst_name, dst_cap, "layers.%" PRIu64 ".%s", layer, kSpStep5LayerRules[i].dst_suffix);
			*mode = kSpStep5LayerRules[i].mode;
			*cast_bf16 = kSpStep5LayerRules[i].cast_f32_to_bf16;
			return true;
		}
	return false;
}

typedef struct SpStepSliceReq {
	const char *name;
	SpSrcDtype dtype;
	bool cast_bf16;
	const uint32_t *shape;
	uint32_t ndim;
	const uint8_t *raw;
	size_t elem_count;
	size_t elem_width;
} SpStepSliceReq;

static bool SpStepSlice(SpRankWriter *w, const SpStepSliceReq *q)
{
	if (!q->cast_bf16 || q->dtype != SP_DTYPE_F32)
		return SpWriterAppendEntry(w, q->name, SpStepKindDtype(q->dtype),
			q->shape, q->ndim, q->raw, q->elem_count * q->elem_width, false, 0.0f);
	uint16_t *bf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, q->elem_count * sizeof(*bf), false);
	if (bf == 0)
		return false;
	for (size_t k = 0u; k < q->elem_count; ++k)
		bf[k] = SpToBf(SpLoadElementF32(q->raw, SP_DTYPE_F32, k));
	const bool ok = SpWriterAppendEntry(
		w, q->name, "bf16", q->shape, q->ndim, bf, q->elem_count * sizeof(*bf), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, bf);
	return ok;
}

static bool SpStepCols(SpRankWriter *writers, uint32_t tp, const SpTensorMeta *tm,
	const SpStepSliceReq *base)
{
	const bool bad = tp == 0u || tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX;
	if (bad || tm->shape[1] == 0u || tm->shape[1] > UINT32_MAX || (tm->shape[1] % tp) != 0u)
		return false;
	const uint32_t rows = (uint32_t)tm->shape[0], cols = (uint32_t)tm->shape[1], scols = cols / tp;
	const uint32_t out_shape[2] = { rows, scols };
	const size_t w = base->elem_width;
	uint8_t *buf = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, (size_t)rows * scols * w, false);
	bool ok = buf != 0;
	for (uint32_t r = 0u; ok && r < tp; ++r) {
		for (uint32_t row = 0u; row < rows; ++row)
			memcpy(buf + (size_t)row * scols * w,
				base->raw + ((size_t)row * cols + (size_t)r * scols) * w, (size_t)scols * w);
		SpStepSliceReq q = *base;
		q.shape = out_shape;
		q.ndim = 2u;
		q.raw = buf;
		q.elem_count = (size_t)rows * scols;
		ok = SpStepSlice(&writers[r], &q);
	}
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

static bool SpStepWrite(SpRankWriter *writers, uint32_t tp, const SpTensorMeta *tm,
	const uint8_t *raw, uint64_t total_elems)
{
	char dst_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SpShardMode mode = SP_SHARD_REPLICATED;
	bool cast_bf16 = false;
	uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
	if (strncmp(tm->name, "vision_model.", sizeof("vision_model.") - 1u) == 0 ||
		strncmp(tm->name, "vit_large_projector.", sizeof("vit_large_projector.") - 1u) == 0)
		return true;
	if (!SpStepMap(tm->name, dst_name, sizeof(dst_name), &mode, &cast_bf16)) {
		fprintf(stderr, "sparkpipe_pack: unmapped Step 5 tensor %s\n", tm->name);
		return false;
	}
	if (tp == 0u || tm->ndim == 0u || tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE || !SpTensorShapeSpan(tm, shape, 0))
		return false;
	SpStepSliceReq q = { dst_name, tm->dtype, cast_bf16, shape, tm->ndim, raw,
		(size_t)total_elems, SpSrcDtypeWidth(tm->dtype) };
	if (mode == SP_SHARD_COL && tp > 1u)
		return SpStepCols(writers, tp, tm, &q);
	const bool rep = tp <= 1u || mode == SP_SHARD_REPLICATED;
	uint32_t groups = (mode == SP_SHARD_GROUP_ROW && tp > 4u) ? 4u : tp;
	if (rep)
		groups = 1u;
	if ((tp % groups) != 0u || (shape[0] % groups) != 0u)
		return false;
	shape[0] /= groups;
	q.elem_count = (size_t)(total_elems / groups);
	for (uint32_t r = 0u; r < tp; ++r) {
		q.raw = raw + (size_t)(r / (tp / groups)) * q.elem_count * q.elem_width;
		if (!SpStepSlice(&writers[r], &q))
			return false;
	}
	return true;
}


typedef struct SpPackJob {
	const char *contract_path;
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	const char *codec_arg;
	uint32_t tp;
	SpCodec codec;
	SpContract contract;
	SpCheckpoint ckpt;
	SpRankWriter *writers;
} SpPackJob;

static void SpLoadTileFlt(const uint8_t *raw, SpSrcDtype dt, uint32_t full_cols,
	const uint32_t box[4], float *dst)
{
	const uint32_t r0 = box[0], sr = box[1], c0 = box[2], sc = box[3];
	for (uint32_t y = 0u; y < sr; ++y)
		for (uint32_t x = 0u; x < sc; ++x)
			dst[(size_t)y * sc + x] = SpLoadElementF32(
				raw, dt, (size_t)(r0 + y) * full_cols + (c0 + x));
}

static bool SpPackSharded(SpPackJob *j, const SpTensorMeta *tm, const uint8_t *raw,
	const uint32_t rc[2], SpShardMode mode)
{
	const uint32_t rows = rc[0], cols = rc[1];
	const uint32_t sr = mode == SP_SHARD_ROW ? rows / j->tp : rows;
	const uint32_t sc = mode == SP_SHARD_COL ? cols / j->tp : cols;
	float *buf = (float *)sp_pack_arena_take(&g_sp_core_ar, (size_t)sr * sc * sizeof(float), false);
	if (buf == 0)
		return false;
	bool ok = true;
	if (mode == SP_SHARD_REPLICATED)
		SpLoadTileFlt(raw, tm->dtype, cols, (const uint32_t[4]){ 0u, sr, 0u, sc }, buf);
	for (uint32_t r = 0u; ok && r < j->tp; ++r) {
		if (mode != SP_SHARD_REPLICATED) {
			const uint32_t r0 = mode == SP_SHARD_ROW ? r * sr : 0u;
			const uint32_t c0 = mode == SP_SHARD_COL ? r * sc : 0u;
			SpLoadTileFlt(raw, tm->dtype, cols, (const uint32_t[4]){ r0, sr, c0, sc }, buf);
		}
		const bool is_2d = mode != SP_SHARD_REPLICATED || tm->ndim == 2u;
		ok = SpPackTensorSlice(&j->writers[r], tm->name, buf, sr, sc, is_2d, j->codec);
	}
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

static bool SpPackTensor(SpPackJob *j, const SpTensorMeta *tm)
{
	const uint8_t *raw = j->ckpt.shards[tm->shard_index].base + tm->data_begin;
	uint64_t elems = 0u;
	uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u };
	if (!SpTensorShapeSpan(tm, sh, &elems))
		return false;
	if (j->contract.is_step5)
		return elems > 0u && SpStepWrite(j->writers, j->tp, tm, raw, elems);
	if (!SpIsFloatDtype(tm->dtype) || elems > (uint64_t)(SIZE_MAX / sizeof(float)))
		return false;
	if (tm->ndim != 2u && elems > UINT32_MAX)
		return false;
	const uint32_t rc[2] = { tm->ndim == 2u ? sh[0] : 1u, tm->ndim == 2u ? sh[1] : (uint32_t)elems };
	SpShardMode mode = SpClassifyShard(&j->contract, tm, j->tp);
	if ((mode == SP_SHARD_ROW && (rc[0] % j->tp) != 0u) ||
		(mode == SP_SHARD_COL && (rc[1] % j->tp) != 0u))
		mode = SP_SHARD_REPLICATED;
	return SpPackSharded(j, tm, raw, rc, mode);
}

static int32_t SpParsePackCli(int32_t argc, char **argv, SpPackJob *j)
{
	j->pack_name = "stagepack";
	j->tp = 1u;
	for (int32_t i = 0; i < argc; i += 2) {
		if (i + 1 >= argc)
			return 2;
		if (strcmp(argv[i], "--contract") == 0)
			j->contract_path = argv[i + 1];
		else if (strcmp(argv[i], "--source") == 0)
			j->source_dir = argv[i + 1];
		else if (strcmp(argv[i], "--out") == 0)
			j->out_dir = argv[i + 1];
		else if (strcmp(argv[i], "--codec") == 0)
			j->codec_arg = argv[i + 1];
		else if (strcmp(argv[i], "--name") == 0)
			j->pack_name = argv[i + 1];
		else if (strcmp(argv[i], "--tp") == 0) {
			if (!SpParseArgU32(argv[i + 1], &j->tp) || j->tp < 1u || j->tp > SP_MAX_TP_DEGREE)
				return 2;
		} else
			return 2;
	}
	return 0;
}

static bool SpOpenPackRanks(SpPackJob *j)
{
	j->writers = (SpRankWriter *)sp_pack_arena_take(
		&g_sp_core_ar, j->tp * sizeof(*j->writers), true);
	if (j->writers == 0)
		return false;
	for (uint32_t r = 0u; r < j->tp; ++r) {
		j->writers[r].rank = r;
		snprintf(j->writers[r].final_path, sizeof(j->writers[r].final_path),
			"%s/%s.tp%u.rank%02u.pack", j->out_dir, j->pack_name, j->tp, r);
		snprintf(j->writers[r].payload_path, sizeof(j->writers[r].payload_path),
			"%s.payload", j->writers[r].final_path);
		j->writers[r].payload_fp = fopen(j->writers[r].payload_path, "wb");
		if (j->writers[r].payload_fp == 0)
			return false;
	}
	return true;
}

static int32_t SpFinishPackJob(SpPackJob *j, bool ok)
{
	for (uint32_t r = 0u; j->writers != 0 && r < j->tp; ++r) {
		if (ok) {
			ok = SpWriterFinalize(&j->writers[r], &j->contract, j->tp, j->codec);
			if (ok)
				printf("WROTE %s tensors=%zu\n", j->writers[r].final_path, j->writers[r].entry_count);
		} else {
			SpWriterCleanupPayload(&j->writers[r]);
		}
		sp_writer_destroy(&j->writers[r]);
	}
	sp_pack_arena_put(&g_sp_core_ar, j->writers);
	sp_checkpoint_destroy(&j->ckpt);
	sp_contract_destroy(&j->contract);
	return ok ? 0 : 1;
}

static int32_t SpCmdPack(int32_t argc, char **argv)
{
	SpPackJob j;
	memset(&j, 0, sizeof(j));
	if (SpParsePackCli(argc, argv, &j) != 0)
		return 2;
	const bool dirs_ok = j.source_dir != 0 && j.out_dir != 0 && SpIsSafeName(j.pack_name);
	if (dirs_ok && SpNemIsNemotronConfig(j.source_dir))
		return SpPackNemotronRun(j.source_dir, j.out_dir, j.pack_name, j.tp, -1);
	if (dirs_ok && j.contract_path == 0 && SpNsigIsSourceDir(j.source_dir))
		return SpPackNemotronSigma(j.source_dir, j.out_dir, j.pack_name);
	if (!dirs_ok || j.contract_path == 0)
		return 2;
	if (!SpContractLoad(j.contract_path, &j.contract))
		return 1;
	j.codec = j.contract.has_default_codec ? j.contract.default_codec : SP_CODEC_BF16;
	if (j.codec_arg != 0 && !SpParseCodec(j.codec_arg, &j.codec)) {
		sp_contract_destroy(&j.contract);
		return 2;
	}
	bool ok = SpCheckpointLoad(j.source_dir, &j.ckpt) && SpMakeDirs(j.out_dir) && SpOpenPackRanks(&j);
	for (size_t ti = 0u; ok && ti < j.ckpt.tensor_count; ++ti)
		ok = SpPackTensor(&j, &j.ckpt.tensors[ti]);
	return SpFinishPackJob(&j, ok);
}

#include "sparkpipe_pack_dflash2.h"
#include "sparkpipe_pack_minimax_m3.h"
#include "sparkpipe_pack_nemotron.h"
#include "sparkpipe_pack_ergo_muse.h"
#include "sparkpipe_pack_raon1.h"
#include "sparkpipe_pack_inkling2.h"
#include "sparkpipe_pack_mistral4.h"
#include "sparkpipe_pack_ernie55.h"
#include "sparkpipe_pack_gigachat4.h"
#include "sparkpipe_pack_hy4_flash.h"
#include "sparkpipe_pack_beam.h"
#include "sparkpipe_pack_keye_vl.h"
#include "sparkpipe_pack_qwen4.h"
#include "sparkpipe_pack_gemma4.h"
#include "sparkpipe_pack_ling.h"

typedef struct SpSubCmd {
	const char *name;
	int32_t (*fn)(int32_t, char **);
} SpSubCmd;

static const SpSubCmd kSpSubCmds[] = {
	{ "inspect", SpCmdInspect }, { "verify", SpCmdVerify }, { "pack", SpCmdPack },
	{ "pack-ergo", SpCmdPackErgo }, { "pack-ergo-dspark", SpCmdErgoDspark },
	{ "pack-muse-spark", SpCmdPackMuseSpark }, { "pack-muse-spark-drafter", SpCmdMuseDrafter },
	{ "pack-minimax-m3", SpCmdPackMinimaxM3 },
	{ "pack-minimax-m3-dflash2", SpCmdPackMinimaxM3Dflash2 },
	{ "pack-dflash2", SpCmdPackDflash2 },
	{ "pack-qwen4", SpCmdPackQwen4 }, { "pack-qwen38", SpCmdPackQwen4 },
	{ "pack-gemma4", SpCmdPackGemma4 }, { "pack-ling", SpCmdPackLing },
	{ "pack-nemotron", SpCmdPackNemotron }, { "pack-nemotron-sigma", SpCmdPackNemotronSigma },
	{ "pack-raon1", SpCmdPackRaon1 }, { "pack-inkling2", SpCmdPackInkling2 },
	{ "pack-mistral4", SpCmdPackMistral4 }, { "pack-mistral4-dspark", SpCmdPackMistral4Dspark },
	{ "pack-ernie55", SpCmdPackErnie55 }, { "pack-ernie55-dspark", SpCmdPackErnie55Dspark },
	{ "pack-gigachat4", SpCmdPackGigaChat4 }, { "pack-gigachat4-mtp", SpCmdPackGigaChat4Mtp },
	{ "pack-hy4-flash", SpCmdPackHy4Flash }, { "pack-beam", SpCmdPackBeam },
	{ "pack-keye-vl", SpCmdPackKeyeVl },
};

int main(int argc, char **argv)
{
	if (argc < 2)
		return 2;
	for (size_t i = 0u; i < sizeof(kSpSubCmds) / sizeof(kSpSubCmds[0]); ++i)
		if (strcmp(argv[1], kSpSubCmds[i].name) == 0) {
			const int32_t rc = kSpSubCmds[i].fn((int32_t)argc - 2, argv + 2);
			sp_pack_arena_destroy(&g_sp_core_ar);
			return rc;
		}
	fprintf(stderr, "sparkpipe_pack: unknown subcommand '%s'\n", argv[1]);
	return 2;
}

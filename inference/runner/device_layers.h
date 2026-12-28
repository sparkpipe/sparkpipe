#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_H

#include <stdint.h>

#include "inference/runner/device_stage_model.h"
#include "sparkpipe/spark_weight_codec.h"

#define SPARK_DEVICE_GATED_DELTA_STATE_POOL 0u
#define SPARK_DEVICE_GATED_DELTA_WINDOW_POOL 1u
#define SPARK_DEVICE_GATED_DELTA_POOLS 2u
#define SPARK_LATENT_GATE_HEAD 1u
#define SPARK_LATENT_GATE_ELEMENT 2u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SparkDeviceGatedDeltaShape
{
	uint32_t key_heads, value_heads, key_dimension, value_dimension, conv_taps;
	float epsilon;
	uint32_t sigmoid_gate;
} SparkDeviceGatedDeltaShape;

typedef struct SparkDeviceGatedDeltaWeights
{
	SparkDeviceWeight mix, gates;
	SparkTensor conv, log_scale, bias, norm;
	SparkDeviceWeight out;
} SparkDeviceGatedDeltaWeights;

typedef struct SparkDeviceGatedDeltaScratch
{
	SparkTensor mix, gates, delta, core, gated, keep, snapshots;
} SparkDeviceGatedDeltaScratch;

typedef struct SparkDeviceChannelDeltaShape
{
	uint32_t heads, dimension, conv_taps, low_rank;
	float epsilon, l2_epsilon, minimum_log_decay;
	uint32_t beta_mode, norm_f32, norm_round, conv_f32, gate_full_rank;
	float prenorm_epsilon;
	uint32_t conv_swish_once, norm_round_once, output_f32;
} SparkDeviceChannelDeltaShape;

typedef struct SparkDeviceChannelDeltaWeights
{
	SparkDeviceWeight qkv, beta, decay_down, decay, gate_down, gate;
	SparkTensor conv, log_scale, bias, norm;
	SparkDeviceWeight out;
} SparkDeviceChannelDeltaWeights;

typedef struct SparkDeviceChannelDeltaScratch
{
	SparkTensor qkv, beta, low, decay, gate, delta, core, gated, keep;
} SparkDeviceChannelDeltaScratch;

typedef struct SparkDeviceLatentAttentionShape
{
	uint32_t heads, nope, rope, latent, value_dimension;
	double rope_theta;
	float epsilon, scale;
	uint32_t head_gate, query_lora, norm_bf16, query_norm_once, sinks;
	const char *tensor_prefix;
	uint32_t query_concat, query_gate;
	float rope_factor, rope_beta_fast, rope_beta_slow;
	uint32_t rope_original, rope_unrotated, gate_unrounded, rope_half, rope_rounding, window, differential;
	uint32_t norm_a_name, gate_query_lora;
} SparkDeviceLatentAttentionShape;

typedef struct SparkDeviceLatentAttentionRope
{
	SparkHeadRopeParams query, key;
} SparkDeviceLatentAttentionRope;

typedef struct SparkDeviceLatentAttentionWeights
{
	SparkDeviceWeight query_down;
	SparkTensor query_norm, sinks;
	SparkDeviceWeight query, kv;
	SparkTensor kv_norm, key_up, value_up;
	SparkDeviceWeight gate, out, lambda;
	SparkTensor query_pos_scale, query_pos_bias;
} SparkDeviceLatentAttentionWeights;

typedef struct SparkDeviceLatentAttentionScratch
{
	SparkTensor query_lora, query, kv, gate, packed, records, latent, value, lambda, differential;
} SparkDeviceLatentAttentionScratch;

typedef SparkStatus (*SparkDeviceLatentSelect)(void *context, SparkDeviceQueue *queue, SparkTensor query_input,
	uint32_t query_input_stride);

typedef struct SparkDeviceLatentSelection
{
	SparkDeviceLatentSelect select;
	void *context;
	uint32_t sparse;
	SparkTensor selected;
	uint32_t topk, key_ratio;
} SparkDeviceLatentSelection;

typedef struct SparkDeviceAttentionShape
{
	uint32_t heads, kv_heads, head_dimension, rope_dimension;
	double rope_theta;
	float epsilon, scale;
	uint32_t output_gate, gate_projection, key_is_value, value_norm, qk_weightless, qk_plain;
	float query_multiply;
	uint32_t value_dimension;
	float value_scale;
	uint32_t sinks, window, rope_pairs, rope_rounding;
	float rope_scale, yarn_factor, yarn_original, yarn_beta_fast, yarn_beta_slow;
	uint32_t head_gate, norm_round_first;
	const char *tensor_prefix;
	uint32_t output_f32;
} SparkDeviceAttentionShape;

typedef struct SparkDeviceAttentionRope
{
	SparkHeadRopeParams query, key, value;
} SparkDeviceAttentionRope;

typedef struct SparkDeviceAttentionWeights
{
	SparkDeviceWeight qkv, gate, out;
	SparkTensor q_norm, k_norm, sinks, gate_bias;
} SparkDeviceAttentionWeights;

typedef struct SparkDeviceAttentionScratch
{
	SparkTensor qkv, query, key, value, records, gate, gated, qkv_local, qkv_gathered;
} SparkDeviceAttentionScratch;

typedef struct SparkDeviceAttentionSelection
{
	SparkTensor selected;
	uint32_t topk, key_ratio;
} SparkDeviceAttentionSelection;

typedef struct SparkDeviceFfnWeights
{
	SparkDeviceWeight gate_up, down;
} SparkDeviceFfnWeights;

typedef struct SparkDeviceExpertsShape
{
	uint32_t experts, top_k, intermediate, activation;
	float epsilon, routed_scale;
	uint32_t round_logits, groups, topk_groups;
	float limit;
	const char *router;
	uint32_t tensor_parallel, weight_after_down, output_f32;
} SparkDeviceExpertsShape;

typedef struct SparkDeviceExpertMatrix
{
	uint32_t codec, scale_group;
	SparkTensor values, scale, global;
} SparkDeviceExpertMatrix;

typedef struct SparkDeviceExpertsWeights
{
	SparkTensor router, router_scale, expert_scale, bias, input_norm;
	SparkDeviceExpertMatrix gate, up, down;
} SparkDeviceExpertsWeights;

typedef struct SparkDeviceExpertsScratch
{
	SparkTensor routed, logits, experts, weights, normed, gate_up, act, out, sorted;
} SparkDeviceExpertsScratch;

typedef struct SparkDeviceLowRankGateWeights
{
	SparkDeviceWeight down, up;
} SparkDeviceLowRankGateWeights;

typedef struct SparkDeviceLowRankGateScratch
{
	SparkTensor bottleneck, gate;
} SparkDeviceLowRankGateScratch;

typedef struct SparkDeviceRoutedFfnShape
{
	uint32_t experts, top_k, intermediate, activation, weighted;
	float limit, up_limit;
	uint32_t width;
} SparkDeviceRoutedFfnShape;

typedef struct SparkDeviceRoutedPoly
{
	SparkTensor params;
	float clamp, bias_clamp, scale, epsilon;
} SparkDeviceRoutedPoly;

typedef struct SparkDeviceFfnScratch
{
	SparkTensor gate_up, act;
} SparkDeviceFfnScratch;

typedef struct SparkLayerCall
{
	SparkDeviceQueue *queue;
	const void *shape, *weights, *scratch, *rope, *extra;
	const SparkDeviceStepTensors *step;
	const SparkDeviceKeepTensors *keep;
	const SparkStageRunnerDeviceWeights *pack;
	const SparkDeviceExpertMatrix *mat[3];
	const SparkTensor *opt[4];
	const char *str[2];
	void *out;
	SparkTensor t[3];
	uint32_t u[5];
	float f[2];
} SparkLayerCall;

SparkStatus SparkDeviceLayerDispatch(uint32_t id, SparkDeviceStage *st, const SparkLayerCall *c);
void SparkDeviceLatentRopeInit(const SparkDeviceLatentAttentionShape *shape, uint32_t local_heads,
	SparkDeviceLatentAttentionRope *rope);
void SparkDeviceLatentAttentionParams(const SparkDeviceStage *stage, const SparkDeviceLatentAttentionShape *shape,
	uint32_t rows, SparkAttentionParams *attention);
void SparkDeviceAttentionRopePrepare(const SparkDeviceAttentionShape *shape, SparkDeviceAttentionRope *rope);
uint64_t SparkDeviceExpertsScratchBytes(const SparkDeviceStage *stage, const SparkDeviceExpertsShape *shape,
	uint32_t part);
SparkStatus SparkDeviceExpertsBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const SparkDeviceExpertsShape *shape, SparkDeviceExpertsWeights *bound);
SparkStatus SparkDeviceSigmoidExpertsBind(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer, const SparkDeviceExpertsShape *shape, SparkDeviceExpertsWeights *bound);

#define SparkDeviceLatentAttentionRopePrepare SparkDeviceLatentRopeInit
#define SparkDeviceLatentAttentionSlot(s) ((s)->latent + (s)->rope)
#define SparkDeviceGatedDeltaQk(s) ((s)->key_heads * (s)->key_dimension)
#define SparkDeviceGatedDeltaValues(s) ((s)->value_heads * (s)->value_dimension)
#define SparkDeviceGatedDeltaChannels(s) (2u * SparkDeviceGatedDeltaQk(s) + SparkDeviceGatedDeltaValues(s))
#define SparkDeviceGatedDeltaMix(s) (SparkDeviceGatedDeltaChannels(s) + SparkDeviceGatedDeltaValues(s))
#define SparkDeviceGatedDeltaGates(s) (2u * (s)->value_heads)
#define SparkDeviceGatedDeltaStateBytes(s) (4ULL * (s)->value_heads * (s)->key_dimension * (s)->value_dimension)
#define SparkDeviceGatedDeltaWindowBytes(s) (2ULL * SparkDeviceGatedDeltaChannels(s) * (s)->conv_taps)
#define SparkDeviceGatedDeltaKeepBytes(s, r, l) \
	(2ULL * (l) * (r) * (SparkDeviceGatedDeltaMix(s) + SparkDeviceGatedDeltaGates(s)))
#define SparkDeviceGatedDeltaSnapshotBytes(s) (SPARK_DELTA_SNAPSHOT_MAX * SparkDeviceGatedDeltaStateBytes(s))

#define SparkDeviceChannelDeltaWidth(s) ((s)->heads * (s)->dimension)
#define SparkDeviceChannelDeltaStateBytes(s) (4ULL * (s)->heads * (s)->dimension * (s)->dimension)
#define SparkDeviceChannelDeltaWindowBytes(s) (6ULL * SparkDeviceChannelDeltaWidth(s) * (s)->conv_taps)
#define SparkDeviceChannelDeltaKeepBytes(s, r, l) \
	(2ULL * (l) * (r) * (4u * SparkDeviceChannelDeltaWidth(s) + (s)->heads))

#define SparkDeviceAttentionValDim(s) ((s)->value_dimension ? (s)->value_dimension : (s)->head_dimension)
#define SparkDeviceAttentionQueryWidth(s) ((s)->heads * (s)->head_dimension)
#define SparkDeviceAttentionKvWidth(s) ((s)->kv_heads * (s)->head_dimension)
#define SparkDeviceAttentionValueWidth(s) ((s)->kv_heads * SparkDeviceAttentionValDim(s))
#define SparkDeviceAttentionOutputWidth(s) ((s)->heads * SparkDeviceAttentionValDim(s))
#define SparkDeviceAttentionKeyOff(s) \
	(((s)->output_gate && !(s)->gate_projection ? 2u : 1u) * SparkDeviceAttentionQueryWidth(s))
#define SparkDeviceAttentionFusedWidth(s) \
	(SparkDeviceAttentionKeyOff(s) + SparkDeviceAttentionKvWidth(s) \
		+ ((s)->key_is_value ? 0u : SparkDeviceAttentionValueWidth(s)))
#define SparkDeviceAttentionHeadGateRows(s, d) (((s)->heads / (d)) + (((s)->heads / (d)) & 1u))

#define SPARK_LC(id, st, q, ...) SparkDeviceLayerDispatch(id, st, &(const SparkLayerCall){(q), __VA_ARGS__})
#define SPARK_LS(id, st, q, sh, w, sc, tn, u0, ...) \
	SPARK_LC(id, st, q, sh, w, sc, .step = tn, .u = {u0}, .t = {__VA_ARGS__})
#define SPARK_LR(id, st, q, sh, rp, tn, w, kl, sc, ex, ...) \
	SPARK_LC(id, st, q, sh, w, sc, rp, ex, tn, .u = {kl}, .t = {__VA_ARGS__})
#define SPARK_LK(id, st, q, sh, kp, w, rl, sc) SPARK_LC(id, st, q, sh, w, sc, .keep = kp, .u = {rl})
#define SPARK_LB(id, st, pw, ly, sh, bd) SPARK_LC(id, st, 0, sh, .pack = pw, .u = {ly}, .out = bd)
#define SPARK_LG(f32, st, q, ff, ac, lm, ul, tn, w, sc, nm, out) \
	SPARK_LC(12, st, q, 0, w, sc, .step = tn, .u = {ff, ac, f32}, .f = {lm, ul}, .t = {nm, out})
#define SPARK_LM(id, qd, st, q, sh, rw, g, up, dn, py, sc, in) \
	SPARK_LC(id, st, q, sh, 0, sc, 0, py, .mat = {g, up, dn}, .u = {rw, qd}, .t = {in})

#define SparkDeviceGatedDelta(st, q, sh, tn, w, rl, sc, nm, out) SPARK_LS(0, st, q, sh, w, sc, tn, rl, nm, out)
#define SparkDeviceGatedDeltaKeep(st, q, sh, kp, w, rl, sc) SPARK_LK(1, st, q, sh, kp, w, rl, sc)
#define SparkDeviceChannelDelta(st, q, sh, tn, w, rl, sc, nm, out) SPARK_LS(2, st, q, sh, w, sc, tn, rl, nm, out)
#define SparkDeviceChannelDeltaKeep(st, q, sh, kp, w, rl, sc) SPARK_LK(3, st, q, sh, kp, w, rl, sc)
#define SparkDeviceLatentAttentionProject(st, q, sh, rp, tn, w, kl, sc, nm) \
	SPARK_LR(4, st, q, sh, rp, tn, w, kl, sc, 0, nm)
#define SparkDeviceLatentAttentionAttend(st, q, sh, tn, w, kl, sc, fr, rw) \
	SPARK_LC(5, st, q, sh, w, sc, .step = tn, .u = {kl, fr, rw})
#define SparkDeviceLatentAttentionAttendSelected(st, q, sh, tn, w, kl, sc, sl, pt, fr, rw) \
	SPARK_LC(6, st, q, sh, w, sc, 0, sl, tn, .t = {pt}, .u = {kl, fr, rw})
#define SparkDeviceLatentAttentionOutput(st, q, sh, tn, w, sc, out) \
	SPARK_LC(7, st, q, sh, w, sc, .step = tn, .t = {out})
#define SparkDeviceLatentAttention(st, q, sh, rp, tn, w, kl, sc, nm, out) \
	SPARK_LR(8, st, q, sh, rp, tn, w, kl, sc, 0, nm, out)
#define SparkDeviceLatentAttentionSelected(st, q, sh, rp, tn, w, kl, sc, sl, nm, out) \
	SPARK_LR(8, st, q, sh, rp, tn, w, kl, sc, sl, nm, out)
#define SparkDeviceAttention(st, q, sh, rp, tn, w, kl, sc, nm, out) \
	SPARK_LR(9, st, q, sh, rp, tn, w, kl, sc, 0, nm, out)
#define SparkDeviceAttentionSelected(st, q, sh, rp, tn, w, kl, sc, sl, nm, out) \
	SPARK_LR(10, st, q, sh, rp, tn, w, kl, sc, sl, nm, out)
#define SparkDeviceFfnBindNamed(st, pw, ly, gu, dn, ff, bd) \
	SPARK_LC(11, st, 0, .pack = pw, .str = {gu, dn}, .u = {ly, ff}, .out = bd)
#define SparkDeviceFfnBind(st, pw, ly, ff, bd) SparkDeviceFfnBindNamed(st, pw, ly, "ffn_gate_up", "ffn_down", ff, bd)
#define SparkDeviceGatedFfn(st, q, ff, ac, lm, tn, w, sc, nm, out) \
	SPARK_LG(0, st, q, ff, ac, lm, 0.0f, tn, w, sc, nm, out)
#define SparkDeviceGatedFfnLimits(st, q, ff, ac, lm, ul, tn, w, sc, nm, out) \
	SPARK_LG(0, st, q, ff, ac, lm, ul, tn, w, sc, nm, out)
#define SparkDeviceGatedFfnF32(st, q, ff, ac, lm, tn, w, sc, nm, out) \
	SPARK_LG(1, st, q, ff, ac, lm, 0.0f, tn, w, sc, nm, out)
#define SparkDeviceExperts(st, q, sh, tn, ly, w, sc, out) SPARK_LS(13, st, q, sh, w, sc, tn, ly, out)
#define SparkDeviceRoutedFfn(st, q, sh, rw, g, up, dn, sc, in) SPARK_LM(14, 0, st, q, sh, rw, g, up, dn, 0, sc, in)
#define SparkDeviceRoutedFfnPoly(st, q, sh, rw, g, up, dn, py, sc, in) \
	SPARK_LM(15, 0, st, q, sh, rw, g, up, dn, py, sc, in)
#define SparkDeviceRoutedFfnQdq(st, q, sh, rw, g, up, dn, sc, in) SPARK_LM(14, 1, st, q, sh, rw, g, up, dn, 0, sc, in)
#define SparkDeviceSigmoidExperts(st, q, sh, tn, ly, w, sc, nm, shd, out) \
	SPARK_LS(16, st, q, sh, w, sc, tn, ly, nm, shd, out)
#define SparkDeviceBranchNorm(st, q, tn, f1, f2, w1, w2, ow, sc) \
	SPARK_LC(17, st, q, .step = tn, .opt = {f2, w1, w2, sc}, .t = {f1, ow})
#define SparkDeviceResidualNorm(st, q, tn, ad, w, nm) SPARK_LC(18, st, q, .step = tn, .opt = {ad}, .t = {w, nm})
#define SparkDeviceLinear(st, q, x, xs, w, y, ys, rw, id, od) \
	SPARK_LC(19, st, q, .t = {x, w, y}, .u = {xs, ys, rw, id, od})
#define SparkDeviceLowRankGateBind(st, pw, ly, pf, rk, bd) \
	SPARK_LC(20, st, 0, .pack = pw, .str = {pf}, .u = {ly, rk}, .out = bd)
#define SparkDeviceLowRankGate(st, q, rw, rk, w, sc, v) SPARK_LC(21, st, q, 0, w, sc, .u = {rw, rk}, .t = {v})
#define SparkDeviceLinearWeight(st, q, x, xs, w, y, ys, rw, id, od) \
	SPARK_LC(22, st, q, 0, w, .t = {x, y}, .u = {xs, ys, rw, id, od})
#define SparkDeviceGatedDeltaBind(st, pw, ly, sh, bd) SPARK_LB(23, st, pw, ly, sh, bd)
#define SparkDeviceChannelDeltaBind(st, pw, ly, sh, bd) SPARK_LB(24, st, pw, ly, sh, bd)
#define SparkDeviceLatentAttentionBind(st, pw, ly, sh, bd) SPARK_LB(25, st, pw, ly, sh, bd)
#define SparkDeviceAttentionBind(st, pw, ly, sh, bd) SPARK_LB(26, st, pw, ly, sh, bd)

#ifdef __cplusplus
}
#endif

#endif

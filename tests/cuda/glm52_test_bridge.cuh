#pragma once

#include <numeric>
#include "model-families/glm52/source/glm52_stage.h"
#include "tests/cuda/test_family_geometries.cuh"
#include "tests/cuda/legacy_cpp_shims.cuh"

struct GlmDefaults
{
	static constexpr uint32_t kQueryGate = 0u;
	static constexpr bool kQueryConcat = false;
	static constexpr uint32_t kNormGateRank = 0u;
	static constexpr uint32_t kExpertGroups = 1u;
	static constexpr uint32_t kTopGroups = 1u;
	static constexpr float kRopeFactor = 1.0f;
	static constexpr float kRopeBetaFast = 0.0f;
	static constexpr float kRopeBetaSlow = 0.0f;
	static constexpr uint32_t kRopeOriginalPositions = 0u;
};

template<uint32_t LINEAR_CODEC, uint32_t EXPERT_CODEC>
struct Glm52Dimensions : GlmDefaults
{
	static constexpr uint32_t kLinearCodec = LINEAR_CODEC;
	static constexpr uint32_t kExpertCodec = EXPERT_CODEC;
	static constexpr uint32_t kHidden = SPARK_GLM52_MODEL_HIDDEN_DIMENSION;
	static constexpr uint32_t kLayers = SPARK_GLM52_MODEL_LAYER_COUNT;
	static constexpr uint32_t kFirstRouted = SPARK_GLM52_MODEL_FIRST_ROUTED_LAYER;
	static constexpr uint32_t kVocab = SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT;
	static constexpr uint32_t kHeads = SPARK_GLM52_MODEL_HEAD_COUNT;
	static constexpr uint32_t kLatent = SPARK_GLM52_MODEL_LATENT_DIMENSION;
	static constexpr uint32_t kRope = SPARK_GLM52_MODEL_ROPE_DIMENSION;
	static constexpr uint32_t kNope = SPARK_GLM52_MODEL_QK_NOPE_HEAD_DIMENSION;
	static constexpr uint32_t kValue = SPARK_GLM52_MODEL_VALUE_HEAD_DIMENSION;
	static constexpr uint32_t kQueryA = SPARK_GLM52_MODEL_QUERY_A_DIMENSION;
	static constexpr uint32_t kSelected = SPARK_GLM52_MODEL_DSA_SELECTED_TOKEN_COUNT;
	static constexpr uint32_t kMaxPositions = SPARK_GLM52_MODEL_MAXIMUM_CONTEXT_TOKENS;
	static constexpr uint32_t kIndexHeads = SPARK_GLM52_MODEL_DSA_INDEX_HEAD_COUNT;
	static constexpr uint32_t kIndexDim = SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION;
	static constexpr uint32_t kExperts = SPARK_GLM52_MODEL_MOE_EXPERT_COUNT;
	static constexpr uint32_t kTopK = SPARK_GLM52_MODEL_MOE_TOP_K;
	static constexpr uint32_t kExpertInter = SPARK_GLM52_MODEL_MOE_INTERMEDIATE_DIMENSION;
	static constexpr uint32_t kDenseInter = SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION;
	static constexpr float kRmsEpsilon = SPARK_GLM52_MODEL_RMS_NORM_EPSILON;
	static constexpr bool kNormRoundFirst = true;
	static constexpr float kIndexEpsilon = SPARK_GLM52_MODEL_DSA_INDEX_NORM_EPSILON;
	static constexpr float kIndexScale = SPARK_GLM52_MODEL_DSA_INDEX_SOFTMAX_SCALE;
	static constexpr float kRopeTheta = SPARK_GLM52_MODEL_ROPE_THETA;
	static constexpr float kQkScale = SPARK_GLM52_MODEL_QK_SCALE;
	static constexpr float kRoutedScale = SPARK_GLM52_MODEL_MOE_ROUTED_SCALING_FACTOR;
	static uint32_t FullIndexer(uint32_t layer) { return SparkGlm52StagePackLayerHasFullIndexer(layer); }
	static const SparkGlm52StagePackGeometry *PackGeometry(void) { return SparkGlm52StagePackGeometryGlm52(); }
	static constexpr LmRopePairing kIndexPairing = LM_ROPE_INTERLEAVED;
	static constexpr bool kRopeRoundedTerms = true;
};

#ifdef GLM53_FULL_LINEAR_CODEC
struct Glm53FullGeometry : Glm52Dimensions<GLM53_FULL_LINEAR_CODEC, GLM53_FULL_EXPERT_CODEC>
{
	static constexpr uint32_t kTpDegree = SPARK_GLM53_FULL_TP16_STAGE_TP_DEGREE;
	static constexpr uint32_t kIndexLayers = SPARK_GLM53_FULL_TP16_STAGE_INDEX_LAYERS;
	static const char *Tag(void) { return "sparkpipe_glm53_full"; }
	static const char *ReportTag(void) { return "GLM53-FULL-STATE"; }
	static const char *WeightdModel(void) { return "glm52_stage"; }
	static const char *Revision(void) { return GLM53_FULL_MODEL_REVISION; }
	static const char *Contract(void) { return GLM53_FULL_CONTRACT_SHA256; }
};
#endif

#ifdef SPARKPIPE_SPARK_AXK2_TP16_STAGE_MODEL_H
static inline uint32_t TestAxk2HasIndexer(uint32_t layer) { return layer < SPARK_AXK2_TP16_STAGE_LAYERS ? 1u : 0u; }
struct Axk2Geometry : GlmDefaults
{
	static constexpr uint32_t kTpDegree = SPARK_AXK2_TP16_STAGE_TP_DEGREE;
	static constexpr uint32_t kIndexLayers = SPARK_AXK2_TP16_STAGE_INDEX_LAYERS;
	static constexpr uint32_t kHidden = Axk2Dimensions::kHidden;
	static constexpr uint32_t kLayers = Axk2Dimensions::kLayers;
	static constexpr uint32_t kFirstRouted = Axk2Dimensions::kFirstRouted;
	static constexpr uint32_t kVocab = Axk2Dimensions::kVocab;
	static constexpr uint32_t kHeads = Axk2Dimensions::kHeads;
	static constexpr uint32_t kLatent = Axk2Dimensions::kLatent;
	static constexpr uint32_t kRope = Axk2Dimensions::kRope;
	static constexpr uint32_t kNope = Axk2Dimensions::kNope;
	static constexpr uint32_t kValue = Axk2Dimensions::kValue;
	static constexpr uint32_t kQueryA = Axk2Dimensions::kQueryA;
	static constexpr uint32_t kSelected = Axk2Dimensions::kSelected;
	static constexpr uint32_t kMaxPositions = 262144u;
	static constexpr uint32_t kIndexHeads = 64u;
	static constexpr uint32_t kIndexDim = SPARK_AXK2_TP16_STAGE_INDEX_DIM;
	static constexpr uint32_t kExperts = Axk2Dimensions::kExperts;
	static constexpr uint32_t kTopK = Axk2Dimensions::kTopK;
	static constexpr uint32_t kExpertInter = Axk2Dimensions::kExpertInter;
	static constexpr uint32_t kDenseInter = Axk2Dimensions::kDenseInter;
	static constexpr float kRmsEpsilon = Axk2Dimensions::kRmsEpsilon;
	static constexpr bool kNormRoundFirst = Axk2Dimensions::kNormRoundFirst;
	static constexpr bool kRopeRoundedTerms = Axk2Dimensions::kRopeRoundedTerms;
	static constexpr float kIndexEpsilon = 1e-06f;
	static constexpr float kIndexScale = 0.0883883476f;
	static constexpr float kRopeTheta = Axk2Dimensions::kRopeTheta;
	static constexpr float kQkScale = Axk2Dimensions::kQkScale;
	static constexpr float kRoutedScale = Axk2Dimensions::kRoutedScale;
	static constexpr uint32_t kQueryGate = Axk2Dimensions::kQueryGate;
	static constexpr bool kQueryConcat = Axk2Dimensions::kQueryConcat;
	static constexpr uint32_t kNormGateRank = Axk2Dimensions::kNormGateRank;
	static constexpr LmRopePairing kIndexPairing = LM_ROPE_HALF_SPLIT;
	static constexpr uint32_t kExpertGroups = Axk2Dimensions::kExpertGroups;
	static constexpr uint32_t kTopGroups = Axk2Dimensions::kTopGroups;
	static constexpr float kRopeFactor = Axk2Dimensions::kRopeFactor;
	static constexpr float kRopeBetaFast = Axk2Dimensions::kRopeBetaFast;
	static constexpr float kRopeBetaSlow = Axk2Dimensions::kRopeBetaSlow;
	static constexpr uint32_t kRopeOriginalPositions = Axk2Dimensions::kRopeOriginalPositions;
	static uint32_t FullIndexer(uint32_t layer) { return TestAxk2HasIndexer(layer); }
	static const SparkGlm52StagePackGeometry *PackGeometry(void)
	{
		static const SparkGlm52StagePackGeometry g = { kLayers, kFirstRouted, kHidden, kVocab, kHeads, kQueryA, 2u * kQueryA, kNope + kRope + kQueryGate, kNope, kValue, kLatent, kRope, kIndexHeads, kIndexDim, kDenseInter, kExpertInter, kExperts, kNormGateRank, TestAxk2HasIndexer };
		return &g;
	}
	static const char *Tag(void) { return "sparkpipe_axk2"; }
	static const char *ReportTag(void) { return "AXK2-STATE"; }
	static const char *WeightdModel(void) { return "axk2_stage"; }
	static const char *Revision(void) { return AXK2_MODEL_REVISION; }
	static const char *Contract(void) { return AXK2_CONTRACT_SHA256; }
	static constexpr uint32_t kExpertCodec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	static constexpr uint32_t kLinearCodec = SPARK_WEIGHT_CODEC_FP8_E4M3;
};
#endif

template<class G>
struct GlmShape : G
{
	static constexpr uint32_t kSlot = G::kLatent + G::kRope;
	static constexpr uint32_t kSlotBytes = kSlot * 2u;
	static constexpr uint32_t kIndexQuery = G::kIndexHeads * G::kIndexDim;
	static constexpr uint32_t kGatherWidth = G::kQueryA + kSlot;
	static constexpr uint64_t kUnitBytes = (uint64_t)G::kHidden * 2u;
	static constexpr uint32_t kSlotAlign = (uint32_t)(kSlotBytes / std::gcd(kUnitBytes, (uint64_t)kSlotBytes));
	static constexpr uint32_t kPartialFloats = G::kLatent + 2u;
	static constexpr uint32_t kQueryHead = G::kNope + G::kRope + G::kQueryGate;
	static constexpr uint32_t kQueryInput = G::kQueryConcat ? 2u * G::kQueryA : G::kQueryA;
	static constexpr uint32_t kMlpScratchInter = G::kTopK * G::kExpertInter > G::kDenseInter ? G::kTopK * G::kExpertInter : G::kDenseInter;
	static constexpr bool kRopeTable = G::kRopeFactor > 1.0f;
};

template<class S>
struct GlmKv
{
	static constexpr uint32_t kSlotBytes = S::kSlotBytes;
	static constexpr uint32_t kPageSlots = GLM_PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = S::kSlotBytes * GLM_PAGE_SLOTS * S::kLayers;
	static constexpr bool kGrows = true;
};

template<class S>
using GlmIndexKv = LmKvLatent<16u, S::kIndexDim, 0u, GLM_PAGE_SLOTS>;

template<class S>
static constexpr bool GlmLinearScaled = LmWeightCodec<S::kLinearCodec>::kScaleEncoding != LM_SCALE_ENCODING_NONE;
template<class S>
static constexpr bool GlmExpertScaled = LmWeightCodec<S::kExpertCodec>::kScaleEncoding != LM_SCALE_ENCODING_NONE;

template<class G>
struct GlmModel
{
	using S = GlmShape<G>;
	using State = GlmState;
	using Frame = GlmFrame;

	static const GlmConfig *Config(void)
	{
		static const GlmConfig cfg = {
			G::kTpDegree, G::kIndexLayers, G::kLinearCodec, G::kExpertCodec,
			G::kHidden, G::kLayers, G::kFirstRouted, G::kVocab, G::kHeads, G::kLatent, G::kRope, G::kNope, G::kValue, G::kQueryA, G::kSelected, G::kMaxPositions,
			G::kIndexHeads, G::kIndexDim, G::kExperts, G::kTopK, G::kExpertInter, G::kDenseInter,
			G::kQueryGate, G::kQueryConcat ? 1u : 0u, G::kNormGateRank, G::kExpertGroups, G::kTopGroups, G::kRopeOriginalPositions,
			G::kNormRoundFirst ? 1u : 0u, G::kRopeRoundedTerms ? 1u : 0u, G::kIndexPairing,
			G::kRmsEpsilon, G::kIndexEpsilon, G::kIndexScale, G::kRopeTheta, G::kQkScale, G::kRoutedScale, G::kRopeFactor, G::kRopeBetaFast, G::kRopeBetaSlow,
			G::FullIndexer, G::PackGeometry, G::Tag(), G::ReportTag(), G::WeightdModel(), G::Revision(), G::Contract()
		};
		return &cfg;
	}

	struct Schedule
	{
		static SparkStatus Begin(State *s, const SparkStageRunnerStep *step, void *q, Frame *f) { return GlmStepBegin(s, step, f, q); }
		static SparkStatus Wave(State *s, Frame &f, uint32_t *more) { return GlmStepWave(s, &f, f.stream, more); }
		static SparkStatus Layer(State *s, Frame &f, uint32_t layer) { return GlmStepLayer(s, &f, layer, f.stream); }
		static SparkStatus WaveEnd(State *s, Frame &f) { return GlmStepWaveEnd(s, &f, f.stream); }
		static SparkStatus End(State *s, Frame &f, SparkStatus st) { return GlmStepEnd(s, &f, st, f.stream); }
	};

	static const SparkStageRunnerModelInterface *Interface(void)
	{
		static SparkStageRunnerModelInterface iface;
		static int init = 0;
		if ( !init ) { GlmFillInterface(&iface, Config(), 0); init = 1; }
		return &iface;
	}

	static SparkStatus Size(State *s) { GlmInitSpec(s, Config()); return GlmSize(s); }
	static SparkStatus Allocate(State *s) { GlmInitSpec(s, Config()); return SparkGpuStageAllocate(&s->spec, s); }
	static SparkStatus AttachKv(State *s, const SparkStageRunnerKv *kv) { GlmInitSpec(s, Config()); return GlmAttachKv(s, kv); }
	static SparkStatus Step(State *s, const SparkStageRunnerStep *step, void *stream) { return GlmStep(s, step, stream); }
	static SparkStatus KeepRows(State *s, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream) { return GlmKeepRows(s, step, kept, stream); }
	static SparkStatus TapPlan(State *s, const SparkStageRunnerTapPlan *plan) { return GlmTapPlan(s, plan); }
	static SparkStatus CheckErrors(State *s) { return GlmCheckErrors(s); }
	static uint32_t GraphKey(State *s, const SparkStageRunnerStep *step) { return GlmGraphKey(s, step); }
	static uint32_t RowSharded(const GlmWave *w) { return GlmRowSharded(w); }
	static void Close(State *s) { SparkGpuStageClose(s); }
};

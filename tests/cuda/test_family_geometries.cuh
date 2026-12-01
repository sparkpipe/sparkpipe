#ifdef __cplusplus
#if !defined(SPARK_TEST_FAM_GEMMA4_DEFINED) && (defined(SPARKPIPE_SPARK_GEMMA4_FAMILY_H) || defined(SPARKPIPE_SPARK_GEMMA4_26B_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_GEMMA4_31B_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_KEXAONE2_TP16_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_LAGUNA_TP16_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_MUSE_TP16_STAGE_MODEL_H))
#define SPARK_TEST_FAM_GEMMA4_DEFINED
#include "model-families/gemma4/include/sparkpipe/spark_gemma4_family.h"
struct GemmaDefaults
{
	static constexpr bool kEmbedNorm = false;
	static constexpr bool kOutputGate = false;
	static constexpr bool kUntiedHead = false;
	static constexpr float kLogitScale = 0.0f;
	static constexpr bool kMoe = false;
	static constexpr uint32_t kExperts = 0u;
	static constexpr uint32_t kLocalExperts = 0u;
	static constexpr uint32_t kTopK = 0u;
	static constexpr uint32_t kMoeInter = 0u;
	static constexpr uint32_t kFullRopeDim = 0u;
	static constexpr float kFullRopeScale = 1.0f;
	static constexpr float kYarnFactor = 0.0f;
	static constexpr float kYarnOriginal = 0.0f;
	static constexpr float kYarnBetaFast = 0.0f;
	static constexpr float kYarnBetaSlow = 0.0f;
	static constexpr bool kHeadGate = false;
	static constexpr uint32_t kFirstMoeLayer = 0u;
	static constexpr uint32_t kEmbedAliasFirst = 0u;
	static constexpr uint32_t kEmbedAliasCount = 0u;
	static constexpr uint32_t kEmbedAliasRow = 0u;
	static constexpr bool kLayerTable = false;
};

template<class G>
struct GemmaLayout
{
	static constexpr bool Full(uint32_t index)
	{
		if constexpr ( G::kLayerTable )
			return G::LayerWindow(index) == 0u;
		else
			return index % G::kPeriod == G::kPhase;
	}
	static constexpr uint32_t Window(uint32_t index)
	{
		if constexpr ( G::kLayerTable )
			return G::LayerWindow(index);
		else
			return Full(index) ? 0u : G::kWindow;
	}
	static constexpr float SwigluLimit(uint32_t index)
	{
		if constexpr ( G::kLayerTable )
			return G::LayerSwigluLimit(index);
		else
			return INFINITY;
	}
	static constexpr uint32_t CountFull(void)
	{
		uint32_t count = 0u;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
			count += Full(index) ? 1u : 0u;
		return count;
	}
	static constexpr uint32_t kFullLayers = CountFull();
	static_assert(G::kLayerTable || kFullLayers == G::kLayers / G::kPeriod, "a periodic layout has one full layer per period");
	static constexpr uint32_t kSlidingLayers = G::kLayers - kFullLayers;
	static constexpr uint32_t kSlidingQ = G::kSlidingHeads * G::kSlidingDim;
	static constexpr uint32_t kSlidingKv = G::kSlidingKvHeads * G::kSlidingDim;
	static constexpr uint32_t kSlidingFused = kSlidingQ + 2u * kSlidingKv;
	static constexpr uint32_t kFullQ = G::kFullHeads * G::kFullDim;
	static constexpr uint32_t kFullKv = G::kFullKvHeads * G::kFullDim;
	static constexpr uint32_t kFullFused = kFullQ + (G::kKeyIsValue ? 1u : 2u) * kFullKv;
	static constexpr uint32_t kMaxFused = kSlidingFused > kFullFused ? kSlidingFused : kFullFused;
	static constexpr uint32_t kMaxQ = kSlidingQ > kFullQ ? kSlidingQ : kFullQ;
	static constexpr uint32_t kMaxKv = kSlidingKv > kFullKv ? kSlidingKv : kFullKv;
	static constexpr uint32_t kFullRopeWidth = G::kFullRopeDim != 0u ? G::kFullRopeDim : G::kFullDim;
	static constexpr uint32_t kSlidingGateRows = (G::kSlidingHeads / G::kTpDegree + 1u) & ~1u;
	static constexpr uint32_t kFullGateRows = (G::kFullHeads / G::kTpDegree + 1u) & ~1u;
	static constexpr uint32_t kMaxGateRows = kSlidingGateRows > kFullGateRows ? kSlidingGateRows : kFullGateRows;
	static_assert(!G::kHeadGate || (G::kSlidingHeads % G::kTpDegree == 0u && G::kFullHeads % G::kTpDegree == 0u),
		"a per-head gate needs whole heads on every rank");
	static_assert(kFullRopeWidth % 2u == 0u && kFullRopeWidth <= G::kFullDim, "the full-layer rope rotates an even prefix of the head");
	static_assert(G::kYarnFactor <= 1.0f || (G::kYarnOriginal > 0.0f && G::kYarnBetaFast > 0.0f && G::kYarnBetaSlow > 0.0f),
		"a geometry that turns YaRN on chooses its betas and original positions");
};
#endif

#if !defined(SPARK_TEST_FAM_LING_DEFINED) && (defined(SPARKPIPE_SPARK_LING_FAMILY_H) || defined(SPARKPIPE_SPARK_LING3_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_SOLAR_OPEN2_TP16_STAGE_MODEL_H))
#define SPARK_TEST_FAM_LING_DEFINED
#include "model-families/ling/include/sparkpipe/spark_ling_family.h"
struct LingDefaults
{
	static constexpr uint32_t kKdaRank = 0u;
	static constexpr uint32_t kMlaHeads = 0u;
	static constexpr uint32_t kNope = 0u;
	static constexpr uint32_t kRope = 0u;
	static constexpr uint32_t kValueDim = 0u;
	static constexpr uint32_t kLatent = 0u;
	static constexpr uint32_t kQLora = 0u;
	static constexpr float kRopeTheta = 0.0f;
	static constexpr uint32_t kGqaHeads = 0u;
	static constexpr uint32_t kGqaKvHeads = 0u;
	static constexpr uint32_t kGqaHeadDim = 0u;
	static constexpr uint32_t kVerifyRows = 0u;
	static float RoutedLimit(uint32_t layer) { (void)layer; return 0.0f; }
	static float SharedLimit(uint32_t layer) { (void)layer; return 0.0f; }
};

template<uint32_t TP>
struct Ling31FlashGeometry : LingDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = 4096u;
	static constexpr uint32_t kLayers = 72u;
	static constexpr uint32_t kVocab = 157184u;
	static constexpr uint32_t kPeriod = 8u;
	static constexpr uint32_t kPhase = 7u;
	static constexpr uint32_t kDenseLayers = 4u;
	static constexpr uint32_t kKdaHeads = 64u;
	static constexpr uint32_t kKdaDim = 128u;
	static constexpr uint32_t kConv = 4u;
	static constexpr float kKdaLowerBound = -5.0f;
	static constexpr uint32_t kMlaHeads = 64u;
	static constexpr uint32_t kNope = 128u;
	static constexpr uint32_t kRope = 64u;
	static constexpr uint32_t kValueDim = 128u;
	static constexpr uint32_t kLatent = 512u;
	static constexpr uint32_t kQLora = 1536u;
	static constexpr float kRopeTheta = 6000000.0f;
	static constexpr uint32_t kExperts = 512u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kGroups = 8u;
	static constexpr uint32_t kTopkGroups = 4u;
	static constexpr uint32_t kMoeInter = 1280u;
	static constexpr uint32_t kSharedInter = 1280u;
	static constexpr uint32_t kSharedRows = (kSharedInter / TP + 63u) / 64u * 64u;
	static constexpr uint32_t kVerifyRows = 256u;
	static constexpr float kRouteScale = 2.5f;
	static constexpr uint32_t kPageSlots = 64u;
	static float RoutedLimit(uint32_t layer) { return layer >= 65u ? 10.0f : 0.0f; }
	static float SharedLimit(uint32_t layer) { return layer >= 64u ? 10.0f : 0.0f; }
	static const char *Tag(void) { return "sparkpipe_ling31"; }
	static const char *Name(void) { return "ling-3.1-flash"; }
	static const char *ReportTag(void) { return "LING31-STATE"; }
	static constexpr uint32_t kAttention = LING_ATTENTION_MLA;
	static constexpr float kNormEpsilon = LG_EPSILON;
	static constexpr bool kNormRoundFirst = true;
	static constexpr bool kKdaDoubledBeta = false;
	static constexpr bool kKdaConvRoundedSum = false;
	static constexpr bool kKdaNormRoundOnce = true;
	static constexpr bool kFfnSiluRounded = true;
	static constexpr bool kExpertWeightAfterDown = true;
	static constexpr bool kTpPartialsF32 = false;
};

template<class G>
struct LingLayout
{
	static constexpr bool Attention(uint32_t index)
	{
		return index % G::kPeriod == G::kPhase;
	}
	static constexpr bool kGqa = G::kAttention == LING_ATTENTION_GQA;
	static constexpr uint32_t kAttnLayers = G::kLayers / G::kPeriod;
	static constexpr uint32_t kKdaLayers = G::kLayers - kAttnLayers;
	static constexpr uint32_t kKdaRankHeads = G::kKdaHeads / G::kTpDegree;
	static constexpr uint32_t kKdaWidth = kKdaRankHeads * G::kKdaDim;
	static constexpr uint32_t kKdaChannels = 3u * kKdaWidth;
	static constexpr uint32_t kMlaRankHeads = G::kMlaHeads / G::kTpDegree;
	static constexpr uint32_t kQkDim = G::kNope + G::kRope;
	static constexpr uint32_t kGqaWidth = G::kGqaHeads * G::kGqaHeadDim;
	static constexpr uint32_t kGqaKvWidth = G::kGqaKvHeads * G::kGqaHeadDim;
	static constexpr uint32_t kGqaFused = kGqaWidth + 2u * kGqaKvWidth;
	static constexpr uint32_t kGqaRankFused = kGqaFused / G::kTpDegree;
	static constexpr uint32_t kGqaRankWidth = kGqaWidth / G::kTpDegree;
	static constexpr uint32_t kSlot = kGqa ? 2u * kGqaKvWidth : G::kLatent + G::kRope;
	static_assert(G::kKdaHeads % G::kTpDegree == 0u && G::kMlaHeads % G::kTpDegree == 0u && G::kExperts % G::kTpDegree == 0u,
		"heads and experts split evenly over the ranks");
};
#endif

#if !defined(SPARK_TEST_FAM_MIMO26_DEFINED) && (defined(SPARKPIPE_SPARK_MIMO26_FAMILY_H) || defined(SPARKPIPE_SPARK_MIMO26_FLASH_TP16_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_MIMO26_PRO_TP16_STAGE_MODEL_H))
#define SPARK_TEST_FAM_MIMO26_DEFINED
#include "model-families/mimo26/include/sparkpipe/spark_mimo26_family.h"
template<class G>
struct MimoLayout
{
	static bool Full(uint32_t index)
	{
		return G::FullLayer(index);
	}
	static constexpr uint32_t kRankHeads = G::kHeads / G::kTpDegree;
	static constexpr uint32_t kQuery = G::kHeads * G::kHeadDim;
	static constexpr uint32_t kSlidingKey = G::kSlidingKvHeads * G::kHeadDim;
	static constexpr uint32_t kSlidingValue = G::kSlidingKvHeads * G::kValueDim;
	static constexpr uint32_t kSlidingFused = kQuery + kSlidingKey + kSlidingValue;
	static constexpr uint32_t kFullKey = G::kFullKvHeads * G::kHeadDim;
	static constexpr uint32_t kFullValue = G::kFullKvHeads * G::kValueDim;
	static constexpr uint32_t kFullFused = kQuery + kFullKey + kFullValue;
	static constexpr uint32_t kMaxFused = kSlidingFused > kFullFused ? kSlidingFused : kFullFused;
	static constexpr uint32_t kMaxKey = kSlidingKey > kFullKey ? kSlidingKey : kFullKey;
	static constexpr uint32_t kMaxValue = kSlidingValue > kFullValue ? kSlidingValue : kFullValue;
	static constexpr uint32_t kRankWidth = kRankHeads * G::kValueDim;
	static constexpr uint32_t kSlidingLayers = G::kLayers - G::kFullLayers;
	static constexpr uint32_t kDenseRows = G::kDenseInter / G::kTpDegree;
	static_assert(G::kHeads % G::kTpDegree == 0u && G::kLocalExperts * G::kTpDegree == G::kExperts, "heads and experts split evenly over the ranks");
	static_assert(kSlidingFused % G::kTpDegree == 0u && kFullFused % G::kTpDegree == 0u, "the fused q|k|v rows split evenly over the ranks");
	static_assert(G::kRopeDim % 2u == 0u && G::kRopeDim <= G::kHeadDim, "the rotary part is whole pairs inside a head");
};
#endif

#if !defined(SPARK_TEST_FAM_HY4_DEFINED) && (defined(SPARKPIPE_SPARK_HY4_FAMILY_H) || defined(SPARKPIPE_SPARK_HY4_TP16_STAGE_MODEL_H))
#define SPARK_TEST_FAM_HY4_DEFINED
#include "model-families/hy4/include/sparkpipe/spark_hy4_family.h"
template<class G>
struct HyLayout
{
	static constexpr uint32_t kRankHeads = G::kHeads / G::kTpDegree;
	static constexpr uint32_t kQkDim = G::kNope + G::kRope;
	static constexpr uint32_t kSlot = G::kLatent + G::kRope;
	static constexpr uint32_t kResidual = G::kStreams * G::kHidden;
	static constexpr uint32_t kIndexWidth = G::kIndexHeads * G::kIndexDim;
	static constexpr uint32_t kCandidateSplit = (G::kIndexTopk * 4u + G::kHidden - 1u) / G::kHidden;
	static_assert(G::kHeads % G::kTpDegree == 0u && G::kExperts % G::kTpDegree == 0u, "heads and experts split evenly over the ranks");
	static_assert(G::kIndexTopk % kCandidateSplit == 0u, "the candidate rows split evenly into collective rows");
};
#endif

#if !defined(SPARK_TEST_FAM_QWEN38_DEFINED) && (defined(SPARKPIPE_SPARK_QWEN38_FAMILY_H) || defined(SPARKPIPE_SPARK_QWEN38_27B_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_QWEN38_FLASH_STAGE_MODEL_H) || defined(SPARKPIPE_SPARK_QWEN38_MAX_STAGE_MODEL_H))
#define SPARK_TEST_FAM_QWEN38_DEFINED
#include "model-families/qwen38/include/sparkpipe/spark_qwen38_family.h"
struct QwenHybridDefaults
{
	static constexpr uint32_t kStreams = 1u;
	static constexpr uint32_t kHcLowRank = 0u;
	static constexpr uint32_t kPleLayer = 0xffffffffu;
	static constexpr uint32_t kPleOrders = 0u;
	static constexpr uint32_t kPleHeadsPerOrder = 0u;
	static constexpr uint32_t kPleHeadDim = 0u;
	static constexpr uint32_t kPleConv = 1u;
	static constexpr uint32_t kPleDilation = 1u;
	static constexpr uint32_t kPleEos = 0u;
	static constexpr uint32_t kIndexHeads = 0u;
	static constexpr uint32_t kIndexDim = 0u;
	static constexpr uint32_t kIndexBudget = 0u;
	static constexpr uint32_t kIndexRatio = 1u;
	static constexpr uint32_t kVerifyRows = 0u;
	static constexpr bool kTiedHead = false;
};

template<class G>
struct QwenHybridLayout
{
	static constexpr bool Attention(uint32_t index)
	{
		return index % G::kPeriod == G::kPhase;
	}
	static constexpr uint32_t kGdnLayers = G::kLayers - G::kLayers / G::kPeriod;
	static constexpr uint32_t kAttnLayers = G::kLayers / G::kPeriod;
	static constexpr uint32_t kQWidth = G::kHeads * G::kHeadDim;
	static constexpr uint32_t kKvWidth = G::kKvHeads * G::kHeadDim;
	static constexpr uint32_t kQkvWidth = 2u * kQWidth + 2u * kKvWidth;
	static constexpr bool kHyper = G::kStreams > 1u;
	static constexpr uint32_t kResidual = G::kStreams * G::kHidden;
	static constexpr bool kPle = G::kPleLayer < G::kLayers;
	static constexpr uint32_t kPleColumns = G::kPleOrders * G::kPleHeadsPerOrder;
	static constexpr uint32_t kPleSpan = (G::kPleConv - 1u) * G::kPleDilation + 1u;
	static constexpr uint32_t kPleHistory = 4u;
	static constexpr bool kIndexer = G::kIndexHeads > 0u;
	static constexpr uint32_t kIndexWidth = (G::kIndexHeads + 1u) * G::kIndexDim;
	static constexpr uint32_t kIndexBlocks = G::kIndexBudget / G::kIndexRatio;
	static constexpr uint32_t kIndexTail = G::kIndexRatio - 1u;
};
#endif

#if defined(SPARKPIPE_SPARK_AXK2_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_AXK2_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_AXK2_TP16_STAGE_MODEL_H_DEFINED
struct Axk2Dimensions
{
	static constexpr uint32_t kHidden = SPARK_AXK2_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_AXK2_TP16_STAGE_LAYERS;
	static constexpr uint32_t kFirstRouted = 1u;
	static constexpr uint32_t kVocab = 163840u;
	static constexpr uint32_t kHeads = 64u;
	static constexpr uint32_t kLatent = SPARK_AXK2_TP16_STAGE_LATENT;
	static constexpr uint32_t kRope = SPARK_AXK2_TP16_STAGE_ROPE;
	static constexpr uint32_t kNope = 128u;
	static constexpr uint32_t kValue = 128u;
	static constexpr uint32_t kQueryA = 1536u;
	static constexpr uint32_t kSelected = 2048u;
	static constexpr uint32_t kExperts = 256u;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kExpertInter = 2048u;
	static constexpr uint32_t kDenseInter = 18432u;
	static constexpr float kRmsEpsilon = 1e-06f;
	static constexpr bool kNormRoundFirst = true;
	static constexpr bool kRopeRoundedTerms = true;
	static constexpr float kRopeTheta = 1000000.0f;
	static constexpr float kQkScale = 0.0825202391f;
	static constexpr float kRoutedScale = 2.5f;
	static constexpr uint32_t kQueryGate = 128u;
	static constexpr bool kQueryConcat = true;
	static constexpr uint32_t kNormGateRank = 16u;
	static constexpr uint32_t kExpertGroups = 8u;
	static constexpr uint32_t kTopGroups = 4u;
	static constexpr float kRopeFactor = 2.0f;
	static constexpr float kRopeBetaFast = 32.0f;
	static constexpr float kRopeBetaSlow = 1.0f;
	static constexpr uint32_t kRopeOriginalPositions = 131072u;
};
#endif

#if defined(SPARKPIPE_SPARK_GEMMA4_26B_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_GEMMA4_26B_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_GEMMA4_26B_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Gemma4_26bGeometry : GemmaDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_GEMMA4_26B_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_GEMMA4_26B_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 262144u;
	static constexpr uint32_t kPeriod = SPARK_GEMMA4_26B_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 5u;
	static constexpr uint32_t kSlidingHeads = 16u;
	static constexpr uint32_t kFullHeads = 16u;
	static constexpr uint32_t kSlidingKvHeads = SPARK_GEMMA4_26B_STAGE_SLIDING_KV_HEADS;
	static constexpr uint32_t kSlidingDim = SPARK_GEMMA4_26B_STAGE_SLIDING_DIM;
	static constexpr uint32_t kFullKvHeads = SPARK_GEMMA4_26B_STAGE_FULL_KV_HEADS;
	static constexpr uint32_t kFullDim = SPARK_GEMMA4_26B_STAGE_FULL_DIM;
	static constexpr bool kKeyIsValue = true;
	static constexpr uint32_t kWindow = 1024u;
	static constexpr float kSlidingTheta = 10000.0f;
	static constexpr float kFullTheta = 1000000.0f;
	static constexpr uint32_t kFullRopePairs = 64u;
	static constexpr float kEmbedScale = 53.0f;
	static constexpr float kLogitSoftcap = 30.0f;
	static constexpr uint32_t kPageSlots = SPARK_GEMMA4_26B_STAGE_PAGE_SLOTS;
	static constexpr bool kMoe = true;
	static constexpr uint32_t kExperts = 128u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kMoeInter = 704u;
	static const char *Tag(void) { return "sparkpipe_gemma4_26b"; }
	static const char *Name(void) { return "gemma4-26b-a4b"; }
	static const char *ReportTag(void) { return "GEMMA4_26B-STATE"; }
	static constexpr float kNormEpsilon = 1e-6f;
	static constexpr bool kNormRoundFirst = false;
	static constexpr float kPostEpsilon = 1e-6f;
	static constexpr bool kQkNormWeighted = true;
	static constexpr float kQueryMultiply = 1.0f;
	static constexpr bool kValueNorm = true;
	static constexpr float kAttentionScale = 1.0f;
	static constexpr bool kFullRope = true;
	static constexpr bool kGeluMlp = true;
	static constexpr bool kLayerScalar = true;
	static constexpr bool kPreNorm = false;
	static constexpr bool kSigmoidRouter = false;
	static constexpr float kRoutedScale = 1.0f;
	static constexpr bool kRouterFloat = false;
};
#endif

#if defined(SPARKPIPE_SPARK_GEMMA4_31B_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_GEMMA4_31B_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_GEMMA4_31B_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Gemma4_31bGeometry : GemmaDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_GEMMA4_31B_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_GEMMA4_31B_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 262144u;
	static constexpr uint32_t kPeriod = SPARK_GEMMA4_31B_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 5u;
	static constexpr uint32_t kSlidingHeads = 32u;
	static constexpr uint32_t kFullHeads = 32u;
	static constexpr uint32_t kSlidingKvHeads = SPARK_GEMMA4_31B_STAGE_SLIDING_KV_HEADS;
	static constexpr uint32_t kSlidingDim = SPARK_GEMMA4_31B_STAGE_SLIDING_DIM;
	static constexpr uint32_t kFullKvHeads = SPARK_GEMMA4_31B_STAGE_FULL_KV_HEADS;
	static constexpr uint32_t kFullDim = SPARK_GEMMA4_31B_STAGE_FULL_DIM;
	static constexpr bool kKeyIsValue = true;
	static constexpr uint32_t kWindow = 1024u;
	static constexpr float kSlidingTheta = 10000.0f;
	static constexpr float kFullTheta = 1000000.0f;
	static constexpr uint32_t kFullRopePairs = 64u;
	static constexpr float kEmbedScale = 73.5f;
	static constexpr float kLogitSoftcap = 30.0f;
	static constexpr uint32_t kPageSlots = SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS;
	static const char *Tag(void) { return "sparkpipe_gemma4_31b"; }
	static const char *Name(void) { return "gemma4-31b"; }
	static const char *ReportTag(void) { return "GEMMA4_31B-STATE"; }
	static constexpr float kNormEpsilon = 1e-6f;
	static constexpr bool kNormRoundFirst = false;
	static constexpr float kPostEpsilon = 1e-6f;
	static constexpr bool kQkNormWeighted = true;
	static constexpr float kQueryMultiply = 1.0f;
	static constexpr bool kValueNorm = true;
	static constexpr float kAttentionScale = 1.0f;
	static constexpr bool kFullRope = true;
	static constexpr bool kGeluMlp = true;
	static constexpr bool kLayerScalar = true;
	static constexpr bool kPreNorm = false;
	static constexpr bool kSigmoidRouter = false;
	static constexpr float kRoutedScale = 1.0f;
	static constexpr bool kRouterFloat = false;
};
#endif

#if defined(SPARKPIPE_SPARK_HY4_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_HY4_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_HY4_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Hy4Geometry
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_HY4_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_HY4_TP16_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 120832u;
	static constexpr uint32_t kStreams = 4u;
	static constexpr uint32_t kHeads = 64u;
	static constexpr uint32_t kNope = 192u;
	static constexpr uint32_t kRope = SPARK_HY4_TP16_STAGE_ROPE;
	static constexpr uint32_t kValueDim = 256u;
	static constexpr uint32_t kLatent = SPARK_HY4_TP16_STAGE_LATENT;
	static constexpr uint32_t kQLora = 2048u;
	static constexpr float kRopeTheta = 10000000.0f;
	static constexpr uint32_t kIndexHeads = 32u;
	static constexpr uint32_t kIndexDim = SPARK_HY4_TP16_STAGE_INDEX_DIM;
	static constexpr uint32_t kIndexTopk = 2048u;
	static constexpr uint32_t kIndexLayers = SPARK_HY4_TP16_STAGE_INDEX_LAYERS;
	static constexpr uint32_t kDenseLayers = 1u;
	static constexpr uint32_t kExperts = 256u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kMoeInter = 2048u;
	static constexpr float kRouteScale = 2.827f;
	static constexpr float kSwigluLimit = 10.0f;
	static constexpr float kEpsilon = 1e-5f;
	static constexpr float kIndexNormEpsilon = 1e-6f;
	static constexpr float kHcEpsilon = 1e-6f;
	static constexpr float kHcMagnitude = 2.0f;
	static constexpr uint32_t kPageSlots = SPARK_HY4_TP16_STAGE_PAGE_SLOTS;
	static bool IndexerLayer(uint32_t layer) { return layer == 0u || layer % 4u == 1u; }
#ifdef HY4_FP8
	static const char *Tag(void) { return "sparkpipe_hy4_fp8"; }
	static const char *Name(void) { return "hy4-fp8"; }
	static const char *ReportTag(void) { return "HY4_FP8-STATE"; }
#else
	static const char *Tag(void) { return "sparkpipe_hy4"; }
	static const char *Name(void) { return "hy4-preview"; }
	static const char *ReportTag(void) { return "HY4-STATE"; }
#endif
};
#endif

#if defined(SPARKPIPE_SPARK_KEXAONE2_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_KEXAONE2_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_KEXAONE2_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Kexaone2Geometry : GemmaDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_KEXAONE2_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_KEXAONE2_TP16_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 153600u;
	static constexpr uint32_t kPeriod = 4u;
	static constexpr uint32_t kPhase = 1u;
	static constexpr uint32_t kSlidingHeads = SPARK_KEXAONE2_TP16_STAGE_HEADS;
	static constexpr uint32_t kFullHeads = SPARK_KEXAONE2_TP16_STAGE_HEADS;
	static constexpr uint32_t kSlidingKvHeads = SPARK_KEXAONE2_TP16_STAGE_KV_HEADS;
	static constexpr uint32_t kSlidingDim = SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM;
	static constexpr uint32_t kFullKvHeads = SPARK_KEXAONE2_TP16_STAGE_KV_HEADS;
	static constexpr uint32_t kFullDim = SPARK_KEXAONE2_TP16_STAGE_HEAD_DIM;
	static constexpr bool kKeyIsValue = false;
	static constexpr uint32_t kWindow = SPARK_KEXAONE2_TP16_STAGE_WINDOW;
	static constexpr float kSlidingTheta = 1000000.0f;
	static constexpr float kFullTheta = 1000000.0f;
	static constexpr uint32_t kFullRopePairs = 0u;
	static constexpr bool kFullRope = false;
	static constexpr float kEmbedScale = 1.0f;
	static constexpr float kLogitSoftcap = 0.0f;
	static constexpr uint32_t kPageSlots = SPARK_KEXAONE2_TP16_STAGE_PAGE_SLOTS;
	static constexpr float kNormEpsilon = 1e-5f;
	static constexpr bool kNormRoundFirst = true;
	static constexpr bool kValueNorm = false;
	static constexpr float kAttentionScale = 0.08838834764831845f;
	static constexpr bool kGeluMlp = false;
	static constexpr bool kUntiedHead = true;
	static constexpr bool kLayerScalar = false;
	static constexpr bool kMoe = true;
	static constexpr uint32_t kExperts = 256u;
	static constexpr uint32_t kLocalExperts = kExperts;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kMoeInter = 2048u / kTpDegree;
	static constexpr bool kPreNorm = true;
	static constexpr bool kSigmoidRouter = true;
	static constexpr bool kRouterFloat = true;
	static constexpr uint32_t kFirstMoeLayer = 2u;
	static constexpr float kRoutedScale = 2.5f;
	static constexpr bool kLayerTable = true;
	static constexpr uint32_t LayerWindow(uint32_t index)
	{
		return index == 0u ? 0u : index == 1u ? SPARK_KEXAONE2_TP16_STAGE_WIDE_WINDOW : index % kPeriod == kPhase ? 0u : kWindow;
	}
	static constexpr float LayerSwigluLimit(uint32_t index)
	{
		return index >= 62u ? 7.0f : INFINITY;
	}
	static const char *Tag(void) { return "sparkpipe_kexaone2"; }
	static const char *Name(void) { return "k-exaone-2.0"; }
	static const char *ReportTag(void) { return "KEXAONE2-STATE"; }
	static constexpr float kPostEpsilon = 1e-6f;
	static constexpr bool kQkNormWeighted = true;
	static constexpr float kQueryMultiply = 1.0f;
};
#endif

#if defined(SPARKPIPE_SPARK_LAGUNA_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_LAGUNA_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_LAGUNA_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct LagunaGeometry : GemmaDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_LAGUNA_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_LAGUNA_TP16_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 100352u;
	static constexpr uint32_t kPeriod = SPARK_LAGUNA_TP16_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 0u;
	static constexpr uint32_t kSlidingHeads = SPARK_LAGUNA_TP16_STAGE_SLIDING_HEADS;
	static constexpr uint32_t kFullHeads = SPARK_LAGUNA_TP16_STAGE_FULL_HEADS;
	static constexpr uint32_t kSlidingKvHeads = SPARK_LAGUNA_TP16_STAGE_KV_HEADS;
	static constexpr uint32_t kSlidingDim = SPARK_LAGUNA_TP16_STAGE_HEAD_DIM;
	static constexpr uint32_t kFullKvHeads = SPARK_LAGUNA_TP16_STAGE_KV_HEADS;
	static constexpr uint32_t kFullDim = SPARK_LAGUNA_TP16_STAGE_HEAD_DIM;
	static constexpr bool kKeyIsValue = false;
	static constexpr uint32_t kWindow = 512u;
	static constexpr float kSlidingTheta = 10000.0f;
	static constexpr float kFullTheta = 500000.0f;
	static constexpr uint32_t kFullRopePairs = 0u;
	static constexpr float kEmbedScale = 1.0f;
	static constexpr float kLogitSoftcap = 0.0f;
	static constexpr uint32_t kPageSlots = SPARK_LAGUNA_TP16_STAGE_PAGE_SLOTS;
	static constexpr float kNormEpsilon = 1e-6f;
	static constexpr bool kNormRoundFirst = true;
	static constexpr bool kValueNorm = false;
	static constexpr float kAttentionScale = 0.08838834764831845f;
	static constexpr bool kGeluMlp = false;
	static constexpr bool kUntiedHead = true;
	static constexpr bool kLayerScalar = false;
	static constexpr bool kMoe = true;
	static constexpr uint32_t kExperts = 256u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 10u;
	static constexpr uint32_t kMoeInter = 1024u;
	static constexpr bool kPreNorm = true;
	static constexpr uint32_t kFullRopeDim = 64u;
	static constexpr float kFullRopeScale = 1.4852030263919618f;
	static constexpr float kYarnFactor = 128.0f;
	static constexpr float kYarnOriginal = 8192.0f;
	static constexpr float kYarnBetaFast = 32.0f;
	static constexpr float kYarnBetaSlow = 1.0f;
	static constexpr bool kHeadGate = true;
	static constexpr bool kSigmoidRouter = true;
	static constexpr uint32_t kFirstMoeLayer = 1u;
	static constexpr float kRoutedScale = 2.5f;
	static const char *Tag(void) { return "sparkpipe_laguna"; }
	static const char *Name(void) { return "laguna-s-2.1"; }
	static const char *ReportTag(void) { return "LAGUNA-STATE"; }
	static constexpr float kPostEpsilon = 1e-6f;
	static constexpr bool kQkNormWeighted = true;
	static constexpr float kQueryMultiply = 1.0f;
	static constexpr bool kFullRope = true;
	static constexpr bool kRouterFloat = false;
};
#endif

#if defined(SPARKPIPE_SPARK_LING3_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_LING3_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_LING3_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Ling3Geometry : LingDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_LING3_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_LING3_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 157184u;
	static constexpr uint32_t kPeriod = SPARK_LING3_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 5u;
	static constexpr uint32_t kDenseLayers = 2u;
	static constexpr uint32_t kKdaHeads = 32u;
	static constexpr uint32_t kKdaDim = 128u;
	static constexpr uint32_t kConv = 4u;
	static constexpr float kKdaLowerBound = -5.0f;
	static constexpr uint32_t kMlaHeads = 32u;
	static constexpr uint32_t kNope = 128u;
	static constexpr uint32_t kRope = SPARK_LING3_STAGE_ROPE;
	static constexpr uint32_t kValueDim = 128u;
	static constexpr uint32_t kLatent = SPARK_LING3_STAGE_LATENT;
	static constexpr float kRopeTheta = 6000000.0f;
	static constexpr uint32_t kExperts = 512u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kGroups = 8u;
	static constexpr uint32_t kTopkGroups = 4u;
	static constexpr uint32_t kMoeInter = 768u;
	static constexpr uint32_t kSharedInter = 768u;
	static constexpr uint32_t kSharedRows = (kSharedInter / TP + 63u) / 64u * 64u;
	static constexpr uint32_t kVerifyRows = SPARK_LING3_STAGE_VERIFY_ROWS;
	static constexpr float kRouteScale = 2.5f;
	static constexpr uint32_t kPageSlots = SPARK_LING3_STAGE_PAGE_SLOTS;
	static float RoutedLimit(uint32_t layer) { return layer >= 35u ? 4.0f : 0.0f; }
	static float SharedLimit(uint32_t layer) { return layer >= 40u ? 7.0f : layer >= 34u ? 5.0f : 0.0f; }
#ifdef LING32_AIR
	static const char *Tag(void) { return "sparkpipe_ling32_air"; }
	static const char *Name(void) { return "ling-3.2-air"; }
	static const char *ReportTag(void) { return "LING32_AIR-STATE"; }
#else
	static const char *Tag(void) { return "sparkpipe_ling3"; }
	static const char *Name(void) { return "ling-3.0-flash"; }
	static const char *ReportTag(void) { return "LING3-STATE"; }
#endif
	static constexpr uint32_t kAttention = LING_ATTENTION_MLA;
	static constexpr float kNormEpsilon = LG_EPSILON;
	static constexpr bool kNormRoundFirst = true;
	static constexpr bool kKdaDoubledBeta = false;
	static constexpr bool kKdaConvRoundedSum = false;
	static constexpr bool kKdaNormRoundOnce = true;
	static constexpr bool kFfnSiluRounded = true;
	static constexpr bool kExpertWeightAfterDown = true;
	static constexpr bool kTpPartialsF32 = false;
};
#endif

#if defined(SPARKPIPE_SPARK_MIMO26_FLASH_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_MIMO26_FLASH_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_MIMO26_FLASH_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Mimo26FlashGeometry
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_MIMO26_FLASH_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_MIMO26_FLASH_TP16_STAGE_LAYERS;
	static constexpr uint32_t kFullLayers = SPARK_MIMO26_FLASH_TP16_STAGE_FULL_LAYERS;
	static constexpr uint32_t kVocab = 152576u;
	static constexpr uint32_t kHeads = SPARK_MIMO26_FLASH_TP16_STAGE_HEADS;
	static constexpr uint32_t kSlidingKvHeads = SPARK_MIMO26_FLASH_TP16_STAGE_SLIDING_KV_HEADS;
	static constexpr uint32_t kFullKvHeads = SPARK_MIMO26_FLASH_TP16_STAGE_FULL_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_MIMO26_FLASH_TP16_STAGE_HEAD_DIM;
	static constexpr uint32_t kValueDim = SPARK_MIMO26_FLASH_TP16_STAGE_VALUE_DIM;
	static constexpr uint32_t kRopeDim = 64u;
	static constexpr uint32_t kWindow = 128u;
	static constexpr float kSlidingTheta = 10000.0f;
	static constexpr float kFullTheta = 10000000.0f;
	static constexpr float kValueScale = 0.707f;
	static constexpr float kAttentionScale = 0.07216878364870322f;
	static constexpr float kEpsilon = 1e-6f;
	static constexpr uint32_t kDenseLayers = 1u;
	static constexpr uint32_t kDenseInter = 16384u;
	static constexpr uint32_t kExperts = 256u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kMoeInter = 2048u;
	static constexpr uint32_t kPageSlots = SPARK_MIMO26_FLASH_TP16_STAGE_PAGE_SLOTS;
	static bool FullLayer(uint32_t layer) { return layer < kLayers && "011110111110111110111110111110111110111110111110"[layer] == '0'; }
	static const char *Tag(void) { return "sparkpipe_mimo26_flash"; }
	static const char *Name(void) { return "mimo-v2.6-flash"; }
	static const char *ReportTag(void) { return "MIMO26-FLASH-STATE"; }
};
#endif

#if defined(SPARKPIPE_SPARK_MIMO26_PRO_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_MIMO26_PRO_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_MIMO26_PRO_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Mimo26ProGeometry
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_MIMO26_PRO_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_MIMO26_PRO_TP16_STAGE_LAYERS;
	static constexpr uint32_t kFullLayers = SPARK_MIMO26_PRO_TP16_STAGE_FULL_LAYERS;
	static constexpr uint32_t kVocab = 152576u;
	static constexpr uint32_t kHeads = SPARK_MIMO26_PRO_TP16_STAGE_HEADS;
	static constexpr uint32_t kSlidingKvHeads = SPARK_MIMO26_PRO_TP16_STAGE_SLIDING_KV_HEADS;
	static constexpr uint32_t kFullKvHeads = SPARK_MIMO26_PRO_TP16_STAGE_FULL_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_MIMO26_PRO_TP16_STAGE_HEAD_DIM;
	static constexpr uint32_t kValueDim = SPARK_MIMO26_PRO_TP16_STAGE_VALUE_DIM;
	static constexpr uint32_t kRopeDim = 64u;
	static constexpr uint32_t kWindow = 128u;
	static constexpr float kSlidingTheta = 10000.0f;
	static constexpr float kFullTheta = 10000000.0f;
	static constexpr float kValueScale = 0.612f;
	static constexpr float kAttentionScale = 0.07216878364870322f;
	static constexpr float kEpsilon = 1e-5f;
	static constexpr uint32_t kDenseLayers = 1u;
	static constexpr uint32_t kDenseInter = 16384u;
	static constexpr uint32_t kExperts = 384u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kMoeInter = 2048u;
	static constexpr uint32_t kPageSlots = SPARK_MIMO26_PRO_TP16_STAGE_PAGE_SLOTS;
	static bool FullLayer(uint32_t layer) { return layer < kLayers && "0111111011111110111111101111111011111110111111101111111011111101111110"[layer] == '0'; }
	static const char *Tag(void) { return "sparkpipe_mimo26_pro"; }
	static const char *Name(void) { return "mimo-v2.6-pro"; }
	static const char *ReportTag(void) { return "MIMO26-PRO-STATE"; }
};
#endif

#if defined(SPARKPIPE_SPARK_MUSE_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_MUSE_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_MUSE_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct MuseGlimmerGeometry : GemmaDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_MUSE_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_MUSE_TP16_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 202048u;
	static constexpr uint32_t kPeriod = SPARK_MUSE_TP16_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 3u;
	static constexpr uint32_t kSlidingHeads = 32u;
	static constexpr uint32_t kFullHeads = 32u;
	static constexpr uint32_t kSlidingKvHeads = SPARK_MUSE_TP16_STAGE_SLIDING_KV_HEADS;
	static constexpr uint32_t kSlidingDim = SPARK_MUSE_TP16_STAGE_SLIDING_DIM;
	static constexpr uint32_t kFullKvHeads = SPARK_MUSE_TP16_STAGE_FULL_KV_HEADS;
	static constexpr uint32_t kFullDim = SPARK_MUSE_TP16_STAGE_FULL_DIM;
	static constexpr bool kKeyIsValue = false;
	static constexpr uint32_t kWindow = 2048u;
	static constexpr float kSlidingTheta = 500000.0f;
	static constexpr float kFullTheta = 500000.0f;
	static constexpr uint32_t kFullRopePairs = 0u;
	static constexpr float kEmbedScale = 1.0f;
	static constexpr float kLogitSoftcap = 20.0f;
	static constexpr float kLogitScale = 0.19611613513818404f;
	static constexpr uint32_t kPageSlots = SPARK_MUSE_TP16_STAGE_PAGE_SLOTS;
	static constexpr bool kEmbedNorm = true;
	static constexpr float kNormEpsilon = 1e-5f;
	static constexpr bool kNormRoundFirst = false;
	static constexpr float kPostEpsilon = 1e-8f;
	static constexpr bool kQkNormWeighted = false;
	static constexpr float kQueryMultiply = 3.87f;
	static constexpr bool kValueNorm = false;
	static constexpr float kAttentionScale = 0.08838834764831845f;
	static constexpr bool kFullRope = false;
	static constexpr bool kOutputGate = true;
	static constexpr bool kGeluMlp = false;
	static constexpr bool kUntiedHead = true;
	static constexpr bool kLayerScalar = false;
	static constexpr uint32_t kEmbedAliasFirst = 200091u;
	static constexpr uint32_t kEmbedAliasCount = 2u;
	static constexpr uint32_t kEmbedAliasRow = 0u;
	static const char *Tag(void) { return "sparkpipe_muse_glimmer"; }
	static const char *Name(void) { return "muse-glimmer-30b"; }
	static const char *ReportTag(void) { return "MUSE-STATE"; }
	static constexpr bool kPreNorm = false;
	static constexpr bool kSigmoidRouter = false;
	static constexpr float kRoutedScale = 1.0f;
	static constexpr bool kRouterFloat = false;
};
#endif

#if defined(SPARKPIPE_SPARK_QWEN38_27B_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_27B_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_27B_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Qwen38_27bGeometry : QwenHybridDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_QWEN38_27B_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = 64u;
	static constexpr uint32_t kVocab = 248320u;
	static constexpr uint32_t kPeriod = 4u;
	static constexpr uint32_t kPhase = 3u;
	static constexpr uint32_t kGdnKeyHeads = 16u;
	static constexpr uint32_t kGdnValueHeads = 48u;
	static constexpr uint32_t kHeads = 24u;
	static constexpr uint32_t kKvHeads = SPARK_QWEN38_27B_STAGE_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_QWEN38_27B_STAGE_HEAD_DIM;
	static constexpr uint32_t kRopeDim = 64u;
	static constexpr float kRopeTheta = 10000000.0f;
	static constexpr uint32_t kPageSlots = SPARK_QWEN38_27B_STAGE_PAGE_SLOTS;
	static constexpr uint32_t kVerifyRows = SPARK_QWEN38_27B_STAGE_VERIFY_ROWS;
	static constexpr bool kRankHeads = false;
	static constexpr bool kMoe = false;
	static constexpr uint32_t kExperts = 0u;
	static constexpr uint32_t kLocalExperts = 0u;
	static constexpr uint32_t kTopK = 0u;
	static constexpr uint32_t kMoeInter = 0u;
	static constexpr uint32_t kSharedRows = 0u;
	static const char *Tag(void) { return "sparkpipe_qwen38_27b"; }
	static const char *Name(void) { return "qwen3.8-27b"; }
	static const char *DumpEnv(void) { return "SPARK_QWEN38_27B_LAYER_DUMP"; }
	static const char *ReportTag(void) { return "QWEN38_27B-STATE"; }
	static constexpr bool kGdnSigmoidGate = false;
	static constexpr bool kRopeRoundedTerms = true;
};
#endif

#if defined(SPARKPIPE_SPARK_QWEN38_FLASH_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_FLASH_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_FLASH_STAGE_MODEL_H_DEFINED
template<uint32_t TP, uint32_t EXPERT_CODEC, uint32_t PLE_TABLE_CODEC>
struct Qwen38FlashGeometry : QwenHybridDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kExpertCodec = EXPERT_CODEC;
	static constexpr uint32_t kPleTableCodec = PLE_TABLE_CODEC;
	static constexpr uint32_t kHidden = SPARK_QWEN38_FLASH_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_QWEN38_FLASH_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 248320u;
	static constexpr uint32_t kPeriod = 4u;
	static constexpr uint32_t kPhase = 3u;
	static constexpr uint32_t kGdnKeyHeads = 16u;
	static constexpr uint32_t kGdnValueHeads = 48u;
	static constexpr uint32_t kHeads = 24u;
	static constexpr uint32_t kKvHeads = SPARK_QWEN38_FLASH_STAGE_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_QWEN38_FLASH_STAGE_HEAD_DIM;
	static constexpr uint32_t kRopeDim = 64u;
	static constexpr float kRopeTheta = 10000000.0f;
	static constexpr uint32_t kPageSlots = SPARK_QWEN38_FLASH_STAGE_PAGE_SLOTS;
	static constexpr uint32_t kVerifyRows = SPARK_QWEN38_FLASH_STAGE_VERIFY_ROWS;
	static constexpr bool kRankHeads = false;
	static constexpr bool kMoe = true;
	static constexpr uint32_t kExperts = 512u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 10u;
	static constexpr uint32_t kMoeInter = 640u;
	static constexpr uint32_t kSharedRows = 64u;
	static constexpr uint32_t kStreams = 4u;
	static constexpr uint32_t kHcLowRank = 320u;
	static constexpr uint32_t kPleLayer = 1u;
	static constexpr uint32_t kPleOrders = 2u;
	static constexpr uint32_t kPleHeadsPerOrder = 8u;
	static constexpr uint32_t kPleHeadDim = 160u;
	static constexpr uint32_t kPleConv = 4u;
	static constexpr uint32_t kPleDilation = 3u;
	static constexpr uint32_t kPleEos = 248044u;
	static constexpr bool kGdnSigmoidGate = true;
	static constexpr bool kRopeRoundedTerms = false;
	static constexpr uint32_t kIndexHeads = 4u;
	static constexpr uint32_t kIndexDim = 128u;
	static constexpr uint32_t kIndexBudget = 2048u;
	static constexpr uint32_t kIndexRatio = 4u;
	static const char *Tag(void) { return "sparkpipe_qwen38_flash"; }
	static const char *Name(void) { return "qwen3.8-flash"; }
	static const char *DumpEnv(void) { return "SPARK_QWEN38_FLASH_LAYER_DUMP"; }
	static const char *ReportTag(void) { return "QWEN38_FLASH-STATE"; }
};
#endif

#if defined(SPARKPIPE_SPARK_QWEN38_MAX_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_MAX_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_QWEN38_MAX_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct Qwen38MaxGeometry : QwenHybridDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kExpertCodec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	static constexpr uint32_t kHidden = SPARK_QWEN38_MAX_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_QWEN38_MAX_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 248320u;
	static constexpr uint32_t kPeriod = 4u;
	static constexpr uint32_t kPhase = 3u;
	static constexpr uint32_t kGdnKeyHeads = 16u;
	static constexpr uint32_t kGdnValueHeads = 128u;
	static constexpr uint32_t kHeads = 64u;
	static constexpr uint32_t kKvHeads = SPARK_QWEN38_MAX_STAGE_KV_HEADS;
	static constexpr uint32_t kHeadDim = SPARK_QWEN38_MAX_STAGE_HEAD_DIM;
	static constexpr uint32_t kRopeDim = 64u;
	static constexpr float kRopeTheta = 10000000.0f;
	static constexpr uint32_t kPageSlots = SPARK_QWEN38_MAX_STAGE_PAGE_SLOTS;
	static constexpr uint32_t kVerifyRows = SPARK_QWEN38_MAX_STAGE_VERIFY_ROWS;
	static constexpr bool kRankHeads = true;
	static constexpr bool kMoe = true;
	static constexpr uint32_t kExperts = 512u;
	static constexpr uint32_t kLocalExperts = kExperts / kTpDegree;
	static constexpr uint32_t kTopK = 10u;
	static constexpr uint32_t kMoeInter = 2048u;
	static constexpr uint32_t kSharedRows = 2048u / kTpDegree;
	static const char *Tag(void) { return "sparkpipe_qwen38_max"; }
	static const char *Name(void) { return "qwen3.8-max"; }
	static const char *DumpEnv(void) { return "SPARK_QWEN38_MAX_LAYER_DUMP"; }
	static const char *ReportTag(void) { return "QWEN38_MAX-STATE"; }
	static constexpr bool kGdnSigmoidGate = false;
	static constexpr bool kRopeRoundedTerms = true;
};
#endif

#if defined(SPARKPIPE_SPARK_SOLAR_OPEN2_TP16_STAGE_MODEL_H) && !defined(SPARK_TEST_MOD_SPARKPIPE_SPARK_SOLAR_OPEN2_TP16_STAGE_MODEL_H_DEFINED)
#define SPARK_TEST_MOD_SPARKPIPE_SPARK_SOLAR_OPEN2_TP16_STAGE_MODEL_H_DEFINED
template<uint32_t TP>
struct SolarOpen2Geometry : LingDefaults
{
	static constexpr uint32_t kTpDegree = TP;
	static constexpr uint32_t kHidden = SPARK_SOLAR_OPEN2_TP16_STAGE_HIDDEN;
	static constexpr uint32_t kLayers = SPARK_SOLAR_OPEN2_TP16_STAGE_LAYERS;
	static constexpr uint32_t kVocab = 196608u;
	static constexpr uint32_t kPeriod = SPARK_SOLAR_OPEN2_TP16_STAGE_PERIOD;
	static constexpr uint32_t kPhase = 0u;
	static constexpr uint32_t kDenseLayers = 0u;
	static constexpr float kNormEpsilon = 1e-5f;
	static constexpr bool kNormRoundFirst = true;
	static constexpr uint32_t kKdaHeads = 64u;
	static constexpr uint32_t kKdaDim = 128u;
	static constexpr uint32_t kKdaRank = 128u;
	static constexpr bool kKdaDoubledBeta = true;
	static constexpr bool kKdaConvRoundedSum = true;
	static constexpr bool kKdaNormRoundOnce = true;
	static constexpr bool kFfnSiluRounded = true;
	static constexpr bool kExpertWeightAfterDown = true;
	static constexpr bool kTpPartialsF32 = true;
	static constexpr uint32_t kConv = 4u;
	static constexpr float kKdaLowerBound = -5.0f;
	static constexpr uint32_t kAttention = LING_ATTENTION_GQA;
	static constexpr uint32_t kGqaHeads = SPARK_SOLAR_OPEN2_TP16_STAGE_HEADS;
	static constexpr uint32_t kGqaKvHeads = SPARK_SOLAR_OPEN2_TP16_STAGE_KV_HEADS;
	static constexpr uint32_t kGqaHeadDim = SPARK_SOLAR_OPEN2_TP16_STAGE_HEAD_DIM;
	static constexpr uint32_t kExperts = 320u;
	static constexpr uint32_t kLocalExperts = kExperts;
	static constexpr uint32_t kTopK = 8u;
	static constexpr uint32_t kGroups = 1u;
	static constexpr uint32_t kTopkGroups = 1u;
	static constexpr uint32_t kMoeFullInter = 1280u;
	static constexpr uint32_t kMoeInter = kMoeFullInter / TP;
	static constexpr uint32_t kSharedRows = (kMoeFullInter / TP + 63u) / 64u * 64u;
	static constexpr uint32_t kVerifyRows = SPARK_SOLAR_OPEN2_TP16_VERIFY_ROWS;
	static constexpr float kRouteScale = 1.0f;
	static constexpr uint32_t kPageSlots = SPARK_SOLAR_OPEN2_TP16_STAGE_PAGE_SLOTS;
	static const char *Tag(void) { return "sparkpipe_solar_open2"; }
	static const char *Name(void) { return "solar-open-2"; }
	static const char *ReportTag(void) { return "SOLAR-OPEN2-STATE"; }
};
#endif

#endif

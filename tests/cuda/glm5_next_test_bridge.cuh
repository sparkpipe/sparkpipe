#pragma once

#include "model-families/glm5_next/source/glm5_next_stage.h"

struct Glm5NextKv
{
	static constexpr uint32_t kSlotBytes = G5N_KV_SLOT_BYTES;
	static constexpr uint32_t kPageSlots = G5N_PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = G5N_KV_PAGE_BYTES;
	static constexpr bool kGrows = true;
};

struct Glm5NextIndexKv
{
	static constexpr uint32_t kSlotBytes = G5N_INDEX_KV_SLOT_BYTES;
	static constexpr uint32_t kPageSlots = G5N_PAGE_SLOTS;
	static constexpr uint32_t kPageBytes = G5N_INDEX_KV_PAGE_BYTES;
	static constexpr bool kGrows = true;
};

template<class G>
struct Glm5NextStage
{
	using State = Glm5NextModelState;
	using Frame = Glm5NextFrame;

	static const Glm5NextConfig *Config(void)
	{
		static const Glm5NextConfig cfg = {
			G::kTpDegree, G::kExpertCodec, G::kVerifyRows,
			G::Tag(), G::WeightdModel(), G::WeightdRevision(), G::ReportTag()
		};
		return &cfg;
	}

	static const SparkStageRunnerModelInterface *Interface(void)
	{
		static SparkStageRunnerModelInterface iface;
		static int init = 0;
		if ( !init )
		{
			memset(&iface, 0, sizeof(iface));
			iface.abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION;
			iface.tag = Config()->tag;
			iface.attach_kv = Glm5NextAttachKv;
			iface.reset_slot = Glm5NextResetSlot;
			iface.step = Glm5NextStep;
			iface.keep_rows = Glm5NextKeepRows;
			iface.tap_plan = Glm5NextTapPlan;
			iface.recurrent_copy = Glm5NextRecurrentCopy;
			iface.close = Glm5NextClose;
			init = 1;
		}
		return &iface;
	}

	static SparkStatus AttachKv(State *s, const SparkStageRunnerKv *kv) { if ( s ) s->cfg = Config(); return Glm5NextAttachKv(s, kv); }
	static SparkStatus ResetSlot(State *s, uint32_t slot, void *stream) { if ( s ) s->cfg = Config(); return Glm5NextResetSlot(s, slot, stream); }
	static SparkStatus Step(State *s, const SparkStageRunnerStep *step, void *stream) { if ( s ) s->cfg = Config(); return Glm5NextStep(s, step, stream); }
	static SparkStatus KeepRows(State *s, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream) { if ( s ) s->cfg = Config(); return Glm5NextKeepRows(s, step, kept, stream); }
	static SparkStatus TapPlan(State *s, const SparkStageRunnerTapPlan *plan) { if ( s ) s->cfg = Config(); return Glm5NextTapPlan(s, plan); }
	static SparkStatus RecurrentCopy(State *s, uint32_t to_buf, uint32_t slot, void *buf, uint64_t bytes, void *stream) { if ( s ) s->cfg = Config(); return Glm5NextRecurrentCopy(s, to_buf, slot, buf, bytes, stream); }
	static void Close(State *s) { Glm5NextClose(s); }
};

from dataclasses import asdict, dataclass
import json
import sys


@dataclass(frozen=True)
class RiverProfileSpec:
    profile_id: str
    model_id: str
    architecture: str
    quant: str
    tp: int
    target_fleet: str
    stage_dir: str
    layers: int
    hidden_size: int
    vocab_size: int
    output_vocab_size: int
    sota_b1_tok_s: float
    target_b1_tok_s: float
    mandatory_prefix_bos: int | None
    engram_layers: tuple[int, ...]
    memory_pool_tib: float
    driver_ref: str


RIVER_PROFILES: tuple[RiverProfileSpec, ...] = (
    RiverProfileSpec(
        profile_id="river-decider-v0-bf16-tp2",
        model_id="river-decider-v0",
        architecture="Qwen3_5ForConditionalGeneration",
        quant="BF16",
        tp=2,
        target_fleet="quad5090",
        stage_dir="/srv/models/river-decider-v0",
        layers=64,
        hidden_size=5120,
        vocab_size=248320,
        output_vocab_size=248077,
        sota_b1_tok_s=38.0,
        target_b1_tok_s=41.8,
        mandatory_prefix_bos=None,
        engram_layers=(),
        memory_pool_tib=0.0625,
        driver_ref="pr3277:SparkRiver27bDeviceStageModelAt",
    ),
    RiverProfileSpec(
        profile_id="river-decider-v0-fp8-tp1",
        model_id="river-decider-v0",
        architecture="Qwen3_5ForConditionalGeneration",
        quant="FP8",
        tp=1,
        target_fleet="fleet0",
        stage_dir="/srv/models/river-decider-v0",
        layers=64,
        hidden_size=5120,
        vocab_size=248320,
        output_vocab_size=248077,
        sota_b1_tok_s=56.0,
        target_b1_tok_s=61.6,
        mandatory_prefix_bos=None,
        engram_layers=(),
        memory_pool_tib=0.125,
        driver_ref="pr3277:SparkRiver27bDeviceStageModelAt",
    ),
    RiverProfileSpec(
        profile_id="river-1-base-nvfp4-2tb-tp16",
        model_id="River-1-Base",
        architecture="River1ForCausalLM",
        quant="NVFP4",
        tp=16,
        target_fleet="fleet0",
        stage_dir="/srv/models/river-1-base.nvfp4.tp16",
        layers=62,
        hidden_size=8192,
        vocab_size=128256,
        output_vocab_size=128256,
        sota_b1_tok_s=58.0,
        target_b1_tok_s=63.8,
        mandatory_prefix_bos=128000,
        engram_layers=(1, 30),
        memory_pool_tib=2.0,
        driver_ref="river1:swa46_mla16_engram_nvfp4",
    ),
    RiverProfileSpec(
        profile_id="river-1-base-fp8-5tb-tp32",
        model_id="River-1-Base",
        architecture="River1ForCausalLM",
        quant="FP8",
        tp=32,
        target_fleet="pod_1_2",
        stage_dir="/srv/models/river-1-base.fp8.tp32",
        layers=62,
        hidden_size=8192,
        vocab_size=128256,
        output_vocab_size=128256,
        sota_b1_tok_s=41.0,
        target_b1_tok_s=45.1,
        mandatory_prefix_bos=128000,
        engram_layers=(1, 30),
        memory_pool_tib=5.0,
        driver_ref="river1:swa46_mla16_engram_fp8",
    ),
    RiverProfileSpec(
        profile_id="river-1-base-bf16-5tb-tp32",
        model_id="River-1-Base",
        architecture="River1ForCausalLM",
        quant="BF16",
        tp=32,
        target_fleet="pod_1_2",
        stage_dir="/srv/models/river-1-base.bf16.tp32",
        layers=62,
        hidden_size=8192,
        vocab_size=128256,
        output_vocab_size=128256,
        sota_b1_tok_s=22.0,
        target_b1_tok_s=24.2,
        mandatory_prefix_bos=128000,
        engram_layers=(1, 30),
        memory_pool_tib=5.0,
        driver_ref="river1:swa46_mla16_engram_bf16",
    ),
)

ALLOWED_CUDA_FLEETS: frozenset[str] = frozenset({"fleet0", "pod_1_2", "quad5090"})


def build_river_profiles() -> dict[str, RiverProfileSpec]:
    return {spec.profile_id: spec for spec in RIVER_PROFILES}


def get_river_profile(profile_id: str) -> RiverProfileSpec:
    profiles = build_river_profiles()
    if profile_id not in profiles:
        raise KeyError(f"unknown river profile: {profile_id}")
    return profiles[profile_id]


def validate_river_profile(spec: RiverProfileSpec) -> list[str]:
    errors: list[str] = []
    if spec.target_fleet not in ALLOWED_CUDA_FLEETS:
        errors.append("unapproved_target_fleet")
    if spec.target_b1_tok_s < round(spec.sota_b1_tok_s * 1.1, 2):
        errors.append("target_below_sota_plus_10pct")
    if not spec.stage_dir.startswith("/srv/models/"):
        errors.append("download_001_stage_path_required")
    if spec.architecture == "River1ForCausalLM" and spec.mandatory_prefix_bos != 128000:
        errors.append("river1_missing_bos_128000")
    if spec.architecture == "River1ForCausalLM" and spec.engram_layers != (1, 30):
        errors.append("river1_engram_layers_mismatch")
    return errors


def render_launch_env(profile_id: str) -> dict[str, str]:
    spec = get_river_profile(profile_id)
    errors = validate_river_profile(spec)
    if errors:
        raise ValueError(",".join(errors))
    env = {
        "SPARKPIPE_MODEL_ID": spec.model_id,
        "SPARKPIPE_ARCH": spec.architecture,
        "SPARKPIPE_QUANT": spec.quant,
        "SPARKPIPE_TP": str(spec.tp),
        "SPARKPIPE_STAGE_DIR": spec.stage_dir,
        "SPARKPIPE_OUTPUT_VOCAB": str(spec.output_vocab_size),
        "SPARKPIPE_NO_DIRECT_DOWNLOAD": "1",
    }
    if spec.mandatory_prefix_bos is not None:
        env["SPARKPIPE_MANDATORY_PREFIX_BOS"] = str(spec.mandatory_prefix_bos)
    if spec.engram_layers:
        env["SPARKPIPE_ENGRAM_LAYERS"] = ",".join(str(layer) for layer in spec.engram_layers)
    return env


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "--list":
        payload = [asdict(spec) for spec in RIVER_PROFILES]
        print(json.dumps(payload, indent=2))
        return 0
    print(json.dumps(render_launch_env(args[0]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

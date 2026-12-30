#!/usr/bin/env python3
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CC = os.environ.get("CC", "cc")
SHA = "0" * 64

ADAPTERS = (
    (
        "ergo",
        "modules/ergo_tp16_resident_decode_stage/source/spark_ergo_tp16_stage_serving.c",
        ["modules/ergo_tp16_resident_decode_stage/include"],
        [
            f'-DERGO_TP16_CONTRACT_SHA256="{SHA}"',
            "-DERGO_TP_DEGREE=16u",
            '-DERGO_ADAPTER_ID="ergo-tp16"',
            '-DERGO_MODULE_TAG="ergo_stage"',
        ],
        "SparkErgoTp16StageModel",
        16,
        1,
    ),
    (
        "kexaone2",
        "modules/kexaone2_tp16_resident_decode_stage/source/spark_kexaone2_tp16_stage_serving.c",
        ["modules/kexaone2_tp16_resident_decode_stage/include"],
        [
            f'-DKEXAONE2_TP16_CONTRACT_SHA256="{SHA}"',
            "-DKEXAONE2_TP_DEGREE=16u",
            '-DKEXAONE2_ADAPTER_ID="kexaone2-tp16"',
            '-DKEXAONE2_MODULE_TAG="kexaone2_stage"',
        ],
        "SparkKexaone2Tp16StageModel",
        16,
        1,
    ),
    (
        "gemma4_26b",
        "modules/gemma4_26b_resident_decode_stage/source/spark_gemma4_26b_stage_serving.c",
        ["modules/gemma4_26b_resident_decode_stage/include"],
        [
            f'-DGEMMA4_26B_CONTRACT_SHA256="{SHA}"',
            "-DGEMMA4_26B_TP_DEGREE=16u",
            '-DGEMMA4_26B_ADAPTER_ID="gemma4_26b-tp16"',
            '-DGEMMA4_26B_MODULE_TAG="gemma4_26b_stage"',
            "-DGEMMA4_26B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DGEMMA4_26B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkGemma4_26bStageModel",
        16,
        1,
    ),
    (
        "gemma4_26b_tp1",
        "modules/gemma4_26b_resident_decode_stage/source/spark_gemma4_26b_stage_serving.c",
        ["modules/gemma4_26b_resident_decode_stage/include"],
        [
            f'-DGEMMA4_26B_CONTRACT_SHA256="{SHA}"',
            "-DGEMMA4_26B_TP_DEGREE=1u",
            '-DGEMMA4_26B_ADAPTER_ID="gemma4_26b-tp1"',
            '-DGEMMA4_26B_MODULE_TAG="gemma4_26b_tp1_stage"',
            "-DGEMMA4_26B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DGEMMA4_26B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkGemma4_26bStageModel",
        1,
        1,
    ),
    (
        "gemma4_31b",
        "modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_serving.c",
        ["modules/gemma4_31b_resident_decode_stage/include"],
        [
            f'-DGEMMA4_31B_CONTRACT_SHA256="{SHA}"',
            "-DGEMMA4_31B_TP_DEGREE=16u",
            '-DGEMMA4_31B_ADAPTER_ID="gemma4_31b-tp16"',
            '-DGEMMA4_31B_MODULE_TAG="gemma4_31b_stage"',
            "-DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkGemma4_31bStageModel",
        16,
        1,
    ),
    (
        "gemma4_31b_tp4",
        "modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_serving.c",
        ["modules/gemma4_31b_resident_decode_stage/include"],
        [
            f'-DGEMMA4_31B_CONTRACT_SHA256="{SHA}"',
            "-DGEMMA4_31B_TP_DEGREE=4u",
            '-DGEMMA4_31B_ADAPTER_ID="gemma4_31b-tp4"',
            '-DGEMMA4_31B_MODULE_TAG="gemma4_31b_tp4_stage"',
            "-DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkGemma4_31bStageModel",
        4,
        1,
    ),
    (
        "muse_glimmer",
        "modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_serving.c",
        ["modules/muse_glimmer_tp16_resident_decode_stage/include"],
        [
            f'-DMUSE_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMUSE_TP_DEGREE=16u",
            '-DMUSE_ADAPTER_ID="muse_glimmer-tp16"',
            '-DMUSE_MODULE_TAG="muse_glimmer_stage"',
            "-DMUSE_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkMuseTp16StageModel",
        16,
        1,
    ),
    (
        "muse_glimmer_tp1",
        "modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_serving.c",
        ["modules/muse_glimmer_tp16_resident_decode_stage/include"],
        [
            f'-DMUSE_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMUSE_TP_DEGREE=1u",
            '-DMUSE_ADAPTER_ID="muse_glimmer-tp1"',
            '-DMUSE_MODULE_TAG="muse_glimmer_tp1_stage"',
            "-DMUSE_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
        ],
        "SparkMuseTp16StageModel",
        1,
        1,
    ),
    (
        "muse_spark",
        "modules/muse_spark_tp16_resident_decode_stage/source/spark_muse_spark_tp16_stage_serving.c",
        ["modules/muse_spark_tp16_resident_decode_stage/include"],
        [
            f'-DMUSE_SPARK_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMUSE_SPARK_TP_DEGREE=16u",
            '-DMUSE_SPARK_ADAPTER_ID="muse_spark-tp16"',
            '-DMUSE_SPARK_MODULE_TAG="muse_spark_stage"',
        ],
        "SparkMuseSparkTp16StageModel",
        1,
        1,
    ),
    (
        "laguna",
        "modules/laguna_tp16_resident_decode_stage/source/spark_laguna_tp16_stage_serving.c",
        ["modules/laguna_tp16_resident_decode_stage/include"],
        [
            f'-DLAGUNA_TP16_CONTRACT_SHA256="{SHA}"',
            "-DLAGUNA_TP_DEGREE=16u",
            '-DLAGUNA_ADAPTER_ID="laguna-tp16"',
            '-DLAGUNA_MODULE_TAG="laguna_stage"',
        ],
        "SparkLagunaTp16StageModel",
        16,
        1,
    ),
    (
        "hy4",
        "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c",
        ["modules/hy4_tp16_resident_decode_stage/include"],
        [f'-DHY4_TP16_CONTRACT_SHA256="{SHA}"'],
        "SparkHy4Tp16StageModel",
        16,
        1,
    ),
    (
        "hy4_fp8",
        "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c",
        ["modules/hy4_tp16_resident_decode_stage/include"],
        [f'-DHY4_TP16_CONTRACT_SHA256="{SHA}"', "-DHY4_FP8=1"],
        "SparkHy4Tp16StageModel",
        16,
        1,
    ),
    (
        "hy4_flash_fp8",
        "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c",
        ["modules/hy4_tp16_resident_decode_stage/include"],
        [f'-DHY4_TP16_CONTRACT_SHA256="{SHA}"', "-DHY4_FLASH=1"],
        "SparkHy4Tp16StageModel",
        64,
        4,
    ),
    (
        "hy4_flash_bf16",
        "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c",
        ["modules/hy4_tp16_resident_decode_stage/include"],
        [f'-DHY4_TP16_CONTRACT_SHA256="{SHA}"', "-DHY4_FLASH=1", "-DHY4_FLASH_BF16=1"],
        "SparkHy4Tp16StageModel",
        64,
        4,
    ),
    (
        "mimo26_pro",
        "modules/mimo26_pro_tp16_resident_decode_stage/source/spark_mimo26_pro_tp16_stage_serving.c",
        ["modules/mimo26_pro_tp16_resident_decode_stage/include"],
        [
            f'-DMIMO26_PRO_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMIMO26_PRO_TP_DEGREE=16u",
            '-DMIMO26_PRO_ADAPTER_ID="mimo26_pro-tp16"',
            '-DMIMO26_PRO_MODULE_TAG="mimo26_pro_tp16_stage"',
        ],
        "SparkMimoProModel",
        16,
        1,
    ),
    (
        "mimo26_flash",
        "modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_serving.c",
        ["modules/mimo26_flash_tp16_resident_decode_stage/include"],
        [
            f'-DMIMO26_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMIMO26_FLASH_TP_DEGREE=16u",
            '-DMIMO26_FLASH_ADAPTER_ID="mimo26_flash-tp16"',
            '-DMIMO26_FLASH_MODULE_TAG="mimo26_flash_tp16_stage"',
        ],
        "SparkMimoFlashModel",
        16,
        1,
    ),
    (
        "mimo26_flash_tp4",
        "modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_serving.c",
        ["modules/mimo26_flash_tp16_resident_decode_stage/include"],
        [
            f'-DMIMO26_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMIMO26_FLASH_TP_DEGREE=4u",
            '-DMIMO26_FLASH_ADAPTER_ID="mimo26_flash-tp4"',
            '-DMIMO26_FLASH_MODULE_TAG="mimo26_flash_tp4_stage"',
        ],
        "SparkMimoFlashModel",
        4,
        1,
    ),
    (
        "glm53_full",
        "modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c",
        ["modules/glm53_full_tp16_resident_decode_stage/include", "model-families/glm52/include"],
        [
            f'-DGLM53_FULL_CONTRACT_SHA256="{SHA}"',
            '-DGLM53_FULL_MODEL_REVISION="test"',
            "-DGLM53_FULL_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DGLM53_FULL_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGLM53_FULL_ADAPTER_ID="glm53_full-tp16"',
            '-DGLM53_FULL_MODEL_ID="zai-org/GLM-5.3"',
            '-DGLM53_FULL_MODULE_TAG="glm53_full"',
        ],
        "SparkGlm53FullModel",
        16,
        1,
    ),
    (
        "axk2",
        "modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_serving.c",
        ["modules/axk2_tp16_resident_decode_stage/include", "model-families/glm52/include"],
        [f'-DAXK2_CONTRACT_SHA256="{SHA}"', '-DAXK2_MODEL_REVISION="test"'],
        "SparkAxk2StageModel",
        16,
        1,
    ),
    (
        "glm53_flash",
        "modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c",
        ["modules/glm53_flash_tp16_resident_decode_stage/include", "model-families/glm5_next/include"],
        [
            f'-DGLM53_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DGLM53_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGLM53_FLASH_ADAPTER_ID="glm53_flash-tp16"',
            '-DGLM53_FLASH_MODULE_TAG="glm53_flash"',
            '-DGLM53_FLASH_MODEL_ID="zai-org/GLM-5.3-Flash"',
            '-DGLM53_FLASH_MODEL_REVISION="test"',
            '-DGLM53_FLASH_PROGRAM="glm53_flash"',
            "-DGLM53_FLASH_TP_DEGREE=16u",
        ],
        "SparkGlm53FlashModel",
        64,
        4,
    ),
    (
        "glm53_flash_tp4",
        "modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c",
        ["modules/glm53_flash_tp16_resident_decode_stage/include", "model-families/glm5_next/include"],
        [
            f'-DGLM53_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DGLM53_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGLM53_FLASH_ADAPTER_ID="glm53_flash-tp4"',
            '-DGLM53_FLASH_MODULE_TAG="glm53_flash_tp4_stage"',
            '-DGLM53_FLASH_MODEL_ID="zai-org/GLM-5.3-Flash"',
            '-DGLM53_FLASH_MODEL_REVISION="test"',
            '-DGLM53_FLASH_PROGRAM="glm53_flash"',
            "-DGLM53_FLASH_TP_DEGREE=4u",
        ],
        "SparkGlm53FlashModel",
        16,
        4,
    ),
    (
        "glm53_flash_tp1",
        "modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c",
        ["modules/glm53_flash_tp16_resident_decode_stage/include", "model-families/glm5_next/include"],
        [
            f'-DGLM53_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DGLM53_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGLM53_FLASH_ADAPTER_ID="glm53_flash-tp1"',
            '-DGLM53_FLASH_MODULE_TAG="glm53_flash_tp1_stage"',
            '-DGLM53_FLASH_MODEL_ID="zai-org/GLM-5.3-Flash"',
            '-DGLM53_FLASH_MODEL_REVISION="test"',
            '-DGLM53_FLASH_PROGRAM="glm53_flash"',
            "-DGLM53_FLASH_TP_DEGREE=1u",
        ],
        "SparkGlm53FlashModel",
        4,
        4,
    ),
    (
        "sage21_flash",
        "modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c",
        ["modules/glm53_flash_tp16_resident_decode_stage/include", "model-families/glm5_next/include"],
        [
            f'-DGLM53_FLASH_TP16_CONTRACT_SHA256="{SHA}"',
            "-DGLM53_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGLM53_FLASH_ADAPTER_ID="sage21_flash-tp16"',
            '-DGLM53_FLASH_MODULE_TAG="sage21_flash_stage"',
            '-DGLM53_FLASH_MODEL_ID="internlm/Sage-S2.1-Flash-FP8"',
            '-DGLM53_FLASH_MODEL_REVISION="716e6436905650b7be93e1b7dedfb0bb95afd3a3"',
            "-DSAGE21_FLASH=1",
            '-DGLM53_FLASH_PROGRAM="sage21_flash"',
            "-DGLM53_FLASH_TP_DEGREE=16u",
        ],
        "SparkGlm53FlashModel",
        64,
        4,
    ),
    (
        "qwen38_flash",
        "modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_serving.c",
        ["modules/qwen38_flash_resident_decode_stage/include"],
        [
            f'-DQWEN38_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DQWEN38_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DQWEN38_FLASH_ADAPTER_ID="qwen38_flash-tp16"',
            '-DQWEN38_FLASH_MODULE_TAG="qwen38_flash"',
            "-DQWEN38_FLASH_TP_DEGREE=16u",
        ],
        "SparkQwen38FlashStageModel",
        0,
        0,
    ),
    (
        "qwen38_flash_tp4",
        "modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_serving.c",
        ["modules/qwen38_flash_resident_decode_stage/include"],
        [
            f'-DQWEN38_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DQWEN38_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DQWEN38_FLASH_ADAPTER_ID="qwen38_flash-tp4"',
            '-DQWEN38_FLASH_MODULE_TAG="qwen38_flash_tp4_stage"',
            "-DQWEN38_FLASH_TP_DEGREE=4u",
        ],
        "SparkQwen38FlashStageModel",
        0,
        0,
    ),
    (
        "qwen4_35b",
        "modules/qwen4_35b_resident_decode_stage/source/spark_qwen4_35b_stage_serving.c",
        ["modules/qwen4_35b_resident_decode_stage/include"],
        [
            f'-DQWEN4_35B_CONTRACT_SHA256="{SHA}"',
            "-DQWEN4_35B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DQWEN4_35B_ADAPTER_ID="qwen4_35b-tp16"',
            '-DQWEN4_35B_MODULE_TAG="qwen4_35b"',
            "-DQWEN4_35B_TP_DEGREE=16u",
        ],
        "SparkQwen4_35bStageModel",
        0,
        0,
    ),
    (
        "qwen4_35b_tp4",
        "modules/qwen4_35b_resident_decode_stage/source/spark_qwen4_35b_stage_serving.c",
        ["modules/qwen4_35b_resident_decode_stage/include"],
        [
            f'-DQWEN4_35B_CONTRACT_SHA256="{SHA}"',
            "-DQWEN4_35B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DQWEN4_35B_ADAPTER_ID="qwen4_35b-tp4"',
            '-DQWEN4_35B_MODULE_TAG="qwen4_35b_tp4_stage"',
            "-DQWEN4_35B_TP_DEGREE=4u",
        ],
        "SparkQwen4_35bStageModel",
        0,
        0,
    ),
    (
        "qwen4_35b_tp1",
        "modules/qwen4_35b_resident_decode_stage/source/spark_qwen4_35b_stage_serving.c",
        ["modules/qwen4_35b_resident_decode_stage/include"],
        [
            f'-DQWEN4_35B_CONTRACT_SHA256="{SHA}"',
            "-DQWEN4_35B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DQWEN4_35B_ADAPTER_ID="qwen4_35b-tp1"',
            '-DQWEN4_35B_MODULE_TAG="qwen4_35b_tp1_stage"',
            "-DQWEN4_35B_TP_DEGREE=1u",
        ],
        "SparkQwen4_35bStageModel",
        0,
        0,
    ),
    (
        "ling3",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="ling3_flash-tp16"', '-DLING3_MODULE_TAG="ling3_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "ling31_flash",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLING31_FLASH=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="ling31_flash-tp16"', '-DLING3_MODULE_TAG="ling31_flash_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "ling32_air",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLING32_AIR=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="ling32_air-tp16"', '-DLING3_MODULE_TAG="ling32_air_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "ling32_air_tp4",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLING32_AIR=1", "-DLING3_TP_DEGREE=4u", '-DLING3_ADAPTER_ID="ling32_air-tp4"', '-DLING3_MODULE_TAG="ling32_air_tp4_stage"'],
        "SparkLing3StageModel",
        4,
        1,
    ),
    (
        "lingsante31_flash_mxfp4",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLINGSANTE31_FLASH_MXFP4=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="lingsante31_flash_mxfp4-tp16"', '-DLING3_MODULE_TAG="lingsante31_flash_mxfp4_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "lingsante31_flash",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLINGSANTE31_FLASH=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="lingsante31_flash-tp16"', '-DLING3_MODULE_TAG="lingsante31_flash_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "lingsante31_air_mxfp4",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLINGSANTE31_AIR_MXFP4=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="lingsante31_air_mxfp4-tp16"', '-DLING3_MODULE_TAG="lingsante31_air_mxfp4_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "lingsante31_air_bf16",
        "modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c",
        ["modules/ling3_resident_decode_stage/include", "model-families/ling/include"],
        [f'-DLING3_CONTRACT_SHA256="{SHA}"', "-DLINGSANTE31_AIR_BF16=1", "-DLING3_TP_DEGREE=16u", '-DLING3_ADAPTER_ID="lingsante31_air_bf16-tp16"', '-DLING3_MODULE_TAG="lingsante31_air_bf16_stage"'],
        "SparkLing3StageModel",
        16,
        1,
    ),
    (
        "daisyrose_27b_fp8",
        "modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c",
        ["modules/qwen38_27b_resident_decode_stage/include"],
        [
            f'-DQWEN38_27B_CONTRACT_SHA256="{SHA}"',
            "-DDAISYROSE_27B=1",
            "-DQWEN38_27B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DQWEN38_27B_TP_DEGREE=16u",
            '-DQWEN38_27B_ADAPTER_ID="daisyrose_27b_fp8-tp16"',
            '-DQWEN38_27B_MODULE_TAG="daisyrose_27b_fp8_stage"',
        ],
        "SparkQwen38_27bStageModel",
        16,
        1,
    ),
    (
        "daisyrose_27b_bf16",
        "modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c",
        ["modules/qwen38_27b_resident_decode_stage/include"],
        [
            f'-DQWEN38_27B_CONTRACT_SHA256="{SHA}"',
            "-DDAISYROSE_27B=1",
            "-DQWEN38_27B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DQWEN38_27B_TP_DEGREE=16u",
            '-DQWEN38_27B_ADAPTER_ID="daisyrose_27b_bf16-tp16"',
            '-DQWEN38_27B_MODULE_TAG="daisyrose_27b_bf16_stage"',
        ],
        "SparkQwen38_27bStageModel",
        16,
        1,
    ),
    (
        "intern_s2_397b_bf16",
        "modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_serving.c",
        ["modules/qwen38_max_resident_decode_stage/include"],
        [
            f'-DQWEN38_MAX_CONTRACT_SHA256="{SHA}"',
            "-DINTERN_S2_397B=1",
            "-DQWEN38_MAX_TP_DEGREE=16u",
            '-DQWEN38_MAX_ADAPTER_ID="intern_s2_397b_bf16-tp16"',
            '-DQWEN38_MAX_MODULE_TAG="intern_s2_397b_bf16_stage"',
        ],
        "SparkQwen38MaxStageModel",
        16,
        1,
    ),
    (
        "motif3",
        "modules/motif3_tp16_resident_decode_stage/source/spark_motif3_tp16_stage_serving.c",
        ["modules/motif3_tp16_resident_decode_stage/include", "model-families/motif/include"],
        [
            f'-DMOTIF3_TP16_CONTRACT_SHA256="{SHA}"',
            "-DMOTIF3_TP_DEGREE=16u",
            '-DMOTIF3_ADAPTER_ID="motif3-tp16"',
            '-DMOTIF3_MODULE_TAG="motif3_stage"',
        ],
        "SparkMotif3Tp16StageModel",
        16,
        1,
    ),
    (
        "inkling2_small_tp16",
        "modules/inkling2_small_tp16_resident_decode_stage/source/spark_inkling2_small_tp16_stage_serving.c",
        ["modules/inkling2_small_tp16_resident_decode_stage/include"],
        [
            f'-DINKLING2_SMALL_TP16_CONTRACT_SHA256="{SHA}"',
            "-DINKLING2_SMALL_TP_DEGREE=16u",
            '-DINKLING2_SMALL_ADAPTER_ID="inkling2_small-tp16"',
            '-DINKLING2_SMALL_MODULE_TAG="inkling2_small_stage"',
        ],
        "SparkInkling2SmallTp16StageModel",
        1,
        1,
    ),
    (
        "raon1_mini_tp16",
        "modules/raon1_resident_decode_stage/source/spark_raon1_stage_serving.c",
        ["modules/raon1_resident_decode_stage/include"],
        [
            "-DRAON1_TP_DEGREE=16u",
            '-DRAON1_ADAPTER_ID="raon1_mini-tp16"',
            '-DRAON1_MODULE_TAG="raon1_mini_tp16_stage"',
            '-DRAON1_MODEL_ID="KRAFTON/Raon-1-Mini"',
            '-DRAON1_PROGRAM="raon1_mini"',
            "-DRAON1_LAYERS=25u",
            "-DRAON1_MLA_LAYERS=7u",
            "-DRAON1_HIDDEN=2560u",
            "-DRAON1_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DRAON1_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DRAON1_COLLECTIVE_MULT=1u",
            f'-DRAON1_CONTRACT_SHA256="{SHA}"',
        ],
        "SparkRaon1StageModel",
        1,
        1,
    ),
    (
        "raon1_nano_tp1",
        "modules/raon1_resident_decode_stage/source/spark_raon1_stage_serving.c",
        ["modules/raon1_resident_decode_stage/include"],
        [
            "-DRAON1_TP_DEGREE=1u",
            '-DRAON1_ADAPTER_ID="raon1_nano-tp1"',
            '-DRAON1_MODULE_TAG="raon1_nano_tp1_stage"',
            '-DRAON1_MODEL_ID="KRAFTON/Raon-1-Nano"',
            '-DRAON1_PROGRAM="raon1_nano"',
            "-DRAON1_LAYERS=24u",
            "-DRAON1_MLA_LAYERS=6u",
            "-DRAON1_HIDDEN=1536u",
            "-DRAON1_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DRAON1_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DRAON1_COLLECTIVE_MULT=4u",
            f'-DRAON1_CONTRACT_SHA256="{SHA}"',
        ],
        "SparkRaon1StageModel",
        1,
        1,
    ),
    (
        "raon1_nano_tp16",
        "modules/raon1_resident_decode_stage/source/spark_raon1_stage_serving.c",
        ["modules/raon1_resident_decode_stage/include"],
        [
            "-DRAON1_TP_DEGREE=16u",
            '-DRAON1_ADAPTER_ID="raon1_nano-tp16"',
            '-DRAON1_MODULE_TAG="raon1_nano_tp16_stage"',
            '-DRAON1_MODEL_ID="KRAFTON/Raon-1-Nano"',
            '-DRAON1_PROGRAM="raon1_nano"',
            "-DRAON1_LAYERS=24u",
            "-DRAON1_MLA_LAYERS=6u",
            "-DRAON1_HIDDEN=1536u",
            "-DRAON1_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DRAON1_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DRAON1_COLLECTIVE_MULT=4u",
            f'-DRAON1_CONTRACT_SHA256="{SHA}"',
        ],
        "SparkRaon1StageModel",
        1,
        1,
    ),
    (
        "mistral4_1t_nvfp4",
        "modules/mistral4_tp16_resident_decode_stage/source/spark_mistral4_tp16_stage_serving.c",
        ["modules/mistral4_tp16_resident_decode_stage/include", "model-families/mistral4/include"],
        [
            f'-DMISTRAL4_1T_CONTRACT_SHA256="{SHA}"',
            "-DMISTRAL4_1T_TP_DEGREE=16u",
            '-DMISTRAL4_1T_MODEL_REVISION="b8897f6fc5e8"',
            "-DMISTRAL4_1T_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1",
            '-DMISTRAL4_1T_ADAPTER_ID="mistral4-1t-nvfp4-tp16"',
            '-DMISTRAL4_1T_MODEL_ID="mistralai/Mistral-Large-4-1T-A52B-NVFP4"',
            '-DMISTRAL4_1T_MODULE_TAG="mistral4_1t_nvfp4_tp16_stage"',
        ],
        "SparkMistral4Tp16StageModel",
        16,
        1,
    ),
    (
        "mistral4_1t_mxfp4",
        "modules/mistral4_tp16_resident_decode_stage/source/spark_mistral4_tp16_stage_serving.c",
        ["modules/mistral4_tp16_resident_decode_stage/include", "model-families/mistral4/include"],
        [
            f'-DMISTRAL4_1T_CONTRACT_SHA256="{SHA}"',
            "-DMISTRAL4_1T_TP_DEGREE=16u",
            '-DMISTRAL4_1T_MODEL_REVISION="793c850b6b81"',
            "-DMISTRAL4_1T_EXPERT_CODEC=SPARK_WEIGHT_CODEC_MXFP4_E2M1",
            '-DMISTRAL4_1T_ADAPTER_ID="mistral4-1t-mxfp4-tp16"',
            '-DMISTRAL4_1T_MODEL_ID="mistralai/Mistral-Large-4-1T-A52B-MXFP4"',
            '-DMISTRAL4_1T_MODULE_TAG="mistral4_1t_mxfp4_tp16_stage"',
        ],
        "SparkMistral4Tp16StageModel",
        16,
        1,
    ),
    (
        "ernie55_flash_mxfp4",
        "modules/ernie55_tp16_resident_decode_stage/source/spark_ernie55_tp16_stage_serving.c",
        ["modules/ernie55_tp16_resident_decode_stage/include", "model-families/ernie55/include"],
        [
            f'-DERNIE55_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DERNIE55_FLASH_TP_DEGREE=16u",
            '-DERNIE55_FLASH_MODEL_REVISION="ace1100dcde7"',
            "-DERNIE55_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_MXFP4_E2M1",
            '-DERNIE55_FLASH_ADAPTER_ID="ernie55-flash-mxfp4-tp16"',
            '-DERNIE55_FLASH_MODEL_ID="baidu/ERNIE-5.5-Flash-Preview"',
            '-DERNIE55_FLASH_MODULE_TAG="ernie55_flash_mxfp4_tp16_stage"',
        ],
        "SparkErnie55Tp16StageModel",
        0,
        0,
    ),
    (
        "ernie55_flash_fp8",
        "modules/ernie55_tp16_resident_decode_stage/source/spark_ernie55_tp16_stage_serving.c",
        ["modules/ernie55_tp16_resident_decode_stage/include", "model-families/ernie55/include"],
        [
            f'-DERNIE55_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DERNIE55_FLASH_TP_DEGREE=16u",
            '-DERNIE55_FLASH_MODEL_REVISION="be26a1d08b61"',
            "-DERNIE55_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DERNIE55_FLASH_ADAPTER_ID="ernie55-flash-fp8-tp16"',
            '-DERNIE55_FLASH_MODEL_ID="baidu/ERNIE-5.5-Flash-Preview-FP8"',
            '-DERNIE55_FLASH_MODULE_TAG="ernie55_flash_fp8_tp16_stage"',
        ],
        "SparkErnie55Tp16StageModel",
        0,
        0,
    ),
    (
        "gigachat4_37b_fp8",
        "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c",
        ["modules/gigachat4_tp16_resident_decode_stage/include", "model-families/gigachat4/include"],
        [
            f'-DGIGACHAT4_CONTRACT_SHA256="{SHA}"',
            '-DGIGACHAT4_MODEL_REVISION="1b4ca599016a"',
            "-DGIGACHAT4_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGIGACHAT4_ADAPTER_ID="gigachat4-37b-fp8-tp16"',
            '-DGIGACHAT4_MODEL_ID="ai-sage/GigaChat4-37B-A4B"',
            '-DGIGACHAT4_MODULE_TAG="gigachat4_37b_fp8_tp16_stage"',
            '-DGIGACHAT4_PROGRAM="gigachat4_37b"',
            "-DGIGACHAT4_VARIANT_HIDDEN=SPARK_GIGACHAT4_37B_HIDDEN",
            "-DGIGACHAT4_VARIANT_LAYERS=SPARK_GIGACHAT4_37B_LAYERS",
            "-DGIGACHAT4_VARIANT_FULL_LAYERS=SPARK_GIGACHAT4_37B_FULL_LAYERS",
            "-DGIGACHAT4_VARIANT_RUNNER=SparkGigaChat437bTp16StageModel",
            "-DGIGACHAT4_TP_DEGREE=16u",
        ],
        "SparkGigaChat437bTp16StageModel",
        16,
        1,
    ),
    (
        "gigachat4_37b_fp8_tp1",
        "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c",
        ["modules/gigachat4_tp16_resident_decode_stage/include", "model-families/gigachat4/include"],
        [
            f'-DGIGACHAT4_CONTRACT_SHA256="{SHA}"',
            '-DGIGACHAT4_MODEL_REVISION="1b4ca599016a"',
            "-DGIGACHAT4_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGIGACHAT4_ADAPTER_ID="gigachat4-37b-fp8-tp1"',
            '-DGIGACHAT4_MODEL_ID="ai-sage/GigaChat4-37B-A4B"',
            '-DGIGACHAT4_MODULE_TAG="gigachat4_37b_fp8_tp1_stage"',
            '-DGIGACHAT4_PROGRAM="gigachat4_37b"',
            "-DGIGACHAT4_VARIANT_HIDDEN=SPARK_GIGACHAT4_37B_HIDDEN",
            "-DGIGACHAT4_VARIANT_LAYERS=SPARK_GIGACHAT4_37B_LAYERS",
            "-DGIGACHAT4_VARIANT_FULL_LAYERS=SPARK_GIGACHAT4_37B_FULL_LAYERS",
            "-DGIGACHAT4_VARIANT_RUNNER=SparkGigaChat437bTp16StageModel",
            "-DGIGACHAT4_TP_DEGREE=1u",
        ],
        "SparkGigaChat437bTp16StageModel",
        1,
        1,
    ),
    (
        "gigachat4_37b_fp8_tp4",
        "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c",
        ["modules/gigachat4_tp16_resident_decode_stage/include", "model-families/gigachat4/include"],
        [
            f'-DGIGACHAT4_CONTRACT_SHA256="{SHA}"',
            '-DGIGACHAT4_MODEL_REVISION="1b4ca599016a"',
            "-DGIGACHAT4_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGIGACHAT4_ADAPTER_ID="gigachat4-37b-fp8-tp4"',
            '-DGIGACHAT4_MODEL_ID="ai-sage/GigaChat4-37B-A4B"',
            '-DGIGACHAT4_MODULE_TAG="gigachat4_37b_fp8_tp4_stage"',
            '-DGIGACHAT4_PROGRAM="gigachat4_37b"',
            "-DGIGACHAT4_VARIANT_HIDDEN=SPARK_GIGACHAT4_37B_HIDDEN",
            "-DGIGACHAT4_VARIANT_LAYERS=SPARK_GIGACHAT4_37B_LAYERS",
            "-DGIGACHAT4_VARIANT_FULL_LAYERS=SPARK_GIGACHAT4_37B_FULL_LAYERS",
            "-DGIGACHAT4_VARIANT_RUNNER=SparkGigaChat437bTp16StageModel",
            "-DGIGACHAT4_TP_DEGREE=4u",
        ],
        "SparkGigaChat437bTp16StageModel",
        4,
        1,
    ),
    (
        "gigachat4_37b_bf16",
        "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c",
        ["modules/gigachat4_tp16_resident_decode_stage/include", "model-families/gigachat4/include"],
        [
            f'-DGIGACHAT4_CONTRACT_SHA256="{SHA}"',
            '-DGIGACHAT4_MODEL_REVISION="1d0e8225215d"',
            "-DGIGACHAT4_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_BF16",
            "-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16",
            '-DGIGACHAT4_ADAPTER_ID="gigachat4-37b-bf16-tp16"',
            '-DGIGACHAT4_MODEL_ID="ai-sage/GigaChat4-37B-A4B-bf16"',
            '-DGIGACHAT4_MODULE_TAG="gigachat4_37b_bf16_tp16_stage"',
            '-DGIGACHAT4_PROGRAM="gigachat4_37b"',
            "-DGIGACHAT4_VARIANT_HIDDEN=SPARK_GIGACHAT4_37B_HIDDEN",
            "-DGIGACHAT4_VARIANT_LAYERS=SPARK_GIGACHAT4_37B_LAYERS",
            "-DGIGACHAT4_VARIANT_FULL_LAYERS=SPARK_GIGACHAT4_37B_FULL_LAYERS",
            "-DGIGACHAT4_VARIANT_RUNNER=SparkGigaChat437bTp16StageModel",
            "-DGIGACHAT4_TP_DEGREE=16u",
        ],
        "SparkGigaChat437bTp16StageModel",
        16,
        1,
    ),
    (
        "gigachat4_708b_fp8",
        "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c",
        ["modules/gigachat4_tp16_resident_decode_stage/include", "model-families/gigachat4/include"],
        [
            f'-DGIGACHAT4_CONTRACT_SHA256="{SHA}"',
            '-DGIGACHAT4_MODEL_REVISION="4606462222c9"',
            "-DGIGACHAT4_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            "-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DGIGACHAT4_ADAPTER_ID="gigachat4-708b-fp8-tp16"',
            '-DGIGACHAT4_MODEL_ID="ai-sage/GigaChat4-708B-A41B"',
            '-DGIGACHAT4_MODULE_TAG="gigachat4_708b_fp8_tp16_stage"',
            '-DGIGACHAT4_PROGRAM="gigachat4_708b"',
            "-DGIGACHAT4_VARIANT_HIDDEN=SPARK_GIGACHAT4_708B_HIDDEN",
            "-DGIGACHAT4_VARIANT_LAYERS=SPARK_GIGACHAT4_708B_LAYERS",
            "-DGIGACHAT4_VARIANT_FULL_LAYERS=SPARK_GIGACHAT4_708B_FULL_LAYERS",
            "-DGIGACHAT4_VARIANT_RUNNER=SparkGigaChat4708bTp16StageModel",
            "-DGIGACHAT4_TP_DEGREE=16u",
        ],
        "SparkGigaChat4708bTp16StageModel",
        16,
        1,
    ),
    (
        "beam_bf16",
        "modules/beam_tp16_resident_decode_stage/source/spark_beam_tp16_stage_serving.c",
        ["modules/beam_tp16_resident_decode_stage/include", "model-families/beam/include"],
        [
            f'-DBEAM_TP16_CONTRACT_SHA256="{SHA}"',
            "-DBEAM_TP_DEGREE=16u",
            "-DBEAM_TP16_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_BF16",
            '-DBEAM_TP16_ADAPTER_ID="beam-bf16-tp16"',
            '-DBEAM_TP16_MODULE_TAG="beam_bf16_tp16_stage"',
        ],
        "SparkBeamTp16StageModel",
        16,
        1,
    ),
    (
        "beam_fp8",
        "modules/beam_tp16_resident_decode_stage/source/spark_beam_tp16_stage_serving.c",
        ["modules/beam_tp16_resident_decode_stage/include", "model-families/beam/include"],
        [
            f'-DBEAM_TP16_CONTRACT_SHA256="{SHA}"',
            "-DBEAM_TP_DEGREE=16u",
            "-DBEAM_TP16_WEIGHT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3",
            '-DBEAM_TP16_ADAPTER_ID="beam-fp8-tp16"',
            '-DBEAM_TP16_MODULE_TAG="beam_fp8_tp16_stage"',
        ],
        "SparkBeamTp16StageModel",
        16,
        1,
    ),
    (
        "keye_vl",
        "modules/keye_vl_tp16_resident_decode_stage/source/spark_keye_vl_tp16_stage_serving.c",
        ["modules/keye_vl_tp16_resident_decode_stage/include", "model-families/keye_vl/include"],
        [
            f'-DKEYE_VL_CONTRACT_SHA256="{SHA}"',
            "-DKEYE_VL_TP_DEGREE=16u",
            '-DKEYE_VL_ADAPTER_ID="keye_vl-tp16"',
            '-DKEYE_VL_MODULE_TAG="keye_vl_stage"',
        ],
        "SparkKeyeVlTp16StageModel",
        16,
        1,
    ),
    (
        "dsv41_flash",
        "modules/dsv41_flash_resident_decode_stage/source/spark_dsv41_flash_stage_serving.c",
        ["modules/dsv41_flash_resident_decode_stage/include"],
        [
            f'-DDSV41_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DDSV41_FLASH_TP_DEGREE=16u",
            '-DDSV41_FLASH_ADAPTER_ID="dsv41_flash-tp16"',
            '-DDSV41_FLASH_MODULE_TAG="dsv41_flash_stage"',
        ],
        "SparkDsv41StageModel",
        256,
        2,
    ),
    (
        "dsv41_flash_tp4",
        "modules/dsv41_flash_resident_decode_stage/source/spark_dsv41_flash_stage_serving.c",
        ["modules/dsv41_flash_resident_decode_stage/include"],
        [
            f'-DDSV41_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DDSV41_FLASH_TP_DEGREE=4u",
            '-DDSV41_FLASH_ADAPTER_ID="dsv41_flash-tp4"',
            '-DDSV41_FLASH_MODULE_TAG="dsv41_flash_tp4_stage"',
        ],
        "SparkDsv41StageModel",
        8,
        1,
    ),
    (
        "minimax_m31_flash",
        "modules/minimax_m31_flash_resident_decode_stage/source/spark_minimax_m31_flash_stage_serving.c",
        ["modules/minimax_m31_flash_resident_decode_stage/include"],
        [
            f'-DMINIMAX_M31_FLASH_CONTRACT_SHA256="{SHA}"',
            "-DMINIMAX_M31_FLASH_TP_DEGREE=16u",
            '-DMINIMAX_M31_FLASH_ADAPTER_ID="minimax_m31_flash-tp16"',
            '-DMINIMAX_M31_FLASH_MODULE_TAG="minimax_m31_flash_stage"',
        ],
        "SparkMinimaxM31FlashStageModel",
        1,
        1,
    ),
    (
        "step5_preview",
        "modules/step5_preview_resident_decode_stage/source/spark_step5_preview_stage_serving.c",
        ["modules/step5_preview_resident_decode_stage/include"],
        [
            f'-DSTEP5_PREVIEW_CONTRACT_SHA256="{SHA}"',
            "-DSTEP5_PREVIEW_TP_DEGREE=16u",
            '-DSTEP5_PREVIEW_ADAPTER_ID="step5_preview-tp16"',
            '-DSTEP5_PREVIEW_MODULE_TAG="step5_preview_stage"',
        ],
        "SparkStep5StageModel",
        1,
        1,
    ),
    (
        "solar_open2",
        "modules/solar_open2_tp16_resident_decode_stage/source/spark_solar_open2_tp16_stage_serving.c",
        ["modules/solar_open2_tp16_resident_decode_stage/include"],
        [
            f'-DSOLAR_OPEN2_CONTRACT_SHA256="{SHA}"',
            "-DSOLAR_OPEN2_TP_DEGREE=16u",
            '-DSOLAR_OPEN2_ADAPTER_ID="solar_open2-tp16"',
            '-DSOLAR_OPEN2_MODULE_TAG="solar_open2_stage"',
        ],
        "SparkSolarOpen2StageModel",
        16,
        1,
    ),
    (
        "inkling2_mini",
        "modules/inkling2_mini_resident_decode_stage/source/spark_inkling2_mini_stage_serving.c",
        ["modules/inkling2_mini_resident_decode_stage/include"],
        [
            f'-DINKLING2_MINI_CONTRACT_SHA256="{SHA}"',
        ],
        "SparkInkling2MiniStageModel",
        1,
        1,
    ),
)

HARNESS = """
#include <stdio.h>
#include <string.h>
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

const SparkModelServingAdapterInterface *SparkModelServingAdapterGetInterface(void);

const SparkStageRunnerModelInterface *RUNNER_SYMBOL(void)
{
	return 0;
}

static SparkModelServingAdapterDescriptor captured_descriptor;
static SparkModelServingAdapterInterface captured_interface;
static const SparkStageServingModel *captured_model;

static SparkStatus DummyInitialize(const SparkModelServingAdapterConfiguration *c, void **s) { (void)c; (void)s; return SPARK_STATUS_OK; }
static void DummyDestroy(void *s) { (void)s; }
static SparkStatus DummyValidate(void *s, const SparkModelServingSubmission *sub) { (void)s; (void)sub; return SPARK_STATUS_OK; }
static SparkStatus DummySubmit(void *s, const SparkModelServingSubmission *sub) { (void)s; (void)sub; return SPARK_STATUS_OK; }
static SparkStatus DummyPrefetch(void *s, const SparkModelServingSubmission *subs, uint32_t n) { (void)s; (void)subs; (void)n; return SPARK_STATUS_OK; }
static SparkStatus DummyResolve(void *s, const SparkModelServingSubmission *sub, uint32_t r) { (void)s; (void)sub; (void)r; return SPARK_STATUS_OK; }
static SparkStatus DummyProgress(void *s, uint32_t n) { (void)s; (void)n; return SPARK_STATUS_OK; }
static SparkStatus DummyQuiesce(void *s, uint64_t t) { (void)s; (void)t; return SPARK_STATUS_OK; }
static SparkStatus DummySnapshot(void *s, SparkModelServingAdapterSnapshot *st) { (void)s; (void)st; return SPARK_STATUS_OK; }
static SparkStatus DummyReset(void *s, uint64_t g) { (void)s; (void)g; return SPARK_STATUS_OK; }
static SparkStatus DummyCacheHint(void *s, const SparkModelServingCacheIdentity *id, uint32_t n) { (void)s; (void)id; (void)n; return SPARK_STATUS_OK; }
static SparkStatus DummyCacheProbe(void *s, const SparkModelServingCacheIdentity *id, uint32_t n, SparkModelServingCacheProbe *p) { (void)s; (void)id; (void)n; (void)p; return SPARK_STATUS_OK; }

const SparkModelServingAdapterInterface *SparkStageServingAdapterInterface(const SparkStageServingModel *model)
{
	uint32_t stage;
	captured_model = model;
	memset(&captured_descriptor, 0, sizeof(captured_descriptor));
	captured_descriptor.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	captured_descriptor.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES;
	captured_descriptor.adapter_id = model->adapter_id;
	captured_descriptor.model_id = model->model_id;
	captured_descriptor.model_revision = model->model_revision;
	captured_descriptor.driver_program_name = model->program;
	captured_descriptor.artifact_sha256 = model->contract_sha256;
	captured_descriptor.capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS |
		(model->speculative_tokens != 0u ? SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION : 0u) |
		(model->verify_rows != 0u ? SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY : 0u) |
		(model->tree_slot_grain != 0u ? SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY : 0u);
	captured_descriptor.stage_count = model->tp_degree;
	captured_descriptor.layer_count = model->layer_count;
	captured_descriptor.boundary_format = SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16;
	captured_descriptor.boundary_element_count = model->hidden;
	captured_descriptor.boundary_element_bytes = 2u;
	captured_descriptor.linear_weight_codec = model->linear_weight_codec;
	captured_descriptor.expert_weight_codec = model->expert_weight_codec;
	captured_descriptor.kv_cache_codec = SPARK_WEIGHT_CODEC_BF16;
	captured_descriptor.max_inflight_submission_count = 16u;
	captured_descriptor.max_active_sequence_count = SPARK_STAGE_SERVING_MAX_LANES;
	captured_descriptor.max_input_row_count = model->max_rows;
	captured_descriptor.max_resident_sequence_count = SPARK_STAGE_SERVING_MAX_LANES;
	captured_descriptor.max_output_token_count = SPARK_STAGE_SERVING_MAX_LANES * SPARK_STAGE_SERVING_CHAIN_TOKENS;
	captured_descriptor.max_speculative_token_count = model->speculative_tokens;
	for ( stage = 0u; stage < model->tp_degree; ++stage )
		captured_descriptor.stage_layer_counts[stage] = model->layer_count;
	captured_descriptor.minimum_efficient_submission_row_count = 1u;
	captured_descriptor.cache_block_token_count = model->cache_block_token_count;
	captured_descriptor.parallel_group_size = 0u;
	captured_descriptor.cache_checkpoint_token_count = model->cache_checkpoint_token_count;
	captured_descriptor.max_verify_row_count = model->verify_rows;
	captured_descriptor.tree_slot_grain = model->tree_slot_grain;
	memset(&captured_interface, 0, sizeof(captured_interface));
	captured_interface.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	captured_interface.interface_bytes = SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES;
	captured_interface.descriptor = &captured_descriptor;
	captured_interface.initialize = DummyInitialize;
	captured_interface.destroy = DummyDestroy;
	captured_interface.validate_submission = DummyValidate;
	captured_interface.submit = DummySubmit;
	captured_interface.prefetch = DummyPrefetch;
	captured_interface.resolve_prefetch = DummyResolve;
	captured_interface.progress = DummyProgress;
	captured_interface.quiesce = DummyQuiesce;
	captured_interface.snapshot = DummySnapshot;
	captured_interface.reset = DummyReset;
	captured_interface.cache_hint = DummyCacheHint;
	captured_interface.cache_probe = DummyCacheProbe;
	return &captured_interface;
}

int main(void)
{
	const SparkModelServingAdapterInterface *iface = SparkModelServingAdapterGetInterface();
	SparkStageKvConfiguration kv;
	uint32_t runner_grain;
	if ( iface == 0 || iface->descriptor == 0 || captured_model == 0 )
	{
		fprintf(stderr, "FAIL: null interface\\n");
		return 1;
	}
	if ( SparkModelServingAdapterValidateInterface(iface, 0u) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "FAIL: SparkModelServingAdapterValidateInterface rejected %s\\n", captured_model->adapter_id);
		return 1;
	}
	memset(&kv, 0, sizeof(kv));
	captured_model->kv_layout(0u, captured_model->tp_degree, &kv);
	{
		SparkKvCacheCapacityRequest req = kv.capacity_request;
		SparkKvCacheCapacityEstimate est;
		uint64_t arena_slot_bytes = (uint64_t)kv.arena_kv_head_count *
			(uint64_t)kv.arena_head_dim * (uint64_t)kv.arena_bytes_per_scalar;
		req.context_token_count = captured_model->cache_block_token_count;
		req.block_token_count = captured_model->cache_block_token_count;
		req.cache_bytes_per_rank = UINT64_C(1) << 34;
		if ( SparkKvCacheEstimateCapacity(&req, &est) != SPARK_STATUS_OK )
		{
			fprintf(stderr, "FAIL: SparkKvCacheEstimateCapacity rejected %s\\n", captured_model->adapter_id);
			return 1;
		}
		if ( est.attention_bytes_per_token_per_layer == 0u ||
		     est.bytes_per_block_per_layer != est.attention_bytes_per_token_per_layer * (uint64_t)captured_model->cache_block_token_count )
		{
			fprintf(stderr, "FAIL: bad capacity estimate for %s\\n", captured_model->adapter_id);
			return 1;
		}
		if ( req.fp8_scale_block_size == 0u )
		{
			uint64_t idx_per_layer = req.index_key_layer_count != 0u
				? est.index_key_bytes_per_token / (uint64_t)req.index_key_layer_count : 0u;
			if ( est.attention_bytes_per_token_per_layer != arena_slot_bytes &&
			     est.attention_bytes_per_token_per_layer + idx_per_layer != arena_slot_bytes )
			{
				fprintf(stderr, "FAIL: %s est_attn=%llu idx=%llu arena_slot=%llu\\n",
					captured_model->adapter_id,
					(unsigned long long)est.attention_bytes_per_token_per_layer,
					(unsigned long long)idx_per_layer,
					(unsigned long long)arena_slot_bytes);
				return 1;
			}
		}
	}
	runner_grain = (uint32_t)(EXPECTED_POOL_MULT) * kv.context_shard.degree * kv.context_shard.grain;
	if ( iface->descriptor->tree_slot_grain != (uint32_t)(EXPECTED_GRAIN) )
	{
		fprintf(stderr, "FAIL: %s tree_slot_grain=%u expected=%u\\n", captured_model->adapter_id, iface->descriptor->tree_slot_grain, (uint32_t)(EXPECTED_GRAIN));
		return 1;
	}
	if ( (uint32_t)(EXPECTED_GRAIN) != 0u && iface->descriptor->tree_slot_grain != runner_grain )
	{
		fprintf(stderr, "FAIL: %s tree_slot_grain=%u != runner_grain=%u\\n", captured_model->adapter_id, iface->descriptor->tree_slot_grain, runner_grain);
		return 1;
	}
	if ( ((iface->descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u) != ((uint32_t)(EXPECTED_GRAIN) != 0u) )
	{
		fprintf(stderr, "FAIL: %s TREE_VERIFY capability flag mismatch\\n", captured_model->adapter_id);
		return 1;
	}
	return 0;
}
"""


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="spark-tree-grain-") as directory:
        harness = pathlib.Path(directory) / "harness.c"
        harness.write_text(HARNESS, encoding="utf-8")
        for name, source, includes, defines, symbol, expected_grain, pool_mult in ADAPTERS:
            binary = pathlib.Path(directory) / f"check_{name}"
            cmd = [
                CC,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Iinclude",
                "-Isrc",
                "-Imodel-families/common/include",
                *[f"-I{inc}" for inc in includes],
                *defines,
                f"-DRUNNER_SYMBOL={symbol}",
                f"-DEXPECTED_GRAIN={expected_grain}u",
                f"-DEXPECTED_POOL_MULT={pool_mult}u",
                str(harness),
                source,
                "cache/kv_cache.c",
                "runtime/model_serving_adapter.c",
                "src/spark_io.c",
                "src/spark_speculation_tree_frame.c",
                "src/spark_status.c",
                "-o",
                str(binary),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
            subprocess.run([str(binary)], cwd=ROOT, check=True)
    tree_count = sum(1 for entry in ADAPTERS if entry[5] != 0)
    non_tree_count = len(ADAPTERS) - tree_count
    print(f"PASS test_tree_slot_grain_adapters: verified {tree_count} tree-enabled adapters and {non_tree_count} non-tree adapters")


if __name__ == "__main__":
    main()

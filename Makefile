CC ?= cc
AR ?= ar

CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O3 -g -pthread
CFLAGS += -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64
CORE_INCLUDE_FLAGS := -I. -Iinclude -Isrc
CUDA_STUB_INCLUDE_FLAGS := -Itests/cuda_stub -Imodel-families/common/include
DEVICE_CORE_SOURCES := runtime/device/device.c runtime/device/program.c
DEVICE_CUDA_STUB_TEST_SOURCES := $(DEVICE_CORE_SOURCES) tests/cuda_stub/device_stub.c
SPARKPIPE_TEST_CUDA_STUB_SOURCE := tests/cuda_stub/cuda_runtime_stub.c
MODEL_COMMON_INCLUDE_FLAGS := $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include
SPARKPIPE_DEVICE ?= nvrm
SPARKPIPE_DEVICE_FLAVOURS := nvrm
SPARK_BUILD_COMMIT ?= $(shell git rev-parse --short=9 HEAD 2>/dev/null || (test -r BUILD_COMMIT && cat BUILD_COMMIT) || printf unknown)
SPARK_BUILD_KERNEL_PROVIDER ?= skl2
ifneq ($(words $(SPARKPIPE_DEVICE)) $(filter $(SPARKPIPE_DEVICE),$(SPARKPIPE_DEVICE_FLAVOURS)),1 $(SPARKPIPE_DEVICE))
$(error SPARKPIPE_DEVICE=$(SPARKPIPE_DEVICE) is not a device flavour; the flavours are $(SPARKPIPE_DEVICE_FLAVOURS))
endif
GLM52_INCLUDE_FLAGS := $(MODEL_COMMON_INCLUDE_FLAGS) -Imodel-families/glm52/include
K3_INCLUDE_FLAGS := $(MODEL_COMMON_INCLUDE_FLAGS) -Imodel-families/k3/include
MODEL_FAMILY_INCLUDE_FLAGS := \
    -Imodel-families/common/include \
    -Imodel-families/glm52/include \
    -Imodel-families/k3/include
DEPLOYMENT_INCLUDE_FLAGS := $(CORE_INCLUDE_FLAGS) -Ideployment/include -Ideployment/src
CPPFLAGS ?= $(CORE_INCLUDE_FLAGS) $(MODEL_FAMILY_INCLUDE_FLAGS) -Ideployment/include -Ideployment/src
LDFLAGS ?=
LDLIBS ?= -ldl -pthread
CUDA_ARCH ?= sm_121a
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

spark-cc-supports = $(shell printf 'int main(void){return 0;}' | $(CC) $(1) -x c -c - -o /dev/null >/dev/null 2>&1 && printf '%s' '$(1)')
ifeq ($(UNAME_M),aarch64)
ARCH_TUNE_FLAGS ?= $(or $(call spark-cc-supports,-mcpu=neoverse-v2),$(call spark-cc-supports,-mcpu=native))
else ifeq ($(UNAME_M),arm64)
ARCH_TUNE_FLAGS ?= $(or $(call spark-cc-supports,-mcpu=native),$(call spark-cc-supports,-mcpu=apple-m1))
else ifeq ($(UNAME_M),x86_64)
ARCH_TUNE_FLAGS ?= $(call spark-cc-supports,-march=native)
else
ARCH_TUNE_FLAGS ?=
endif
CFLAGS += $(ARCH_TUNE_FLAGS)
ifeq ($(UNAME_S),Darwin)
SHARED_LIBRARY_FLAGS ?= -dynamiclib
SHARED_LIBRARY_EXT ?= dylib
else
SHARED_LIBRARY_FLAGS ?= -shared
SHARED_LIBRARY_EXT ?= so
endif
DEVICE_RUNTIME_DIR := build/runtime_libs
DEVICE_HOST_LIBRARY := $(DEVICE_RUNTIME_DIR)/libsparkpipe_device_host.$(SHARED_LIBRARY_EXT)
DEVICE_HOST_SOURCES := $(DEVICE_CORE_SOURCES) runtime/device/host/device_host.c
DEVICE_METAL_LIBRARY := $(DEVICE_RUNTIME_DIR)/libsparkpipe_device_metal.$(SHARED_LIBRARY_EXT)
DEVICE_NVRM_LIBRARY := $(DEVICE_RUNTIME_DIR)/libsparkpipe_device_nvrm.$(SHARED_LIBRARY_EXT)
DEVICE_KERNEL_DIR := $(DEVICE_RUNTIME_DIR)/sparkpipe_device_kernels
DEVICE_TENSOR_MAP_IMAGE := $(DEVICE_KERNEL_DIR)/tensor_map_build.cubin
DEVICE_PROGRAM_OPS_IMAGE := $(DEVICE_KERNEL_DIR)/program_ops.cubin
DEVICE_NVRM_SOURCES := $(DEVICE_CORE_SOURCES) src/spark_sha256.c $(wildcard runtime/device/nvrm/*.c)
NVRM_VENDOR := runtime/device/nvrm/vendor
NVRM_MODULE_RELEASES := 580.178.04 595.84
NVRM_MODULE_RELEASE ?= 580.178.04
ifneq ($(words $(filter $(NVRM_MODULE_RELEASE),$(NVRM_MODULE_RELEASES))),1)
$(error NVRM_MODULE_RELEASE=$(NVRM_MODULE_RELEASE) is not a pinned open kernel module release; the pins are $(NVRM_MODULE_RELEASES))
endif
NVRM_RELEASE_STAMP := build/nvrm_module_release
NVRM_RELEASE_DEPENDENCIES := runtime/device/nvrm/release/$(NVRM_MODULE_RELEASE)/nvrm_release.h $(NVRM_RELEASE_STAMP)
DEVICE_NVRM_INCLUDE_FLAGS := -Iruntime/device/nvrm/release/$(NVRM_MODULE_RELEASE) -I$(NVRM_VENDOR)/open-gpu-kernel-modules/$(NVRM_MODULE_RELEASE) -I$(NVRM_VENDOR)/open-gpu-doc
NVRM_COMPILE_FLAGS := -DSPARKPIPE_DEVICE_NVRM $(DEVICE_NVRM_INCLUDE_FLAGS)
DEVICE_FLAVOUR_LIBRARY := $(DEVICE_NVRM_LIBRARY)
ifeq ($(UNAME_S),Darwin)
DEVICE_LIBRARY_NAME_FLAGS = -install_name @rpath/$(notdir $@)
DEVICE_RPATH_FLAGS := -Wl,-rpath,@loader_path/runtime_libs
else
DEVICE_LIBRARY_NAME_FLAGS = -Wl,-soname,$(notdir $@)
DEVICE_RPATH_FLAGS := -Wl,-rpath,'$$ORIGIN/runtime_libs'
endif
DEVICE_FLAVOUR_LINK := -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS)
NVRM_DEVICE_LINK := $(DEVICE_FLAVOUR_LINK)
DEVICE_HEADERS := include/sparkpipe/spark_device.h include/sparkpipe/spark_skl2_bundle.h runtime/device/device_backend.h $(wildcard runtime/device/device_*.h)
DEVICE_NVRM_INPUTS := $(DEVICE_NVRM_SOURCES) $(DEVICE_HEADERS) $(wildcard runtime/device/nvrm/*.h) $(NVRM_RELEASE_DEPENDENCIES)
METAL_KERNEL_UNITS := inference/kernels/metal/norm.metal inference/kernels/metal/gemv.metal inference/kernels/metal/gemm.metal \
	inference/kernels/metal/recurrent.metal inference/kernels/metal/attention.metal inference/kernels/metal/elementwise.metal \
	inference/kernels/metal/hyper.metal inference/kernels/metal/ngram.metal inference/kernels/metal/collective.metal \
	inference/kernels/metal/sample.metal inference/kernels/metal/indexer.metal
METAL_KERNEL_INCLUDES := inference/kernels/metal/common.metal inference/kernels/metal/kernel_params.h inference/kernels/kernel_math.h
METAL_KERNEL_LIBRARY := $(DEVICE_RUNTIME_DIR)/sparkpipe_kernels.metallib
METAL_SKL2_BUNDLES := $(DEVICE_RUNTIME_DIR)/NormSkl2.skl2bin $(DEVICE_RUNTIME_DIR)/LinearSkl2.skl2bin
METAL_TEST_KERNEL_LIBRARY := build/metal/test_device_kernels.metallib
METAL_FLAGS := -std=metal4.0 -O3 -fno-fast-math -Wall -Werror -I.
METAL_TEST_FLAGS := -std=metal3.2 -O3 -fno-fast-math -Wall -Werror -I.
METAL_TOOLCHAIN := $(if $(filter Darwin,$(UNAME_S)),$(shell xcrun --find metal 2>/dev/null))
METAL4_TOOLCHAIN := $(if $(METAL_TOOLCHAIN),$(shell printf 'kernel void probe(){}' | xcrun -sdk macosx metal -std=metal4.0 -x metal -c - -o /dev/null 2>/dev/null && echo metal4))
HIDDEN_TRANSPORT_SPARK_HOST_RDMA := build/libhidden_transport_spark_host_rdma_verbs.$(SHARED_LIBRARY_EXT)

include sources.mk

CORE_SOURCES := $(SPARKPIPE_CORE_SOURCES)
MODEL_COMMON_SOURCES := $(SPARKPIPE_MODEL_COMMON_SOURCES)
DEPLOYMENT_SOURCES := $(SPARKPIPE_DEPLOYMENT_SOURCES)
GLM52_HOST_SOURCES := $(SPARKPIPE_GLM52_SOURCES)
COMPILER_SOURCES := $(SPARKPIPE_COMPILER_SOURCES)
RUNTIME_SOURCES := $(SPARKPIPE_RUNTIME_SOURCES)

sp_objects = $(patsubst %.c,build/obj/%.o,$(1))

CORE_OBJECTS := $(call sp_objects,$(CORE_SOURCES))
MODEL_COMMON_OBJECTS := $(call sp_objects,$(MODEL_COMMON_SOURCES))
DEPLOYMENT_OBJECTS := $(call sp_objects,$(DEPLOYMENT_SOURCES))
GLM52_HOST_OBJECTS := $(call sp_objects,$(GLM52_HOST_SOURCES))
COMPILER_OBJECTS := $(call sp_objects,$(COMPILER_SOURCES))
RUNTIME_OBJECTS := $(call sp_objects,$(RUNTIME_SOURCES))
ALL_HOST_OBJECTS := $(CORE_OBJECTS) $(MODEL_COMMON_OBJECTS) $(DEPLOYMENT_OBJECTS) \
    $(GLM52_HOST_OBJECTS) $(COMPILER_OBJECTS) $(RUNTIME_OBJECTS)

$(CORE_OBJECTS): SP_INCLUDE_FLAGS = $(CORE_INCLUDE_FLAGS)
$(COMPILER_OBJECTS): SP_INCLUDE_FLAGS = $(CORE_INCLUDE_FLAGS)
$(RUNTIME_OBJECTS): SP_INCLUDE_FLAGS = $(CORE_INCLUDE_FLAGS)
$(MODEL_COMMON_OBJECTS): SP_INCLUDE_FLAGS = $(MODEL_COMMON_INCLUDE_FLAGS)
build/obj/runtime/spark_weightd.o build/obj/runtime/spark_weightd_attach.o build/obj/runtime/spark_weightd_kv_pool.o build/obj/runtime/spark_weightd_map.o build/obj/runtime/spark_weightd_lease_sets.o build/obj/runtime/spark_weightd_spine.o build/obj/runtime/spark_weightd_receipt.o build/obj/runtime/spark_weightd_worker.o build/obj/runtime/spark_weightd_lazy_pack.o: SP_INCLUDE_FLAGS = $(MODEL_COMMON_INCLUDE_FLAGS)
$(DEPLOYMENT_OBJECTS): SP_INCLUDE_FLAGS = $(DEPLOYMENT_INCLUDE_FLAGS)
$(GLM52_HOST_OBJECTS): SP_INCLUDE_FLAGS = $(GLM52_INCLUDE_FLAGS)
CORE_LIBRARY := build/libsparkpipe_core.a
MODEL_COMMON_LIBRARY := build/libsparkpipe_model_common.a
DEPLOYMENT_LIBRARY := build/libsparkpipe_deployment.a
GLM52_HOST_LIBRARY := build/libglm52_host.a
COMPILER_LIBRARY := build/libsparkpipe_compiler.a
RUNTIME_LIBRARY := build/libsparkpipe_runtime.a
COMMON_LIBRARY := $(CORE_LIBRARY)
LIBRARIES := $(CORE_LIBRARY) $(MODEL_COMMON_LIBRARY) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(DEPLOYMENT_LIBRARY) $(GLM52_HOST_LIBRARY)

K3_TP16_SERVING_ADAPTER := build/libk3_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
K31_PRO_TP16_SERVING_ADAPTER := build/libk31_pro_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
K31_PRO_TP16_CONTRACT := model_contracts/k31_pro_authoritative.json
K31_PRO_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(K31_PRO_TP16_CONTRACT)"; else shasum -a 256 "$(K31_PRO_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_27B_TP16_SERVING_ADAPTER := build/libqwen38_27b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
DSV41_FLASH_TP16_SERVING_ADAPTER := build/libdsv41_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
DSV41_FLASH_TP16_CONTRACT := model_contracts/dsv41_flash_authoritative.json
DSV41_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(DSV41_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(DSV41_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
DSV41_FLASH_TP16_SOURCES := modules/dsv41_flash_resident_decode_stage/source/spark_dsv41_flash_stage_serving.c inference/runner/stage_serving_adapter.c
QWEN38_27B_BF16_TP16_SERVING_ADAPTER := build/libqwen38_27b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
DAISYROSE_27B_FP8_TP16_SERVING_ADAPTER := build/libdaisyrose_27b_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
DAISYROSE_27B_BF16_TP16_SERVING_ADAPTER := build/libdaisyrose_27b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_27B_TP16_CONTRACT := model_contracts/qwen38_27b_authoritative.json
DAISYROSE_27B_TP16_CONTRACT := model_contracts/daisyrose_27b_authoritative.json
QWEN35_2B_CONTRACT := model_contracts/qwen35_2b_authoritative.json
QWEN35_4B_CONTRACT := model_contracts/qwen35_4b_authoritative.json
MIMO26_DISTILL_9B_CONTRACT := model_contracts/mimo26_distill_qwen_9b_authoritative.json
define sha256_file
$(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(1)"; else shasum -a 256 "$(1)"; fi | awk '{print $$1}')
endef
QWEN38_27B_TP16_CONTRACT_SHA256 ?= $(call sha256_file,$(QWEN38_27B_TP16_CONTRACT))
DAISYROSE_27B_TP16_CONTRACT_SHA256 ?= $(call sha256_file,$(DAISYROSE_27B_TP16_CONTRACT))
QWEN35_2B_CONTRACT_SHA256 ?= $(call sha256_file,$(QWEN35_2B_CONTRACT))
QWEN35_4B_CONTRACT_SHA256 ?= $(call sha256_file,$(QWEN35_4B_CONTRACT))
MIMO26_DISTILL_9B_CONTRACT_SHA256 ?= $(call sha256_file,$(MIMO26_DISTILL_9B_CONTRACT))
QWEN38_27B_TP16_SOURCES := modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c inference/runner/stage_serving_adapter.c modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_model.c
QWEN38_MAX_TP16_SERVING_ADAPTER := build/libqwen38_max_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
INTERN_S2_397B_BF16_TP16_SERVING_ADAPTER := build/libintern_s2_397b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_MAX_TP16_CONTRACT := model_contracts/qwen38_authoritative.json
INTERN_S2_397B_TP16_CONTRACT := model_contracts/intern_s2_397b_authoritative.json
QWEN38_MAX_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN38_MAX_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN38_MAX_TP16_CONTRACT)"; fi | awk '{print $$1}')
INTERN_S2_397B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(INTERN_S2_397B_TP16_CONTRACT)"; else shasum -a 256 "$(INTERN_S2_397B_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_MAX_TP16_SOURCES := modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_serving.c inference/runner/stage_serving_adapter.c modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_model.c
QWEN38_FLASH_TP16_SERVING_ADAPTER := build/libqwen38_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER := build/libqwen38_flash_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_FLASH_TP16_CONTRACT := model_contracts/qwen4_flash_authoritative.json
QWEN38_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN38_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN38_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_FLASH_TP16_SOURCES := modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_serving.c inference/runner/stage_serving_adapter.c modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_model.c
QWEN4_35B_TP16_SERVING_ADAPTER := build/libqwen4_35b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN4_35B_BF16_TP16_SERVING_ADAPTER := build/libqwen4_35b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN4_35B_TP_SERVING_ADAPTERS := build/libqwen4_35b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen4_35b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen4_35b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen4_35b_bf16_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN4_35B_TP16_CONTRACT := model_contracts/qwen4_35b_authoritative.json
QWEN4_35B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN4_35B_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN4_35B_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN4_35B_TP16_SOURCES := modules/qwen4_35b_resident_decode_stage/source/spark_qwen4_35b_stage_serving.c inference/runner/stage_serving_adapter.c
GEMMA4_31B_TP16_SERVING_ADAPTER := build/libgemma4_31b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GEMMA4_31B_TP16_CONTRACT := model_contracts/gemma4_31b_authoritative.json
GEMMA4_12B_CONTRACT := model_contracts/gemma4_12b_authoritative.json
DEEPSEEK_PROVER_V2_7B_CONTRACT := model_contracts/deepseek_prover_v2_7b_authoritative.json
JOYAI_VL_CONTRACT := model_contracts/joyai_vl_interaction_authoritative.json
GEMMA4_31B_TP16_CONTRACT_SHA256 ?= $(call sha256_file,$(GEMMA4_31B_TP16_CONTRACT))
GEMMA4_12B_CONTRACT_SHA256 ?= $(call sha256_file,$(GEMMA4_12B_CONTRACT))
DEEPSEEK_PROVER_V2_7B_CONTRACT_SHA256 ?= $(call sha256_file,$(DEEPSEEK_PROVER_V2_7B_CONTRACT))
JOYAI_VL_CONTRACT_SHA256 ?= $(call sha256_file,$(JOYAI_VL_CONTRACT))
GEMMA4_31B_TP16_SOURCES := modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_serving.c inference/runner/stage_serving_adapter.c modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_model.c
GEMMA4_26B_TP16_SERVING_ADAPTER := build/libgemma4_26b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GEMMA4_26B_TP16_CONTRACT := model_contracts/gemma4_26b_a4b_authoritative.json
GEMMA4_26B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GEMMA4_26B_TP16_CONTRACT)"; else shasum -a 256 "$(GEMMA4_26B_TP16_CONTRACT)"; fi | awk '{print $$1}')
GEMMA4_26B_TP16_SOURCES := modules/gemma4_26b_resident_decode_stage/source/spark_gemma4_26b_stage_serving.c inference/runner/stage_serving_adapter.c
INKLING2_MINI_TP1_SERVING_ADAPTER := build/libinkling2_mini_tp1_serving_adapter.$(SHARED_LIBRARY_EXT)
INKLING2_MINI_TP1_CONTRACT := model_contracts/inkling2_mini_authoritative.json
INKLING2_MINI_TP1_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(INKLING2_MINI_TP1_CONTRACT)"; else shasum -a 256 "$(INKLING2_MINI_TP1_CONTRACT)"; fi | awk '{print $$1}')
INKLING2_MINI_TP1_SOURCES := modules/inkling2_mini_resident_decode_stage/source/spark_inkling2_mini_stage_serving.c inference/runner/stage_serving_adapter.c modules/inkling2_mini_resident_decode_stage/source/spark_inkling2_mini_stage_model.c
INKLING2_SMALL_TP16_SERVING_ADAPTER := build/libinkling2_small_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
INKLING2_SMALL_TP16_CONTRACT := model_contracts/inkling2_small_authoritative.json
INKLING2_SMALL_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(INKLING2_SMALL_TP16_CONTRACT)"; else shasum -a 256 "$(INKLING2_SMALL_TP16_CONTRACT)"; fi | awk '{print $$1}')
INKLING2_SMALL_TP16_SOURCES := modules/inkling2_small_tp16_resident_decode_stage/source/spark_inkling2_small_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/inkling2_small_tp16_resident_decode_stage/source/spark_inkling2_small_tp16_stage_model.c
MISTRAL4_1T_NVFP4_TP16_SERVING_ADAPTER := build/libmistral4_1t_nvfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MISTRAL4_1T_MXFP4_TP16_SERVING_ADAPTER := build/libmistral4_1t_mxfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MISTRAL4_1T_CONTRACT := model_contracts/mistral4_1t_authoritative.json
MISTRAL4_1T_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MISTRAL4_1T_CONTRACT)"; else shasum -a 256 "$(MISTRAL4_1T_CONTRACT)"; fi | awk '{print $$1}')
MISTRAL4_1T_TP16_SOURCES := modules/mistral4_tp16_resident_decode_stage/source/spark_mistral4_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
ERNIE55_FLASH_MXFP4_TP16_SERVING_ADAPTER := build/libernie55_flash_mxfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
ERNIE55_FLASH_FP8_TP16_SERVING_ADAPTER := build/libernie55_flash_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
ERNIE55_FLASH_CONTRACT := model_contracts/ernie55_flash_authoritative.json
ERNIE55_FLASH_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(ERNIE55_FLASH_CONTRACT)"; else shasum -a 256 "$(ERNIE55_FLASH_CONTRACT)"; fi | awk '{print $$1}')
ERNIE55_FLASH_TP16_SOURCES := modules/ernie55_tp16_resident_decode_stage/source/spark_ernie55_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
GIGACHAT4_37B_FP8_TP16_SERVING_ADAPTER := build/libgigachat4_37b_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GIGACHAT4_37B_BF16_TP16_SERVING_ADAPTER := build/libgigachat4_37b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GIGACHAT4_708B_FP8_TP16_SERVING_ADAPTER := build/libgigachat4_708b_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GIGACHAT4_37B_CONTRACT := model_contracts/gigachat4_37b_authoritative.json
GIGACHAT4_708B_CONTRACT := model_contracts/gigachat4_708b_authoritative.json
GIGACHAT4_37B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GIGACHAT4_37B_CONTRACT)"; else shasum -a 256 "$(GIGACHAT4_37B_CONTRACT)"; fi | awk '{print $$1}')
GIGACHAT4_708B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GIGACHAT4_708B_CONTRACT)"; else shasum -a 256 "$(GIGACHAT4_708B_CONTRACT)"; fi | awk '{print $$1}')
GIGACHAT4_TP16_SOURCES := modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_model.c
BEAM_BF16_TP16_SERVING_ADAPTER := build/libbeam_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
BEAM_FP8_TP16_SERVING_ADAPTER := build/libbeam_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
BEAM_CONTRACT := model_contracts/beam_1_0_501b_authoritative.json
BEAM_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(BEAM_CONTRACT)"; else shasum -a 256 "$(BEAM_CONTRACT)"; fi | awk '{print $$1}')
BEAM_TP16_SOURCES := modules/beam_tp16_resident_decode_stage/source/spark_beam_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
KEYE_VL_TP16_SERVING_ADAPTER := build/libkeye_vl_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
KEYE_VL_CONTRACT := model_contracts/keye_vl_671b_authoritative.json
KEYE_VL_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(KEYE_VL_CONTRACT)"; else shasum -a 256 "$(KEYE_VL_CONTRACT)"; fi | awk '{print $$1}')
KEYE_VL_TP16_SOURCES := modules/keye_vl_tp16_resident_decode_stage/source/spark_keye_vl_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/keye_vl_tp16_resident_decode_stage/source/spark_keye_vl_tp16_stage_model.c
MINIMAX_M31_FLASH_TP4_SERVING_ADAPTER := build/libminimax_m31_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
MINIMAX_M31_FLASH_TP8_SERVING_ADAPTER := build/libminimax_m31_flash_tp8_serving_adapter.$(SHARED_LIBRARY_EXT)
MINIMAX_M31_FLASH_TP16_SERVING_ADAPTER := build/libminimax_m31_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MINIMAX_M31_FLASH_CONTRACT := model_contracts/minimax_m31_flash_authoritative.json
MINIMAX_M31_FLASH_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MINIMAX_M31_FLASH_CONTRACT)"; else shasum -a 256 "$(MINIMAX_M31_FLASH_CONTRACT)"; fi | awk '{print $$1}')
MINIMAX_M31_FLASH_SOURCES := modules/minimax_m31_flash_resident_decode_stage/source/spark_minimax_m31_flash_stage_serving.c inference/runner/stage_serving_adapter.c
STEP5_PREVIEW_TP4_SERVING_ADAPTER := build/libstep5_preview_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
STEP5_PREVIEW_TP8_SERVING_ADAPTER := build/libstep5_preview_tp8_serving_adapter.$(SHARED_LIBRARY_EXT)
STEP5_PREVIEW_TP16_SERVING_ADAPTER := build/libstep5_preview_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
STEP5_PREVIEW_CONTRACT := model_contracts/step5_preview_authoritative.json
STEP5_PREVIEW_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(STEP5_PREVIEW_CONTRACT)"; else shasum -a 256 "$(STEP5_PREVIEW_CONTRACT)"; fi | awk '{print $$1}')
STEP5_PREVIEW_SOURCES := modules/step5_preview_resident_decode_stage/source/spark_step5_preview_stage_serving.c inference/runner/stage_serving_adapter.c modules/step5_preview_resident_decode_stage/source/spark_step5_preview_stage_model.c
NEMOTRON_H_TP1_SERVING_ADAPTER := build/libnemotron_h_tp1_serving_adapter.$(SHARED_LIBRARY_EXT)
NEMOTRON_H_TP4_SERVING_ADAPTER := build/libnemotron_h_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
NEMOTRON_H_TP8_SERVING_ADAPTER := build/libnemotron_h_tp8_serving_adapter.$(SHARED_LIBRARY_EXT)
NEMOTRON_H_TP16_SERVING_ADAPTER := build/libnemotron_h_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
NEMOTRON_3_NANO_OMNI_TP16_SERVING_ADAPTER := build/libnemotron_3_nano_omni_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
NEMOTRON_H_CONTRACT := model_contracts/nemotron_h_authoritative.json
NEMOTRON_H_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(NEMOTRON_H_CONTRACT)"; else shasum -a 256 "$(NEMOTRON_H_CONTRACT)"; fi | awk '{print $$1}')
NEMOTRON_H_SOURCES := modules/nemotron_h_resident_decode_stage/source/spark_nemotron_h_stage_serving.c inference/runner/stage_serving_adapter.c modules/nemotron_h_resident_decode_stage/source/spark_nemotron_h_stage_model.c
RAON1_MINI_TP16_SERVING_ADAPTER := build/libraon1_mini_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
RAON1_NANO_TP1_SERVING_ADAPTER := build/libraon1_nano_tp1_serving_adapter.$(SHARED_LIBRARY_EXT)
RAON1_NANO_TP16_SERVING_ADAPTER := build/libraon1_nano_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
RAON1_MINI_CONTRACT := model_contracts/raon1_mini_authoritative.json
RAON1_MINI_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(RAON1_MINI_CONTRACT)"; else shasum -a 256 "$(RAON1_MINI_CONTRACT)"; fi | awk '{print $$1}')
RAON1_NANO_CONTRACT := model_contracts/raon1_nano_authoritative.json
RAON1_NANO_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(RAON1_NANO_CONTRACT)"; else shasum -a 256 "$(RAON1_NANO_CONTRACT)"; fi | awk '{print $$1}')
RAON1_SOURCES := modules/raon1_resident_decode_stage/source/spark_raon1_stage_serving.c inference/runner/stage_serving_adapter.c
LING3_FLASH_TP16_SERVING_ADAPTER := build/libling3_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING3_FIN_TP16_SERVING_ADAPTER := build/libling3_fin_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING31_FLASH_TP16_SERVING_ADAPTER := build/libling31_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING33_FLASH_TP16_SERVING_ADAPTER := build/libling33_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING32_AIR_TP16_SERVING_ADAPTER := build/libling32_air_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LINGSANTE31_FLASH_MXFP4_TP16_SERVING_ADAPTER := build/liblingsante31_flash_mxfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LINGSANTE31_FLASH_TP16_SERVING_ADAPTER := build/liblingsante31_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LINGSANTE31_AIR_MXFP4_TP16_SERVING_ADAPTER := build/liblingsante31_air_mxfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LINGSANTE31_AIR_BF16_TP16_SERVING_ADAPTER := build/liblingsante31_air_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING3_FLASH_TP16_CONTRACT := model_contracts/ling_authoritative.json
LING3_FIN_TP16_CONTRACT := model_contracts/lingfin_authoritative.json
LINGSANTE31_FLASH_CONTRACT := model_contracts/lingsante_3_1_flash_authoritative.json
LINGSANTE31_AIR_CONTRACT := model_contracts/lingsante_3_1_air_vl_authoritative.json
LING3_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LING3_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(LING3_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
LING3_FIN_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LING3_FIN_TP16_CONTRACT)"; else shasum -a 256 "$(LING3_FIN_TP16_CONTRACT)"; fi | awk '{print $$1}')
LINGSANTE31_FLASH_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LINGSANTE31_FLASH_CONTRACT)"; else shasum -a 256 "$(LINGSANTE31_FLASH_CONTRACT)"; fi | awk '{print $$1}')
LINGSANTE31_AIR_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LINGSANTE31_AIR_CONTRACT)"; else shasum -a 256 "$(LINGSANTE31_AIR_CONTRACT)"; fi | awk '{print $$1}')
LING3_TP16_SOURCES := modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c inference/runner/stage_serving_adapter.c modules/ling3_resident_decode_stage/source/spark_ling3_stage_model.c
HY4_TP16_SERVING_ADAPTER := build/libhy4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_FP8_TP16_SERVING_ADAPTER := build/libhy4_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_FLASH_FP8_TP16_SERVING_ADAPTER := build/libhy4_flash_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_FLASH_BF16_TP16_SERVING_ADAPTER := build/libhy4_flash_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_TP16_CONTRACT := model_contracts/hy4_authoritative.json
HY4_FLASH_TP16_CONTRACT := model_contracts/hy4_flash_authoritative.json
HY4_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(HY4_TP16_CONTRACT)"; else shasum -a 256 "$(HY4_TP16_CONTRACT)"; fi | awk '{print $$1}')
HY4_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(HY4_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(HY4_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
HY4_TP16_SOURCES := modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_model.c
CONTRACT_REV = $(shell awk -F'"' '/"revision":/{print $$4; exit}' "$(1)")
CONTRACT_SHA = $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(1)"; else shasum -a 256 "$(1)"; fi | awk '{print $$1}')
CONTRACT_MODEL_ID = $(shell awk -F'"' '/"source_model":/{f=1} f && /"id":/{print $$4; exit}' "$(1)")
GLM53_FULL_TP16_SERVING_ADAPTER := build/libglm53_full_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FULL_TP16_CONTRACT := examples/model_descriptions/glm52_resident_decode_stage_fp8_firmware.json
GLM53_FULL_TP16_REVISION := $(call CONTRACT_REV,$(GLM53_FULL_TP16_CONTRACT))
GLM53_FULL_TP16_CONTRACT_SHA256 := $(call CONTRACT_SHA,$(GLM53_FULL_TP16_CONTRACT))
GLM53_FULL_BF16_TP16_SERVING_ADAPTER := build/libglm53_full_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FULL_BF16_TP16_CONTRACT := examples/model_descriptions/glm52_resident_decode_stage_bf16_firmware.json
GLM53_FULL_BF16_TP16_REVISION := $(call CONTRACT_REV,$(GLM53_FULL_BF16_TP16_CONTRACT))
GLM53_FULL_BF16_TP16_CONTRACT_SHA256 := $(call CONTRACT_SHA,$(GLM53_FULL_BF16_TP16_CONTRACT))
GLM53_FULL_BF16_TP16_MODEL_ID := $(call CONTRACT_MODEL_ID,$(GLM53_FULL_BF16_TP16_CONTRACT))
GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER := build/libglm54_loop106_nvfp4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM54_LOOP106_NVFP4_TP16_CONTRACT := examples/model_descriptions/glm54_loop106_resident_decode_stage_nvfp4_firmware.json
GLM54_LOOP106_NVFP4_TP16_REVISION := $(call CONTRACT_REV,$(GLM54_LOOP106_NVFP4_TP16_CONTRACT))
GLM54_LOOP106_NVFP4_TP16_CONTRACT_SHA256 := $(call CONTRACT_SHA,$(GLM54_LOOP106_NVFP4_TP16_CONTRACT))
GLM54_LOOP106_NVFP4_TP16_MODEL_ID := $(call CONTRACT_MODEL_ID,$(GLM54_LOOP106_NVFP4_TP16_CONTRACT))
GLM53_FULL_TP16_SOURCES := modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_model.c
AXK2_TP16_SERVING_ADAPTER := build/libaxk2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
AXK2_TP16_CONTRACT := model_contracts/axk2_authoritative.json
AXK2_TP16_CONTRACT_SHA256 ?= $(call CONTRACT_SHA,$(AXK2_TP16_CONTRACT))
AXK2_TP16_REVISION ?= $(shell awk -F'"' '/^ "revision":/{print $$4; exit}' "$(AXK2_TP16_CONTRACT)")
AXK2_TP16_SOURCES := modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_model.c
SOLAR_OPEN2_TP16_SERVING_ADAPTER := build/libsolar_open2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
SOLAR_OPEN2_TP16_CONTRACT := model_contracts/solar_open2_authoritative.json
SOLAR_OPEN2_TP16_CONTRACT_SHA256 ?= $(call CONTRACT_SHA,$(SOLAR_OPEN2_TP16_CONTRACT))
SOLAR_OPEN2_TP16_SOURCES := modules/solar_open2_tp16_resident_decode_stage/source/spark_solar_open2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
MUSE_TP16_SERVING_ADAPTER := build/libmuse_glimmer_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MUSE_TP16_CONTRACT := model_contracts/muse_glimmer_authoritative.json
MUSE_TP16_CONTRACT_SHA256 ?= $(call CONTRACT_SHA,$(MUSE_TP16_CONTRACT))
MUSE_TP16_SOURCES := modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_model.c
MUSE_SPARK_TP16_SERVING_ADAPTER := build/libmuse_spark_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MUSE_SPARK_TP16_CONTRACT := model_contracts/muse_spark_authoritative.json
MUSE_SPARK_TP16_CONTRACT_SHA256 ?= $(call CONTRACT_SHA,$(MUSE_SPARK_TP16_CONTRACT))
MUSE_SPARK_TP16_SOURCES := modules/muse_spark_tp16_resident_decode_stage/source/spark_muse_spark_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
GLM53_FLASH_TP16_SERVING_ADAPTER := build/libglm53_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FLASH_TP_SERVING_ADAPTERS := build/libglm53_flash_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libglm53_flash_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libglm53_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libglm53_flash_bf16_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
MOTIF3_TP16_SERVING_ADAPTER := build/libmotif3_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MOTIF3_TP16_CONTRACT := model_contracts/motif3_authoritative.json
MOTIF3_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MOTIF3_TP16_CONTRACT)"; else shasum -a 256 "$(MOTIF3_TP16_CONTRACT)"; fi | awk '{print $$1}')
MOTIF3_TP16_SOURCES := modules/motif3_tp16_resident_decode_stage/source/spark_motif3_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
GLM53_FLASH_TP16_CONTRACT := model_contracts/glm53_flash_authoritative.json
GLM53_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GLM53_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(GLM53_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
GLM53_FLASH_BF16_TP16_SERVING_ADAPTER := build/libglm53_flash_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
SAGE21_FLASH_TP16_SERVING_ADAPTER := build/libsage21_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FLASH_TP16_SOURCES := modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_model.c
LAGUNA_TP16_SERVING_ADAPTER := build/liblaguna_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LAGUNA_TP16_CONTRACT := model_contracts/laguna_authoritative.json
LAGUNA_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LAGUNA_TP16_CONTRACT)"; else shasum -a 256 "$(LAGUNA_TP16_CONTRACT)"; fi | awk '{print $$1}')
LAGUNA_TP16_SOURCES := modules/laguna_tp16_resident_decode_stage/source/spark_laguna_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/laguna_tp16_resident_decode_stage/source/spark_laguna_tp16_stage_model.c
KEXAONE2_TP16_SERVING_ADAPTER := build/libkexaone2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
KEXAONE2_TP16_CONTRACT := model_contracts/kexaone2_authoritative.json
KEXAONE2_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(KEXAONE2_TP16_CONTRACT)"; else shasum -a 256 "$(KEXAONE2_TP16_CONTRACT)"; fi | awk '{print $$1}')
KEXAONE2_TP16_SOURCES := modules/kexaone2_tp16_resident_decode_stage/source/spark_kexaone2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/kexaone2_tp16_resident_decode_stage/source/spark_kexaone2_tp16_stage_model.c
MIMO26_FLASH_TP16_SERVING_ADAPTER := build/libmimo26_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MIMO26_FLASH_TP16_CONTRACT := model_contracts/mimo26_flash_authoritative.json
MIMO26_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MIMO26_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(MIMO26_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
MIMO26_FLASH_TP16_SOURCES := modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_model.c
MIMO26_PRO_TP16_SERVING_ADAPTER := build/libmimo26_pro_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MIMO26_PRO_TP16_CONTRACT := model_contracts/mimo26_pro_authoritative.json
MIMO26_PRO_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MIMO26_PRO_TP16_CONTRACT)"; else shasum -a 256 "$(MIMO26_PRO_TP16_CONTRACT)"; fi | awk '{print $$1}')
MIMO26_PRO_TP16_SOURCES := modules/mimo26_pro_tp16_resident_decode_stage/source/spark_mimo26_pro_tp16_stage_serving.c inference/runner/stage_serving_adapter.c modules/mimo26_pro_tp16_resident_decode_stage/source/spark_mimo26_pro_tp16_stage_model.c
ERGO_TP16_SERVING_ADAPTER := build/libergo_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
ERGO_TP16_CONTRACT := model_contracts/ergo_authoritative.json
ERGO_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(ERGO_TP16_CONTRACT)"; else shasum -a 256 "$(ERGO_TP16_CONTRACT)"; fi | awk '{print $$1}')
ERGO_TP16_SOURCES := modules/ergo_tp16_resident_decode_stage/source/spark_ergo_tp16_stage_serving.c inference/runner/stage_serving_adapter.c
FLEET_TP_SERVING_ADAPTERS := \
	build/libnemotron_3_nano_omni_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libnemotron_3_nano_omni_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libraon1_mini_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libraon1_mini_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libgemma4_26b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libgemma4_26b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libgemma4_31b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libgemma4_31b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libmuse_glimmer_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libmuse_glimmer_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libgigachat4_37b_fp8_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libgigachat4_37b_fp8_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libling32_air_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libmimo26_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
STAGE_RUNNER_BINARIES := $(FLEET_TP_SERVING_ADAPTERS) $(RTX5090_TP1_SERVING_ADAPTERS) $(ERGO_TP16_SERVING_ADAPTER) $(INKLING2_MINI_TP1_SERVING_ADAPTER) $(INKLING2_SMALL_TP16_SERVING_ADAPTER) \
	$(MISTRAL4_1T_NVFP4_TP16_SERVING_ADAPTER) $(MISTRAL4_1T_MXFP4_TP16_SERVING_ADAPTER) $(ERNIE55_FLASH_MXFP4_TP16_SERVING_ADAPTER) $(ERNIE55_FLASH_FP8_TP16_SERVING_ADAPTER) \
	$(GIGACHAT4_37B_FP8_TP16_SERVING_ADAPTER) $(GIGACHAT4_37B_BF16_TP16_SERVING_ADAPTER) $(GIGACHAT4_708B_FP8_TP16_SERVING_ADAPTER) $(BEAM_BF16_TP16_SERVING_ADAPTER) $(BEAM_FP8_TP16_SERVING_ADAPTER) \
	$(KEYE_VL_TP16_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP4_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP8_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP16_SERVING_ADAPTER) \
	$(STEP5_PREVIEW_TP4_SERVING_ADAPTER) $(STEP5_PREVIEW_TP8_SERVING_ADAPTER) $(STEP5_PREVIEW_TP16_SERVING_ADAPTER) \
	$(NEMOTRON_H_TP1_SERVING_ADAPTER) $(NEMOTRON_H_TP4_SERVING_ADAPTER) $(NEMOTRON_H_TP8_SERVING_ADAPTER) $(NEMOTRON_H_TP16_SERVING_ADAPTER) $(NEMOTRON_3_NANO_OMNI_TP16_SERVING_ADAPTER) \
	$(RAON1_MINI_TP16_SERVING_ADAPTER) $(RAON1_NANO_TP1_SERVING_ADAPTER) $(RAON1_NANO_TP16_SERVING_ADAPTER) $(K3_TP16_SERVING_ADAPTER) $(K31_PRO_TP16_SERVING_ADAPTER) \
	$(QWEN38_27B_TP16_SERVING_ADAPTER) $(DSV41_FLASH_TP16_SERVING_ADAPTER) $(QWEN38_27B_BF16_TP16_SERVING_ADAPTER) $(DAISYROSE_27B_FP8_TP16_SERVING_ADAPTER) $(DAISYROSE_27B_BF16_TP16_SERVING_ADAPTER) \
	$(QWEN38_MAX_TP16_SERVING_ADAPTER) $(INTERN_S2_397B_BF16_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER) \
	$(QWEN4_35B_TP_SERVING_ADAPTERS) $(QWEN4_35B_TP16_SERVING_ADAPTER) $(QWEN4_35B_BF16_TP16_SERVING_ADAPTER) $(GEMMA4_31B_TP16_SERVING_ADAPTER) $(GEMMA4_26B_TP16_SERVING_ADAPTER) \
	$(LING3_FLASH_TP16_SERVING_ADAPTER) $(LING3_FIN_TP16_SERVING_ADAPTER) $(LING31_FLASH_TP16_SERVING_ADAPTER) $(LING32_AIR_TP16_SERVING_ADAPTER) \
	$(LINGSANTE31_FLASH_MXFP4_TP16_SERVING_ADAPTER) $(LINGSANTE31_FLASH_TP16_SERVING_ADAPTER) $(LINGSANTE31_AIR_MXFP4_TP16_SERVING_ADAPTER) $(LINGSANTE31_AIR_BF16_TP16_SERVING_ADAPTER) \
	$(HY4_TP16_SERVING_ADAPTER) $(HY4_FP8_TP16_SERVING_ADAPTER) $(HY4_FLASH_FP8_TP16_SERVING_ADAPTER) $(HY4_FLASH_BF16_TP16_SERVING_ADAPTER) \
	$(GLM53_FULL_TP16_SERVING_ADAPTER) $(GLM53_FULL_BF16_TP16_SERVING_ADAPTER) $(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER) $(AXK2_TP16_SERVING_ADAPTER) $(SOLAR_OPEN2_TP16_SERVING_ADAPTER) $(MUSE_TP16_SERVING_ADAPTER) $(MUSE_SPARK_TP16_SERVING_ADAPTER) \
	$(GLM53_FLASH_TP_SERVING_ADAPTERS) $(GLM53_FLASH_TP16_SERVING_ADAPTER) $(MOTIF3_TP16_SERVING_ADAPTER) $(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER) \
	$(SAGE21_FLASH_TP16_SERVING_ADAPTER) $(LAGUNA_TP16_SERVING_ADAPTER) $(KEXAONE2_TP16_SERVING_ADAPTER) $(MIMO26_FLASH_TP16_SERVING_ADAPTER) $(MIMO26_PRO_TP16_SERVING_ADAPTER) \
	build/libqwen38_27b_tp8_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp8_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp2_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp2_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libdsv41_flash_rows16_serving_adapter.$(SHARED_LIBRARY_EXT)

TOOL_NAMES := sparkpipe_module_publish sparkpipe_model_compile sparkpipe_driver_inspect sparkpipe_model_residentd sparkpipe_model_batch sparkpipe_model_api sparkpipe_tokenize_prompt sparkpipe_nfc sparkpipe_split sparkpipe_release_manager sparkpipe_registrar sparkpipe_weightd sparkpipe_weightsd sparkpipe_mesh_status sparkpipe_draftd sparkpipe_cli sparkpipe_telemetryd sparkpipe_pack sparkpipe_audit sparkpipe_river_launch sparkpipe_sota_harness

TOOL_BINARIES := $(addprefix build/,$(TOOL_NAMES))

TEST_NAMES := test_status test_score_dump_keys test_launch test_arena test_model_serving_adapter test_model_resident_deployment test_model_resident_ipc test_model_resident_deadline test_model_resident_adapter_budget test_model_resident_session test_model_pipeline_client test_model_batch_engine_mock test_model_batch_engine_mock_debug test_model_pipeline_client_mock test_tp_device_collective_mock test_upload_ordering test_tp_mesh_pipeline_boundaries test_tp_chain_graph test_pass_plan test_tp_allreduce_fuzz test_steploop_admission test_model_api_text test_system_loopback test_child_guard test_tokenizer_sidecar test_pipeline_runtime test_serving_fault_fuzz test_kv_lane_fuzz test_kv_shared_index test_kv_page_cache_lru test_model_resident_end_to_end test_model_resident_reconnect test_json test_quant_arm test_hidden_transport test_hidden_transport_rdma test_hidden_transport_rdma_control test_draft_bridge test_draft_server test_tap_stream_reader test_row_layout_round_span test_fabric_topology test_release test_serving_cache_admission test_kda_reference test_gdn_reference test_numerical_metrics test_kv_cache test_kv_state_retention test_kv_snapshot test_huge_pages test_kv_page_layout test_k3_kv_cache test_k3_llm_defines test_k3_run_equivalence test_k3_attach_contract test_k3_pool_sizing test_k3_pack_bind test_k3_serving_adapter test_kv_model_table test_gemm_tile_k_fallback test_serial_tp_replay test_rope_plan test_glm52_stagepack test_tokenizer test_model_description test_stage_module_claims test_weightd test_weightd_lease test_weightd_pool_bytes test_weightd_working_set test_weightd_held_pack test_draftd_engine test_weightd_lease_sets test_weightd_dense_manifest test_weightd_churn test_weightd_expert_stress test_glm5_next_index_cp_math test_weightd_worker test_weightd_direct \
    test_cuda_arg_validation \
    test_weightd_fd_frames \
    test_weightd_attach \
    test_weightd_receipt \
    test_weightd_expert \
    test_wave14_15_cr_rw \
    test_prefix_cache_cr01_04 \
    test_kv_snapshot_purge_cr10 \
    test_weightd_map \
    test_weightd_spine_lazy \
    test_expert_working_set \
    test_weightd_mesh_mock \
    test_weight_stream_links \
    test_module_library \
    test_speculation_lookup_draft \
    test_river_launch_configs \
    test_river1_base_driver \
    test_glm54_loop106_adapter \
    test_phase2_quant_sota_harness \
    test_wave10a_surgical \
    test_wave10d_rw01_06_11 \
    test_weightd_pacer \
    test_speculation_frame \
    test_speculation_tree_frame \
    test_topk_exact_plan \
    test_driver_compiler \
    test_orchestrator \
    test_tensor_map_geometry \
    test_kv_geometry \
    test_mma_fragment_mapping \
    test_weight_codec \
    test_stage_kv_layout_digest \
    test_stage_kv_binding \
    test_stage_serving_publish_reset \
    test_stage_kv_pool_resize \
    test_k3_kv_binding \
    test_dsv41_flash_pack_directory \
    test_named_pack_bind \
    test_row_file \
    test_spark_io_rt12

ifneq ($(UNAME_S),Darwin)
TEST_NAMES += test_stage_kv_shared_prefix
TEST_NAMES += test_device_contract test_device_instance test_device_shared_memory
endif
TEST_NAMES += test_device_serving_runner test_device_collective_tb5 test_waveb_collectives
TEST_NAMES += test_skl2_bundle test_skl2_train_bridge test_device_nvrm test_nvrm_cubin test_nvrm_qmd test_nvrm_submit test_nvrm_open_order test_nvrm_register test_nvrm_gpu_front test_nvrm_wait test_nvrm_fault

TEST_BINARIES := $(addprefix build/,$(TEST_NAMES))
SHELL_TESTS := \
	tests/fuzz_system_loopback.sh \
	tests/test_deploy_restart_scope.sh
PYTHON_TESTS := \
	tests/test_reg04_program_64k_bank.py \
	tests/test_skl2_six_pillars_gate.py \
	tests/test_skl2_order_reductions_cpu.py \
	tests/test_tool_mediator_pillars.py tests/test_shadow_manager_tp4_t13.py \
	tests/test_invariant_link_audit.py \
	tests/test_dsv41_mediator_mcp.py \
	tests/test_dynamic_mcp_fleet_router.py \
	tests/test_dsv41_tp4_rollout.py tests/test_phase2_fleet_unpin_prep.py \
	tests/test_http_server_backlog.py \
	tests/test_metal_all56_stages.py \
	tests/test_metal_to_rais_jsonl.py \
	tests/test_tb5_rdma_wave.py \
	tests/test_stray_fixture_processes.py \
	tests/test_fixture_reaping.py \
	tests/test_child_guard_inherited_signals.py \
	tests/test_kv_binding_async_source.py \
	tests/test_kv_snapshot_law.py \
	tests/test_metal_stage_run_inputs.py \
	tests/test_weightd_supervised.py \
	tests/test_weightd_supervision.py \
	tests/test_fleet_agent_doctor.py \
	tests/test_fleet_agent_mesh_exchange.py \
	tests/test_fleet_agent_boot_breaker.py \
	tests/test_roce_qos_contract.py \
	tests/test_fleet_agent_multi_root.py \
	tests/test_fleet_agent_compaction.py \
	tests/test_ling_contract_freeze.py \
	tests/test_code_size.py \
	tests/test_run_1h_thermal_soak.py \
	tests/test_fleet_six_pillar_rollout.py \
	tests/test_ctoken_limits.py \
	tests/test_simplicity.py \
	tests/test_name_clarity.py \
	tests/test_clone_dry.py \
	tests/test_funcshape_dry_eval.py \
	tests/test_layering.py \
	tests/test_c_safety_style.py \
	tests/test_complexity_ceiling.py \
	tests/test_config_coverage.py \
	tests/test_cuda_performance_contracts.py \
	tests/test_device_neutral.py \
	tests/test_device_property_bits.py \
	tests/test_bulk_copy_forms.py \
	tests/test_launch_path.py \
	tests/test_gpu_api.py \
	tests/test_upload_ordering_sites.py \
	tests/test_device_contract_metal.py \
	tests/test_metal_kernels.py \
	tests/test_metal_bf16_convert.py \
	tests/test_dry_law.py \
	tests/test_no_symlinks.py \
	tests/test_name_lengths.py \
	tests/test_ci_lanes.py tests/test_zero_cuda_deployment_gate.py \
	tests/test_no_weight_links.py \
	tests/test_device_stage_tables.py \
	tests/test_geometry_required_switches.py \
	tests/test_graph_ignores_gather.py \
	tests/test_family_defines_single_source.py \
	tests/test_skl2_launch_shapes.py tests/test_skl2_ternary158.py \
	tests/test_no_source_comments.py \
	tests/test_ci_supply_chain.py \
	tests/test_cuda_gate_toolkit.py \
	tests/test_third_party_notices.py \
	tests/test_device_flavours.py \
	tests/test_device_link_flags.py \
	tests/test_nvrm_kernel_manifest.py \
	tests/test_nvrm_gpu_gate.py \
	tests/test_nvrm_kernel_log.py \
	tests/test_nvrm_skl_overlay.py \
	tests/test_unicode_nfc.py \
	tests/test_tokenizer_unicode_split.py \
	tests/test_fleet_registrar.py \
	tests/test_expert_grouping.py \
	tests/test_inkling2_skl2_cpu.py \
	tests/test_ergo_skl2_cpu.py \
	tests/test_muse_spark_skl2_cpu.py \
	tests/test_minimax_m3_skl2_cpu.py \
	tests/test_step5_skl2_cpu.py \
	tests/test_nemotron_h_skl2_cpu.py \
	tests/test_wave10b_fm01_04_07.py \
	tests/test_nemotron_sigma_skl2_cpu.py tests/test_hy4_flash_pack.py tests/test_beam_pack.py tests/test_keye_vl_pack.py tests/test_lingsante_dropins_pack.py \
	tests/test_sparkpipe_fsck_health_automount.py \
	tests/test_gemm_k_alignment.py \
	tests/test_grouped_moe_source_contracts.py \
	tests/test_hidden_transport_rdma_source.py \
	tests/test_k3_driver_contracts.py \
	tests/test_k3_device_combine.py \
	tests/test_k3_stage_ordering.py \
	tests/test_k3_head_rank_host.py \
	tests/test_k3_kv_geometry.py \
	tests/test_k3_layer_host.py \
	tests/test_k3_quant_recipe.py \
	tests/test_k3_slice_host.py \
	tests/test_k3_kda_rank_heads.py \
	tests/test_k3_kda_row_order.py \
	tests/test_kda_bf16_state.py \
	tests/test_kda_decay.py \
	tests/test_kda_host.py \
	tests/test_tp_reduce_host.py \
	tests/test_hc_post_host.py \
	tests/test_bf16_rms_host.py \
	tests/test_bf16_conv_host.py \
	tests/test_bf16_sigmoid_host.py \
	tests/test_tp_f32_tree_host.py \
	tests/test_kv_failure_host.py \
	tests/test_frame_error_host.py \
	tests/test_weight_prefetch_host.py \
	tests/test_kernel_frame_error_source.py \
	tests/test_ue8m0_encoder_oracle.py \
	tests/test_kernel_algorithms.py \
	tests/test_layer_dataflow.py \
	tests/test_layer_host.py \
	tests/test_layer_kinds.py \
	tests/test_measured_status.py \
	tests/test_memory_contracts.py \
	tests/test_model_serving_architecture.py \
	tests/test_mla_absorption.py \
	tests/test_mla_host.py \
	tests/test_model_driver_contracts.py \
	tests/test_model_families.py \
	tests/test_must_work_targets.py \
	tests/test_package_manifest.py \
	tests/test_python_syntax.py \
	tests/test_release_agent.py \
	tests/test_rope_pairing.py \
	tests/test_router_host.py \
	tests/test_router_precision_contract.py \
	tests/test_situ_activation.py \
	tests/test_sources_exist.py \
	tests/test_doc_paths_exist.py \
	tests/test_unlinked_components.py \
	tests/test_status_truth.py \
	tests/test_site_app_audit.py \
	tests/test_site.py tests/test_rais_score.py \
	tests/test_site_legal_audit.py \
	tests/test_site_marketing_audit.py \
	tests/test_pay.py \
	tests/test_market.py \
	tests/test_gateway_holder_cap.py \
	tests/test_chat_controls.py \
	tests/test_weightd_manifest.py \
	tests/test_weightd_cli_counts.py \
	tests/test_weightd_node_root.py \
	tests/test_generated_control_admission.py \
	tests/test_topk_exact_host.py \
	tests/test_glm5_next_graph_regime.py \
	tests/test_glm5_next_verify_regime.py \
	tests/test_glm5_next_rows_kernels_host.py \
	tests/test_head_sampling_host.py \
	tests/test_skinny_grouped_host.py \
	tests/test_skinny_mxfp4_host.py \
	tests/test_skinny_scale_host.py \
	tests/test_release_build.py \
	tests/test_kv_shard_host.py \
	tests/test_index_shard_host.py \
	tests/test_sparse_context_threshold.py \
	tests/test_tree_slot_grain_adapters.py \
	tests/test_weight_stream_loopback.py \
	tests/test_pack_window_loopback.py \
	tests/test_sklc.py \
	tests/test_skl2c.py \
	tests/test_skl2_metal.py \
	tests/test_skl2_cpu_exec.py \
	tests/test_u32_divmod.py \
	tests/test_glm_row_shard_host.py \
	tests/test_hidden_transport_host_rdma_load.py \
	tests/test_score_merge.py \
	tests/test_kernel_spill_audit.py \
	tests/test_stage_runner_link_rules.py \
	tests/test_wave11_it11_12_stage_runner.py \
	tests/test_release_rollout_gx.py \
	tests/test_tp_mesh_cancel_lifetime.py \
	tests/test_clamped_up_gate.py \
	tests/test_kernel_math_bf16.py \
	tests/test_ds4_spark_brickproof.py \
	tests/test_node_baseline_contract.py \
	tests/test_node_baseline_audit.py \
	tests/test_hosted_dependency_audit.py \
	tests/test_hosted_release_gate.py \
	tests/test_audit_md12_13.py \
	tests/test_hosted_image.py \
	tests/test_dsv41_flash_geometry.py \
	tests/test_dsv41_tap_paths.py \
	tests/test_glm53_contract.py \
	tests/test_glm5_next_geometry.py \
	tests/test_head_host.py \
	tests/test_sample_host.py \
	tests/test_chat_frontend_sampling.py \
	tests/test_chat_frontend_control_tokens.py \
	tests/test_chat_frontend_engine_stream.py \
	tests/test_chat_frontend_request_fields.py \
	tests/test_chat_frontend_output_cap.py \
	tests/test_chat_frontend_prefix_ledger.py \
	tests/test_chat_frontend_miss_ledger.py \
	tests/test_chat_frontend_sampling_defaults.py \
	tests/test_chat_frontend_effort_levels.py \
	tests/test_open_webui_models_opt_in.py \
	tests/test_model_swap_drain_quiet.py \
	tests/test_model_swap_force.py \
	tests/test_model_swap_deactivate.py \
	tests/test_release_rt03_11_14.py \
	tests/test_audit1_sp02_03_05_07.py \
	tests/test_model_swap_token.py \
	tests/test_swap_token_shell.py \
	tests/test_chat_frontend_switch_now.py \
	tests/test_chat_frontend_disconnect.py \
	tests/test_chat_frontend_piece_cache.py \
	tests/test_chat_frontend_classes.py \
	tests/test_litellm_queue_settings.py \
	tests/test_fleet_gateway.py \
	tests/test_ceph_canary.py \
	tests/test_memory_connector.py \
	tests/test_chat_memory_frontend.py \
	tests/test_chat_frontend_trace.py \
	tests/test_chat_frontend_citations.py \
	tests/test_chat_frontend_warm_queue.py \
	tests/test_chat_frontend_tool_call_recovery.py \
	tests/test_chat_frontend_tagged_calls.py \
	tests/test_chat_frontend_function_xml_calls.py \
	tests/test_chat_frontend_json_calls.py \
	tests/test_model_swap_memory_guard.py \
	tests/test_model_swap_shared_label.py \
	tests/test_model_swap_failures.py \
	tests/test_model_swap_hub_services.py \
	tests/test_glm53_flash_warm_identity.py \
	tests/test_chat_api_keys.py \
	tests/test_chat_frontend_object_and_channel_calls.py \
	tests/test_chat_frontend_messages.py \
	tests/test_chat_frontend_responses.py \
	tests/test_chat_frontend_client_fidelity.py \
	tests/test_chat_frontend_fleet_api.py \
	tests/test_context_packs.py \
	tests/test_chat_frontend_interactive_first.py \
	tests/test_chat_replay_store.py \
	tests/test_python_tests_registered.py \
	tests/test_host_turn_bench.py \
	tests/test_mimo26_census.py \
	tests/test_model_api_queue_lifetime.py \
	tests/test_model_api_accept.py \
	tests/test_model_api_cancel.py \
	tests/test_model_api_utf8.py \
	tests/test_no_python_in_production.py \
	tests/test_gen_geometry_header.py \
	tests/test_motif_schedule.py \
	tests/test_lane_run_log.py \
	tests/test_no_build_defaults.py \
	tests/test_dependent_wait_audit.py \
	tests/test_weightd_map_fd_ownership.py \
	tests/test_weightd_mesh_source.py \
	tests/test_mesh_status_tool.py \
	tests/test_weightd_warm_family.py
PYTHON_TEST_BINARIES := build/test_tiktoken_compiled \
	build/host_turn_bench \
	build/test_child_guard_thread \
	build/test_sparkpipe_weightd \
	build/sparkpipe_mesh_status \
	build/sparkpipe_draftd \
	build/test_dsv41_flash_pack_contract
TEST_SUPPORT_OBJECT := build/test_support.o
TEST_MODULE_OBJECTS := \
    build/test_modules/module_add_one.o \
    build/test_modules/module_add_two.o \
    build/test_modules/module_double.o \
    build/test_modules/module_affine_entry.o \
    build/test_modules/module_affine_helper.o
TEST_MODULE_ARCHIVES := \
    build/test_modules/module_affine.a
TEST_MODULE_LINK_UNITS := $(TEST_MODULE_OBJECTS) $(TEST_MODULE_ARCHIVES)
TEST_MODULE_DEPENDENCIES := $(TEST_MODULE_OBJECTS:.o=.d)
K31_DSPARK_DRAFTER_MODULE := build/modules/k31_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
DSV41_DSPARK_DRAFTER_MODULE := build/modules/dsv41_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
QWEN38_DSPINE_DRAFTER_MODULE := build/modules/qwen38_dspine_draft_stage.$(SHARED_LIBRARY_EXT)
GLM53_DSPARK_DRAFTER_MODULE := build/modules/glm53_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
QWEN38_MAX_DSPARK_DRAFTER_MODULE := build/modules/qwen38_max_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
KEXAONE2_DSPARK_DRAFTER_MODULE := build/modules/kexaone2_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
GLM53_FLASH_DFLASH2_DRAFTER_MODULE := build/modules/glm53_flash_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
MINIMAX_M31_FLASH_DFLASH2_DRAFTER_MODULE := build/modules/minimax_m31_flash_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
AXK2_DSPARK_DRAFTER_MODULE := build/modules/axk2_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
ERGO_DSPARK_DRAFTER_MODULE := build/modules/ergo_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
MUSE_SPARK_DFLASH2_DRAFTER_MODULE := build/modules/muse_spark_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
MUSE_SPARK_DSPARK_DRAFTER_MODULE := build/modules/muse_spark_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
NEMOTRON_SIGMA_DRAFTER_MODULE := build/modules/nemotron_sigma_draft_stage.$(SHARED_LIBRARY_EXT)
QWEN4_35B_DFLASH2_DRAFTER_MODULE := build/modules/qwen4_35b_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
INKLING2_MINI_DFLASH2_DRAFTER_MODULE := build/modules/inkling2_mini_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
RAON1_MINI_DFLASH2_DRAFTER_MODULE := build/modules/raon1_mini_dflash2_draft_stage.$(SHARED_LIBRARY_EXT)
MISTRAL4_DSPARK_DRAFTER_MODULE := build/modules/mistral4_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
ERNIE55_DSPARK_DRAFTER_MODULE := build/modules/ernie55_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
GIGACHAT4_MTP_DRAFTER_MODULE := build/modules/gigachat4_mtp_draft_stage.$(SHARED_LIBRARY_EXT)
DRAFTER_MODULES := $(K31_DSPARK_DRAFTER_MODULE) $(DSV41_DSPARK_DRAFTER_MODULE) $(QWEN38_DSPINE_DRAFTER_MODULE) $(GLM53_DSPARK_DRAFTER_MODULE) $(QWEN38_MAX_DSPARK_DRAFTER_MODULE) $(KEXAONE2_DSPARK_DRAFTER_MODULE) $(GLM53_FLASH_DFLASH2_DRAFTER_MODULE) $(MINIMAX_M31_FLASH_DFLASH2_DRAFTER_MODULE) $(AXK2_DSPARK_DRAFTER_MODULE) $(ERGO_DSPARK_DRAFTER_MODULE) $(MUSE_SPARK_DFLASH2_DRAFTER_MODULE) $(MUSE_SPARK_DSPARK_DRAFTER_MODULE) $(NEMOTRON_SIGMA_DRAFTER_MODULE) $(QWEN4_35B_DFLASH2_DRAFTER_MODULE) $(INKLING2_MINI_DFLASH2_DRAFTER_MODULE) $(RAON1_MINI_DFLASH2_DRAFTER_MODULE) $(MISTRAL4_DSPARK_DRAFTER_MODULE) $(ERNIE55_DSPARK_DRAFTER_MODULE) $(GIGACHAT4_MTP_DRAFTER_MODULE)
STAGE_RUNNER_BINARIES += $(DRAFTER_MODULES)
TEST_DRAFTER_PROBE_MODULE := build/test_modules/drafter_probe.$(SHARED_LIBRARY_EXT)
TEST_DRAFTER_PROBE_ABI_MODULE := build/test_modules/drafter_probe_abi.$(SHARED_LIBRARY_EXT)
TEST_HIDDEN_TRANSPORT_MODULE := \
    build/test_modules/libhidden_transport_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_ADAPTER_MODULE := \
    build/test_modules/libmodel_serving_adapter_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE := \
    build/test_modules/libmodel_serving_adapter_without_prefix_reuse_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE := \
    build/test_modules/libmodel_serving_adapter_speculative_inline_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE := \
    build/test_modules/libmodel_serving_adapter_speculative_deferred_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE := \
    build/test_modules/libmodel_serving_adapter_speculative_verify_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE := \
    build/test_modules/libmodel_serving_adapter_speculative_long_verify_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE := \
    build/test_modules/libmodel_serving_adapter_recurrent_checkpoints_module.$(SHARED_LIBRARY_EXT)
TEST_MODEL_SERVING_ADAPTER_VARIANT_MODULES := \
    $(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE) \
    $(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE) \
    $(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE) \
    $(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE) \
    $(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE) \
    $(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)
TEST_MODEL_RESIDENT_TRANSPORT_MODULE := \
    build/test_modules/libmodel_resident_transport_module.$(SHARED_LIBRARY_EXT)
HOST_TURN_BENCH_ADAPTER_MODULE := \
    build/test_modules/libhost_turn_bench_adapter.$(SHARED_LIBRARY_EXT)
TEST_VALIDATOR := build/test_module_validator
TEST_VALIDATOR_CHANGED := build/test_module_validator_identity_changed
.PHONY: all clean test tools drafter-modules demo FORCE \
    hidden_transport_spark_host_rdma_verbs \
    tree_summary \
    architecture_audit \
    model_driver_contracts

all: $(LIBRARIES) tools $(K3_TP16_SERVING_ADAPTER) $(K31_PRO_TP16_SERVING_ADAPTER) $(DEVICE_NVRM_LIBRARY) $(DRAFTER_MODULES)

tools: $(TOOL_BINARIES)

.PHONY: core model_common deployment audit-boundaries architecture_audit model_driver_contracts non_glm_model_driver_contracts

core: $(CORE_LIBRARY) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY)

model_common: $(MODEL_COMMON_LIBRARY)

deployment: $(DEPLOYMENT_LIBRARY)

audit-boundaries: core
	python3 tools/audit_core_boundaries.py --repository . --core-archive $(CORE_LIBRARY) --compiler-archive $(COMPILER_LIBRARY) --runtime-archive $(RUNTIME_LIBRARY)

architecture_audit: audit-boundaries

non_glm_model_driver_contracts:

model_driver_contracts: build/test_model_description build/test_stage_module_claims non_glm_model_driver_contracts
	./build/test_stage_module_claims
	python3 tests/test_model_driver_contracts.py

MODEL_COMMON_LINK_TARGETS := \
    build/sparkpipe_tokenize_prompt \
    build/sparkpipe_nfc \
    build/sparkpipe_split \
    build/test_hidden_transport \
    build/test_draft_bridge \
    build/test_tokenizer \
    build/test_tokenizer_sidecar \
    $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA)
GLM52_LINK_TARGETS := \
    $(filter build/sparkpipe_glm52_% build/test_glm52_%,$(TOOL_BINARIES) $(TEST_BINARIES)) \
    build/test_glm52_batchplane_model \
    build/test_model_description

DEPLOYMENT_LINK_TARGETS := build/sparkpipe_release_manager build/test_release

$(MODEL_COMMON_LINK_TARGETS): COMMON_LIBRARY = $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
$(MODEL_COMMON_LINK_TARGETS): $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
$(GLM52_LINK_TARGETS): COMMON_LIBRARY = $(GLM52_HOST_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
$(GLM52_LINK_TARGETS): $(GLM52_HOST_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)

$(DEPLOYMENT_LINK_TARGETS): COMMON_LIBRARY = $(DEPLOYMENT_LIBRARY) $(CORE_LIBRARY)
$(DEPLOYMENT_LINK_TARGETS): $(DEPLOYMENT_LIBRARY) $(CORE_LIBRARY)

HOSTED_RELEASE_NODE_FILES := build/sparkpipe_model_residentd build/weightd_warm $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA) build/sparkpipe_weightd build/weightd_receipt build/weightdctl build/sparkpipe_model_batch
HOSTED_RELEASE_HUB_FILES := build/sparkpipe_model_api build/sparkpipe_tokenize_prompt
HOSTED_RELEASE_HOST_ONLY_FILES := build/sparkpipe_model_api build/sparkpipe_tokenize_prompt build/sparkpipe_model_batch build/weightd_receipt tools/fleet_node_agent.sh
HOSTED_RELEASE_ADAPTERS = $(sort $(foreach variable,$(filter-out %_METAL_SERVING_ADAPTER,$(filter %_SERVING_ADAPTER,$(.VARIABLES))),$($(variable))) $(QWEN4_35B_TP_SERVING_ADAPTERS) $(GLM53_FLASH_TP_SERVING_ADAPTERS) $(FLEET_TP_SERVING_ADAPTERS))
HOSTED_RELEASE_FILES ?= $(sort $(HOSTED_RELEASE_NODE_FILES) $(HOSTED_RELEASE_HUB_FILES) $(HOSTED_RELEASE_ADAPTERS) tools/fleet_node_agent.sh)
HOSTED_RELEASE_KERNELS = $(addsuffix .kernels,$(filter $(HOSTED_RELEASE_ADAPTERS),$(HOSTED_RELEASE_FILES)))
HOSTED_RELEASE_ROOT ?= build/hosted_release_root
HOSTED_RELEASE_GATE_FLAGS ?=
NVRM_SERVING_ADAPTER_SOURCES := $(FLEET_TP_SERVING_ADAPTERS) $(AXK2_TP16_SERVING_ADAPTER) $(DSV41_FLASH_TP16_SERVING_ADAPTER) $(ERGO_TP16_SERVING_ADAPTER) $(GEMMA4_31B_TP16_SERVING_ADAPTER) $(GLM53_FULL_BF16_TP16_SERVING_ADAPTER) $(GLM53_FULL_TP16_SERVING_ADAPTER) $(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER) $(HY4_FP8_TP16_SERVING_ADAPTER) $(HY4_FLASH_FP8_TP16_SERVING_ADAPTER) $(HY4_FLASH_BF16_TP16_SERVING_ADAPTER) $(HY4_TP16_SERVING_ADAPTER) $(INKLING2_MINI_TP1_SERVING_ADAPTER) $(INKLING2_SMALL_TP16_SERVING_ADAPTER) $(MISTRAL4_1T_NVFP4_TP16_SERVING_ADAPTER) $(MISTRAL4_1T_MXFP4_TP16_SERVING_ADAPTER) $(ERNIE55_FLASH_MXFP4_TP16_SERVING_ADAPTER) $(ERNIE55_FLASH_FP8_TP16_SERVING_ADAPTER) $(GIGACHAT4_37B_FP8_TP16_SERVING_ADAPTER) $(GIGACHAT4_37B_BF16_TP16_SERVING_ADAPTER) $(GIGACHAT4_708B_FP8_TP16_SERVING_ADAPTER) $(BEAM_BF16_TP16_SERVING_ADAPTER) $(BEAM_FP8_TP16_SERVING_ADAPTER) $(KEYE_VL_TP16_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP4_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP8_SERVING_ADAPTER) $(MINIMAX_M31_FLASH_TP16_SERVING_ADAPTER) $(STEP5_PREVIEW_TP4_SERVING_ADAPTER) $(STEP5_PREVIEW_TP8_SERVING_ADAPTER) $(STEP5_PREVIEW_TP16_SERVING_ADAPTER) $(NEMOTRON_H_TP1_SERVING_ADAPTER) $(NEMOTRON_H_TP4_SERVING_ADAPTER) $(NEMOTRON_H_TP8_SERVING_ADAPTER) $(NEMOTRON_H_TP16_SERVING_ADAPTER) $(NEMOTRON_3_NANO_OMNI_TP16_SERVING_ADAPTER) $(RAON1_MINI_TP16_SERVING_ADAPTER) $(RAON1_NANO_TP1_SERVING_ADAPTER) $(RAON1_NANO_TP16_SERVING_ADAPTER) $(MIMO26_FLASH_TP16_SERVING_ADAPTER) $(MIMO26_PRO_TP16_SERVING_ADAPTER) $(MUSE_TP16_SERVING_ADAPTER) $(MUSE_SPARK_TP16_SERVING_ADAPTER) $(QWEN38_27B_BF16_TP16_SERVING_ADAPTER) $(QWEN38_27B_TP16_SERVING_ADAPTER) $(DAISYROSE_27B_FP8_TP16_SERVING_ADAPTER) $(DAISYROSE_27B_BF16_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_TP16_SERVING_ADAPTER) $(QWEN38_MAX_TP16_SERVING_ADAPTER) $(INTERN_S2_397B_BF16_TP16_SERVING_ADAPTER) $(QWEN4_35B_TP_SERVING_ADAPTERS) $(QWEN4_35B_TP16_SERVING_ADAPTER) $(QWEN4_35B_BF16_TP16_SERVING_ADAPTER) $(GEMMA4_26B_TP16_SERVING_ADAPTER) $(GLM53_FLASH_TP_SERVING_ADAPTERS) $(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER) $(GLM53_FLASH_TP16_SERVING_ADAPTER) $(K31_PRO_TP16_SERVING_ADAPTER) $(K3_TP16_SERVING_ADAPTER) $(KEXAONE2_TP16_SERVING_ADAPTER) $(LAGUNA_TP16_SERVING_ADAPTER) $(LING31_FLASH_TP16_SERVING_ADAPTER) $(LING32_AIR_TP16_SERVING_ADAPTER) $(LINGSANTE31_FLASH_MXFP4_TP16_SERVING_ADAPTER) $(LINGSANTE31_FLASH_TP16_SERVING_ADAPTER) $(LINGSANTE31_AIR_MXFP4_TP16_SERVING_ADAPTER) $(LINGSANTE31_AIR_BF16_TP16_SERVING_ADAPTER) $(LING3_FIN_TP16_SERVING_ADAPTER) $(LING3_FLASH_TP16_SERVING_ADAPTER) $(MOTIF3_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER) $(SAGE21_FLASH_TP16_SERVING_ADAPTER) $(SOLAR_OPEN2_TP16_SERVING_ADAPTER)
HOSTED_RELEASE_NVRM_FILES := build/sparkpipe_weightd build/weightd_warm build/weightdctl build/sparkpipe_model_residentd $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA) $(NVRM_SERVING_ADAPTER_SOURCES)
HOSTED_RELEASE_NVRM_LINKED := build/sparkpipe_model_residentd $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA) $(NVRM_SERVING_ADAPTER_SOURCES)
DEVICE_NVRM_RUNTIME_FILES := $(DEVICE_NVRM_LIBRARY) $(DEVICE_TENSOR_MAP_IMAGE) $(DEVICE_KERNEL_DIR)/tensor_map_build.manifest $(DEVICE_PROGRAM_OPS_IMAGE) $(DEVICE_KERNEL_DIR)/program_ops.manifest
HOSTED_RELEASE_DEVICE_LIBRARIES = $(if $(filter $(HOSTED_RELEASE_NVRM_LINKED),$(HOSTED_RELEASE_FILES)),$(filter-out $(HOSTED_RELEASE_FILES),$(DEVICE_NVRM_RUNTIME_FILES)))
HOSTED_RELEASE_SOURCES = $(HOSTED_RELEASE_FILES) $(HOSTED_RELEASE_DEVICE_LIBRARIES)
HOSTED_RELEASE_STAGED = $(HOSTED_RELEASE_FILES) $(HOSTED_RELEASE_KERNELS) $(HOSTED_RELEASE_DEVICE_LIBRARIES)

.PHONY: hosted-release-gate
hosted-release-gate: $(HOSTED_RELEASE_SOURCES)
	python3 tools/hosted_release_gate.py check $(HOSTED_RELEASE_GATE_FLAGS) $(HOSTED_RELEASE_ROOT) --stage $(strip $(HOSTED_RELEASE_STAGED))

ADAPTER_LIBRARIES = $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY)
ADAPTER_DEVICE_LINK = $(NVRM_DEVICE_LINK)
STAGE_RUNNER_OBJECT := build/obj/runner/stage_runner.o
define c_adapter_module
rm -rf $@.kernels $@.obj && mkdir -p $(@D) $@.kernels $@.obj && { set -e; objs=""; i=0; \
for f in $(filter %.c,$(1)); do i=$$((i+1)); $(CC) $(CFLAGS) -fPIC -DSPARKPIPE_SKL2_HOST_LAUNCH -DSPARK_STAGE_LINK_MODEL $(NVRM_COMPILE_FLAGS) $(filter -I% -D%,$(1)) -c "$$f" -o "$@.obj/c$$i.o"; objs="$$objs $@.obj/c$$i.o"; done; \
$(CC) $(SHARED_LIBRARY_FLAGS) -pthread $$objs $(filter %.o %.a,$(1)) $(filter -L% -l% -Wl%,$(filter-out $(ADAPTER_DEVICE_LINK),$(1))) $(NVRM_DEVICE_LINK) -lm -ldl -o $@ && rm -rf $@.obj; } || { status=$$?; rm -rf $@ $@.kernels $@.obj; exit $$status; }
endef
define adapter_module
@$(call c_adapter_module,$(1))
endef
SKL2_BUILD_DIR := build
SKL2_ALLREDUCE_POLICY_H := $(SKL2_BUILD_DIR)/skl2_allreduce_policy.h
SKL2_ALLREDUCE_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_allreduce_embedded.h
SKL2_HEAD_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_head_embedded.h
SKL2_LINEAR_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_linear_embedded.h
SKL2_ROUTE_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_route_embedded.h
SKL2_NORM_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_norm_embedded.h
SKL2_ATTN_SHARED_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_attn_shared_embedded.h
SKL2C_SOURCES := $(wildcard skl2/compiler_c/*.c) src/spark_sha256.c
SKL2C_HEADERS := $(wildcard skl2/compiler_c/*.h) include/sparkpipe/spark_skl2_bundle.h include/sparkpipe/spark_sha256.h
SKL2C_BIN := $(SKL2_BUILD_DIR)/skl2c
SKL2_ARCH_STAMP := $(SKL2_BUILD_DIR)/cuda_arch
SKL2_COMPILER_DEPS := $(SKL2C_BIN) $(SKL2_ARCH_STAMP)

$(SKL2C_BIN): $(SKL2C_SOURCES) $(SKL2C_HEADERS) | build
	$(CC) $(CFLAGS) -I. -Iinclude -Iskl2/compiler_c $(SKL2C_SOURCES) -lm -o $@

build/sparkpipe_pack: tools/sparkpipe_pack.c $(wildcard tools/sparkpipe_pack*.h) model-families/mistral4/include/sparkpipe/spark_mistral4_model.h model-families/ernie55/include/sparkpipe/spark_ernie55_model.h model-families/gigachat4/include/sparkpipe/spark_gigachat4_model.h model-families/beam/include/sparkpipe/spark_beam_model.h model-families/keye_vl/include/sparkpipe/spark_keye_vl_model.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/mistral4/include -Imodel-families/ernie55/include -Imodel-families/gigachat4/include -Imodel-families/beam/include -Imodel-families/keye_vl/include $(CFLAGS) tools/sparkpipe_pack.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/sparkpipe_audit: tools/sparkpipe_audit.c $(wildcard tools/sparkpipe_audit_*.h) | build
	$(CC) $(CFLAGS) tools/sparkpipe_audit.c -o $@

build/sparkpipe_river_launch: tools/sparkpipe_river_launch.c tools/sparkpipe_river_launch.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/sparkpipe_river_launch.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/sparkpipe_sota_harness: tools/sparkpipe_sota_harness.c tools/sparkpipe_sota_harness.h tools/sparkpipe_cli_http.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/sparkpipe_sota_harness.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_phase2_quant_sota_harness: tests/test_phase2_quant_sota_harness.c tools/sparkpipe_sota_harness.h tools/sparkpipe_cli_http.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_phase2_quant_sota_harness.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_river_launch_configs: tests/test_river_launch_configs.c tools/sparkpipe_river_launch.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_river_launch_configs.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_river1_base_driver: tests/test_river1_base_driver.c model-families/river1/device/river1_device_stage.c model-families/river1/include/sparkpipe/spark_river1_device_stage.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/river1/include $(CFLAGS) tests/test_river1_base_driver.c model-families/river1/device/river1_device_stage.c -lm -o $@

build/test_glm54_loop106_adapter: tests/test_glm54_loop106_adapter.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_glm54_loop106_adapter.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_cli: tools/sparkpipe_cli.c tools/sparkpipe_cli_http.h src/spark_sha256.c include/sparkpipe/spark_sha256.h | build
	$(CC) $(CFLAGS) -Iinclude tools/sparkpipe_cli.c src/spark_sha256.c -pthread -o $@

build/sparkpipe_telemetryd: tools/sparkpipe_telemetryd.c | build
	$(CC) $(CFLAGS) tools/sparkpipe_telemetryd.c -o $@

build/test_skl2_train_bridge: tests/test_skl2_train_bridge.c skl2/train/spark_megatron_skl2_bridge.c skl2/train/spark_megatron_skl2_bridge.h | build
	$(CC) $(CFLAGS) -I. -Iinclude -Iskl2/train tests/test_skl2_train_bridge.c skl2/train/spark_megatron_skl2_bridge.c -o $@

build/test_skl2_bundle: tests/test_skl2_bundle.c runtime/device/nvrm/nvrm_bundle.c src/spark_sha256.c include/sparkpipe/spark_skl2_bundle.h runtime/device/nvrm/nvrm_bundle.h | build $(SKL2C_BIN)
	$(CC) $(CFLAGS) -I. -Iinclude -Iruntime/device/nvrm tests/test_skl2_bundle.c runtime/device/nvrm/nvrm_bundle.c src/spark_sha256.c -o $@

$(SKL2_ALLREDUCE_POLICY_H): skl2/stdlib/allreduce.skl2 $(SKL2_COMPILER_DEPS) | build
	$(SKL2C_BIN) --emit-policy-h $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_ALLREDUCE_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/allreduce.skl2 skl2/kernels/collective.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.allreduce@latest --prefix AllReduceSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_HEAD_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/head_screen.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.head@latest --prefix HeadSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_LINEAR_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/linear.skl2 skl2/kernels/skinny_swiglu.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.linear@latest --prefix LinearSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_ROUTE_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/indexer.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/route_quant.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.route_topk@latest --prefix RouteSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_NORM_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/norm_rope.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.norm_rope@latest --prefix NormSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_ATTN_SHARED_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/attention.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.attention@latest --primitive std.recurrent@latest --prefix AttnSharedSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_BUNDLE_DIR := $(SKL2_BUILD_DIR)/bundles
SKL2_BUNDLES := $(addprefix $(SKL2_BUNDLE_DIR)/,$(addsuffix .skl2bin,AllReduceSkl2 HeadSkl2 LinearSkl2 RouteSkl2 NormSkl2 AttnSharedSkl2 K3Skl2 QwenSkl2 D41Skl2 Glm5NextSkl2 Glm52Skl2 LingSkl2 Mimo26Skl2 MotifSkl2 Gemma4Skl2 Hy4Skl2 Inkling2Skl2 ErgoSkl2 MuseSparkSkl2 MinimaxM31Skl2 Step5Skl2 NemotronHSkl2 DraftersSkl2 NemotronSigmaSkl2 Raon1Skl2 Mistral4Skl2 Ernie55Skl2 BeamSkl2 KeyeVlSkl2 GigaChat4Skl2))

$(SKL2_BUNDLE_DIR):
	mkdir -p $@

$(SKL2_BUNDLE_DIR)/AllReduceSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/allreduce.skl2 skl2/kernels/collective.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.allreduce@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/HeadSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/head_screen.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.head@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/LinearSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/linear.skl2 skl2/kernels/skinny_swiglu.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.linear@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/RouteSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/indexer.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/route_quant.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.route_topk@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/NormSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/norm_rope.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.norm_rope@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/AttnSharedSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/stdlib/concepts.skl2 skl2/kernels/attention.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --primitive std.attention@latest --primitive std.recurrent@latest --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/K3Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model kimi_k31_pro --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/QwenSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/attn_tp1.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_nvfp_b1.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/norm_fast.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model qwen38_27b --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/D41Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/mxfp_gemm.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/route_quant.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model deepseek_v41_flash --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Glm5NextSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model glm53_flash --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Glm52Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model glm53 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/LingSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ling_30_flash --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Mimo26Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model mimo26 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/MotifSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model motif --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Gemma4Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_nvfp_b1.skl2 skl2/kernels/g4_fast.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/norm_fast.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model gemma4_31b --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Hy4Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model hy4 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Inkling2Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/inkling2.skl2 skl2/kernels/inkling2_fast.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model inkling2_mini --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/ErgoSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/ergo.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ergo --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/MuseSparkSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/muse_spark.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model muse_spark --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/MinimaxM31Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/minimax_m3.skl2 skl2/stdlib/math.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model minimax_m31_flash --emit-bundle $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/minimax_m3.skl2

$(SKL2_BUNDLE_DIR)/Step5Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/step5.skl2 skl2/stdlib/math.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model step5_preview --emit-bundle $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/step5.skl2

$(SKL2_BUNDLE_DIR)/NemotronHSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/nemotron_h.skl2 skl2/stdlib/math.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model nemotron_h --emit-bundle $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/nemotron_h.skl2

$(SKL2_BUNDLE_DIR)/DraftersSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/ernie55.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/linear.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/muse_spark.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model drafters --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Mistral4Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model mistral4 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/Ernie55Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/ernie55.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ernie55 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/NemotronSigmaSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/nemotron_sigma.skl2 skl2/stdlib/math.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model nemotron_sigma --emit-bundle $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/nemotron_sigma.skl2

$(SKL2_BUNDLE_DIR)/Raon1Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/raon1.skl2 skl2/kernels/raon1_fast.skl2 skl2/stdlib/math.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model raon1 --emit-bundle $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/raon1.skl2 skl2/kernels/raon1_fast.skl2

$(SKL2_BUNDLE_DIR)/BeamSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/beam.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/raon1.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/attention.skl2 skl2/kernels/mistral4.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model beam --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/KeyeVlSkl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_route.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model keye_vl --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(SKL2_BUNDLE_DIR)/GigaChat4Skl2.skl2bin: $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/gigachat4.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/indexer.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 | $(SKL2_BUNDLE_DIR)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model gigachat4 --emit-bundle $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

.PHONY: skl2-bundles
skl2-bundles: $(SKL2_BUNDLES)

STAGE_RUNNER_HEADER_DEPS := $(SKL2_ALLREDUCE_POLICY_H) $(SKL2_ALLREDUCE_EMBEDDED) $(SKL2_HEAD_EMBEDDED) $(SKL2_NORM_EMBEDDED) inference/runner/stage_runner_types.h inference/runner/stage_runner_collective.h inference/runner/stage_runner_head.h inference/runner/stage_runner_lanes.h inference/runner/stage_runner_graph.h inference/runner/stage_runner_weights.h inference/runner/stage_runner_setup.h inference/runner/stage_runner_api.h inference/runner/stage_runner_submit.h inference/runner/stage_runner_dist_util.h inference/runner/stage_runner_sms.h

CUDA_HEADER_DEPS := $(SKL2_ALLREDUCE_POLICY_H) $(SKL2_ALLREDUCE_EMBEDDED) $(SKL2_HEAD_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_ROUTE_EMBEDDED) $(SKL2_NORM_EMBEDDED) $(SKL2_ATTN_SHARED_EMBEDDED) $(wildcard inference/kernels/*.h inference/kernels/formats/*.h \
	inference/runner/*.h runtime/*.h runtime/device/*.h runtime/device/nvrm/*.h \
	model-families/common/include/sparkpipe/*.h \
	include/sparkpipe/*.h include/sparkpipe/family/*.h include/sparkpipe/family/*/*.h)

build:
	mkdir -p build

build/test_glm5_next_index_cp_math: tests/test_glm5_next_index_cp_math.c model-families/glm5_next/include/sparkpipe/spark_glm5_next_index_cp.h | build
	$(CC) -I. -Iinclude -Imodel-families/glm5_next/include $(CFLAGS) $< -o $@

build/test_modules:
	mkdir -p build/test_modules

.PHONY: nvrm-weightd
nvrm-weightd: build/sparkpipe_weightd build/weightd_warm build/weightdctl

build/test_nvrm_weightd_attach: tests/nvrm/weightd_attach.c $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

.PHONY: nvrm-node
nvrm-node: nvrm-weightd build/sparkpipe_model_residentd $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA)

NVRM_SERVING_ADAPTERS := $(NVRM_SERVING_ADAPTER_SOURCES) build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)
$(STAGE_RUNNER_OBJECT): inference/runner/stage_runner.c $(STAGE_RUNNER_HEADER_DEPS) | build
	@mkdir -p $(@D) && $(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Ibuild $(NVRM_COMPILE_FLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

.PHONY: nvrm-adapters
nvrm-adapters: $(NVRM_SERVING_ADAPTERS)

build/obj/%.o: %.c | build
	@mkdir -p $(dir $@) && $(CC) $(SP_INCLUDE_FLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

$(CORE_LIBRARY): $(CORE_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(MODEL_COMMON_LIBRARY): $(MODEL_COMMON_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(DEPLOYMENT_LIBRARY): $(DEPLOYMENT_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(GLM52_HOST_LIBRARY): $(GLM52_HOST_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(COMPILER_LIBRARY): $(COMPILER_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(RUNTIME_LIBRARY): $(RUNTIME_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

build/sparkpipe_module_publish: tools/sparkpipe_module_publish.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_model_compile: tools/sparkpipe_model_compile.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_driver_inspect: tools/sparkpipe_driver_inspect.c $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_page_layout: tests/test_kv_page_layout.c include/sparkpipe/spark_kv_page_store.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_kda_reference: tests/test_kda_reference.c include/sparkpipe/spark_kda_reference.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@

build/test_gdn_reference: model-families/common/validation/spark_gdn_reference.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

build/test_numerical_metrics: tests/test_numerical_metrics.c include/sparkpipe/spark_numerical_metrics.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

build/test_prefix_cache_cr01_04: tests/test_prefix_cache_cr01_04.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_cache: tests/test_kv_cache.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_state_retention: tests/test_kv_state_retention.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_huge_pages: tests/test_huge_pages.c include/sparkpipe/spark_huge_pages.h | build
	$(CC) $(CFLAGS) -Iinclude $< $(LDFLAGS) -o $@

build/test_kv_snapshot build/test_kv_snapshot_purge_cr10: build/test_%: tests/test_%.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_kv_cache: tests/test_k3_kv_cache.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Imodel-families/k3/include $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_llm_defines: tests/test_k3_llm_defines.c model-families/k3/source/config.h model-families/k3/source/generated_config.h model-families/k3/include/sparkpipe/spark_k3_llm_defines.h | build
	$(CC) -I. -Iinclude -Imodel-families/k3/include $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_attach_contract: tests/test_k3_attach_contract.c include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_status.h $(K3_TP16_SERVING_ADAPTER) | build
	@if [ -f "$(K3_TP16_SERVING_ADAPTER)" ]; then $(CC) $(CPPFLAGS) -I. -Iinclude -Imodules/k3_resident_decode_stage/include -DTEST_K3_SERVING_ADAPTER_PATH=\"$(K3_TP16_SERVING_ADAPTER)\" $(CFLAGS) $< $(LDFLAGS) -ldl -o $@; else echo "SKIP $@ ($(K3_TP16_SERVING_ADAPTER) not built on this host; spark-gated test)"; fi

build/test_k3_pool_sizing: tests/test_k3_pool_sizing.c model-families/k3/include/sparkpipe/spark_k3_pool_sizing.h model-families/k3/include/sparkpipe/spark_k3_llm_defines.h | build
	$(CC) -I. -Iinclude -Imodel-families/k3/include -Imodules/k3_resident_decode_stage/include $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

K3_PACK_BIND_SOURCES := runtime/named_pack.c model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c

build/test_k3_pack_bind: tests/test_k3_pack_bind.c $(K3_PACK_BIND_SOURCES) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/k3/include -Imodules/k3_resident_decode_stage/include $(CFLAGS) $< $(K3_PACK_BIND_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_serving_adapter: tests/test_k3_serving_adapter.c tests/test_k3_runner_stub.h modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c include/sparkpipe/spark_stage_serving_adapter.h modules/k3_resident_decode_stage/configs/model_resident.json $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests/cuda_stub -Imodules/k3_resident_decode_stage/include $(CFLAGS) -Wno-unused-function -DSPARK_K3_SERVING_INDEXER=0 $< $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_kv_binding: tests/test_k3_kv_binding.c tests/test_k3_runner_stub.h tests/test_weightd_kv_server.h modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c include/sparkpipe/spark_stage_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests/cuda_stub -Imodules/k3_resident_decode_stage/include $(CFLAGS) -Wno-unused-function -DSPARK_K3_SERVING_INDEXER=0 $< $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_run_equivalence: tests/test_k3_run_equivalence.c tests/host_c/lm_host_skl2_emu.c $(SKL2_ATTN_SHARED_EMBEDDED) $(SKL2_NORM_EMBEDDED) inference/kernels/linear_attn.h inference/kernels/norm.h | build
	$(CC) $(CFLAGS) -Wno-unused-function -DSPARKPIPE_SKL2_HOST_LAUNCH -DLM_GPU_LAUNCH_ACTIVE -I. -Iinclude -Ibuild -Itests/host_c -Imodel-families/common/include tests/test_k3_run_equivalence.c tests/host_c/lm_host_skl2_emu.c $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_kv_model_table: tests/test_kv_model_table.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_glm52_batchplane_model: tests/studies/sparkpipe_glm52_batchplane_model.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/sparkpipe_tokenize_prompt: tools/sparkpipe_tokenize_prompt.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_nfc: tools/sparkpipe_nfc.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_split: tools/sparkpipe_split.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_release_manager: deployment/tools/sparkpipe_release_manager.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_model_residentd: node/model_residentd.c $(wildcard node/model_residentd_*.h) node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) node/model_residentd.c node/weightd_spawn.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(NVRM_DEVICE_LINK) -o $@

build/test_sparkpipe_model_residentd: node/model_residentd.c $(wildcard node/model_residentd_*.h) node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) node/model_residentd.c node/weightd_spawn.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_model_batch: node/model_batch.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) node/model_batch.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/debug/sparkpipe_model_batch: node/model_batch.c runtime/model_batch_engine.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(dir $@)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) -DDEBUG node/model_batch.c runtime/model_batch_engine.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_registrar: tools/sparkpipe_registrar.c | build
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE tools/sparkpipe_registrar.c $(LDFLAGS) -o $@

build/sparkpipe_model_api: node/model_api.c $(wildcard node/model_api_*.h) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_BUILD_COMMIT=\"$(SPARK_BUILD_COMMIT)\" -DSPARK_BUILD_BACKEND=\"$(SPARKPIPE_DEVICE)\" -DSPARK_BUILD_KERNEL_PROVIDER=\"$(SPARK_BUILD_KERNEL_PROVIDER)\" node/model_api.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

$(HIDDEN_TRANSPORT_SPARK_HOST_RDMA): ring/transport/rdma.c ring/transport/rdma_control.c include/sparkpipe/spark_hidden_transport.h include/sparkpipe/spark_hidden_transport_rdma_control.h include/sparkpipe/spark_weightd.h $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(DEVICE_NVRM_LIBRARY) | build
	@if [ ! -f "/usr/include/infiniband/verbs.h" ]; then \
		echo "hidden_transport_spark_host_rdma_verbs failed: libibverbs headers unavailable" >&2; exit 1; \
	else \
		$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) ring/transport/rdma.c ring/transport/rdma_control.c $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(NVRM_DEVICE_LINK) -libverbs -ldl -lpthread -o $@; \
	fi

hidden_transport_spark_host_rdma_verbs: $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA)

FORCE:

$(TEST_SUPPORT_OBJECT): tests/test_support.c tests/test_support.h $(COMPILER_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) -MMD -MP -c tests/test_support.c -o $@

build/test_modules/module_add_one.o: tests/fixtures/module_add_one.c | build/test_modules
	$(CC) -Iinclude $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

build/test_modules/module_add_two.o: tests/fixtures/module_add_two.c | build/test_modules
	$(CC) -Iinclude $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

build/test_modules/module_double.o: tests/fixtures/module_double.c | build/test_modules
	$(CC) -Iinclude $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

build/test_modules/module_affine_entry.o: tests/fixtures/module_affine_entry.c | build/test_modules
	$(CC) -Iinclude $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

build/test_modules/module_affine_helper.o: tests/fixtures/module_affine_helper.c | build/test_modules
	$(CC) -Iinclude $(CFLAGS) -fPIC -fvisibility=hidden -MMD -MP -c $< -o $@

build/test_modules/module_affine.a: build/test_modules/module_affine_entry.o build/test_modules/module_affine_helper.o | build/test_modules
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(TEST_HIDDEN_TRANSPORT_MODULE): tests/fixtures/hidden_transport_module.c include/sparkpipe/spark_hidden_transport.h | build/test_modules
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_ADAPTER_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_SPECULATIVE_INLINE_CHECKPOINTS $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_SPECULATIVE_DEFERRED_CHECKPOINTS $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_SPECULATIVE_VERIFY $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE): tests/fixtures/model_serving_adapter_module.c include/sparkpipe/spark_model_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build/test_modules
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE): tests/fixtures/model_resident_transport_module.c include/sparkpipe/spark_hidden_transport.h | build/test_modules
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(HOST_TURN_BENCH_ADAPTER_MODULE): tests/fixtures/host_turn_bench_adapter.c include/sparkpipe/spark_model_serving_adapter.h | build/test_modules
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/host_turn_bench: tests/host_turn_bench.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/test_sparkpipe_model_residentd $(HOST_TURN_BENCH_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DHOST_TURN_BENCH_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DHOST_TURN_BENCH_ADAPTER_PATH=\"$(HOST_TURN_BENCH_ADAPTER_MODULE)\" -DHOST_TURN_BENCH_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/host_turn_bench.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_VALIDATOR): tests/fixtures/module_validator.c | build
	$(CC) $(CFLAGS) $< -o $@

$(TEST_VALIDATOR_CHANGED): tests/fixtures/module_validator.c | build
	$(CC) $(CFLAGS) -DSPARK_TEST_MODULE_VALIDATOR_IDENTITY=1u $< -o $@

build/test_arena: tests/test_arena.c runtime/arena.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_arena.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_status: tests/test_status.c $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_status.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_score_dump_keys: tests/test_score_dump_keys.c src/spark_score_dump.c include/sparkpipe/spark_score_dump.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_score_dump_keys.c src/spark_score_dump.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_serving_cache_admission: tests/test_serving_cache_admission.c include/sparkpipe/spark_serving_cache_admission.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_serving_adapter: tests/test_model_serving_adapter.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(TEST_MODEL_SERVING_ADAPTER_MODULE) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_MODULE_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" $(CFLAGS) tests/test_model_serving_adapter.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_deployment: tests/test_model_resident_deployment.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_model_resident_deployment.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_ipc: tests/test_model_resident_ipc.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_model_resident_ipc.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_wave14_15_cr_rw: tests/test_wave14_15_cr_rw.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_wave14_15_cr_rw.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_deadline: tests/test_model_resident_deadline.c node/model_residentd.c $(wildcard node/model_residentd_*.h) node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_deadline.c node/weightd_spawn.c $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_adapter_budget: tests/test_model_resident_adapter_budget.c node/model_residentd.c $(wildcard node/model_residentd_*.h) node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_adapter_budget.c node/weightd_spawn.c $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(DEVICE_HOST_LIBRARY): $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_HOST_SOURCES) $(LDLIBS) -o $@

$(STAGE_RUNNER_BINARIES): $(DEVICE_NVRM_LIBRARY)
$(STAGE_RUNNER_BINARIES): $(STAGE_RUNNER_OBJECT)

$(NVRM_RELEASE_STAMP): FORCE | build
	@if [ "$$(cat $@ 2>/dev/null)" != "$(NVRM_MODULE_RELEASE)" ]; then echo "$(NVRM_MODULE_RELEASE)" > $@; fi

$(SKL2_ARCH_STAMP): FORCE | build
	@if [ "$$(cat $@ 2>/dev/null)" != "$(CUDA_ARCH)" ]; then echo "$(CUDA_ARCH)" > $@; fi

$(DEVICE_NVRM_LIBRARY): $(DEVICE_NVRM_INPUTS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_NVRM_SOURCES) $(LDLIBS) -o $@

.PHONY: nvrm-device nvrm-first-light test-nvrm
nvrm-device: $(DEVICE_NVRM_LIBRARY)

$(DEVICE_TENSOR_MAP_IMAGE): skl2/kernels/stage_mem.skl2 $(SKL2_COMPILER_DEPS) | build
	@mkdir -p $(dir $@)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --only device_tensor_map_build_exact --rename device_tensor_map_build_exact=SparkDeviceTensorMapBuild -o $@ --manifest $(DEVICE_KERNEL_DIR)/tensor_map_build.manifest --emit-deps $@.d skl2/kernels/stage_mem.skl2

$(DEVICE_PROGRAM_OPS_IMAGE): skl2/kernels/stage_mem.skl2 $(SKL2_COMPILER_DEPS) | build
	@mkdir -p $(dir $@)
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --only device_program_copy_exact --only device_program_fill_exact --rename device_program_copy_exact=SparkDeviceProgramCopy --rename device_program_fill_exact=SparkDeviceProgramFill -o $@ --manifest $(DEVICE_KERNEL_DIR)/program_ops.manifest --emit-deps $@.d skl2/kernels/stage_mem.skl2

.PHONY: nvrm-device-kernels
nvrm-device-kernels: $(DEVICE_TENSOR_MAP_IMAGE) $(DEVICE_PROGRAM_OPS_IMAGE)

$(DEVICE_KERNEL_DIR)/tensor_map_build.manifest: $(DEVICE_TENSOR_MAP_IMAGE) ;
$(DEVICE_KERNEL_DIR)/program_ops.manifest: $(DEVICE_PROGRAM_OPS_IMAGE) ;

build/nvrm_first_light: tools/nvrm_first_light.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

nvrm-first-light: build/nvrm_first_light

build/nvrm_first_light_static: tools/nvrm_first_light.c $(DEVICE_NVRM_INPUTS) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) -static $< $(DEVICE_NVRM_SOURCES) -pthread -o $@

.PHONY: nvrm-first-light-static
nvrm-first-light-static: build/nvrm_first_light_static

build/test_device_nvrm: tests/test_device_nvrm.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_cubin: tests/test_nvrm_cubin.c tests/nvrm/fixture_kernels.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_pages: tests/test_nvrm_pages.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_qmd: tests/test_nvrm_qmd.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_submit: tests/test_nvrm_submit.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_wait: tests/test_nvrm_wait.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_fault: tests/test_nvrm_fault.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

ifeq ($(UNAME_S),Linux)
NVRM_OPEN_ORDER_FLAGS := -DSPARK_NVRM_FAKE_MODULE -Wl,--wrap=open -Wl,--wrap=ioctl
NVRM_OPEN_ORDER_SOURCES := $(DEVICE_NVRM_SOURCES)
endif
build/test_nvrm_open_order: tests/test_nvrm_open_order.c $(DEVICE_NVRM_INPUTS) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $(NVRM_OPEN_ORDER_FLAGS) $< $(NVRM_OPEN_ORDER_SOURCES) -pthread -o $@

NVRM_TEST_BINARIES := build/test_device_nvrm build/test_nvrm_cubin build/test_nvrm_qmd build/test_nvrm_submit build/test_nvrm_open_order build/test_nvrm_register build/test_nvrm_gpu_front build/test_nvrm_wait build/test_nvrm_fault build/test_nvrm_pages

NVRM_GPU_FIXTURE := tests/fixtures/nvrm/fixture_kernels.$(CUDA_ARCH)
NVRM_GPU_FIXTURE_FLAGS := -DSPARK_NVRM_FIXTURE_CUBIN='"$(NVRM_GPU_FIXTURE).cubin"' -DSPARK_NVRM_FIXTURE_MANIFEST='"$(NVRM_GPU_FIXTURE).manifest"'

build/test_nvrm_launch_dimensions: tests/test_nvrm_launch_dimensions.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $(NVRM_GPU_FIXTURE_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_memory: tests/test_nvrm_memory.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_large_transfers: tests/test_nvrm_large_transfers.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

.PHONY: nvrm-large-transfers
nvrm-large-transfers: nvrm-gpu-present build/test_nvrm_large_transfers
	@set -e; mark=$$(tools/nvrm_kernel_log.sh mark); status=0; \
	./build/test_nvrm_large_transfers || status=1; \
	tools/nvrm_kernel_log.sh check $$mark || status=1; exit $$status

build/test_nvrm_queue_order: tests/test_nvrm_queue_order.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $(NVRM_GPU_FIXTURE_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_shared_memory_nvrm: tests/test_device_shared_memory.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_contract_nvrm: tests/test_device_contract.c tests/nvrm/fixture_kernels.h $(DEVICE_NVRM_LIBRARY) $(DEVICE_TENSOR_MAP_IMAGE) $(DEVICE_PROGRAM_OPS_IMAGE) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(NVRM_GPU_FIXTURE).cubin"' \
		-include tests/nvrm/fixture_kernels.h -DSPARK_DEVICE_TEST_LONG_KERNEL=SPARK_NVRM_FIXTURE_LONG_TEXT $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_module_state: tests/test_nvrm_module_state.c tests/nvrm/fixture_kernels.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $(NVRM_GPU_FIXTURE_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_register: tests/test_nvrm_register.c tests/nvrm/fixture_kernels.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_register_gpu: tests/test_nvrm_register.c tests/nvrm/fixture_kernels.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $(NVRM_GPU_FIXTURE_FLAGS) -DSPARK_NVRM_REGISTER_GPU $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_gpu_front: tests/test_nvrm_gpu_front.c runtime/device/nvrm/spark_gpu_nvrm.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_nvrm_gpu_api: tests/test_nvrm_gpu_api.c runtime/device/nvrm/spark_gpu_nvrm.h include/sparkpipe/spark_gpu.h $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARKPIPE_DEVICE_NVRM $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

NVRM_GPU_TEST_BINARIES := build/test_nvrm_launch_dimensions build/test_nvrm_memory build/test_nvrm_queue_order build/test_device_contract_nvrm build/test_nvrm_module_state build/test_nvrm_register_gpu build/test_nvrm_gpu_api build/test_device_shared_memory_nvrm build/test_nvrm_large_transfers build/test_nvrm_weightd_attach
NVRM_CONTROL_DEVICE := /dev/nvidiactl

.PHONY: test-nvrm-gpu nvrm-gpu-present
nvrm-gpu-present:
	@if [ ! -e $(NVRM_CONTROL_DEVICE) ]; then echo "FAIL test-nvrm-gpu: $(NVRM_CONTROL_DEVICE) is missing; the GPU gate runs only where the open kernel module is loaded"; exit 1; fi

test-nvrm-gpu: nvrm-gpu-present $(NVRM_GPU_TEST_BINARIES) build/nvrm_first_light
	@set -e; mark=$$(tools/nvrm_kernel_log.sh mark); status=0; output=build/test-nvrm-gpu.output; \
	for test_binary in $(NVRM_GPU_TEST_BINARIES) build/nvrm_first_light; do echo "RUN $$test_binary"; \
		case $$test_binary in build/nvrm_first_light) arguments="--cubin $(NVRM_GPU_FIXTURE).cubin" ;; *) arguments="" ;; esac; \
		./$$test_binary $$arguments > $$output 2>&1 || status=1; cat $$output; \
		if grep -q '^SKIP' $$output; then echo "FAIL $$test_binary skipped part of the GPU gate"; status=1; fi; done; \
	tools/nvrm_kernel_log.sh check $$mark || status=1; exit $$status
test-nvrm: $(NVRM_TEST_BINARIES)
	@set -e; for test_binary in $(NVRM_TEST_BINARIES); do echo "RUN $$test_binary"; ./$$test_binary; done

$(DEVICE_METAL_LIBRARY): $(DEVICE_CORE_SOURCES) src/spark_sha256.c runtime/device/metal/device_metal.m $(DEVICE_HEADERS) | build
	@mkdir -p $(dir $@)
	@if [ "$(UNAME_S)" = Darwin ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fobjc-arc -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_CORE_SOURCES) src/spark_sha256.c runtime/device/metal/device_metal.m -framework Metal -framework Foundation -framework IOKit -framework CoreGraphics $(LDLIBS) -o $@; else echo "SKIP $(notdir $@) (not Darwin)"; fi

ifneq ($(METAL_TOOLCHAIN),)
build/metal/%.air: %.metal $(METAL_KERNEL_INCLUDES) | build
	@mkdir -p $(dir $@)
	xcrun -sdk macosx metal $(METAL_FLAGS) -c $< -o $@

ifneq ($(METAL4_TOOLCHAIN),)
$(METAL_KERNEL_LIBRARY): $(addprefix build/metal/,$(METAL_KERNEL_UNITS:.metal=.air)) | build
	@mkdir -p $(dir $@)
	xcrun -sdk macosx metallib $^ -o $@
else
$(METAL_KERNEL_LIBRARY):
	@echo "SKIP $(notdir $@) (the Metal toolchain on this host has no Metal 4.0)"
endif

build/metal/tests/device_contract_kernels.air: METAL_FLAGS := $(METAL_TEST_FLAGS)

$(METAL_TEST_KERNEL_LIBRARY): build/metal/tests/device_contract_kernels.air | build
	xcrun -sdk macosx metallib $^ -o $@
else
$(METAL_KERNEL_LIBRARY) $(METAL_TEST_KERNEL_LIBRARY):
	@echo "SKIP $(notdir $@) (no Metal toolchain on this host)"
endif

ifneq ($(METAL4_TOOLCHAIN),)
build/metal/test_bf16_kernels.metallib: build/metal/tests/bf16_convert_kernels.air | build
	xcrun -sdk macosx metallib $^ -o $@
else
build/metal/test_bf16_kernels.metallib:
	@echo "SKIP $(notdir $@) (the Metal toolchain on this host has no Metal 4.0)"
endif

build/test_metal_bf16_convert: tests/test_metal_bf16_convert.c $(DEVICE_METAL_LIBRARY) build/metal/test_bf16_kernels.metallib | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f build/metal/test_bf16_kernels.metallib ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_BF16_TEST_LIBRARY='"build/metal/test_bf16_kernels.metallib"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP test_metal_bf16_convert (no Metal device or kernel library)"; fi

build/test_device_contract_metal: tests/test_device_contract.c $(DEVICE_METAL_LIBRARY) $(METAL_TEST_KERNEL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_TEST_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(METAL_TEST_KERNEL_LIBRARY)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP test_device_contract_metal (no Metal device or kernel library)"; fi

DEVICE_OPS_SOURCES := inference/runner/device_ops.c inference/runner/device_indexer.c
DEVICE_OPS_HEADERS := inference/runner/device_ops.h inference/runner/device_indexer.h inference/kernels/metal/kernel_params.h

.PHONY: test-metal-kernels
test-metal-kernels: build/test_metal_kernels
	python3 tests/test_metal_kernels.py

$(DEVICE_RUNTIME_DIR)/NormSkl2.skl2bin: build/skl2c skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/norm_rope.skl2 | $(DEVICE_RUNTIME_DIR)
	build/skl2c --arch metal4.0 --primitive std.norm_rope@latest --emit-bundle $@ $(filter skl2/%.skl2,$^)
$(DEVICE_RUNTIME_DIR)/LinearSkl2.skl2bin: build/skl2c skl2/stdlib/concepts.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | $(DEVICE_RUNTIME_DIR)
	build/skl2c --arch metal4.0 --primitive std.linear@latest --emit-bundle $@ $(filter skl2/%.skl2,$^)
build/test_metal_kernels: tests/test_metal_kernels.c $(DEVICE_OPS_SOURCES) $(DEVICE_OPS_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) $(METAL_SKL2_BUNDLES) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_KERNEL_LIBRARY='"$(METAL_KERNEL_LIBRARY)"' tests/test_metal_kernels.c $(DEVICE_OPS_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP test_metal_kernels (no Metal device or kernel library)"; fi

DEVICE_RUNNER_SOURCES := inference/runner/device_stage_runner.c inference/runner/device_stage_model.c inference/runner/device_layers.c inference/runner/device_collective.c inference/runner/device_collective_tcp.c inference/runner/device_collective_tb5.c $(DEVICE_OPS_SOURCES) runtime/named_pack.c runtime/json.c runtime/filesystem.c src/spark_sha256.c
DEVICE_RUNNER_INCLUDE_FLAGS := -Imodel-families/common/include
DEVICE_RUNNER_HEADERS := inference/runner/device_stage_runner.h inference/runner/device_stage_model.h inference/runner/device_stage_c.h inference/runner/device_layers.h inference/runner/device_collective.h $(wildcard inference/runner/device_collective_*.h) include/sparkpipe/spark_dry.h $(DEVICE_OPS_HEADERS) include/sparkpipe/spark_stage_runner_model.h model-families/common/include/sparkpipe/spark_rope_plan.h model-families/common/include/sparkpipe/spark_device_stage_common.h model-families/common/include/sparkpipe/spark_device_stage_ext.h $(wildcard runtime/stage_kv_*.h)
DEVICE_SERVING_SOURCES := inference/runner/stage_serving_adapter.c inference/runner/device_serving_runner.c runtime/stage_kv_binding.c runtime/kv_device_copy.c \
	runtime/stage_module_claims.c runtime/model_serving_adapter.c runtime/spark_weightd_memory.c runtime/spark_weightd_absent.c \
	ring/transport/tp_device_collective_absent.c cache/kv_ledger.c cache/kv_snapshot_purge.c $(SPARKPIPE_CACHE_SOURCES)
QWEN38_DEVICE_SOURCES := model-families/qwen38/device/qwen38_device_stage.c
QWEN38_DEVICE_HEADERS := model-families/qwen38/include/sparkpipe/spark_qwen38_family.h model-families/qwen38/include/sparkpipe/spark_qwen38_device_stage.h \
	modules/qwen38_27b_resident_decode_stage/include/sparkpipe/spark_qwen38_27b_stage_model.h \
	modules/qwen38_flash_resident_decode_stage/include/sparkpipe/spark_qwen38_flash_stage_model.h \
	modules/qwen38_max_resident_decode_stage/include/sparkpipe/spark_qwen38_max_stage_model.h
QWEN38_DEVICE_INCLUDE_FLAGS := -Imodel-families/qwen38/include -Imodules/qwen38_27b_resident_decode_stage/include \
	-Imodules/qwen38_flash_resident_decode_stage/include -Imodules/qwen38_max_resident_decode_stage/include
QWEN38_DEVICE_OBJECT := build/metal/qwen38_device_stage.o

$(QWEN38_DEVICE_OBJECT): $(QWEN38_DEVICE_SOURCES) $(QWEN38_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(QWEN38_DEVICE_SOURCES) -o $@
QWEN38_27B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen38_27b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN38_27B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN38_27B_TP16_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN38_27B_BF16=1 -DQWEN38_27B_DEVICE_STAGE=1 -DQWEN38_27B_CONTRACT_SHA256=\"$(QWEN38_27B_TP16_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
QWEN35_4B_CONTRACT := model_contracts/qwen35_4b_authoritative.json
QWEN35_4B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN35_4B_CONTRACT)"; else shasum -a 256 "$(QWEN35_4B_CONTRACT)"; fi | awk '{print $$1}')
QWEN35_4B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen35_4b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN35_4B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen35_small_stage/source/spark_qwen35_small_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN35_4B_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN35_4B=1 -DQWEN35_SMALL_CONTRACT_SHA256=\"$(QWEN35_4B_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
QWEN35_2B_CONTRACT := model_contracts/qwen35_2b_authoritative.json
QWEN35_2B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN35_2B_CONTRACT)"; else shasum -a 256 "$(QWEN35_2B_CONTRACT)"; fi | awk '{print $$1}')
QWEN35_2B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen35_2b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN35_2B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen35_small_stage/source/spark_qwen35_small_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN35_2B_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN35_2B=1 -DQWEN35_SMALL_CONTRACT_SHA256=\"$(QWEN35_2B_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
GEMMA4_DEVICE_SOURCES := model-families/gemma4/device/gemma4_device_stage.c
GEMMA4_DEVICE_HEADERS := model-families/gemma4/include/sparkpipe/spark_gemma4_family.h model-families/gemma4/include/sparkpipe/spark_gemma4_device_stage.h \
	modules/gemma4_26b_resident_decode_stage/include/sparkpipe/spark_gemma4_26b_stage_model.h \
	modules/gemma4_31b_resident_decode_stage/include/sparkpipe/spark_gemma4_31b_stage_model.h \
	modules/muse_glimmer_tp16_resident_decode_stage/include/sparkpipe/spark_muse_tp16_stage_model.h \
	modules/laguna_tp16_resident_decode_stage/include/sparkpipe/spark_laguna_tp16_stage_model.h \
	modules/kexaone2_tp16_resident_decode_stage/include/sparkpipe/spark_kexaone2_tp16_stage_model.h
GEMMA4_DEVICE_INCLUDE_FLAGS := -Imodel-families/gemma4/include -Imodules/gemma4_26b_resident_decode_stage/include \
	-Imodules/gemma4_31b_resident_decode_stage/include -Imodules/muse_glimmer_tp16_resident_decode_stage/include \
	-Imodules/laguna_tp16_resident_decode_stage/include -Imodules/kexaone2_tp16_resident_decode_stage/include
GEMMA4_DEVICE_OBJECT := build/metal/gemma4_device_stage.o

$(GEMMA4_DEVICE_OBJECT): $(GEMMA4_DEVICE_SOURCES) $(GEMMA4_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(GEMMA4_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(GEMMA4_DEVICE_SOURCES) -o $@

MIMO26_DEVICE_SOURCES := model-families/mimo26/device/mimo26_device_stage.c
MIMO26_DEVICE_HEADERS := model-families/mimo26/include/sparkpipe/spark_mimo26_family.h model-families/mimo26/include/sparkpipe/spark_mimo26_device_stage.h \
	modules/mimo26_flash_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_flash_tp16_stage_model.h \
	modules/mimo26_pro_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_pro_tp16_stage_model.h
MIMO26_DEVICE_INCLUDE_FLAGS := -Imodel-families/mimo26/include -Imodules/mimo26_flash_tp16_resident_decode_stage/include \
	-Imodules/mimo26_pro_tp16_resident_decode_stage/include
MIMO26_DEVICE_OBJECT := build/metal/mimo26_device_stage.o

$(MIMO26_DEVICE_OBJECT): $(MIMO26_DEVICE_SOURCES) $(MIMO26_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(MIMO26_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(MIMO26_DEVICE_SOURCES) -o $@

LING_DEVICE_SOURCES := model-families/ling/device/ling_device_stage.c
LING_DEVICE_HEADERS := model-families/ling/include/sparkpipe/spark_ling_family.h model-families/ling/include/sparkpipe/spark_ling_device_stage.h \
	modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h \
	modules/solar_open2_tp16_resident_decode_stage/include/sparkpipe/spark_solar_open2_tp16_stage_model.h
LING_DEVICE_INCLUDE_FLAGS := -Imodel-families/ling/include -Imodules/ling3_resident_decode_stage/include -Imodules/solar_open2_tp16_resident_decode_stage/include
LING_DEVICE_OBJECT := build/metal/ling_device_stage.o

$(LING_DEVICE_OBJECT): $(LING_DEVICE_SOURCES) $(LING_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(LING_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(LING_DEVICE_SOURCES) -o $@

HY4_DEVICE_SOURCES := model-families/hy4/device/hy4_device_stage.c
HY4_DEVICE_HEADERS := model-families/hy4/include/sparkpipe/spark_hy4_family.h model-families/hy4/include/sparkpipe/spark_hy4_device_stage.h \
	modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h
HY4_DEVICE_INCLUDE_FLAGS := -Imodel-families/hy4/include -Imodules/hy4_tp16_resident_decode_stage/include
HY4_DEVICE_OBJECT := build/metal/hy4_device_stage.o

$(HY4_DEVICE_OBJECT): $(HY4_DEVICE_SOURCES) $(HY4_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(HY4_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(HY4_DEVICE_SOURCES) -o $@

GLM5_NEXT_DEVICE_SOURCES := model-families/glm5_next/device/glm5_next_device_stage.c
GLM5_NEXT_DEVICE_HEADERS := model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h \
	model-families/glm5_next/include/sparkpipe/spark_glm5_next_device_stage.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_model.h \
	modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h
GLM5_NEXT_DEVICE_INCLUDE_FLAGS := -Imodel-families/glm5_next/include -Imodules/glm53_flash_tp16_resident_decode_stage/include
GLM5_NEXT_DEVICE_OBJECT := build/metal/glm5_next_device_stage.o

$(GLM5_NEXT_DEVICE_OBJECT): $(GLM5_NEXT_DEVICE_SOURCES) $(GLM5_NEXT_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(GLM5_NEXT_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(GLM5_NEXT_DEVICE_SOURCES) -o $@

GLM52_DEVICE_SOURCES := model-families/glm52/device/glm52_device_stage.c
GLM52_DEVICE_HEADERS := model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/include/sparkpipe/spark_glm52_device_stage.h \
	model-families/glm52/include/sparkpipe/spark_glm52_model.h modules/axk2_tp16_resident_decode_stage/include/sparkpipe/spark_axk2_tp16_stage_model.h
GLM52_DEVICE_INCLUDE_FLAGS := -Imodel-families/glm52/include -Imodules/axk2_tp16_resident_decode_stage/include
GLM52_DEVICE_OBJECT := build/metal/glm52_device_stage.o

$(GLM52_DEVICE_OBJECT): $(GLM52_DEVICE_SOURCES) $(GLM52_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(GLM52_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(GLM52_DEVICE_SOURCES) -o $@

DSV41_DEVICE_SOURCES := model-families/dsv41_flash/device/dsv41_flash_device_stage.c
DSV41_DEVICE_HEADERS := model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_family.h \
	model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_device_stage.h model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_model.h \
	model-families/dsv41_flash/include/sparkpipe/llm_defines.h $(wildcard model-families/dsv41_flash/device/*.h)
DSV41_DEVICE_INCLUDE_FLAGS := -Imodel-families/dsv41_flash/include
DSV41_DEVICE_OBJECT := build/metal/dsv41_flash_device_stage.o

$(DSV41_DEVICE_OBJECT): $(DSV41_DEVICE_SOURCES) $(DSV41_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DSV41_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(DSV41_DEVICE_SOURCES) -o $@

K3_DEVICE_SOURCES := model-families/k3/device/k3_device_stage.c
K3_DEVICE_HEADERS := model-families/k3/include/sparkpipe/spark_k3_family.h model-families/k3/include/sparkpipe/spark_k3_device_stage.h \
	model-families/k3/source/config.h
K3_DEVICE_INCLUDE_FLAGS := -Imodel-families/k3/include
K3_DEVICE_OBJECT := build/metal/k3_device_stage.o

$(K3_DEVICE_OBJECT): $(K3_DEVICE_SOURCES) $(K3_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(K3_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(K3_DEVICE_SOURCES) -o $@

MOTIF_DEVICE_SOURCES := model-families/motif/device/motif_device_stage.c
MOTIF_DEVICE_HEADERS := model-families/motif/include/sparkpipe/spark_motif_family.h model-families/motif/include/sparkpipe/spark_motif_device_stage.h \
	model-families/motif/include/sparkpipe/spark_motif_model.h modules/motif3_tp16_resident_decode_stage/include/sparkpipe/spark_motif3_tp16_stage_model.h
MOTIF_DEVICE_INCLUDE_FLAGS := -Imodel-families/motif/include -Imodules/motif3_tp16_resident_decode_stage/include
MOTIF_DEVICE_OBJECT := build/metal/motif_device_stage.o

$(MOTIF_DEVICE_OBJECT): $(MOTIF_DEVICE_SOURCES) $(MOTIF_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(MOTIF_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(MOTIF_DEVICE_SOURCES) -o $@

KEYE_VL_DEVICE_SOURCES := model-families/keye_vl/device/keye_vl_device_stage.c
KEYE_VL_DEVICE_HEADERS := model-families/keye_vl/include/sparkpipe/spark_keye_vl_device_stage.h model-families/keye_vl/include/sparkpipe/spark_keye_vl_model.h
KEYE_VL_DEVICE_INCLUDE_FLAGS := -Imodel-families/keye_vl/include
KEYE_VL_DEVICE_OBJECT := build/metal/keye_vl_device_stage.o

$(KEYE_VL_DEVICE_OBJECT): $(KEYE_VL_DEVICE_SOURCES) $(KEYE_VL_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(KEYE_VL_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(KEYE_VL_DEVICE_SOURCES) -o $@

GIGACHAT4_DEVICE_SOURCES := model-families/gigachat4/device/gigachat4_device_stage.c
GIGACHAT4_DEVICE_HEADERS := model-families/gigachat4/include/sparkpipe/spark_gigachat4_device_stage.h model-families/gigachat4/include/sparkpipe/spark_gigachat4_model.h
GIGACHAT4_DEVICE_INCLUDE_FLAGS := -Imodel-families/gigachat4/include
GIGACHAT4_DEVICE_OBJECT := build/metal/gigachat4_device_stage.o

$(GIGACHAT4_DEVICE_OBJECT): $(GIGACHAT4_DEVICE_SOURCES) $(GIGACHAT4_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(GIGACHAT4_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $(GIGACHAT4_DEVICE_SOURCES) -o $@

HY4_FLASH_DEVICE_OBJECT := build/metal/hy4_flash_device_stage.o
$(HY4_FLASH_DEVICE_OBJECT): model-families/hy4/device/hy4_flash_device_stage.c $(HY4_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(HY4_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $< -o $@

DSV4_PRO_DEVICE_OBJECT := build/metal/dsv4_pro_device_stage.o
$(DSV4_PRO_DEVICE_OBJECT): model-families/dsv41_flash/device/dsv4_pro_device_stage.c $(DSV41_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DSV41_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) -fPIC -c $< -o $@

NEW_METAL_FAMILIES := beam mistral4 ergo muse_spark minimax_m3 step5 ernie55 raon1 nemotron_h inkling2 longcat river1
NEW_METAL_DEVICE_INCLUDE_FLAGS := $(foreach fam,$(NEW_METAL_FAMILIES),-Imodel-families/$(fam)/include)
NEW_METAL_DEVICE_OBJECTS := $(foreach fam,$(NEW_METAL_FAMILIES),build/metal/$(fam)_device_stage.o)

define NEW_METAL_DEVICE_RULE
build/metal/$(1)_device_stage.o: model-families/$(1)/device/$(1)_device_stage.c model-families/$(1)/include/sparkpipe/spark_$(1)_device_stage.h $$(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $$(dir $$@)
	$$(CC) $$(CORE_INCLUDE_FLAGS) -Imodel-families/$(1)/include $$(DEVICE_RUNNER_INCLUDE_FLAGS) $$(CFLAGS) -fPIC -c $$< -o $$@
endef
$(foreach fam,$(NEW_METAL_FAMILIES),$(eval $(call NEW_METAL_DEVICE_RULE,$(fam))))

ALL_METAL_DEVICE_OBJECTS := $(QWEN38_DEVICE_OBJECT) $(GEMMA4_DEVICE_OBJECT) $(MIMO26_DEVICE_OBJECT) $(LING_DEVICE_OBJECT) $(GLM5_NEXT_DEVICE_OBJECT) $(HY4_DEVICE_OBJECT) $(HY4_FLASH_DEVICE_OBJECT) $(GLM52_DEVICE_OBJECT) $(DSV41_DEVICE_OBJECT) $(DSV4_PRO_DEVICE_OBJECT) $(K3_DEVICE_OBJECT) $(MOTIF_DEVICE_OBJECT) $(KEYE_VL_DEVICE_OBJECT) $(GIGACHAT4_DEVICE_OBJECT) $(NEW_METAL_DEVICE_OBJECTS)
ALL_METAL_DEVICE_INCLUDE_FLAGS := $(QWEN38_DEVICE_INCLUDE_FLAGS) $(GEMMA4_DEVICE_INCLUDE_FLAGS) $(MIMO26_DEVICE_INCLUDE_FLAGS) $(LING_DEVICE_INCLUDE_FLAGS) $(GLM5_NEXT_DEVICE_INCLUDE_FLAGS) $(HY4_DEVICE_INCLUDE_FLAGS) $(GLM52_DEVICE_INCLUDE_FLAGS) $(DSV41_DEVICE_INCLUDE_FLAGS) $(K3_DEVICE_INCLUDE_FLAGS) $(MOTIF_DEVICE_INCLUDE_FLAGS) $(KEYE_VL_DEVICE_INCLUDE_FLAGS) $(GIGACHAT4_DEVICE_INCLUDE_FLAGS) $(NEW_METAL_DEVICE_INCLUDE_FLAGS)

build/metal_stage_run: tools/metal_stage_run.c $(wildcard tools/metal_stage_run*.h) tools/token_prompts.c src/spark_speculation_lookup_draft.c src/spark_speculation_frame.c src/spark_speculation_tree_frame.c $(ALL_METAL_DEVICE_OBJECTS) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) $(METAL_SKL2_BUNDLES) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(ALL_METAL_DEVICE_INCLUDE_FLAGS) $(CFLAGS) tools/metal_stage_run.c tools/token_prompts.c src/spark_speculation_lookup_draft.c src/spark_speculation_frame.c src/spark_speculation_tree_frame.c $(ALL_METAL_DEVICE_OBJECTS) $(DEVICE_RUNNER_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP metal_stage_run (no Metal device library)"; fi

build/test_device_contract: tests/test_device_contract.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(METAL_TEST_KERNEL_LIBRARY)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_shared_memory: tests/test_device_shared_memory.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_serving_runner: tests/test_device_serving_runner.c inference/runner/device_serving_runner.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c $(DEVICE_RUNNER_HEADERS) $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) tests/test_device_serving_runner.c inference/runner/device_serving_runner.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c $(DEVICE_HOST_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@


build/test_waveb_collectives: tests/test_waveb_collectives.c inference/runner/device_collective_tb5.c inference/runner/device_collective_tcp.c inference/runner/device_collective.c inference/runner/device_collective.h $(wildcard inference/runner/device_collective_*.h) include/sparkpipe/spark_dry.h $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_waveb_collectives.c inference/runner/device_collective_tb5.c inference/runner/device_collective_tcp.c inference/runner/device_collective.c $(DEVICE_HOST_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_device_collective_tb5: tests/test_device_collective_tb5.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c inference/runner/device_collective.h $(wildcard inference/runner/device_collective_*.h) include/sparkpipe/spark_dry.h include/sparkpipe/spark_sha256.h $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_device_collective_tb5.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c $(DEVICE_HOST_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/tb5_allreduce_bench: tools/tb5_allreduce_bench.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c inference/runner/device_collective.h $(wildcard inference/runner/device_collective_*.h) include/sparkpipe/spark_dry.h include/sparkpipe/spark_sha256.h $(if $(filter Darwin,$(UNAME_S)),$(DEVICE_METAL_LIBRARY),$(DEVICE_HOST_SOURCES)) $(DEVICE_HEADERS) $(CORE_LIBRARY) | build
	@if [ "$(UNAME_S)" = Darwin ] && [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/tb5_allreduce_bench.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDFLAGS) $(LDLIBS) -o $@; else $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/tb5_allreduce_bench.c inference/runner/device_collective_tb5.c inference/runner/device_collective.c $(DEVICE_HOST_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@; fi

build/test_device_instance_a.$(SHARED_LIBRARY_EXT) build/test_device_instance_b.$(SHARED_LIBRARY_EXT): tests/device_instance_module.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_instance: tests/test_device_instance.c $(DEVICE_HOST_LIBRARY) build/test_device_instance_a.$(SHARED_LIBRARY_EXT) build/test_device_instance_b.$(SHARED_LIBRARY_EXT) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_TEST_MODULE_EXT='"$(SHARED_LIBRARY_EXT)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_model_resident_session: tests/test_model_resident_session.c node/model_residentd.c $(wildcard node/model_residentd_*.h) node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_session.c node/weightd_spawn.c $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_pipeline_client: tests/test_model_pipeline_client.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/test_sparkpipe_model_residentd build/sparkpipe_model_batch $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_BATCH_PATH=\"build/sparkpipe_model_batch\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_pipeline_client.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_batch_engine_mock: tests/test_model_batch_engine_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_ADAPTER_VARIANT_MODULES) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH=\"$(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_batch_engine_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_batch_engine_mock_debug: tests/test_model_batch_engine_mock.c runtime/model_batch_engine.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_ADAPTER_VARIANT_MODULES) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH=\"$(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) -DDEBUG tests/test_model_batch_engine_mock.c runtime/model_batch_engine.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_chain_graph: tests/test_tp_chain_graph.c include/sparkpipe/spark_tp_chain_graph.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_chain_graph.c $(LDFLAGS) -o $@

build/test_pass_plan: tests/test_pass_plan.c include/sparkpipe/spark_pass_plan.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_pass_plan.c $(LDFLAGS) -o $@

build/test_tp_mesh_pipeline_boundaries: tests/test_tp_mesh_pipeline_boundaries.c model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h include/sparkpipe/spark_weightd.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_mesh_pipeline_boundaries.c $(LDFLAGS) -o $@

build/test_upload_ordering: tests/test_upload_ordering.c tests/cuda_stub/cuda_runtime_stub.c tests/cuda_stub/cuda_runtime_api.h include/sparkpipe/spark_gpu.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_upload_ordering.c tests/cuda_stub/cuda_runtime_stub.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_device_collective_mock: tests/test_tp_device_collective_mock.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) include/sparkpipe/spark_weightd.h include/sparkpipe/spark_tp_device_collective.h ring/transport/tp_device_collective_internal.h ring/transport/tp_device_collective_setup.h ring/transport/tp_device_collective_rounds.h model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_device_collective_mock.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_allreduce_fuzz: tests/test_tp_allreduce_fuzz.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) include/sparkpipe/spark_weightd.h include/sparkpipe/spark_tp_device_collective.h ring/transport/tp_device_collective_internal.h ring/transport/tp_device_collective_setup.h ring/transport/tp_device_collective_rounds.h model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_allreduce_fuzz.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_lane_fuzz build/test_kv_page_cache_lru build/test_kv_shared_index: build/test_%: tests/test_%.c $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) build/libsparkpipe_model_common.a build/libsparkpipe_core.a | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) build/libsparkpipe_model_common.a build/libsparkpipe_core.a $(LDFLAGS) $(LDLIBS) -o $@

build/test_serving_fault_fuzz: tests/test_serving_fault_fuzz.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_serving_fault_fuzz.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_pipeline_client_mock: tests/test_model_pipeline_client_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_pipeline_client_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_child_guard_thread: tests/test_child_guard_thread.c tests/fixtures/test_child_guard.c tests/fixtures/test_child_guard.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_child_guard_thread.c tests/fixtures/test_child_guard.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_steploop_admission: tests/test_steploop_admission.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json tests/fixtures/model_serving_adapter_config_hold.json build/test_sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_steploop_admission.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_pipeline_runtime: tests/test_pipeline_runtime.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_pipeline_runtime.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

SKL2_K3_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_k3_embedded.h
$(SKL2_K3_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model kimi_k31_pro --prefix K3Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

$(K3_TP16_SERVING_ADAPTER): modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c model-families/k3/source/k3_resident_decode_stage_cuda.c modules/k3_resident_decode_stage/include/sparkpipe/spark_k3_serving_adapter.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h ring/transport/weight_stream.c ring/transport/pack_window.c include/sparkpipe/spark_weight_stream.h include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_pass_plan.h inference/runner/pass_prefill.h $(wildcard model-families/k3/source/*.c model-families/k3/source/*.h inference/kernels/*.h modules/k3_resident_decode_stage/source/*.c modules/k3_resident_decode_stage/source/*.h modules/k3_resident_decode_stage/include/sparkpipe/*.h model-families/k3/src/*.c model-families/k3/include/sparkpipe/*.h) $(SKL2_K3_EMBEDDED) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(call adapter_module,-DSPARK_K3_SERVING_INDEXER=0 -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include $(SHARED_LIBRARY_FLAGS) modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c $(STAGE_RUNNER_OBJECT) model-families/k3/source/k3_resident_decode_stage_cuda.c model-families/k3/source/bind.c model-families/k3/source/unity.c model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c ring/transport/weight_stream.c ring/transport/pack_window.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK) -libverbs)

$(K31_PRO_TP16_SERVING_ADAPTER): modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c model-families/k3/source/k3_resident_decode_stage_cuda.c modules/k3_resident_decode_stage/include/sparkpipe/spark_k3_serving_adapter.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h ring/transport/weight_stream.c ring/transport/pack_window.c include/sparkpipe/spark_weight_stream.h include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_pass_plan.h inference/runner/pass_prefill.h $(wildcard model-families/k3/source/*.c model-families/k3/source/*.h inference/kernels/*.h modules/k3_resident_decode_stage/source/*.c modules/k3_resident_decode_stage/source/*.h modules/k3_resident_decode_stage/include/sparkpipe/*.h model-families/k3/src/*.c model-families/k3/include/sparkpipe/*.h) $(SKL2_K3_EMBEDDED) $(K31_PRO_TP16_CONTRACT) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(call adapter_module,-DSPARK_K3_SERVING_INDEXER=1 -DK31_PRO_CONTRACT_SHA256=\"$(K31_PRO_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include $(SHARED_LIBRARY_FLAGS) modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c $(STAGE_RUNNER_OBJECT) model-families/k3/source/k3_resident_decode_stage_cuda.c model-families/k3/source/bind.c model-families/k3/source/unity.c model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c ring/transport/weight_stream.c ring/transport/pack_window.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK) -libverbs)

SKL2_QWEN38_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_qwen38_embedded.h
$(SKL2_QWEN38_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/attn_tp1.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_nvfp_b1.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/norm_fast.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model qwen38_27b --prefix QwenSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_DSV41_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_dsv41_embedded.h
$(SKL2_DSV41_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/mxfp_gemm.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/route_quant.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model deepseek_v41_flash --prefix D41Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_GLM5NEXT_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_glm5next_embedded.h
$(SKL2_GLM5NEXT_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model glm53_flash --prefix Glm5NextSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_GLM52_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_glm52_embedded.h
$(SKL2_GLM52_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model glm53 --prefix Glm52Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_LING_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_ling_embedded.h
$(SKL2_LING_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ling_30_flash --prefix LingSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_MIMO26_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_mimo26_embedded.h
$(SKL2_MIMO26_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model mimo26 --prefix Mimo26Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_MOTIF_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_motif_embedded.h
$(SKL2_MOTIF_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model motif --prefix MotifSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_GEMMA4_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_gemma4_embedded.h
$(SKL2_GEMMA4_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_nvfp_b1.skl2 skl2/kernels/g4_fast.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/norm_fast.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model gemma4_31b --prefix Gemma4Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_INKLING2_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_inkling2_embedded.h
$(SKL2_INKLING2_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/inkling2.skl2 skl2/kernels/inkling2_fast.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model inkling2_mini --prefix Inkling2Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_ERGO_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_ergo_embedded.h
$(SKL2_ERGO_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/ergo.skl2 skl2/kernels/attention.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ergo --prefix ErgoSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_MINIMAX_M31_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_minimax_m31_embedded.h
$(SKL2_MINIMAX_M31_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/minimax_m3.skl2 skl2/stdlib/math.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model minimax_m31_flash --prefix MinimaxM31Skl2 --emit-header $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/minimax_m3.skl2

SKL2_STEP5_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_step5_embedded.h
$(SKL2_STEP5_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/kernels/step5.skl2 skl2/stdlib/math.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --prefix Step5Skl2 --emit-header $@ --emit-deps $@.d skl2/kernels/step5.skl2

SKL2_NEMOTRON_H_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_nemotron_h_embedded.h
$(SKL2_NEMOTRON_H_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/nemotron_h.skl2 skl2/stdlib/math.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model nemotron_h --prefix NemotronHSkl2 --emit-header $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/nemotron_h.skl2

SKL2_HY4_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_hy4_embedded.h
$(SKL2_HY4_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model hy4 --prefix Hy4Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_MUSE_SPARK_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_muse_spark_embedded.h
$(SKL2_MUSE_SPARK_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/muse_spark.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model muse_spark --prefix MuseSparkSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_DRAFTERS_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_drafters_embedded.h
$(SKL2_DRAFTERS_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/attention.skl2 skl2/kernels/ernie55.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/linear.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/muse_spark.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model drafters --prefix DraftersSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_MISTRAL4_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_mistral4_embedded.h
$(SKL2_MISTRAL4_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model mistral4 --prefix Mistral4Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_ERNIE55_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_ernie55_embedded.h
$(SKL2_ERNIE55_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/ernie55.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/indexer.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model ernie55 --prefix Ernie55Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_GIGACHAT4_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_gigachat4_embedded.h
$(SKL2_GIGACHAT4_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/moe_nvfp_b1.skl2 skl2/kernels/gigachat4.skl2 skl2/kernels/gc4_fast.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/indexer.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model gigachat4 --prefix GigaChat4Skl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_BEAM_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_beam_embedded.h
$(SKL2_BEAM_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/beam.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/raon1.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/attention.skl2 skl2/kernels/mistral4.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model beam --prefix BeamSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_KEYE_VL_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_keye_vl_embedded.h
$(SKL2_KEYE_VL_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/mistral4.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/linear.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/moe_route.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model keye_vl --prefix KeyeVlSkl2 --emit-header $@ --emit-deps $@.d $(filter skl2/%.skl2,$^)

SKL2_NEMOTRON_SIGMA_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_nemotron_sigma_embedded.h
$(SKL2_NEMOTRON_SIGMA_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/nemotron_sigma.skl2 skl2/stdlib/math.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model nemotron_sigma --prefix NemotronSigmaSkl2 --emit-header $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/nemotron_sigma.skl2

SKL2_RAON1_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_raon1_embedded.h
$(SKL2_RAON1_EMBEDDED): $(SKL2_COMPILER_DEPS) skl2/models/families.skl2 skl2/kernels/raon1.skl2 skl2/kernels/raon1_fast.skl2 skl2/stdlib/math.skl2 | build
	$(SKL2C_BIN) --arch $(CUDA_ARCH) --model raon1 --prefix Raon1Skl2 --emit-header $@ --emit-deps $@.d skl2/models/families.skl2 skl2/kernels/raon1.skl2 skl2/kernels/raon1_fast.skl2

ADAPTER_COMMON_DEPS := include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(DEVICE_NVRM_LIBRARY) $(STAGE_RUNNER_OBJECT)

RIVER_DECIDER_V0_CONTRACT := model_contracts/river_decider_v0_authoritative.json
RIVER_DECIDER_V0_CONTRACT_SHA256 ?= $(call sha256_file,$(RIVER_DECIDER_V0_CONTRACT))
QWEN38_27B_ADAPTER_DEPS := $(QWEN38_27B_TP16_SOURCES) $(QWEN38_27B_TP16_CONTRACT) $(DAISYROSE_27B_TP16_CONTRACT) $(QWEN35_2B_CONTRACT) $(QWEN35_4B_CONTRACT) $(MIMO26_DISTILL_9B_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_27b_resident_decode_stage/include/sparkpipe/spark_qwen38_27b_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.h model-families/qwen38/include/sparkpipe/spark_qwen38_family.h $(ADAPTER_COMMON_DEPS) | build

define QWEN38_27B_LINK
	$(call adapter_module,$(5) -DQWEN38_27B_LINEAR_CODEC=$(1) -DQWEN38_27B_TP_DEGREE=$(2) -DQWEN38_27B_ADAPTER_ID=\"$(3)\" -DQWEN38_27B_MODULE_TAG=\"$(4)\" -DQWEN38_27B_CONTRACT_SHA256=\"$(if $(6),$(6),$(QWEN38_27B_TP16_CONTRACT_SHA256))\" -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_27b_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(QWEN38_27B_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libriver_decider_v0_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,river_decider_v0_fp8-tp$*,$(if $(filter 16,$*),river_decider_v0_fp8_stage,river_decider_v0_fp8_tp$*_stage),-DRIVER_DECIDER_V0=1,$(RIVER_DECIDER_V0_CONTRACT_SHA256))
build/libriver_decider_v0_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,river_decider_v0_bf16-tp$*,$(if $(filter 16,$*),river_decider_v0_bf16_stage,river_decider_v0_bf16_tp$*_stage),-DRIVER_DECIDER_V0=1,$(RIVER_DECIDER_V0_CONTRACT_SHA256))
build/libriver_decider_v0_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,river_decider_v0_nvfp4-tp$*,river_decider_v0_nvfp4_tp$*_stage,-DRIVER_DECIDER_V0=1,$(RIVER_DECIDER_V0_CONTRACT_SHA256))
build/libqwen38_27b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,qwen38_27b-tp$*,$(if $(filter 16,$*),qwen38_27b_fp8_stage,qwen38_27b_fp8_tp$*_stage))
build/libqwen38_27b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,qwen38_27b-bf16-tp$*,$(if $(filter 16,$*),qwen38_27b_stage,qwen38_27b_tp$*_stage))
build/libqwen38_27b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,qwen38_27b-nvfp4-tp$*,qwen38_27b_nvfp4_tp$*_stage)
build/libdaisyrose_27b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,daisyrose_27b_fp8-tp$*,$(if $(filter 16,$*),daisyrose_27b_fp8_stage,daisyrose_27b_fp8_tp$*_stage),-DDAISYROSE_27B=1,$(DAISYROSE_27B_TP16_CONTRACT_SHA256))
build/libdaisyrose_27b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,daisyrose_27b_bf16-tp$*,$(if $(filter 16,$*),daisyrose_27b_bf16_stage,daisyrose_27b_bf16_tp$*_stage),-DDAISYROSE_27B=1,$(DAISYROSE_27B_TP16_CONTRACT_SHA256))
build/libdaisyrose_27b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,daisyrose_27b_nvfp4-tp$*,daisyrose_27b_nvfp4_tp$*_stage,-DDAISYROSE_27B=1,$(DAISYROSE_27B_TP16_CONTRACT_SHA256))
build/libqwen35_2b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,qwen35_2b-bf16-tp$*,qwen35_2b_tp$*_stage,-DQWEN35_2B=1,$(QWEN35_2B_CONTRACT_SHA256))
build/libqwen35_2b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,qwen35_2b-fp8-tp$*,qwen35_2b_fp8_tp$*_stage,-DQWEN35_2B=1,$(QWEN35_2B_CONTRACT_SHA256))
build/libqwen35_2b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,qwen35_2b-nvfp4-tp$*,qwen35_2b_nvfp4_tp$*_stage,-DQWEN35_2B=1,$(QWEN35_2B_CONTRACT_SHA256))
build/libqwen35_4b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,qwen35_4b-bf16-tp$*,qwen35_4b_tp$*_stage,-DQWEN35_4B=1,$(QWEN35_4B_CONTRACT_SHA256))
build/libqwen35_4b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,qwen35_4b-fp8-tp$*,qwen35_4b_fp8_tp$*_stage,-DQWEN35_4B=1,$(QWEN35_4B_CONTRACT_SHA256))
build/libqwen35_4b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,qwen35_4b-nvfp4-tp$*,qwen35_4b_nvfp4_tp$*_stage,-DQWEN35_4B=1,$(QWEN35_4B_CONTRACT_SHA256))
build/libmimo26_distill_qwen_9b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,$*u,mimo26_distill_qwen_9b-tp$*,mimo26_distill_qwen_9b_tp$*_stage,-DMIMO26_DISTILL_QWEN_9B=1,$(MIMO26_DISTILL_9B_CONTRACT_SHA256))
build/libmimo26_distill_qwen_9b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,$*u,mimo26_distill_qwen_9b-fp8-tp$*,mimo26_distill_qwen_9b_fp8_tp$*_stage,-DMIMO26_DISTILL_QWEN_9B=1,$(MIMO26_DISTILL_9B_CONTRACT_SHA256))
build/libmimo26_distill_qwen_9b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_NVFP4_E2M1,$*u,mimo26_distill_qwen_9b-nvfp4-tp$*,mimo26_distill_qwen_9b_nvfp4_tp$*_stage,-DMIMO26_DISTILL_QWEN_9B=1,$(MIMO26_DISTILL_9B_CONTRACT_SHA256))

QWEN38_MAX_ADAPTER_DEPS := $(QWEN38_MAX_TP16_SOURCES) $(QWEN38_MAX_TP16_CONTRACT) $(INTERN_S2_397B_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_max_resident_decode_stage/include/sparkpipe/spark_qwen38_max_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.h model-families/qwen38/include/sparkpipe/spark_qwen38_family.h $(ADAPTER_COMMON_DEPS) | build

define QWEN38_MAX_LINK
	$(call adapter_module,$(1) -DQWEN38_MAX_TP_DEGREE=$(2) -DQWEN38_MAX_ADAPTER_ID=\"$(3)\" -DQWEN38_MAX_MODULE_TAG=\"$(4)\" -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_max_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(QWEN38_MAX_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libqwen38_max_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_MAX_ADAPTER_DEPS)
	$(call QWEN38_MAX_LINK,-DQWEN38_MAX_CONTRACT_SHA256=\"$(QWEN38_MAX_TP16_CONTRACT_SHA256)\",$*u,qwen38_max-tp$*,$(if $(filter 16,$*),qwen38_max_stage,qwen38_max_tp$*_stage))
build/libintern_s2_397b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_MAX_ADAPTER_DEPS)
	$(call QWEN38_MAX_LINK,-DINTERN_S2_397B=1 -DQWEN38_MAX_CONTRACT_SHA256=\"$(INTERN_S2_397B_TP16_CONTRACT_SHA256)\",$*u,intern_s2_397b_bf16-tp$*,$(if $(filter 16,$*),intern_s2_397b_bf16_stage,intern_s2_397b_bf16_tp$*_stage))

QWEN38_FLASH_ADAPTER_DEPS := $(QWEN38_FLASH_TP16_SOURCES) $(QWEN38_FLASH_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_flash_resident_decode_stage/include/sparkpipe/spark_qwen38_flash_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.h model-families/qwen38/include/sparkpipe/spark_qwen38_family.h $(ADAPTER_COMMON_DEPS) | build
define QWEN38_FLASH_ADAPTER_RECIPE
$(call adapter_module,-DQWEN38_FLASH_CONTRACT_SHA256=\"$(QWEN38_FLASH_TP16_CONTRACT_SHA256)\" -DQWEN38_FLASH_EXPERT_CODEC=$(1) -DQWEN38_FLASH_PLE_TABLE_CODEC=$(2) -DQWEN38_FLASH_ADAPTER_ID=\"$(3)\" -DQWEN38_FLASH_MODULE_TAG=\"$(4)\" -DQWEN38_FLASH_TP_DEGREE=$(5) -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_flash_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(QWEN38_FLASH_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libqwen38_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_FLASH_ADAPTER_DEPS)
	$(call QWEN38_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_NVFP4_E2M1,SPARK_WEIGHT_CODEC_FP8_E4M3,qwen38_flash-tp$*,$(if $(filter 16,$*),qwen38_flash_stage,qwen38_flash_tp$*_stage),$*u)
build/libqwen38_flash_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_FLASH_ADAPTER_DEPS)
	$(call QWEN38_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_BF16,qwen38_flash-bf16-tp$*,$(if $(filter 16,$*),qwen38_flash_bf16_stage,qwen38_flash_bf16_tp$*_stage),$*u)

QWEN4_35B_ADAPTER_DEPS := $(QWEN4_35B_TP16_SOURCES) $(QWEN4_35B_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen4_35b_resident_decode_stage/include/sparkpipe/spark_qwen4_35b_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.h model-families/qwen38/include/sparkpipe/spark_qwen38_family.h $(ADAPTER_COMMON_DEPS) | build
define QWEN4_35B_ADAPTER_RECIPE
$(call adapter_module,-DQWEN4_35B_CONTRACT_SHA256=\"$(QWEN4_35B_TP16_CONTRACT_SHA256)\" -DQWEN4_35B_EXPERT_CODEC=$(1) -DQWEN4_35B_PLE_TABLE_CODEC=$(2) -DQWEN4_35B_ADAPTER_ID=\"$(3)\" -DQWEN4_35B_MODULE_TAG=\"$(4)\" -DQWEN4_35B_TP_DEGREE=$(5) -I. -Ibuild -Iinclude -Isrc -Imodules/qwen4_35b_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(QWEN4_35B_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libqwen4_35b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN4_35B_ADAPTER_DEPS)
	$(call QWEN4_35B_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_NVFP4_E2M1,SPARK_WEIGHT_CODEC_FP8_E4M3,qwen4_35b-tp$*,$(if $(filter 16,$*),qwen4_35b_stage,qwen4_35b_tp$*_stage),$*u)
build/libqwen4_35b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN4_35B_ADAPTER_DEPS)
	$(call QWEN4_35B_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_BF16,qwen4_35b-bf16-tp$*,$(if $(filter 16,$*),qwen4_35b_bf16_stage,qwen4_35b_bf16_tp$*_stage),$*u)

GEMMA4_DENSE_ADAPTER_DEPS := $(GEMMA4_31B_TP16_SOURCES) $(GEMMA4_31B_TP16_CONTRACT) $(GEMMA4_12B_CONTRACT) $(DEEPSEEK_PROVER_V2_7B_CONTRACT) $(JOYAI_VL_CONTRACT) $(SKL2_GEMMA4_EMBEDDED) modules/gemma4_31b_resident_decode_stage/include/sparkpipe/spark_gemma4_31b_stage_model.h model-families/gemma4/source/gemma4_stage.h model-families/gemma4/include/sparkpipe/spark_gemma4_family.h $(ADAPTER_COMMON_DEPS) | build
define GEMMA4_DENSE_LINK
	$(call adapter_module,$(4) -DGEMMA4_31B_CONTRACT_SHA256=\"$(5)\" -DGEMMA4_31B_TP_DEGREE=$(1) -DGEMMA4_31B_ADAPTER_ID=\"$(2)\" -DGEMMA4_31B_MODULE_TAG=\"$(3)\" -I. -Ibuild -Iinclude -Isrc -Imodules/gemma4_31b_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(GEMMA4_31B_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libgemma4_31b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_31b-tp$*,$(if $(filter 16,$*),gemma4_31b_stage,gemma4_31b_tp$*_stage),-DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16,$(GEMMA4_31B_TP16_CONTRACT_SHA256))
build/libgemma4_31b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_31b-fp8-tp$*,gemma4_31b_fp8_tp$*_stage,-DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3,$(GEMMA4_31B_TP16_CONTRACT_SHA256))
build/libgemma4_31b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_31b-nvfp4-tp$*,gemma4_31b_nvfp4_tp$*_stage,-DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1,$(GEMMA4_31B_TP16_CONTRACT_SHA256))
build/libgemma4_12b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_12b-tp$*,gemma4_12b_tp$*_stage,-DGEMMA4_12B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16,$(GEMMA4_12B_CONTRACT_SHA256))
build/libgemma4_12b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_12b-fp8-tp$*,gemma4_12b_fp8_tp$*_stage,-DGEMMA4_12B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3,$(GEMMA4_12B_CONTRACT_SHA256))
build/libgemma4_12b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,gemma4_12b-nvfp4-tp$*,gemma4_12b_nvfp4_tp$*_stage,-DGEMMA4_12B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1,$(GEMMA4_12B_CONTRACT_SHA256))
build/libdeepseek_prover_v2_7b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,deepseek_prover_v2_7b-tp$*,deepseek_prover_v2_7b_tp$*_stage,-DDEEPSEEK_PROVER_V2_7B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16,$(DEEPSEEK_PROVER_V2_7B_CONTRACT_SHA256))
build/libdeepseek_prover_v2_7b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,deepseek_prover_v2_7b-fp8-tp$*,deepseek_prover_v2_7b_fp8_tp$*_stage,-DDEEPSEEK_PROVER_V2_7B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3,$(DEEPSEEK_PROVER_V2_7B_CONTRACT_SHA256))
build/libdeepseek_prover_v2_7b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,deepseek_prover_v2_7b-nvfp4-tp$*,deepseek_prover_v2_7b_nvfp4_tp$*_stage,-DDEEPSEEK_PROVER_V2_7B=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1,$(DEEPSEEK_PROVER_V2_7B_CONTRACT_SHA256))
build/libjoyai_vl_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,joyai_vl-tp$*,joyai_vl_tp$*_stage,-DJOYAI_VL_INTERACTION=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16,$(JOYAI_VL_CONTRACT_SHA256))
build/libjoyai_vl_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,joyai_vl-fp8-tp$*,joyai_vl_fp8_tp$*_stage,-DJOYAI_VL_INTERACTION=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3,$(JOYAI_VL_CONTRACT_SHA256))
build/libjoyai_vl_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_DENSE_ADAPTER_DEPS)
	$(call GEMMA4_DENSE_LINK,$*u,joyai_vl-nvfp4-tp$*,joyai_vl_nvfp4_tp$*_stage,-DJOYAI_VL_INTERACTION=1 -DGEMMA4_31B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1,$(JOYAI_VL_CONTRACT_SHA256))
RTX5090_TP1_SERVING_ADAPTERS := $(addprefix build/lib,$(addsuffix _tp1_serving_adapter.$(SHARED_LIBRARY_EXT),raon1_nano inkling2_mini qwen4_35b qwen38_27b qwen38_27b_nvfp4 daisyrose_27b_fp8 daisyrose_27b_nvfp4 raon1_mini qwen35_2b_bf16 qwen35_2b_fp8 qwen35_2b_nvfp4 qwen35_4b_bf16 qwen35_4b_fp8 qwen35_4b_nvfp4 mimo26_distill_qwen_9b mimo26_distill_qwen_9b_fp8 mimo26_distill_qwen_9b_nvfp4 gemma4_12b gemma4_12b_fp8 gemma4_12b_nvfp4 gemma4_26b_nvfp4 gemma4_26b_all_nvfp4 gemma4_31b_fp8 gemma4_31b_nvfp4 muse_glimmer_fp8 muse_glimmer_nvfp4 deepseek_prover_v2_7b deepseek_prover_v2_7b_fp8 deepseek_prover_v2_7b_nvfp4 joyai_vl joyai_vl_fp8 joyai_vl_nvfp4 nemotron_3_nano_omni_fp8 nemotron_3_nano_omni_nvfp4 gigachat4_37b_fp8_nvfp4))
.PHONY: rtx5090-skl2-models
rtx5090-skl2-models: nvrm-device nvrm-device-kernels skl2-bundles drafter-modules $(RTX5090_TP1_SERVING_ADAPTERS)

MUSE_ADAPTER_DEPS := $(MUSE_TP16_SOURCES) $(MUSE_TP16_CONTRACT) $(SKL2_GEMMA4_EMBEDDED) modules/muse_glimmer_tp16_resident_decode_stage/include/sparkpipe/spark_muse_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.h model-families/gemma4/include/sparkpipe/spark_gemma4_family.h $(ADAPTER_COMMON_DEPS) | build
define MUSE_LINK
	$(call adapter_module,$(4) -DMUSE_TP16_CONTRACT_SHA256=\"$(MUSE_TP16_CONTRACT_SHA256)\" -DMUSE_TP_DEGREE=$(1) -DMUSE_ADAPTER_ID=\"$(2)\" -DMUSE_MODULE_TAG=\"$(3)\" -I. -Ibuild -Iinclude -Isrc -Imodules/muse_glimmer_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MUSE_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libmuse_glimmer_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MUSE_ADAPTER_DEPS)
	$(call MUSE_LINK,$*u,muse_glimmer-tp$*,$(if $(filter 16,$*),muse_glimmer_stage,muse_glimmer_tp$*_stage),-DMUSE_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16)
build/libmuse_glimmer_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MUSE_ADAPTER_DEPS)
	$(call MUSE_LINK,$*u,muse_glimmer-fp8-tp$*,muse_glimmer_fp8_tp$*_stage,-DMUSE_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3)
build/libmuse_glimmer_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MUSE_ADAPTER_DEPS)
	$(call MUSE_LINK,$*u,muse_glimmer-nvfp4-tp$*,muse_glimmer_nvfp4_tp$*_stage,-DMUSE_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1)

build/libmuse_spark_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MUSE_SPARK_TP16_SOURCES) $(MUSE_SPARK_TP16_CONTRACT) $(SKL2_MUSE_SPARK_EMBEDDED) modules/muse_spark_tp16_resident_decode_stage/include/sparkpipe/spark_muse_spark_tp16_stage_model.h model-families/muse_spark/source/muse_spark_stage.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DMUSE_SPARK_TP16_CONTRACT_SHA256=\"$(MUSE_SPARK_TP16_CONTRACT_SHA256)\" -DMUSE_SPARK_TP_DEGREE=$*u -DMUSE_SPARK_ADAPTER_ID=\"muse_spark-tp$*\" -DMUSE_SPARK_MODULE_TAG=\"muse_spark_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/muse_spark_tp16_resident_decode_stage/include -Imodel-families/muse_spark/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MUSE_SPARK_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
STAGEPACK_WIRE_HEADERS := include/sparkpipe/family/stagepack/spark_stagepack_wire.h include/sparkpipe/family/stagepack/spark_stagepack_manifest.h
GLM52_STAGE_HEADERS := model-families/glm52/source/glm52_stage.h model-families/glm52/source/glm52_stage_attn.h model-families/glm52/source/glm52_stage_linear.h model-families/glm52/source/glm52_stage_moe_helpers.h model-families/glm52/source/glm52_stage_pack.h
GLM5_NEXT_STAGE_HEADERS := model-families/glm5_next/source/glm5_next_stage.h model-families/glm5_next/source/glm5_next_stage_types.h model-families/glm5_next/source/glm5_next_stage_kernels.h model-families/glm5_next/source/glm5_next_stage_moe_helpers.h model-families/glm5_next/source/glm5_next_stage_attn_helpers.h
GLM53_FLASH_ADAPTER_DEPS := $(GLM53_FLASH_TP16_SOURCES) $(GLM53_FLASH_TP16_CONTRACT) $(SKL2_GLM5NEXT_EMBEDDED) modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h $(GLM5_NEXT_STAGE_HEADERS) $(STAGEPACK_WIRE_HEADERS) model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_stagepack.h $(ADAPTER_COMMON_DEPS) | build
define GLM53_FLASH_ADAPTER_RECIPE
$(call adapter_module,$(6) -DGLM53_FLASH_TP16_CONTRACT_SHA256=\"$(GLM53_FLASH_TP16_CONTRACT_SHA256)\" -DGLM53_FLASH_EXPERT_CODEC=$(1) -DGLM53_FLASH_ADAPTER_ID=\"$(2)\" -DGLM53_FLASH_MODULE_TAG=\"$(3)\" -DGLM53_FLASH_MODEL_ID=\"$(4)\" -DGLM53_FLASH_MODEL_REVISION=\"$(5)\" -DGLM53_FLASH_TP_DEGREE=$(7) -I. -Ibuild -Iinclude -Isrc -Imodules/glm53_flash_tp16_resident_decode_stage/include -Imodel-families/glm5_next/source -Imodel-families/glm5_next/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(GLM53_FLASH_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libglm53_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GLM53_FLASH_ADAPTER_DEPS)
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_FP8_E4M3,glm53_flash-tp$*,$(if $(filter 16,$*),glm53_flash_stage,glm53_flash_tp$*_stage),zai-org/GLM-5.3-Flash,84c6a6aa9497188e15a635ba793b0f95a79b1033,-DGLM53_FLASH_PROGRAM=\"glm53_flash\",$*u)
build/libglm53_flash_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GLM53_FLASH_ADAPTER_DEPS)
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,glm53_flash-bf16-tp$*,$(if $(filter 16,$*),glm53_flash_bf16_stage,glm53_flash_bf16_tp$*_stage),zai-org/GLM-5.3-Flash-BF16,f12e0fe1f6b2ea274c11a569582edfd99d993c5e,-DGLM53_FLASH_PROGRAM=\"glm53_flash\",$*u)
build/libsage21_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GLM53_FLASH_ADAPTER_DEPS)
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_FP8_E4M3,sage21_flash-tp$*,$(if $(filter 16,$*),sage21_flash_stage,sage21_flash_tp$*_stage),internlm/Sage-S2.1-Flash-FP8,716e6436905650b7be93e1b7dedfb0bb95afd3a3,-DSAGE21_FLASH=1 -DGLM53_FLASH_PROGRAM=\"sage21_flash\",$*u)

build/libmotif3_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MOTIF3_TP16_SOURCES) $(MOTIF3_TP16_CONTRACT) $(SKL2_MOTIF_EMBEDDED) modules/motif3_tp16_resident_decode_stage/include/sparkpipe/spark_motif3_tp16_stage_model.h model-families/motif/source/motif_stage.h model-families/motif/include/sparkpipe/spark_motif_family.h model-families/motif/include/sparkpipe/spark_motif_model.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DMOTIF3_TP16_CONTRACT_SHA256=\"$(MOTIF3_TP16_CONTRACT_SHA256)\" -DMOTIF3_TP_DEGREE=$*u -DMOTIF3_ADAPTER_ID=\"motif3-tp$*\" -DMOTIF3_MODULE_TAG=\"$(if $(filter 16,$*),motif3_stage,motif3_tp$*_stage)\" -I. -Ibuild -Iinclude -Isrc -Imodules/motif3_tp16_resident_decode_stage/include -Imodel-families/motif/source -Imodel-families/motif/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MOTIF3_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/liblaguna_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LAGUNA_TP16_SOURCES) $(LAGUNA_TP16_CONTRACT) $(SKL2_GEMMA4_EMBEDDED) modules/laguna_tp16_resident_decode_stage/include/sparkpipe/spark_laguna_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.h model-families/gemma4/include/sparkpipe/spark_gemma4_family.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DLAGUNA_TP16_CONTRACT_SHA256=\"$(LAGUNA_TP16_CONTRACT_SHA256)\" -DLAGUNA_TP_DEGREE=$*u -DLAGUNA_ADAPTER_ID=\"laguna-tp$*\" -DLAGUNA_MODULE_TAG=\"$(if $(filter 16,$*),laguna_stage,laguna_tp$*_stage)\" -I. -Ibuild -Iinclude -Isrc -Imodules/laguna_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(LAGUNA_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/libkexaone2_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(KEXAONE2_TP16_SOURCES) $(KEXAONE2_TP16_CONTRACT) $(SKL2_GEMMA4_EMBEDDED) modules/kexaone2_tp16_resident_decode_stage/include/sparkpipe/spark_kexaone2_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.h model-families/gemma4/include/sparkpipe/spark_gemma4_family.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DKEXAONE2_TP16_CONTRACT_SHA256=\"$(KEXAONE2_TP16_CONTRACT_SHA256)\" -DKEXAONE2_TP_DEGREE=$*u -DKEXAONE2_ADAPTER_ID=\"kexaone2-tp$*\" -DKEXAONE2_MODULE_TAG=\"$(if $(filter 16,$*),kexaone2_stage,kexaone2_tp$*_stage)\" -I. -Ibuild -Iinclude -Isrc -Imodules/kexaone2_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(KEXAONE2_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/libmimo26_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MIMO26_FLASH_TP16_SOURCES) $(MIMO26_FLASH_TP16_CONTRACT) $(SKL2_MIMO26_EMBEDDED) modules/mimo26_flash_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_flash_tp16_stage_model.h model-families/mimo26/source/mimo26_stage.h model-families/mimo26/include/sparkpipe/spark_mimo26_family.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DMIMO26_FLASH_TP16_CONTRACT_SHA256=\"$(MIMO26_FLASH_TP16_CONTRACT_SHA256)\" -DMIMO26_FLASH_TP_DEGREE=$*u -DMIMO26_FLASH_ADAPTER_ID=\"mimo26_flash-tp$*\" -DMIMO26_FLASH_MODULE_TAG=\"mimo26_flash_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/mimo26_flash_tp16_resident_decode_stage/include -Imodel-families/mimo26/source -Imodel-families/mimo26/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MIMO26_FLASH_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/libmimo26_pro_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MIMO26_PRO_TP16_SOURCES) $(MIMO26_PRO_TP16_CONTRACT) $(SKL2_MIMO26_EMBEDDED) modules/mimo26_pro_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_pro_tp16_stage_model.h model-families/mimo26/source/mimo26_stage.h model-families/mimo26/include/sparkpipe/spark_mimo26_family.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DMIMO26_PRO_TP16_CONTRACT_SHA256=\"$(MIMO26_PRO_TP16_CONTRACT_SHA256)\" -DMIMO26_PRO_TP_DEGREE=$*u -DMIMO26_PRO_ADAPTER_ID=\"mimo26_pro-tp$*\" -DMIMO26_PRO_MODULE_TAG=\"mimo26_pro_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/mimo26_pro_tp16_resident_decode_stage/include -Imodel-families/mimo26/source -Imodel-families/mimo26/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MIMO26_PRO_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

define HY4_TP16_LINK
	$(call adapter_module,$(1) -DHY4_TP16_CONTRACT_SHA256=\"$(2)\" -I. -Ibuild -Iinclude -Isrc -Imodules/hy4_tp16_resident_decode_stage/include -Imodel-families/hy4/source -Imodel-families/hy4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(HY4_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

$(HY4_TP16_SERVING_ADAPTER): $(HY4_TP16_SOURCES) $(HY4_TP16_CONTRACT) $(SKL2_HY4_EMBEDDED) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h $(wildcard model-families/hy4/source/*.h) model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,,$(HY4_TP16_CONTRACT_SHA256))

$(HY4_FP8_TP16_SERVING_ADAPTER): $(HY4_TP16_SOURCES) $(HY4_TP16_CONTRACT) $(SKL2_HY4_EMBEDDED) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h $(wildcard model-families/hy4/source/*.h) model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,-DHY4_FP8=1,$(HY4_TP16_CONTRACT_SHA256))

$(HY4_FLASH_FP8_TP16_SERVING_ADAPTER): $(HY4_TP16_SOURCES) $(HY4_FLASH_TP16_CONTRACT) $(SKL2_HY4_EMBEDDED) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h $(wildcard model-families/hy4/source/*.h) model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,-DHY4_FLASH=1,$(HY4_FLASH_TP16_CONTRACT_SHA256))

$(HY4_FLASH_BF16_TP16_SERVING_ADAPTER): $(HY4_TP16_SOURCES) $(HY4_FLASH_TP16_CONTRACT) $(SKL2_HY4_EMBEDDED) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h $(wildcard model-families/hy4/source/*.h) model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,-DHY4_FLASH=1 -DHY4_FLASH_BF16=1,$(HY4_FLASH_TP16_CONTRACT_SHA256))

define GLM53_FULL_ADAPTER_RECIPE
@test -n "$(2)" -a -n "$(6)" || { echo "glm53_full: contract gave no $(8) build identity" >&2; exit 1; }
$(call adapter_module,-DGLM53_FULL_CONTRACT_SHA256=\"$(2)\" -DGLM53_FULL_MODEL_REVISION=\"$(1)\" -DGLM53_FULL_LINEAR_CODEC=$(3) -DGLM53_FULL_EXPERT_CODEC=$(4) -DGLM53_FULL_ADAPTER_ID=\"$(5)\" -DGLM53_FULL_MODEL_ID=\"$(6)\" -DGLM53_FULL_MODULE_TAG=\"$(7)\" -I. -Ibuild -Iinclude -Isrc -Imodules/glm53_full_tp16_resident_decode_stage/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(GLM53_FULL_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

GLM53_FULL_ADAPTER_DEPS := $(GLM53_FULL_TP16_SOURCES) $(SKL2_GLM52_EMBEDDED) tools/glm52_model_contract.py modules/glm53_full_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_full_tp16_stage_model.h $(GLM52_STAGE_HEADERS) $(STAGEPACK_WIRE_HEADERS) model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/source/glm52_row_shard.h model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)

$(GLM53_FULL_TP16_SERVING_ADAPTER): $(GLM53_FULL_ADAPTER_DEPS) $(GLM53_FULL_TP16_CONTRACT) | build
	$(call GLM53_FULL_ADAPTER_RECIPE,$(GLM53_FULL_TP16_REVISION),$(GLM53_FULL_TP16_CONTRACT_SHA256),SPARK_WEIGHT_CODEC_FP8_E4M3,SPARK_WEIGHT_CODEC_FP8_E4M3,glm53-full-tp16,zai-org/GLM-5.3,glm53_full_tp16_stage,fp8)

$(GLM53_FULL_BF16_TP16_SERVING_ADAPTER): $(GLM53_FULL_ADAPTER_DEPS) $(GLM53_FULL_BF16_TP16_CONTRACT) | build
	$(call GLM53_FULL_ADAPTER_RECIPE,$(GLM53_FULL_BF16_TP16_REVISION),$(GLM53_FULL_BF16_TP16_CONTRACT_SHA256),SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_BF16,glm53-full-bf16-tp16,$(GLM53_FULL_BF16_TP16_MODEL_ID),glm53_full_bf16_tp16_stage,bf16)

$(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER): $(GLM53_FULL_ADAPTER_DEPS) $(GLM54_LOOP106_NVFP4_TP16_CONTRACT) | build
	$(call GLM53_FULL_ADAPTER_RECIPE,$(GLM54_LOOP106_NVFP4_TP16_REVISION),$(GLM54_LOOP106_NVFP4_TP16_CONTRACT_SHA256),SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_NVFP4_E2M1,glm54_loop106-nvfp4-tp16,$(GLM54_LOOP106_NVFP4_TP16_MODEL_ID),glm54_loop106_nvfp4_tp16_stage,nvfp4)

.PHONY: glm54_loop106
glm54_loop106: $(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER)

$(AXK2_TP16_SERVING_ADAPTER): $(AXK2_TP16_SOURCES) $(AXK2_TP16_CONTRACT) $(SKL2_GLM52_EMBEDDED) modules/axk2_tp16_resident_decode_stage/include/sparkpipe/spark_axk2_tp16_stage_model.h $(GLM52_STAGE_HEADERS) $(STAGEPACK_WIRE_HEADERS) model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/source/glm52_row_shard.h model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@test -n "$(AXK2_TP16_REVISION)" || { echo "axk2: $(AXK2_TP16_CONTRACT) names no revision" >&2; exit 1; }
	$(call adapter_module,-DAXK2_CONTRACT_SHA256=\"$(AXK2_TP16_CONTRACT_SHA256)\" -DAXK2_MODEL_REVISION=\"$(AXK2_TP16_REVISION)\" -I. -Ibuild -Iinclude -Isrc -Imodules/axk2_tp16_resident_decode_stage/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(AXK2_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

GEMMA4_26B_ADAPTER_DEPS := $(GEMMA4_26B_TP16_SOURCES) $(GEMMA4_26B_TP16_CONTRACT) $(SKL2_GEMMA4_EMBEDDED) modules/gemma4_26b_resident_decode_stage/include/sparkpipe/spark_gemma4_26b_stage_model.h model-families/gemma4/source/gemma4_stage.h model-families/gemma4/include/sparkpipe/spark_gemma4_family.h $(ADAPTER_COMMON_DEPS) | build
define GEMMA4_26B_LINK
	$(call adapter_module,$(4) -DGEMMA4_26B_CONTRACT_SHA256=\"$(GEMMA4_26B_TP16_CONTRACT_SHA256)\" -DGEMMA4_26B_TP_DEGREE=$(1) -DGEMMA4_26B_ADAPTER_ID=\"$(2)\" -DGEMMA4_26B_MODULE_TAG=\"$(3)\" -I. -Ibuild -Iinclude -Isrc -Imodules/gemma4_26b_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(GEMMA4_26B_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libgemma4_26b_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_26B_ADAPTER_DEPS)
	$(call GEMMA4_26B_LINK,$*u,gemma4_26b-tp$*,$(if $(filter 16,$*),gemma4_26b_stage,gemma4_26b_tp$*_stage),-DGEMMA4_26B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DGEMMA4_26B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16)
build/libgemma4_26b_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_26B_ADAPTER_DEPS)
	$(call GEMMA4_26B_LINK,$*u,gemma4_26b-nvfp4-tp$*,gemma4_26b_nvfp4_tp$*_stage,-DGEMMA4_26B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DGEMMA4_26B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1)
build/libgemma4_26b_all_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GEMMA4_26B_ADAPTER_DEPS)
	$(call GEMMA4_26B_LINK,$*u,gemma4_26b-all-nvfp4-tp$*,gemma4_26b_all_nvfp4_tp$*_stage,-DGEMMA4_26B_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1 -DGEMMA4_26B_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1)

$(INKLING2_MINI_TP1_SERVING_ADAPTER): $(INKLING2_MINI_TP1_SOURCES) $(INKLING2_MINI_TP1_CONTRACT) $(SKL2_INKLING2_EMBEDDED) modules/inkling2_mini_resident_decode_stage/include/sparkpipe/spark_inkling2_mini_stage_model.h model-families/inkling2/source/inkling2_stage.h model-families/inkling2/source/inkling2_fast_helpers.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call adapter_module,-DINKLING2_MINI_CONTRACT_SHA256=\"$(INKLING2_MINI_TP1_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/inkling2_mini_resident_decode_stage/include -Imodel-families/inkling2/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(INKLING2_MINI_TP1_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/libinkling2_small_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(INKLING2_SMALL_TP16_SOURCES) $(INKLING2_SMALL_TP16_CONTRACT) $(SKL2_INKLING2_EMBEDDED) modules/inkling2_small_tp16_resident_decode_stage/include/sparkpipe/spark_inkling2_small_tp16_stage_model.h model-families/inkling2/source/inkling2_stage.h model-families/inkling2/source/inkling2_fast_helpers.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call adapter_module,-DINKLING2_SMALL_TP16_CONTRACT_SHA256=\"$(INKLING2_SMALL_TP16_CONTRACT_SHA256)\" -DINKLING2_SMALL_TP_DEGREE=$*u -DINKLING2_SMALL_ADAPTER_ID=\"inkling2_small-tp$*\" -DINKLING2_SMALL_MODULE_TAG=\"inkling2_small_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/inkling2_small_tp16_resident_decode_stage/include -Imodel-families/inkling2/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(INKLING2_SMALL_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

MISTRAL4_1T_ADAPTER_DEPS := $(MISTRAL4_1T_TP16_SOURCES) $(MISTRAL4_1T_CONTRACT) $(SKL2_MISTRAL4_EMBEDDED) modules/mistral4_tp16_resident_decode_stage/include/sparkpipe/spark_mistral4_tp16_stage_model.h model-families/mistral4/include/sparkpipe/spark_mistral4_model.h model-families/mistral4/source/mistral4_stage.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)

define MISTRAL4_1T_ADAPTER_RECIPE
$(call adapter_module,-DMISTRAL4_1T_CONTRACT_SHA256=\"$(MISTRAL4_1T_CONTRACT_SHA256)\" -DMISTRAL4_1T_MODEL_REVISION=\"$(1)\" -DMISTRAL4_1T_EXPERT_CODEC=$(2) -DMISTRAL4_1T_ADAPTER_ID=\"$(3)\" -DMISTRAL4_1T_MODEL_ID=\"$(4)\" -DMISTRAL4_1T_MODULE_TAG=\"$(5)\" -DMISTRAL4_1T_TP_DEGREE=$(6) -I. -Ibuild -Iinclude -Isrc -Imodules/mistral4_tp16_resident_decode_stage/include -Imodel-families/mistral4/include -Imodel-families/mistral4/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MISTRAL4_1T_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libmistral4_1t_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MISTRAL4_1T_ADAPTER_DEPS) | build
	$(call MISTRAL4_1T_ADAPTER_RECIPE,b8897f6fc5e8,SPARK_WEIGHT_CODEC_NVFP4_E2M1,mistral4-1t-nvfp4-tp$*,mistralai/Mistral-Large-4-1T-A52B-NVFP4,mistral4_1t_nvfp4_tp$*_stage,$*u)

build/libmistral4_1t_mxfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MISTRAL4_1T_ADAPTER_DEPS) | build
	$(call MISTRAL4_1T_ADAPTER_RECIPE,793c850b6b81,SPARK_WEIGHT_CODEC_MXFP4_E2M1,mistral4-1t-mxfp4-tp$*,mistralai/Mistral-Large-4-1T-A52B-MXFP4,mistral4_1t_mxfp4_tp$*_stage,$*u)

ERNIE55_FLASH_ADAPTER_DEPS := $(ERNIE55_FLASH_TP16_SOURCES) $(ERNIE55_FLASH_CONTRACT) $(SKL2_ERNIE55_EMBEDDED) modules/ernie55_tp16_resident_decode_stage/include/sparkpipe/spark_ernie55_tp16_stage_model.h model-families/ernie55/include/sparkpipe/spark_ernie55_model.h model-families/ernie55/source/ernie55_stage.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)

define ERNIE55_FLASH_ADAPTER_RECIPE
$(call adapter_module,-DERNIE55_FLASH_CONTRACT_SHA256=\"$(ERNIE55_FLASH_CONTRACT_SHA256)\" -DERNIE55_FLASH_MODEL_REVISION=\"$(1)\" -DERNIE55_FLASH_EXPERT_CODEC=$(2) -DERNIE55_FLASH_ADAPTER_ID=\"$(3)\" -DERNIE55_FLASH_MODEL_ID=\"$(4)\" -DERNIE55_FLASH_MODULE_TAG=\"$(5)\" -DERNIE55_FLASH_TP_DEGREE=$(6) -I. -Ibuild -Iinclude -Isrc -Imodules/ernie55_tp16_resident_decode_stage/include -Imodel-families/ernie55/include -Imodel-families/ernie55/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(ERNIE55_FLASH_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libernie55_flash_mxfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(ERNIE55_FLASH_ADAPTER_DEPS) | build
	$(call ERNIE55_FLASH_ADAPTER_RECIPE,ace1100dcde7,SPARK_WEIGHT_CODEC_MXFP4_E2M1,ernie55-flash-mxfp4-tp$*,baidu/ERNIE-5.5-Flash-Preview,ernie55_flash_mxfp4_tp$*_stage,$*u)

build/libernie55_flash_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(ERNIE55_FLASH_ADAPTER_DEPS) | build
	$(call ERNIE55_FLASH_ADAPTER_RECIPE,be26a1d08b61,SPARK_WEIGHT_CODEC_FP8_E4M3,ernie55-flash-fp8-tp$*,baidu/ERNIE-5.5-Flash-Preview-FP8,ernie55_flash_fp8_tp$*_stage,$*u)

GIGACHAT4_ADAPTER_DEPS := $(GIGACHAT4_TP16_SOURCES) $(GIGACHAT4_37B_CONTRACT) $(GIGACHAT4_708B_CONTRACT) $(SKL2_GIGACHAT4_EMBEDDED) modules/gigachat4_tp16_resident_decode_stage/include/sparkpipe/spark_gigachat4_tp16_stage_model.h model-families/gigachat4/include/sparkpipe/spark_gigachat4_model.h model-families/gigachat4/source/gigachat4_stage.h $(ADAPTER_COMMON_DEPS)

define GIGACHAT4_ADAPTER_RECIPE
$(call adapter_module,$(13) -DGIGACHAT4_CONTRACT_SHA256=\"$(1)\" -DGIGACHAT4_MODEL_REVISION=\"$(2)\" -DGIGACHAT4_WEIGHT_CODEC=$(3) -DGIGACHAT4_ADAPTER_ID=\"$(4)\" -DGIGACHAT4_MODEL_ID=\"$(5)\" -DGIGACHAT4_MODULE_TAG=\"$(6)\" -DGIGACHAT4_PROGRAM=\"$(7)\" -DGIGACHAT4_VARIANT_HIDDEN=$(8) -DGIGACHAT4_VARIANT_LAYERS=$(9) -DGIGACHAT4_VARIANT_FULL_LAYERS=$(10) -DGIGACHAT4_VARIANT_RUNNER=$(11) -DGIGACHAT4_TP_DEGREE=$(12) -I. -Ibuild -Iinclude -Isrc -Imodules/gigachat4_tp16_resident_decode_stage/include -Imodel-families/gigachat4/include -Imodel-families/gigachat4/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(GIGACHAT4_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libgigachat4_37b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GIGACHAT4_ADAPTER_DEPS) | build
	$(call GIGACHAT4_ADAPTER_RECIPE,$(GIGACHAT4_37B_CONTRACT_SHA256),1b4ca599016a,SPARK_WEIGHT_CODEC_FP8_E4M3,gigachat4-37b-fp8-tp$*,ai-sage/GigaChat4-37B-A4B,gigachat4_37b_fp8_tp$*_stage,gigachat4_37b,SPARK_GIGACHAT4_37B_HIDDEN,SPARK_GIGACHAT4_37B_LAYERS,SPARK_GIGACHAT4_37B_FULL_LAYERS,SparkGigaChat437bTp16StageModel,$*u,-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3)
build/libgigachat4_37b_fp8_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GIGACHAT4_ADAPTER_DEPS) | build
	$(call GIGACHAT4_ADAPTER_RECIPE,$(GIGACHAT4_37B_CONTRACT_SHA256),1b4ca599016a,SPARK_WEIGHT_CODEC_FP8_E4M3,gigachat4-37b-fp8-nvfp4-tp$*,ai-sage/GigaChat4-37B-A4B,gigachat4_37b_fp8_nvfp4_tp$*_stage,gigachat4_37b,SPARK_GIGACHAT4_37B_HIDDEN,SPARK_GIGACHAT4_37B_LAYERS,SPARK_GIGACHAT4_37B_FULL_LAYERS,SparkGigaChat437bTp16StageModel,$*u,-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1)
build/libgigachat4_37b_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GIGACHAT4_ADAPTER_DEPS) | build
	$(call GIGACHAT4_ADAPTER_RECIPE,$(GIGACHAT4_37B_CONTRACT_SHA256),1d0e8225215d,SPARK_WEIGHT_CODEC_BF16,gigachat4-37b-bf16-tp$*,ai-sage/GigaChat4-37B-A4B-bf16,gigachat4_37b_bf16_tp$*_stage,gigachat4_37b,SPARK_GIGACHAT4_37B_HIDDEN,SPARK_GIGACHAT4_37B_LAYERS,SPARK_GIGACHAT4_37B_FULL_LAYERS,SparkGigaChat437bTp16StageModel,$*u,-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16)
build/libgigachat4_708b_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(GIGACHAT4_ADAPTER_DEPS) | build
	$(call GIGACHAT4_ADAPTER_RECIPE,$(GIGACHAT4_708B_CONTRACT_SHA256),4606462222c9,SPARK_WEIGHT_CODEC_FP8_E4M3,gigachat4-708b-fp8-tp$*,ai-sage/GigaChat4-708B-A41B,gigachat4_708b_fp8_tp$*_stage,gigachat4_708b,SPARK_GIGACHAT4_708B_HIDDEN,SPARK_GIGACHAT4_708B_LAYERS,SPARK_GIGACHAT4_708B_FULL_LAYERS,SparkGigaChat4708bTp16StageModel,$*u,-DGIGACHAT4_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3)

BEAM_ADAPTER_DEPS := $(BEAM_TP16_SOURCES) $(BEAM_CONTRACT) $(SKL2_BEAM_EMBEDDED) modules/beam_tp16_resident_decode_stage/include/sparkpipe/spark_beam_tp16_stage_model.h model-families/beam/include/sparkpipe/spark_beam_model.h model-families/beam/source/beam_stage.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)

define BEAM_ADAPTER_RECIPE
$(call adapter_module,-DBEAM_TP16_CONTRACT_SHA256=\"$(BEAM_CONTRACT_SHA256)\" -DBEAM_TP16_WEIGHT_CODEC=$(1) -DBEAM_TP16_ADAPTER_ID=\"$(2)\" -DBEAM_TP16_MODULE_TAG=\"$(3)\" -DBEAM_TP_DEGREE=$(4) -I. -Ibuild -Iinclude -Isrc -Imodules/beam_tp16_resident_decode_stage/include -Imodel-families/beam/include -Imodel-families/beam/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(BEAM_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef

build/libbeam_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(BEAM_ADAPTER_DEPS) | build
	$(call BEAM_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,beam-bf16-tp$*,beam_bf16_tp$*_stage,$*u)

build/libbeam_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(BEAM_ADAPTER_DEPS) | build
	$(call BEAM_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_FP8_E4M3,beam-fp8-tp$*,beam_fp8_tp$*_stage,$*u)

build/libkeye_vl_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(KEYE_VL_TP16_SOURCES) $(KEYE_VL_CONTRACT) $(SKL2_KEYE_VL_EMBEDDED) modules/keye_vl_tp16_resident_decode_stage/include/sparkpipe/spark_keye_vl_tp16_stage_model.h model-families/keye_vl/include/sparkpipe/spark_keye_vl_model.h model-families/keye_vl/source/keye_vl_stage.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call adapter_module,-DKEYE_VL_CONTRACT_SHA256=\"$(KEYE_VL_CONTRACT_SHA256)\" -DKEYE_VL_TP_DEGREE=$*u -DKEYE_VL_ADAPTER_ID=\"keye_vl-tp$*\" -DKEYE_VL_MODULE_TAG=\"keye_vl_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/keye_vl_tp16_resident_decode_stage/include -Imodel-families/keye_vl/include -Imodel-families/keye_vl/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(KEYE_VL_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

build/libergo_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(ERGO_TP16_SOURCES) $(ERGO_TP16_CONTRACT) $(SKL2_ERGO_EMBEDDED) modules/ergo_tp16_resident_decode_stage/include/sparkpipe/spark_ergo_tp16_stage_model.h model-families/ergo/source/ergo_stage.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call adapter_module,-DERGO_TP16_CONTRACT_SHA256=\"$(ERGO_TP16_CONTRACT_SHA256)\" -DERGO_TP_DEGREE=$*u -DERGO_ADAPTER_ID=\"ergo-tp$*\" -DERGO_MODULE_TAG=\"ergo_tp$*_stage\" -I. -Ibuild -Iinclude -Isrc -Imodules/ergo_tp16_resident_decode_stage/include -Imodel-families/ergo/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(ERGO_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

MINIMAX_M31_FLASH_DEPS := $(MINIMAX_M31_FLASH_SOURCES) $(MINIMAX_M31_FLASH_CONTRACT) $(SKL2_MINIMAX_M31_EMBEDDED) modules/minimax_m31_flash_resident_decode_stage/include/sparkpipe/spark_minimax_m31_flash_stage_model.h model-families/minimax_m3/source/minimax_m3_stage.h $(ADAPTER_COMMON_DEPS)
build/libminimax_m31_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(MINIMAX_M31_FLASH_DEPS) | build
	$(call adapter_module,-DMINIMAX_M31_FLASH_TP_DEGREE=$*u -DMINIMAX_M31_FLASH_ADAPTER_ID=\"minimax_m31_flash-tp$*\" -DMINIMAX_M31_FLASH_MODULE_TAG=\"minimax_m31_flash_tp$*_stage\" -DMINIMAX_M31_FLASH_CONTRACT_SHA256=\"$(MINIMAX_M31_FLASH_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/minimax_m31_flash_resident_decode_stage/include -Imodel-families/minimax_m3/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(MINIMAX_M31_FLASH_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

STEP5_PREVIEW_ADAPTER_DEPS := $(STEP5_PREVIEW_SOURCES) $(STEP5_PREVIEW_CONTRACT) $(SKL2_STEP5_EMBEDDED) modules/step5_preview_resident_decode_stage/include/sparkpipe/spark_step5_preview_stage_model.h model-families/step5/source/step5_stage.h $(ADAPTER_COMMON_DEPS)
build/libstep5_preview_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(STEP5_PREVIEW_ADAPTER_DEPS) | build
	$(call adapter_module,-DSTEP5_PREVIEW_TP_DEGREE=$*u -DSTEP5_PREVIEW_ADAPTER_ID=\"step5_preview-tp$*\" -DSTEP5_PREVIEW_MODULE_TAG=\"step5_preview_tp$*_stage\" -DSTEP5_PREVIEW_CONTRACT_SHA256=\"$(STEP5_PREVIEW_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/step5_preview_resident_decode_stage/include -Imodel-families/step5/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(STEP5_PREVIEW_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

NEMOTRON_H_ADAPTER_DEPS := $(NEMOTRON_H_SOURCES) $(NEMOTRON_H_CONTRACT) $(SKL2_NEMOTRON_H_EMBEDDED) modules/nemotron_h_resident_decode_stage/include/sparkpipe/spark_nemotron_h_stage_model.h model-families/nemotron_h/source/nemotron_h_stage.h $(ADAPTER_COMMON_DEPS)
NEMOTRON_H_SUPER_FLAGS := -DNEMOTRON_H_MODEL_ID=\"nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4\" -DNEMOTRON_H_PROGRAM=\"nemotron_h\" -DNEMOTRON_H_LAYERS=88u -DNEMOTRON_H_ATTN_LAYERS=8u -DNEMOTRON_H_HIDDEN=4096u -DNEMOTRON_H_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -DNEMOTRON_H_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1
NEMOTRON_H_NANO_BASE := -DNEMOTRON_H_MODEL_ID=\"nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning\" -DNEMOTRON_H_PROGRAM=\"nemotron_3_nano_omni\" -DNEMOTRON_H_LAYERS=52u -DNEMOTRON_H_ATTN_LAYERS=6u -DNEMOTRON_H_HIDDEN=2688u
NEMOTRON_H_NANO_FLAGS := $(NEMOTRON_H_NANO_BASE) -DNEMOTRON_H_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DNEMOTRON_H_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16
define NEMOTRON_H_LINK
	$(call adapter_module,-DNEMOTRON_H_TP_DEGREE=$(1) -DNEMOTRON_H_ADAPTER_ID=\"$(2)\" -DNEMOTRON_H_MODULE_TAG=\"$(3)\" $(4) -DNEMOTRON_H_CONTRACT_SHA256=\"$(NEMOTRON_H_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/nemotron_h_resident_decode_stage/include -Imodel-families/nemotron_h/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(NEMOTRON_H_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libnemotron_h_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(NEMOTRON_H_ADAPTER_DEPS) | build
	$(call NEMOTRON_H_LINK,$*u,nemotron_h-tp$*,nemotron_h_tp$*_stage,$(NEMOTRON_H_SUPER_FLAGS))
build/libnemotron_3_nano_omni_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(NEMOTRON_H_ADAPTER_DEPS) | build
	$(call NEMOTRON_H_LINK,$*u,nemotron_3_nano_omni-tp$*,nemotron_3_nano_omni_tp$*_stage,$(NEMOTRON_H_NANO_FLAGS))
build/libnemotron_3_nano_omni_fp8_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(NEMOTRON_H_ADAPTER_DEPS) | build
	$(call NEMOTRON_H_LINK,$*u,nemotron_3_nano_omni-fp8-tp$*,nemotron_3_nano_omni_fp8_tp$*_stage,$(NEMOTRON_H_NANO_BASE) -DNEMOTRON_H_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -DNEMOTRON_H_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3)
build/libnemotron_3_nano_omni_nvfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(NEMOTRON_H_ADAPTER_DEPS) | build
	$(call NEMOTRON_H_LINK,$*u,nemotron_3_nano_omni-nvfp4-tp$*,nemotron_3_nano_omni_nvfp4_tp$*_stage,$(NEMOTRON_H_NANO_BASE) -DNEMOTRON_H_LINEAR_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1 -DNEMOTRON_H_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1)

RAON1_ADAPTER_DEPS := $(RAON1_SOURCES) $(RAON1_MINI_CONTRACT) $(RAON1_NANO_CONTRACT) $(SKL2_RAON1_EMBEDDED) modules/raon1_resident_decode_stage/include/sparkpipe/spark_raon1_stage_model.h model-families/raon1/source/raon1_stage.h model-families/raon1/source/raon1_fast_helpers.h $(ADAPTER_COMMON_DEPS)
RAON1_MINI_FLAGS := -DRAON1_MODEL_ID=\"KRAFTON/Raon-1-Mini\" -DRAON1_PROGRAM=\"raon1_mini\" -DRAON1_LAYERS=25u -DRAON1_MLA_LAYERS=7u -DRAON1_HIDDEN=2560u -DRAON1_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DRAON1_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -DRAON1_COLLECTIVE_MULT=1u -DRAON1_CONTRACT_SHA256=\"$(RAON1_MINI_CONTRACT_SHA256)\"
RAON1_NANO_FLAGS := -DRAON1_MODEL_ID=\"KRAFTON/Raon-1-Nano\" -DRAON1_PROGRAM=\"raon1_nano\" -DRAON1_LAYERS=24u -DRAON1_MLA_LAYERS=6u -DRAON1_HIDDEN=1536u -DRAON1_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DRAON1_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16 -DRAON1_COLLECTIVE_MULT=4u -DRAON1_CONTRACT_SHA256=\"$(RAON1_NANO_CONTRACT_SHA256)\"
define RAON1_LINK
	$(call adapter_module,-DRAON1_TP_DEGREE=$(1) -DRAON1_ADAPTER_ID=\"$(2)\" -DRAON1_MODULE_TAG=\"$(3)\" $(4) -I. -Ibuild -Iinclude -Isrc -Imodules/raon1_resident_decode_stage/include -Imodel-families/raon1/source -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(RAON1_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libraon1_mini_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(RAON1_ADAPTER_DEPS) | build
	$(call RAON1_LINK,$*u,raon1_mini-tp$*,raon1_mini_tp$*_stage,$(RAON1_MINI_FLAGS))
build/libraon1_nano_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(RAON1_ADAPTER_DEPS) | build
	$(call RAON1_LINK,$*u,raon1_nano-tp$*,raon1_nano_tp$*_stage,$(RAON1_NANO_FLAGS))

LING3_ADAPTER_DEPS := $(LING3_TP16_SOURCES) $(SKL2_LING_EMBEDDED) modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h model-families/ling/source/ling_stage.h model-families/ling/include/sparkpipe/spark_ling_family.h $(ADAPTER_COMMON_DEPS) | build
define LING3_TP_LINK
	$(call adapter_module,$(1) -DLING3_TP_DEGREE=$(2) -DLING3_ADAPTER_ID=\"$(3)\" -DLING3_MODULE_TAG=\"$(4)\" -I. -Ibuild -Iinclude -Isrc -Imodules/ling3_resident_decode_stage/include -Imodel-families/ling/source -Imodel-families/ling/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(LING3_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libling3_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LING3_FLASH_TP16_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\",$*u,ling3_flash-tp$*,$(if $(filter 16,$*),ling3_stage,ling3_flash_tp$*_stage))
build/libling3_fin_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LING3_FIN_TP16_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLING3_FIN=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FIN_TP16_CONTRACT_SHA256)\",$*u,ling3_fin-tp$*,$(if $(filter 16,$*),ling3_stage,ling3_fin_tp$*_stage))
build/libling31_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LING3_FLASH_TP16_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLING31_FLASH=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\",$*u,ling31_flash-tp$*,$(if $(filter 16,$*),ling31_flash_stage,ling31_flash_tp$*_stage))
build/libling33_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LINGSANTE31_FLASH_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLING33_FLASH=1 -DLING3_CONTRACT_SHA256=\"$(LINGSANTE31_FLASH_CONTRACT_SHA256)\",$*u,ling33_flash-tp$*,ling33_flash_tp$*_stage)
build/libling32_air_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LING3_FLASH_TP16_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLING32_AIR=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\",$*u,ling32_air-tp$*,$(if $(filter 16,$*),ling32_air_stage,ling32_air_tp$*_stage))
build/liblingsante31_flash_mxfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LINGSANTE31_FLASH_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLINGSANTE31_FLASH_MXFP4=1 -DLING3_CONTRACT_SHA256=\"$(LINGSANTE31_FLASH_CONTRACT_SHA256)\",$*u,lingsante31_flash_mxfp4-tp$*,$(if $(filter 16,$*),lingsante31_flash_mxfp4_stage,lingsante31_flash_mxfp4_tp$*_stage))
build/liblingsante31_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LINGSANTE31_FLASH_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLINGSANTE31_FLASH=1 -DLING3_CONTRACT_SHA256=\"$(LINGSANTE31_FLASH_CONTRACT_SHA256)\",$*u,lingsante31_flash-tp$*,$(if $(filter 16,$*),lingsante31_flash_stage,lingsante31_flash_tp$*_stage))
build/liblingsante31_air_mxfp4_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LINGSANTE31_AIR_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLINGSANTE31_AIR_MXFP4=1 -DLING3_CONTRACT_SHA256=\"$(LINGSANTE31_AIR_CONTRACT_SHA256)\",$*u,lingsante31_air_mxfp4-tp$*,$(if $(filter 16,$*),lingsante31_air_mxfp4_stage,lingsante31_air_mxfp4_tp$*_stage))
build/liblingsante31_air_bf16_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(LINGSANTE31_AIR_CONTRACT) $(LING3_ADAPTER_DEPS)
	$(call LING3_TP_LINK,-DLINGSANTE31_AIR_BF16=1 -DLING3_CONTRACT_SHA256=\"$(LINGSANTE31_AIR_CONTRACT_SHA256)\",$*u,lingsante31_air_bf16-tp$*,$(if $(filter 16,$*),lingsante31_air_bf16_stage,lingsante31_air_bf16_tp$*_stage))

build/libsolar_open2_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(SOLAR_OPEN2_TP16_CONTRACT) $(SOLAR_OPEN2_TP16_SOURCES) $(SKL2_LING_EMBEDDED) modules/solar_open2_tp16_resident_decode_stage/include/sparkpipe/spark_solar_open2_tp16_stage_model.h model-families/ling/source/ling_stage.h model-families/ling/include/sparkpipe/spark_ling_family.h $(ADAPTER_COMMON_DEPS) | build
	$(call adapter_module,-DSOLAR_OPEN2_CONTRACT_SHA256=\"$(SOLAR_OPEN2_TP16_CONTRACT_SHA256)\" -DSOLAR_OPEN2_TP_DEGREE=$*u -DSOLAR_OPEN2_ADAPTER_ID=\"solar_open2-tp$*\" -DSOLAR_OPEN2_MODULE_TAG=\"$(if $(filter 16,$*),solar_open2_stage,solar_open2_tp$*_stage)\" -I. -Ibuild -Iinclude -Isrc -Imodules/solar_open2_tp16_resident_decode_stage/include -Imodel-families/ling/source -Imodel-families/ling/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(SOLAR_OPEN2_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))

DSV41_FLASH_ADAPTER_DEPS := $(DSV41_FLASH_TP16_SOURCES) $(DSV41_FLASH_TP16_CONTRACT) $(SKL2_DSV41_EMBEDDED) modules/dsv41_flash_resident_decode_stage/include/sparkpipe/spark_dsv41_flash_stage_model.h $(wildcard model-families/dsv41_flash/source/*.h) model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_stagepack.h $(ADAPTER_COMMON_DEPS) model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_family.h include/sparkpipe/spark_row_file.h
define DSV41_FLASH_LINK
	$(call adapter_module,$(4) -DDSV41_FLASH_TP_DEGREE=$(1) -DDSV41_FLASH_ADAPTER_ID=\"$(2)\" -DDSV41_FLASH_MODULE_TAG=\"$(3)\" -DDSV41_FLASH_CONTRACT_SHA256=\"$(DSV41_FLASH_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/dsv41_flash_resident_decode_stage/include -Imodel-families/dsv41_flash/source -Imodel-families/dsv41_flash/include -Imodel-families/common/include $(SHARED_LIBRARY_FLAGS) $(DSV41_FLASH_TP16_SOURCES) $(STAGE_RUNNER_OBJECT) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(ADAPTER_DEVICE_LINK))
endef
build/libdsv41_flash_tp%_serving_adapter.$(SHARED_LIBRARY_EXT): $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(call DSV41_FLASH_LINK,$*u,dsv41_flash-tp$*,$(if $(filter 16,$*),dsv41_flash_stage,dsv41_flash_tp$*_stage))
build/libdsv41_flash_rows16_serving_adapter.$(SHARED_LIBRARY_EXT): $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(call DSV41_FLASH_LINK,16u,dsv41_flash-rows16,dsv41_flash_rows16_stage,-DDSV41_FLASH_ROWS=1)

build/test_model_resident_reconnect: tests/test_model_resident_reconnect.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/test_sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_resident_reconnect.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_end_to_end: tests/test_model_resident_end_to_end.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/test_sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_resident_end_to_end.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_geometry: tests/test_kv_geometry.c inference/kernels/kv.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/glm52/include $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_mma_fragment_mapping: tests/test_mma_fragment_mapping.c inference/kernels/layout.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wno-unused-function $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_launch: tests/test_launch.c runtime/launch.h inference/kernels/layout.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wno-unused-function $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_tensor_map_geometry: tests/test_tensor_map_geometry.c inference/kernels/tensor_map.h | build
	$(CC) $(CPPFLAGS) -I. $(CFLAGS) tests/test_tensor_map_geometry.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_json: tests/test_json.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_quant_arm: tests/test_quant_arm.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_fabric_topology: tests/test_fabric_topology.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_hidden_transport: tests/test_hidden_transport.c $(COMMON_LIBRARY) $(TEST_HIDDEN_TRANSPORT_MODULE) | build
	$(CC) $(CPPFLAGS) -Itests -DSPARK_TEST_HIDDEN_TRANSPORT_MODULE_PATH=\"$(TEST_HIDDEN_TRANSPORT_MODULE)\" $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_hidden_transport_rdma: tests/test_hidden_transport_rdma.c ring/transport/rdma.c include/sparkpipe/spark_hidden_transport.h include/sparkpipe/spark_weightd.h include/sparkpipe/spark_weightd_attach.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_hidden_transport_rdma.c ring/transport/rdma.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_hidden_transport_rdma_control: tests/test_hidden_transport_rdma_control.c ring/transport/rdma_control.c include/sparkpipe/spark_hidden_transport_rdma_control.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_hidden_transport_rdma_control.c ring/transport/rdma_control.c $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_draft_bridge: tests/test_draft_bridge.c ring/transport/draft_bridge.c include/sparkpipe/spark_draft_bridge.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_draft_bridge.c ring/transport/draft_bridge.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_wave10a_surgical: tests/test_wave10a_surgical.c ring/transport/draft_bridge.c ring/transport/pack_window.c include/sparkpipe/spark_draft_bridge.h include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_speculation_lookup_draft.h runtime/verify_ksplit_dispatch.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_wave10a_surgical.c ring/transport/draft_bridge.c ring/transport/pack_window.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -lm -o $@

build/obj/ring/transport/draft_server.o: ring/transport/draft_server_internal.h
build/test_draft_server: tests/test_draft_server.c include/sparkpipe/spark_draft_server.h include/sparkpipe/spark_draft_bridge.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_draft_server.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_tap_stream_reader: tests/test_tap_stream_reader.c include/sparkpipe/spark_tap_stream_reader.h include/sparkpipe/spark_tap_stream.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_tap_stream_reader.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_draftd: node/draftd.c $(wildcard node/draftd_*.h) include/sparkpipe/spark_draft_server.h include/sparkpipe/spark_tap_stream_reader.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) node/draftd.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_row_layout_round_span: tests/test_row_layout_round_span.c include/sparkpipe/spark_row_layout.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_row_layout_round_span.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_release: tests/test_release.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_rope_plan: tests/test_rope_plan.c model-families/common/include/sparkpipe/spark_rope_plan.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -Imodel-families/common/include $< -lm -o $@

build/test_glm52_stagepack: tests/test_glm52_stagepack.c model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h $(STAGEPACK_WIRE_HEADERS) | build
	$(CC) $(GLM52_INCLUDE_FLAGS) \
		$(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_gemm_tile_k_fallback: tests/test_gemm_tile_k_fallback.c runtime/launch.h inference/kernels/layout.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wno-unused-function $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_serial_tp_replay: tests/test_serial_tp_replay.c tests/serial_tp_replay.c tests/serial_tp_replay.h | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) tests/test_serial_tp_replay.c tests/serial_tp_replay.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_tokenizer: tests/test_tokenizer.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tiktoken_compiled: tests/test_tiktoken_compiled.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tokenizer_sidecar: tests/test_tokenizer_sidecar.c $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_api_text: tests/test_model_api_text.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/sparkpipe_model_api build/test_sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_API_PATH=\"build/sparkpipe_model_api\" -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_api_text.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_system_loopback: tests/test_system_loopback.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/sparkpipe_model_api build/test_sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DTEST_MODEL_API_PATH=\"build/sparkpipe_model_api\" -DTEST_MODEL_RESIDENTD_PATH=\"build/test_sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_system_loopback.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_description: tests/test_model_description.c $(COMPILER_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Itests $(CFLAGS) $< $(COMPILER_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_stage_module_claims: tests/test_stage_module_claims.c runtime/stage_module_claims.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_stage_module_claims.c runtime/stage_module_claims.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES := tests/test_stage_kv_layout_digest.c runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c
build/test_stage_kv_layout_digest: $(STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c $(wildcard runtime/stage_kv_*.h) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_BINDING_COMMON_SRCS := runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c $(SPARKPIPE_WEIGHTD_SOURCES)
build/test_stage_kv_binding build/test_stage_kv_shared_prefix build/test_stage_kv_pool_resize build/test_stage_serving_publish_reset: build/%: tests/%.c $(STAGE_KV_BINDING_COMMON_SRCS) tests/test_weightd_kv_server.h tests/test_stderr_capture.h $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c $(wildcard runtime/stage_kv_*.h) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Imodel-families/common/include $(CFLAGS) $< $(STAGE_KV_BINDING_COMMON_SRCS) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_weightd: node/weightd.c node/weightd_mesh.c $(wildcard node/weightd_mesh_*.h) include/sparkpipe/spark_dry.h $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -libverbs -lmlx5 -o $@

build/test_sparkpipe_weightd: node/weightd.c node/weightd_mesh.c $(wildcard node/weightd_mesh_*.h) include/sparkpipe/spark_dry.h tests/ibv_stub/verbs.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Itests/ibv_stub $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_weightsd: node/weightd.c node/weightd_mesh.c $(wildcard node/weightd_mesh_*.h) include/sparkpipe/spark_dry.h $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -libverbs -lmlx5 -o $@

DSV41_FLASH_PACK_TOOL_FLAGS := $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/dsv41_flash/include -D_FILE_OFFSET_BITS=64
DSV41_FLASH_PACK_FORMAT_HEADER := model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_stagepack.h

build/test_dsv41_flash_pack_contract: tests/test_dsv41_flash_pack_contract.c src/spark_ck128.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< src/spark_ck128.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_dsv41_flash_pack_directory: tests/test_dsv41_flash_pack_directory.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_row_file: tests/test_row_file.c runtime/row_file.c include/sparkpipe/spark_row_file.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_row_file.c runtime/row_file.c src/spark_status.c $(LDLIBS) -o $@

build/test_named_pack_bind: tests/test_named_pack_bind.c include/sparkpipe/spark_named_pack_bind.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_TEST_CUDA_STUB_SOURCE) $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/weightd_receipt: tools/weightd_receipt.c runtime/spark_weightd_receipt.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/sparkpipe_mesh_status: tools/mesh_status.c $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

build/weightdctl: tools/weightdctl.c $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weightd_lease: tests/test_weightd_lease.c runtime/spark_weightd_lease.c runtime/spark_weightd_manifest.c include/sparkpipe/spark_weightd_lease.h include/sparkpipe/spark_weightd_manifest.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_weightd_lease.c runtime/spark_weightd_lease.c runtime/spark_weightd_manifest.c $(LDFLAGS) -o $@

build/test_weightd_pool_bytes: tests/test_weightd_pool_bytes.c runtime/spark_weightd_manifest.c include/sparkpipe/spark_weightd_manifest.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_weightd_pool_bytes.c runtime/spark_weightd_manifest.c $(LDFLAGS) -o $@

build/test_weightd_dense_manifest: tests/test_weightd_dense_manifest.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_working_set: tests/test_weightd_working_set.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(TEST_DRAFTER_PROBE_MODULE): tests/fixtures/drafter_probe_module.c include/sparkpipe/spark_drafter_module.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build/test_modules
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) tests/fixtures/drafter_probe_module.c $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_DRAFTER_PROBE_ABI_MODULE): tests/fixtures/drafter_probe_module.c include/sparkpipe/spark_drafter_module.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build/test_modules
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) -DPROBE_MODULE_ABI=99u -fPIC $(SHARED_LIBRARY_FLAGS) tests/fixtures/drafter_probe_module.c $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

DRAFTER_C99_FLAGS := $(filter-out -std=%,$(CFLAGS)) -std=c11 -fPIC $(SHARED_LIBRARY_FLAGS) -I. -Ibuild -Iinclude -Isrc -Imodel-families/common/include $(NVRM_COMPILE_FLAGS)
ifeq ($(UNAME_S),Linux)
DRAFTER_C99_LINK := $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(NVRM_DEVICE_LINK) -Wl,-rpath,'$$ORIGIN/../runtime_libs' -Wl,--no-undefined -lm -ldl
else
DRAFTER_C99_LINK := $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(NVRM_DEVICE_LINK) -lm -ldl
endif

$(K31_DSPARK_DRAFTER_MODULE): modules/k31_dspark_draft_stage/source/spark_k31_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(DSV41_DSPARK_DRAFTER_MODULE): modules/dsv41_dspark_draft_stage/source/spark_dsv41_dspark_module.c modules/dsv41_dspark_draft_stage/source/dsv41_dspark_pack.h inference/runner/draft_stage.h $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_NORM_EMBEDDED) $(SKL2_ROUTE_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/topk_exact_plan.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(QWEN38_DSPINE_DRAFTER_MODULE): modules/qwen38_dspine_draft_stage/source/spark_qwen38_dspine_module.c inference/runner/draft_stage.h $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(GLM53_DSPARK_DRAFTER_MODULE): modules/glm53_dspark_draft_stage/source/spark_glm53_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/dspark_standard_transformer.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -Imodel-families/glm52/include $< $(DRAFTER_C99_LINK) -o $@

$(QWEN38_MAX_DSPARK_DRAFTER_MODULE): modules/qwen38_max_dspark_draft_stage/source/spark_qwen38_max_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/dspark_standard_transformer.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(KEXAONE2_DSPARK_DRAFTER_MODULE): modules/kexaone2_dspark_draft_stage/source/spark_kexaone2_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/dspark_standard_transformer.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(GLM53_FLASH_DFLASH2_DRAFTER_MODULE): modules/dflash2_config_draft_stage/source/spark_dflash2_config_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dflash2_stage_common.h inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -DSPARK_DFLASH2_GLM53_FLASH -Imodel-families/glm52/include $< $(DRAFTER_C99_LINK) -o $@

$(MINIMAX_M31_FLASH_DFLASH2_DRAFTER_MODULE): modules/minimax_m31_flash_dflash2_draft_stage/source/spark_minimax_m31_flash_dflash2_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_MINIMAX_M31_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(AXK2_DSPARK_DRAFTER_MODULE): modules/axk2_dspark_draft_stage/source/spark_axk2_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/dspark_standard_transformer.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(ERGO_DSPARK_DRAFTER_MODULE): modules/ergo_dspark_draft_stage/source/spark_ergo_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h inference/kernels/dspark_standard_transformer.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(MUSE_SPARK_DFLASH2_DRAFTER_MODULE): modules/dflash2_config_draft_stage/source/spark_dflash2_config_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dflash2_stage_common.h inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -DSPARK_DFLASH2_MUSE_SPARK $< $(DRAFTER_C99_LINK) -o $@

$(QWEN4_35B_DFLASH2_DRAFTER_MODULE): modules/dflash2_config_draft_stage/source/spark_dflash2_config_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dflash2_stage_common.h inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -DSPARK_DFLASH2_QWEN4_35B $< $(DRAFTER_C99_LINK) -o $@

$(INKLING2_MINI_DFLASH2_DRAFTER_MODULE): modules/dflash2_config_draft_stage/source/spark_dflash2_config_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dflash2_stage_common.h inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -DSPARK_DFLASH2_INKLING2_MINI $< $(DRAFTER_C99_LINK) -o $@

$(RAON1_MINI_DFLASH2_DRAFTER_MODULE): modules/dflash2_config_draft_stage/source/spark_dflash2_config_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dflash2_stage_common.h inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -DSPARK_DFLASH2_RAON1_MINI $< $(DRAFTER_C99_LINK) -o $@

$(MUSE_SPARK_DSPARK_DRAFTER_MODULE): modules/muse_spark_dspark_draft_stage/source/spark_muse_spark_dspark_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(NEMOTRON_SIGMA_DRAFTER_MODULE): modules/nemotron_sigma_draft_stage/source/spark_nemotron_sigma_module.c $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_NEMOTRON_SIGMA_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h include/sparkpipe/spark_named_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) $< $(DRAFTER_C99_LINK) -o $@

$(MISTRAL4_DSPARK_DRAFTER_MODULE): modules/mistral4_dspark_draft_stage/source/spark_mistral4_dspark_module.c model-families/mistral4/include/sparkpipe/spark_mistral4_model.h $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -Imodel-families/mistral4/include $< $(DRAFTER_C99_LINK) -o $@

$(ERNIE55_DSPARK_DRAFTER_MODULE): modules/ernie55_dspark_draft_stage/source/spark_ernie55_dspark_module.c model-families/ernie55/include/sparkpipe/spark_ernie55_model.h $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_ERNIE55_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_NORM_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -Imodel-families/ernie55/include $< $(DRAFTER_C99_LINK) -o $@

$(GIGACHAT4_MTP_DRAFTER_MODULE): modules/gigachat4_mtp_draft_stage/source/spark_gigachat4_mtp_module.c model-families/gigachat4/include/sparkpipe/spark_gigachat4_model.h $(SKL2_DRAFTERS_EMBEDDED) $(SKL2_GIGACHAT4_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_NORM_EMBEDDED) inference/kernels/dspark_draft_stage_common.h include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DEVICE_NVRM_LIBRARY) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(DRAFTER_C99_FLAGS) -Imodel-families/gigachat4/include $< $(DRAFTER_C99_LINK) -o $@

$(DRAFTER_MODULES): inference/runner/draft_stage.h

drafter-modules: $(DRAFTER_MODULES)

build/glm53_dspark_block_probe: tests/glm53_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/qwen38_max_dspark_block_probe: tests/qwen38_max_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/kexaone2_dspark_block_probe: tests/kexaone2_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/glm53_flash_dflash2_block_probe: tests/glm53_flash_dflash2_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/axk2_dspark_block_probe: tests/axk2_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/ergo_dspark_block_probe: tests/ergo_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/muse_spark_dflash2_block_probe: tests/muse_spark_dflash2_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/muse_spark_dspark_block_probe: tests/muse_spark_dspark_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/nemotron_sigma_block_probe: tests/nemotron_sigma_block_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/test_draftd_engine: tests/test_draftd_engine.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c build/sparkpipe_draftd $(TEST_DRAFTER_PROBE_MODULE) $(TEST_DRAFTER_PROBE_ABI_MODULE) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_TEST_DRAFTD='"build/sparkpipe_draftd"' -DSPARK_TEST_PROBE_MODULE='"$(TEST_DRAFTER_PROBE_MODULE)"' -DSPARK_TEST_PROBE_ABI_MODULE='"$(TEST_DRAFTER_PROBE_ABI_MODULE)"' tests/test_draftd_engine.c $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weightd_held_pack: tests/test_weightd_held_pack.c tests/test_stderr_capture.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) -o $@

build/test_weightd_lease_sets: tests/test_weightd_lease_sets.c tests/test_stderr_capture.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) -o $@

build/test_child_guard: tests/test_child_guard.c tests/fixtures/test_child_guard.c tests/fixtures/test_child_guard.h | build
	$(CC) $(CFLAGS) -Itests tests/test_child_guard.c tests/fixtures/test_child_guard.c $(LDFLAGS) -o $@

build/test_weightd_churn: tests/test_weightd_churn.c tests/fixtures/test_child_guard.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_expert_stress: tests/test_weightd_expert_stress.c tests/fixtures/test_child_guard.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_fd_frames: tests/test_weightd_fd_frames.c runtime/spark_weightd_spine.c runtime/spark_weightd_direct.c runtime/spark_weightd_receipt.c runtime/spark_weightd.c runtime/spark_weightd_memory.c runtime/spark_weightd_worker.c runtime/spark_weightd_pacer.c runtime/spark_weightd_manifest.c runtime/spark_weightd_lease.c include/sparkpipe/spark_weightd.h include/sparkpipe/spark_weightd_manifest.h include/sparkpipe/spark_weightd_lease.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c %.a,$(filter-out runtime/spark_weightd.c runtime/spark_weightd_direct.c,$^)) $(LDFLAGS) -o $@

build/test_weightd: tests/test_weightd.c tests/fixtures/test_child_guard.c tests/test_stderr_capture.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build build/test_sparkpipe_weightd
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -DSPARK_TEST_WEIGHTD_BINARY=\"build/test_sparkpipe_weightd\" $(CFLAGS) $(filter-out %.h,$^) $(LDFLAGS) -o $@

build/test_weightd_receipt: tests/test_weightd_receipt.c runtime/spark_weightd_receipt.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_attach: tests/test_weightd_attach.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@
build/test_weightd_expert: tests/test_weightd_expert.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_expert_working_set: tests/test_expert_working_set.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_map: tests/test_weightd_map.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_spine_lazy: tests/test_weightd_spine_lazy.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_mesh_mock: tests/test_weightd_mesh_mock.c node/weightd_mesh.c $(wildcard node/weightd_mesh_*.h) include/sparkpipe/spark_dry.h tests/ibv_stub/verbs.c tests/cuda_stub/cuda_runtime_stub.c tests/ibv_stub/infiniband/verbs.h tests/ibv_stub/sys/mman.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Itests/ibv_stub -DSPARK_WEIGHTD_MESH_DIR=\"/tmp/spark-weightd-mesh-mock\" $(CFLAGS) tests/test_weightd_mesh_mock.c tests/ibv_stub/verbs.c tests/cuda_stub/cuda_runtime_stub.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weight_stream_links: tests/test_weight_stream_links.c ring/transport/weight_stream.c tests/ibv_stub/verbs.c tests/ibv_stub/infiniband/verbs.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Itests/ibv_stub $(CFLAGS) tests/test_weight_stream_links.c tests/ibv_stub/verbs.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_module_library: tests/test_module_library.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(TEST_VALIDATOR_CHANGED) $(COMPILER_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@
build/test_speculation_lookup_draft: tests/test_speculation_lookup_draft.c include/sparkpipe/spark_speculation_lookup_draft.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_lookup_draft.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_topk_exact_plan: tests/test_topk_exact_plan.c inference/kernels/topk_exact_plan.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_topk_exact_plan.c $(LDFLAGS) -o $@

build/test_speculation_frame: tests/test_speculation_frame.c include/sparkpipe/spark_speculation_frame.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_frame.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_speculation_tree_frame: tests/test_speculation_tree_frame.c include/sparkpipe/spark_speculation_tree_frame.h include/sparkpipe/spark_speculation_frame.h include/sparkpipe/spark_draft_tree_pack.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_tree_frame.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_driver_compiler: tests/test_driver_compiler.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_orchestrator: tests/test_orchestrator.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weight_codec: tests/test_weight_codec.c include/sparkpipe/spark_weight_codec.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

TEST_EXCLUDE ?=

stray-fixtures:
	python3 tools/stray_fixture_processes.py $(if $(STRAY_UNDER),--under $(STRAY_UNDER))

.PHONY: stray-fixtures

SKL2_EMBEDDED_HEADERS := $(SKL2_NORM_EMBEDDED) $(SKL2_ATTN_SHARED_EMBEDDED) $(SKL2_ROUTE_EMBEDDED) $(SKL2_HEAD_EMBEDDED) $(SKL2_LINEAR_EMBEDDED) $(SKL2_K3_EMBEDDED)

test: all $(SKL2_EMBEDDED_HEADERS) $(TEST_BINARIES) $(PYTHON_TEST_BINARIES)
	@set -e; \
	for test_binary in $(TEST_BINARIES); do \
		if [ ! -x "$$test_binary" ]; then echo "SKIP $$test_binary (host does not build it)"; continue; fi; \
		case " $(TEST_EXCLUDE) " in *" $$test_binary "*) echo "SKIP $$test_binary (TEST_EXCLUDE)"; continue;; esac; \
		echo "RUN $$test_binary"; \
		./$$test_binary; \
	done; \
	for python_test in $(PYTHON_TESTS); do \
		echo "RUN $$python_test"; \
		python3 $$python_test; \
	done; \
	for shell_test in $(SHELL_TESTS); do \
		echo "RUN $$shell_test"; \
		bash $$shell_test; \
	done

OFFLINE_GATES := build-all run-tests package-manifest

.PHONY: fleet-test
fleet-test:
	bash tools/run_fleet_tests.sh

.PHONY: offline-gates
offline-gates:
	@set -e; \
	for gate in $(OFFLINE_GATES); do \
		echo "OFFLINE GATE: $$gate"; \
		case $$gate in \
			build-all) $(MAKE) -j1 all;; \
			run-tests) $(MAKE) -j1 test;; \
			package-manifest) tools/source_package_gate.sh;; \
			*) echo "unknown offline gate: $$gate" >&2; exit 2;; \
		esac; \
	done; \
	echo "OFFLINE GATE PASS: $(OFFLINE_GATES)"

demo: all $(TEST_MODULE_OBJECTS) $(TEST_VALIDATOR)
	rm -rf build/demo
	mkdir -p build/demo
	build/sparkpipe_module_publish --library build/demo/library --module spark.test.add_one.v1 --target host.cpu --link-unit build/test_modules/module_add_one.o --recipe test.module.validator.v1 --initialize SparkTestAddOneInitialize --execute SparkTestAddOneExecute --destroy SparkTestAddOneDestroy --validator build/test_module_validator --validator-arg build/demo/validator_count.txt
	build/sparkpipe_module_publish --library build/demo/library --module spark.test.add_one.v1 --target host.cpu --link-unit build/test_modules/module_add_one.o --recipe test.module.validator.v1 --initialize SparkTestAddOneInitialize --execute SparkTestAddOneExecute --destroy SparkTestAddOneDestroy --validator build/test_module_validator --validator-arg build/demo/validator_count.txt
	build/sparkpipe_module_publish --library build/demo/library --module spark.test.double.v1 --target host.cpu --link-unit build/test_modules/module_double.o --recipe test.module.validator.v1 --execute SparkTestDoubleExecute --validator build/test_module_validator --validator-arg build/demo/validator_count.txt
	build/sparkpipe_module_publish --library build/demo/library --module spark.test.double.v1 --target host.accelerator --link-unit build/test_modules/module_double.o --recipe test.module.validator.v1 --execute SparkTestDoubleExecute --validator build/test_module_validator --validator-arg build/demo/validator_count.txt
	test "$$(cat build/demo/validator_count.txt)" = "3"
	build/sparkpipe_model_compile --model examples/model_descriptions/firmware_demo.json --library build/demo/library --output build/demo/package --include include
	build/sparkpipe_driver_inspect build/demo/package/stages/stage_000/model_driver.so host.cpu
	build/sparkpipe_driver_inspect build/demo/package/stages/stage_001/model_driver.so host.accelerator

tree_summary:
	@printf "core_public_headers="; find include/sparkpipe -type f | wc -l
	@printf "core_support_sources="; printf '%s\n' $(CORE_SOURCES) | wc -l
	@printf "compiler_sources="; printf '%s\n' $(COMPILER_SOURCES) | wc -l
	@printf "runtime_sources="; printf '%s\n' $(RUNTIME_SOURCES) | wc -l
	@printf "model_common_sources="; printf '%s\n' $(MODEL_COMMON_SOURCES) | wc -l
	@printf "glm52_host_sources="; printf '%s\n' $(GLM52_HOST_SOURCES) | wc -l
	@printf "deployment_sources="; printf '%s\n' $(DEPLOYMENT_SOURCES) | wc -l
	@printf "test_executables="; printf '%s\n' $(TEST_NAMES) | wc -l

clean:
	rm -rf build

-include $(ALL_HOST_OBJECTS:.o=.d) $(TEST_SUPPORT_OBJECT:.o=.d) \
    $(TEST_MODULE_DEPENDENCIES) $(STAGE_RUNNER_OBJECT:.o=.d) \
    $(wildcard build/*.d $(SKL2_BUNDLE_DIR)/*.d $(DEVICE_KERNEL_DIR)/*.d)

build/test_weightd_direct: tests/test_weightd_direct.c runtime/spark_weightd_direct.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_cuda_arg_validation: tests/test_cuda_arg_validation.c runtime/device/embedded_manifest_args.h $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c,$^) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weightd_worker: tests/test_weightd_worker.c runtime/spark_weightd_worker.c $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

build/test_weightd_pacer: tests/test_weightd_pacer.c runtime/spark_weightd_pacer.c include/sparkpipe/spark_weightd_pacer.h $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) -o $@

build/weightd_warm: tools/weightd_warm.c $(DEVICE_NVRM_INPUTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_api_tools: tests/test_model_api_tools.c $(wildcard node/model_api_*.h) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_model_api_tools.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -lm -o $@

build/obj/runtime/model_batch_engine.o: runtime/model_batch_engine.c runtime/model_batch_engine_types.h runtime/model_batch_engine_complete.h runtime/model_batch_engine_setup.h runtime/model_batch_engine_select.h runtime/model_batch_engine_lanes.h runtime/model_batch_engine_draft.h runtime/model_batch_engine_batch.h

build/test_wave10d_rw01_06_11: tests/test_wave10d_rw01_06_11.c runtime/model_batch_engine.c runtime/model_batch_engine_types.h runtime/model_batch_engine_complete.h runtime/model_batch_engine_setup.h runtime/model_batch_engine_select.h runtime/model_batch_engine_lanes.h runtime/model_batch_engine_draft.h runtime/model_batch_engine_batch.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iruntime tests/test_wave10d_rw01_06_11.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -lm -o $@

build/test_spark_io_rt12: tests/test_spark_io_rt12.c $(CORE_LIBRARY) build/sparkpipe_pack | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_spark_io_rt12.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -lm -o $@

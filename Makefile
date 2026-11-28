CC ?= cc
CXX ?= c++
AR ?= ar
NVCC ?= nvcc

CUDA_HOME ?= /usr/local/cuda
CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O3 -g -pthread
CFLAGS += -D_GNU_SOURCE
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Werror -O3 -g -pthread
CORE_INCLUDE_FLAGS := -I. -Iinclude -Isrc
CUDA_STUB_INCLUDE_FLAGS := -Itests/cuda_stub -Imodel-families/common/include
DEVICE_CORE_SOURCES := runtime/device/device.c runtime/device/program.c
DEVICE_CUDA_STUB_TEST_SOURCES := $(DEVICE_CORE_SOURCES) runtime/device/cuda/device_cuda.c
CUDA_RUNTIME_HEADER := $(wildcard $(CUDA_HOME)/include/cuda_runtime.h)
ifeq ($(CUDA_RUNTIME_HEADER),)
MODEL_COMMON_INCLUDE_FLAGS := $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS)
SPARKPIPE_HOST_CUDA_STUB_SOURCE := tests/cuda_stub/cuda_runtime_stub.c
SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE :=
else
MODEL_COMMON_INCLUDE_FLAGS := $(CORE_INCLUDE_FLAGS) -I$(CUDA_HOME)/include
SPARKPIPE_HOST_CUDA_STUB_SOURCE :=
SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE := tests/cuda_stub/cuda_runtime_stub.c
endif
SPARKPIPE_DEVICE ?= cuda
SPARKPIPE_DEVICE_FLAVOURS := cuda nvrm
ifneq ($(words $(SPARKPIPE_DEVICE)) $(filter $(SPARKPIPE_DEVICE),$(SPARKPIPE_DEVICE_FLAVOURS)),1 $(SPARKPIPE_DEVICE))
$(error SPARKPIPE_DEVICE=$(SPARKPIPE_DEVICE) is not a device flavour; the flavours are $(SPARKPIPE_DEVICE_FLAVOURS))
endif
SPARKPIPE_CUDA_RUNTIME_LINK :=
SPARKPIPE_CUDA_DRIVER_LINK :=
ifeq ($(SPARKPIPE_DEVICE),cuda)
ifneq ($(CUDA_RUNTIME_HEADER),)
SPARKPIPE_CUDA_RUNTIME_LINK := -L$(CUDA_HOME)/lib64 -lcudart
SPARKPIPE_CUDA_DRIVER_LINK := -L$(CUDA_HOME)/lib64 -lcuda
endif
endif
NVRM_FLAVOUR_GOALS :=
MODEL_COMMON_INCLUDE_FLAGS += -Imodel-families/common/include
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
CUDA_COMPUTE_ARCH ?= $(subst sm_,compute_,$(CUDA_ARCH))
NVCCFLAGS ?= -O3 -gencode arch=$(CUDA_COMPUTE_ARCH),code=$(CUDA_ARCH)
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
CXXFLAGS += $(ARCH_TUNE_FLAGS)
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
DEVICE_CUDA_LIBRARY := $(DEVICE_RUNTIME_DIR)/libsparkpipe_device_cuda.$(SHARED_LIBRARY_EXT)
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
NVRM_BUILD_DIR := build/nvrm
WEIGHTD_DEVICE_SOURCES_cuda := $(DEVICE_CORE_SOURCES) runtime/device/cuda/device_cuda.c
WEIGHTD_DEVICE_SOURCES_nvrm := $(DEVICE_NVRM_SOURCES)
WEIGHTD_DEVICE_SOURCES := $(WEIGHTD_DEVICE_SOURCES_$(SPARKPIPE_DEVICE))
DEVICE_FLAVOUR_LIBRARY_cuda := $(if $(CUDA_RUNTIME_HEADER),$(DEVICE_CUDA_LIBRARY))
DEVICE_FLAVOUR_LIBRARY_nvrm := $(DEVICE_NVRM_LIBRARY)
DEVICE_FLAVOUR_LIBRARY := $(DEVICE_FLAVOUR_LIBRARY_$(SPARKPIPE_DEVICE))
DEVICE_FLAVOUR_RPATH := -Wl,-rpath,'$$ORIGIN/runtime_libs'
DEVICE_FLAVOUR_LINK := $(if $(DEVICE_FLAVOUR_LIBRARY),-L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_$(SPARKPIPE_DEVICE) $(DEVICE_FLAVOUR_RPATH))
DEVICE_HEADERS := include/sparkpipe/spark_device.h runtime/device/device_backend.h
DEVICE_NVRM_INPUTS := $(DEVICE_NVRM_SOURCES) $(DEVICE_HEADERS) $(wildcard runtime/device/nvrm/*.h) $(NVRM_RELEASE_DEPENDENCIES)
DEVICE_CUDA_NVCC_LINK := -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda -Xlinker -rpath -Xlinker '$$ORIGIN/runtime_libs'
METAL_KERNEL_UNITS := inference/kernels/metal/norm.metal inference/kernels/metal/gemv.metal inference/kernels/metal/gemm.metal \
	inference/kernels/metal/recurrent.metal inference/kernels/metal/attention.metal inference/kernels/metal/elementwise.metal \
	inference/kernels/metal/hyper.metal inference/kernels/metal/ngram.metal inference/kernels/metal/collective.metal \
	inference/kernels/metal/sample.metal inference/kernels/metal/indexer.metal
METAL_KERNEL_INCLUDES := inference/kernels/metal/common.metal inference/kernels/metal/kernel_params.h inference/kernels/kernel_math.cuh
METAL_KERNEL_LIBRARY := $(DEVICE_RUNTIME_DIR)/sparkpipe_kernels.metallib
METAL_TEST_KERNEL_LIBRARY := build/metal/test_device_kernels.metallib
METAL_FLAGS := -std=metal4.0 -O3 -fno-fast-math -Wall -Werror -I.
METAL_TEST_FLAGS := -std=metal3.2 -O3 -fno-fast-math -Wall -Werror -I.
METAL_TOOLCHAIN := $(if $(filter Darwin,$(UNAME_S)),$(shell xcrun --find metal 2>/dev/null))
METAL4_TOOLCHAIN := $(if $(METAL_TOOLCHAIN),$(shell printf 'kernel void probe(){}' | xcrun -sdk macosx metal -std=metal4.0 -x metal -c - -o /dev/null 2>/dev/null && echo metal4))
ifeq ($(UNAME_S),Darwin)
DEVICE_LIBRARY_NAME_FLAGS = -install_name @rpath/$(notdir $@)
DEVICE_RPATH_FLAGS := -Wl,-rpath,@loader_path/runtime_libs
else
DEVICE_LIBRARY_NAME_FLAGS = -Wl,-soname,$(notdir $@)
DEVICE_RPATH_FLAGS := -Wl,-rpath,'$$ORIGIN/runtime_libs'
endif
MOONCAKE_ROOT ?=
MOONCAKE_LIB ?= $(MOONCAKE_ROOT)/build/mooncake-store/src
MOONCAKE_DEP_INCLUDE ?= $(MOONCAKE_ROOT)/local/include
HIDDEN_TRANSPORT_SPARK_HOST_RDMA := build/libhidden_transport_spark_host_rdma_verbs.$(SHARED_LIBRARY_EXT)

include sources.mk

CORE_SOURCES := $(SPARKPIPE_CORE_SOURCES)
MODEL_COMMON_SOURCES := $(SPARKPIPE_MODEL_COMMON_SOURCES) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE)
DEPLOYMENT_SOURCES := $(SPARKPIPE_DEPLOYMENT_SOURCES)
GLM52_HOST_SOURCES := $(SPARKPIPE_GLM52_SOURCES)
COMPILER_SOURCES := $(SPARKPIPE_COMPILER_SOURCES)
RUNTIME_SOURCES := $(SPARKPIPE_RUNTIME_SOURCES)

sp_objects = $(patsubst %.c,build/obj/%.o,$(1))

CORE_OBJECTS := $(call sp_objects,$(CORE_SOURCES))
TRANSPORT_SOURCES := $(SPARKPIPE_TRANSPORT_SOURCES)
CACHE_SOURCES := $(SPARKPIPE_CACHE_SOURCES)
TRANSPORT_OBJECTS := $(call sp_objects,$(TRANSPORT_SOURCES))
CACHE_OBJECTS := $(call sp_objects,$(CACHE_SOURCES))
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
TRANSPORT_LIBRARY := build/libsparkpipe_transport.a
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
DSV41_FLASH_TP16_SOURCES := modules/dsv41_flash_resident_decode_stage/source/spark_dsv41_flash_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/dsv41_flash_resident_decode_stage/source/spark_dsv41_flash_stage_model.cu
QWEN38_27B_BF16_TP16_SERVING_ADAPTER := build/libqwen38_27b_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_27B_TP16_CONTRACT := model_contracts/qwen38_27b_authoritative.json
QWEN38_27B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN38_27B_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN38_27B_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_27B_TP16_SOURCES := modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_model.cu
QWEN38_MAX_TP16_SERVING_ADAPTER := build/libqwen38_max_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_MAX_TP16_CONTRACT := model_contracts/qwen38_authoritative.json
QWEN38_MAX_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN38_MAX_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN38_MAX_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_MAX_TP16_SOURCES := modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_model.cu
QWEN38_FLASH_TP16_SERVING_ADAPTER := build/libqwen38_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER := build/libqwen38_flash_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
QWEN38_FLASH_TP16_CONTRACT := model_contracts/qwen4_flash_authoritative.json
QWEN38_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN38_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(QWEN38_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
QWEN38_FLASH_TP16_SOURCES := modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_model.cu
GEMMA4_31B_TP16_SERVING_ADAPTER := build/libgemma4_31b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GEMMA4_31B_TP16_CONTRACT := model_contracts/gemma4_31b_authoritative.json
GEMMA4_31B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GEMMA4_31B_TP16_CONTRACT)"; else shasum -a 256 "$(GEMMA4_31B_TP16_CONTRACT)"; fi | awk '{print $$1}')
GEMMA4_31B_TP16_SOURCES := modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/gemma4_31b_resident_decode_stage/source/spark_gemma4_31b_stage_model.cu
GEMMA4_26B_TP16_SERVING_ADAPTER := build/libgemma4_26b_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GEMMA4_26B_TP16_CONTRACT := model_contracts/gemma4_26b_a4b_authoritative.json
GEMMA4_26B_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GEMMA4_26B_TP16_CONTRACT)"; else shasum -a 256 "$(GEMMA4_26B_TP16_CONTRACT)"; fi | awk '{print $$1}')
GEMMA4_26B_TP16_SOURCES := modules/gemma4_26b_resident_decode_stage/source/spark_gemma4_26b_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/gemma4_26b_resident_decode_stage/source/spark_gemma4_26b_stage_model.cu
LING3_FLASH_TP16_SERVING_ADAPTER := build/libling3_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING3_FIN_TP16_SERVING_ADAPTER := build/libling3_fin_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING31_FLASH_TP16_SERVING_ADAPTER := build/libling31_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING32_AIR_TP16_SERVING_ADAPTER := build/libling32_air_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LING3_FLASH_TP16_CONTRACT := model_contracts/ling_authoritative.json
LING3_FIN_TP16_CONTRACT := model_contracts/lingfin_authoritative.json
LING3_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LING3_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(LING3_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
LING3_FIN_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LING3_FIN_TP16_CONTRACT)"; else shasum -a 256 "$(LING3_FIN_TP16_CONTRACT)"; fi | awk '{print $$1}')
LING3_TP16_SOURCES := modules/ling3_resident_decode_stage/source/spark_ling3_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/ling3_resident_decode_stage/source/spark_ling3_stage_model.cu
HY4_TP16_SERVING_ADAPTER := build/libhy4_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_FP8_TP16_SERVING_ADAPTER := build/libhy4_fp8_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
HY4_TP16_CONTRACT := model_contracts/hy4_authoritative.json
HY4_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(HY4_TP16_CONTRACT)"; else shasum -a 256 "$(HY4_TP16_CONTRACT)"; fi | awk '{print $$1}')
HY4_TP16_SOURCES := modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_model.cu
GLM53_FULL_TP16_SERVING_ADAPTER := build/libglm53_full_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FULL_TP16_IDENTITY := $(shell python3 tools/glm52_model_contract.py --print-build-identity fp8 --expert-codec fp8 2>/dev/null)
GLM53_FULL_TP16_REVISION := $(word 1,$(GLM53_FULL_TP16_IDENTITY))
GLM53_FULL_TP16_CONTRACT_SHA256 := $(word 2,$(GLM53_FULL_TP16_IDENTITY))
GLM53_FULL_BF16_TP16_SERVING_ADAPTER := build/libglm53_full_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FULL_BF16_TP16_IDENTITY := $(shell python3 tools/glm52_model_contract.py --print-build-identity bf16 --expert-codec bf16 2>/dev/null)
GLM53_FULL_BF16_TP16_REVISION := $(word 1,$(GLM53_FULL_BF16_TP16_IDENTITY))
GLM53_FULL_BF16_TP16_CONTRACT_SHA256 := $(word 2,$(GLM53_FULL_BF16_TP16_IDENTITY))
GLM53_FULL_BF16_TP16_MODEL_ID := $(shell python3 tools/glm52_model_contract.py --print-model-id bf16 2>/dev/null)
GLM53_FULL_TP16_SOURCES := modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_model.cu
AXK2_TP16_SERVING_ADAPTER := build/libaxk2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
AXK2_TP16_CONTRACT := model_contracts/axk2_authoritative.json
AXK2_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(AXK2_TP16_CONTRACT)"; else shasum -a 256 "$(AXK2_TP16_CONTRACT)"; fi | awk '{print $$1}')
AXK2_TP16_REVISION ?= $(shell python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$(AXK2_TP16_CONTRACT)" 2>/dev/null)
AXK2_TP16_SOURCES := modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_model.cu
SOLAR_OPEN2_TP16_SERVING_ADAPTER := build/libsolar_open2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
SOLAR_OPEN2_TP16_CONTRACT := model_contracts/solar_open2_authoritative.json
SOLAR_OPEN2_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(SOLAR_OPEN2_TP16_CONTRACT)"; else shasum -a 256 "$(SOLAR_OPEN2_TP16_CONTRACT)"; fi | awk '{print $$1}')
SOLAR_OPEN2_TP16_SOURCES := modules/solar_open2_tp16_resident_decode_stage/source/spark_solar_open2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/solar_open2_tp16_resident_decode_stage/source/spark_solar_open2_tp16_stage_model.cu
MUSE_TP16_SERVING_ADAPTER := build/libmuse_glimmer_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MUSE_TP16_CONTRACT := model_contracts/muse_glimmer_authoritative.json
MUSE_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MUSE_TP16_CONTRACT)"; else shasum -a 256 "$(MUSE_TP16_CONTRACT)"; fi | awk '{print $$1}')
MUSE_TP16_SOURCES := modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/muse_glimmer_tp16_resident_decode_stage/source/spark_muse_tp16_stage_model.cu
GLM53_FLASH_TP16_SERVING_ADAPTER := build/libglm53_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MOTIF3_TP16_SERVING_ADAPTER := build/libmotif3_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MOTIF3_TP16_CONTRACT := model_contracts/motif3_authoritative.json
MOTIF3_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MOTIF3_TP16_CONTRACT)"; else shasum -a 256 "$(MOTIF3_TP16_CONTRACT)"; fi | awk '{print $$1}')
MOTIF3_TP16_SOURCES := modules/motif3_tp16_resident_decode_stage/source/spark_motif3_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/motif3_tp16_resident_decode_stage/source/spark_motif3_tp16_stage_model.cu
GLM53_FLASH_TP16_CONTRACT := model_contracts/glm53_flash_authoritative.json
GLM53_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(GLM53_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(GLM53_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
GLM53_FLASH_BF16_TP16_SERVING_ADAPTER := build/libglm53_flash_bf16_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
SAGE21_FLASH_TP16_SERVING_ADAPTER := build/libsage21_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
GLM53_FLASH_TP16_SOURCES := modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_model.cu
LAGUNA_TP16_SERVING_ADAPTER := build/liblaguna_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
LAGUNA_TP16_CONTRACT := model_contracts/laguna_authoritative.json
LAGUNA_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(LAGUNA_TP16_CONTRACT)"; else shasum -a 256 "$(LAGUNA_TP16_CONTRACT)"; fi | awk '{print $$1}')
LAGUNA_TP16_SOURCES := modules/laguna_tp16_resident_decode_stage/source/spark_laguna_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/laguna_tp16_resident_decode_stage/source/spark_laguna_tp16_stage_model.cu
KEXAONE2_TP16_SERVING_ADAPTER := build/libkexaone2_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
KEXAONE2_TP16_CONTRACT := model_contracts/kexaone2_authoritative.json
KEXAONE2_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(KEXAONE2_TP16_CONTRACT)"; else shasum -a 256 "$(KEXAONE2_TP16_CONTRACT)"; fi | awk '{print $$1}')
KEXAONE2_TP16_SOURCES := modules/kexaone2_tp16_resident_decode_stage/source/spark_kexaone2_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/kexaone2_tp16_resident_decode_stage/source/spark_kexaone2_tp16_stage_model.cu
MIMO26_FLASH_TP16_SERVING_ADAPTER := build/libmimo26_flash_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MIMO26_FLASH_TP16_CONTRACT := model_contracts/mimo26_flash_authoritative.json
MIMO26_FLASH_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MIMO26_FLASH_TP16_CONTRACT)"; else shasum -a 256 "$(MIMO26_FLASH_TP16_CONTRACT)"; fi | awk '{print $$1}')
MIMO26_FLASH_TP16_SOURCES := modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/mimo26_flash_tp16_resident_decode_stage/source/spark_mimo26_flash_tp16_stage_model.cu
MIMO26_PRO_TP16_SERVING_ADAPTER := build/libmimo26_pro_tp16_serving_adapter.$(SHARED_LIBRARY_EXT)
MIMO26_PRO_TP16_CONTRACT := model_contracts/mimo26_pro_authoritative.json
MIMO26_PRO_TP16_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(MIMO26_PRO_TP16_CONTRACT)"; else shasum -a 256 "$(MIMO26_PRO_TP16_CONTRACT)"; fi | awk '{print $$1}')
MIMO26_PRO_TP16_SOURCES := modules/mimo26_pro_tp16_resident_decode_stage/source/spark_mimo26_pro_tp16_stage_serving.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/mimo26_pro_tp16_resident_decode_stage/source/spark_mimo26_pro_tp16_stage_model.cu
STAGE_RUNNER_BINARIES := \
	$(K3_TP16_SERVING_ADAPTER) \
	$(K31_PRO_TP16_SERVING_ADAPTER) \
	$(QWEN38_27B_TP16_SERVING_ADAPTER) \
	$(DSV41_FLASH_TP16_SERVING_ADAPTER) \
	$(QWEN38_27B_BF16_TP16_SERVING_ADAPTER) \
	$(QWEN38_MAX_TP16_SERVING_ADAPTER) \
	$(QWEN38_FLASH_TP16_SERVING_ADAPTER) \
	$(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER) \
	$(GEMMA4_31B_TP16_SERVING_ADAPTER) \
	$(GEMMA4_26B_TP16_SERVING_ADAPTER) \
	$(LING3_FLASH_TP16_SERVING_ADAPTER) \
	$(LING3_FIN_TP16_SERVING_ADAPTER) \
	$(LING31_FLASH_TP16_SERVING_ADAPTER) \
	$(LING32_AIR_TP16_SERVING_ADAPTER) \
	$(HY4_TP16_SERVING_ADAPTER) \
	$(HY4_FP8_TP16_SERVING_ADAPTER) \
	$(GLM53_FULL_TP16_SERVING_ADAPTER) \
	$(GLM53_FULL_BF16_TP16_SERVING_ADAPTER) \
	$(AXK2_TP16_SERVING_ADAPTER) \
	$(SOLAR_OPEN2_TP16_SERVING_ADAPTER) \
	$(MUSE_TP16_SERVING_ADAPTER) \
	$(GLM53_FLASH_TP16_SERVING_ADAPTER) \
	$(MOTIF3_TP16_SERVING_ADAPTER) \
	$(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER) \
	$(SAGE21_FLASH_TP16_SERVING_ADAPTER) \
	$(LAGUNA_TP16_SERVING_ADAPTER) \
	$(KEXAONE2_TP16_SERVING_ADAPTER) \
	$(MIMO26_FLASH_TP16_SERVING_ADAPTER) \
	$(MIMO26_PRO_TP16_SERVING_ADAPTER) \
	build/runner_capture_flags_cuda build/runner_verify_step_cuda build/stage_runner_sum_rule_cuda build/stage_runner_failed_dispatch_cuda build/stage_runner_single_gpu_cuda \
	build/test_gemma4_verify_frames build/test_ling_verify_frames build/test_qwen38_verify_frames build/test_qwen38_verify_frames_bf16 \
	build/test_glm52_verify_frames build/test_glm52_verify_frames_bf16 build/test_hy4_verify_frames build/test_mimo26_verify_frames build/test_four_family_tap_plan \
	build/dsv41_flash_decode_replay build/test_dsv41_flash_fused_exact build/k3_tp_context_cuda build/k3_index_exchange_cuda \
	build/libqwen38_27b_tp8_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp8_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp2_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp2_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libqwen38_27b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) \
	build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) build/libdsv41_flash_rows16_serving_adapter.$(SHARED_LIBRARY_EXT)

TOOL_NAMES := \
    sparkpipe_module_publish \
    sparkpipe_model_compile \
    sparkpipe_driver_inspect \
    sparkpipe_model_residentd \
    sparkpipe_model_batch \
    sparkpipe_model_api \
    sparkpipe_glm52_tokenize \
    sparkpipe_tokenize_prompt \
    sparkpipe_quant_arm \
    sparkpipe_nfc \
    sparkpipe_split \
    sparkpipe_tokenizer_benchmark \
    sparkpipe_release_manager \
    spark_model_kernel_characterize \
    spark_transport_characterize \
    spark_topology_characterize \
    spark_pmtu_characterize \
    sparkpipe_registrar \
    sparkpipe_weightd \
    sparkpipe_weightsd \
    sparkpipe_mesh_status \
    sparkpipe_draftd

TOOL_BINARIES := $(addprefix build/,$(TOOL_NAMES))

TEST_NAMES := \
	test_status \
	test_score_dump_keys \
    test_gemm_descriptor_cache \
    test_launch \
    test_arena \
    test_model_serving_adapter \
	test_model_resident_deployment \
    test_model_resident_ipc \
	test_model_resident_deadline \
	test_model_resident_adapter_budget \
	test_model_resident_session \
    test_model_pipeline_client \
    test_model_batch_engine_mock \
    test_model_batch_engine_mock_debug \
    test_model_pipeline_client_mock \
    test_tp_device_collective_mock \
    test_upload_ordering \
    test_tp_mesh_pipeline_boundaries \
    test_tp_chain_graph \
    test_pass_plan \
    test_tp_allreduce_fuzz \
    test_steploop_admission \
    test_model_api_text \
    test_system_loopback \
    test_child_guard \
    test_tokenizer_sidecar \
    test_pipeline_runtime \
    test_serving_fault_fuzz \
    test_kv_lane_fuzz \
    test_kv_shared_index \
    test_kv_page_cache_lru \
    test_model_resident_end_to_end \
    test_model_resident_reconnect \
	    test_json \
	    test_quant_arm \
	    test_hidden_transport \
	    test_hidden_transport_rdma_control \
	    test_draft_bridge \
	    test_draft_server \
	    test_tap_stream_reader \
    test_row_layout_round_span \
    test_fabric_topology \
    test_release \
    test_serving_cache_admission \
    test_kda_reference \
    test_gdn_reference \
    test_numerical_metrics \
    test_kv_cache \
    test_kv_state_retention \
    test_kv_snapshot \
    test_huge_pages \
    test_kv_page_layout \
	test_k3_kv_cache \
	test_k3_llm_defines \
	test_k3_run_equivalence \
	test_k3_attach_contract \
	test_k3_pool_sizing \
	test_k3_pack_bind \
	test_k3_serving_adapter \
	test_kv_model_table \
    test_gemm_tile_k_fallback \
    test_serial_tp_replay \
    test_rope_plan \
    test_glm52_stagepack \
    test_tokenizer \
    test_model_description \
    test_stage_module_claims \
    test_weightd \
    test_weightd_lease \
    test_weightd_pool_bytes \
    test_weightd_working_set \
    test_weightd_held_pack \
    test_draftd_engine \
    test_weightd_lease_sets \
    test_weightd_dense_manifest \
    test_weightd_churn \
    test_weightd_expert_stress \
    test_glm5_next_index_cp_math \
    test_weightd_worker \
    test_weightd_direct \
    test_weightd_fd_frames \
    test_weightd_attach \
    test_weightd_receipt \
    test_weightd_expert \
    test_weightd_map \
    test_expert_working_set \
    test_weightd_mesh_mock \
    test_weight_stream_links \
    test_module_library \
    test_speculation_lookup_draft \
    test_weightd_pacer \
    test_speculation_frame \
    test_speculation_tree_frame \
    test_topk_exact_plan \
    test_driver_compiler \
    test_orchestrator \
    test_tensor_map_geometry \
    test_tensor_map_encode \
    test_kv_geometry \
    test_mma_fragment_mapping \
    test_weight_codec \
    test_stage_kv_layout_digest \
    test_stage_kv_binding \
    test_stage_kv_pool_resize \
    test_k3_kv_binding \
    test_dsv41_flash_pack_directory \
    test_named_pack_bind \
    test_row_file

ifneq ($(UNAME_S),Darwin)
TEST_NAMES += test_stage_kv_shared_prefix
TEST_NAMES += test_device_contract test_device_instance test_device_shared_memory
endif
TEST_NAMES += test_device_serving_runner
TEST_NAMES += test_device_nvrm test_nvrm_cubin test_nvrm_qmd test_nvrm_submit test_nvrm_open_order test_nvrm_register test_nvrm_gpu_front test_nvrm_wait test_nvrm_fault

TEST_BINARIES := $(addprefix build/,$(TEST_NAMES))
SHELL_TESTS := \
	tests/fuzz_system_loopback.sh \
	tests/test_deploy_restart_scope.sh
PYTHON_TESTS := \
	tests/test_telemetry_auxiliary.py \
	tests/test_telemetry_stop.py \
	tests/test_telemetry_fleet.py \
	tests/test_telemetry_dashboard.py \
	tests/test_telemetry_alert.py \
	tests/test_stray_fixture_processes.py \
	tests/test_fixture_reaping.py \
	tests/test_child_guard_inherited_signals.py \
	tests/test_kv_binding_async_source.py \
	tests/test_kv_snapshot_law.py \
	tests/test_ab_stats.py \
	tests/test_metal_stage_run_inputs.py \
	tests/test_qwen38_pack_geometry.py \
	tests/test_dsv41_flash_tp16_pack_indexer.py \
	tests/test_metal_gate_summary.py \
	tests/test_reference_device_error.py \
	tests/test_reference_flash.py \
	tests/test_ab_verdict.py \
	tests/test_ab_api_score.py \
	tests/test_long_prompt_suite.py \
	tests/test_ds4_eval92_order.py \
	tests/test_ab_arm.py \
	tests/test_ab_receipt.py \
	tests/test_ab_suite_compare.py \
	tests/test_ab_corpus.py \
	tests/test_ab_dry_run.py \
	tests/test_pack_spine_sha.py \
	tests/test_pack_resume_journal.py \
	tests/test_glm5_next_compsec17.py \
	tests/test_compsec17.py \
	tests/test_ling_compsec17.py \
	tests/test_weightd_supervised.py \
	tests/test_weightd_supervision.py \
	tests/test_fleet_agent_doctor.py \
	tests/test_fleet_agent_mesh_exchange.py \
	tests/test_fleet_agent_boot_breaker.py \
	tests/test_roce_qos_contract.py \
	tests/test_fleet_agent_multi_root.py \
	tests/test_fleet_agent_compaction.py \
	tests/test_ab_fleet.py \
	tests/test_ab_campaign_plans.py \
	tests/test_spark_queue.py \
	tests/test_sparkcp.py \
	tests/test_multi_dev_orchestrate.py \
	tests/test_gemma4_smoke_manifest.py \
	tests/test_ling_contract_freeze.py \
	tests/test_laguna_reference_fixture.py \
	tests/test_kexaone2_reference_batch.py \
	tests/test_api_stress.py \
	tests/test_agent_turn_bench.py \
	tests/test_turn_floor.py \
	tests/test_turn_floor_fleet.py \
	tests/test_rais_score.py \
	tests/test_code_size.py \
	tests/test_complexity_ceiling.py \
	tests/test_config_coverage.py \
	tests/test_cuda_performance_contracts.py \
	tests/test_device_neutral.py \
	tests/test_device_property_bits.py \
	tests/test_bulk_copy_forms.py \
	tests/test_launch_path.py \
	tests/test_gpu_api.py \
	tests/test_upload_ordering_sites.py \
	tests/test_device_contract_cuda.py \
	tests/test_device_shared_memory_cuda.py \
	tests/test_device_capture_cuda.py \
	tests/test_tensor_map_build_cuda.py \
	tests/test_device_contract_metal.py \
	tests/test_metal_kernels.py \
	tests/test_metal_bf16_convert.py \
	tests/test_dry_law.py \
	tests/test_no_symlinks.py \
	tests/test_name_lengths.py \
	tests/test_ci_lanes.py \
	tests/test_no_weight_links.py \
	tests/test_device_stage_tables.py \
	tests/test_geometry_required_switches.py \
	tests/test_graph_ignores_gather.py \
	tests/test_family_defines_single_source.py \
	tests/test_no_source_comments.py \
	tests/test_ci_supply_chain.py \
	tests/test_cuda_gate_toolkit.py \
	tests/test_third_party_notices.py \
	tests/test_nvrm_headers.py \
	tests/test_device_flavours.py \
	tests/test_module_kernels.py \
	tests/test_staged_kernels_audit.py \
	tests/test_device_link_flags.py \
	tests/test_nvrm_fixtures.py \
	tests/test_nvrm_kernel_manifest.py \
	tests/test_gpu_test_gate.py \
	tests/test_nvrm_gpu_gate.py \
	tests/test_nvrm_kernel_log.py \
	tests/test_nvrm_skl_overlay.py \
	tests/test_unicode_nfc.py \
	tests/test_tokenizer_unicode_split.py \
	tests/test_fleet_registrar.py \
	tests/test_expert_grouping.py \
	tests/test_ds4_parallel_pxe_rescue.py \
	tests/test_sparkpipe_fsck_health_automount.py \
	tests/test_gemm_k_alignment.py \
	tests/test_glm52_dspark_manifest.py \
	tests/test_glm52_dspark_trace_quality.py \
	tests/test_glm52_pack_fp8_source.py \
	tests/test_glm52_stage_pack.py \
	tests/test_glm52_validate_pack_mirror.py \
	tests/test_glm52_validate_pack_stage.py \
	tests/test_gqa_host.py \
	tests/test_grouped_moe_source_contracts.py \
	tests/test_hardware_topology.py \
	tests/test_hardware_assumption_bindings.py \
	tests/test_hardware_job_runner.py \
	tests/test_hardware_handoff_preflight.py \
	tests/test_hardware_policy_closure.py \
	tests/test_hardware_probe_coverage.py \
	tests/test_hardware_probe_source_contracts.py \
		tests/test_hardware_runner_configs.py \
		tests/test_hidden_transport_rdma_source.py \
		tests/test_spark_model_kernel_probe.py \
	tests/test_spark_transport_probe.py \
	tests/test_spark_topology_probe.py \
	tests/test_spark_pmtu_probe.py \
	tests/test_k3_checkpoint_contract.py \
	tests/test_k3_driver_contracts.py \
	tests/test_k3_device_combine.py \
	tests/test_k3_stage_ordering.py \
	tests/test_k3_head_rank_host.py \
	tests/test_k3_kv_geometry.py \
	tests/test_k3_layer_host.py \
	tests/test_k3_pack.py \
	tests/test_k3_pack_layout.py \
	tests/test_k3_pack_append.py \
	tests/test_k3_quant_recipe.py \
	tests/test_k3_shard.py \
	tests/test_k3_slice_host.py \
	tests/test_k3_kda_rank_heads.py \
	tests/test_k3_kda_row_order.py \
	tests/test_k3_smoke_experts.py \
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
	tests/test_hf_fetch_resume_paths.py \
	tests/test_kernel_frame_error_source.py \
	tests/test_ue8m0_encoder_oracle.py \
	tests/test_kernel_algorithms.py \
	tests/test_kernel_launches.py \
	tests/test_layer_dataflow.py \
	tests/test_layer_host.py \
	tests/test_layer_kinds.py \
	tests/test_measured_status.py \
	tests/test_memory_contracts.py \
	tests/test_generate_model_resident_deployment.py \
	tests/test_deployment_config_drift.py \
	tests/test_k3_deployment_config.py \
	tests/test_model_serving_architecture.py \
	tests/test_mla_absorption.py \
	tests/test_mla_host.py \
	tests/test_model_driver_contracts.py \
	tests/test_model_families.py \
	tests/test_must_work_targets.py \
	tests/test_nvme_kv_estimate.py \
	tests/test_package_manifest.py \
	tests/test_perf_estimate.py \
	tests/test_ptx_capability_gate.py \
	tests/test_python_syntax.py \
	tests/test_glm53full_compsec17.py \
	tests/test_ling_stagepack_resume.py \
	tests/test_mimo26_emit_order.py \
	tests/test_recipe_generation.py \
	tests/test_release_assemble.py \
	tests/test_release_agent.py \
	tests/test_rope_pairing.py \
	tests/test_router_host.py \
	tests/test_router_precision_contract.py \
	tests/test_situ_activation.py \
	tests/test_sources_exist.py \
	tests/test_doc_paths_exist.py \
	tests/test_unlinked_components.py \
	tests/test_staging_manifest.py \
	tests/test_status_truth.py \
	tests/test_site_app_audit.py \
	tests/test_site.py \
	tests/test_site_legal_audit.py \
	tests/test_site_marketing_audit.py \
	tests/test_pay.py \
	tests/test_market.py \
	tests/test_gateway_holder_cap.py \
	tests/test_gateway_capacity_check.py \
	tests/test_chat_controls.py \
	tests/test_weightd_manifest.py \
	tests/test_glm5_next_range_manifest.py \
	tests/test_glm5_next_routed_oracle.py \
	tests/test_glm52_experts_manifest.py \
	tests/test_weightd_lazy_pair.py \
	tests/test_weightd_cli_counts.py \
	tests/test_weightd_node_root.py \
	tests/test_generated_control_admission.py \
	tests/test_topk_exact_host.py \
	tests/test_glm5_next_graph_regime.py \
	tests/test_glm5_next_verify_regime.py \
	tests/test_spec_verify_bench.py \
	tests/test_spec_offline.py \
	tests/test_spec_bakeoff.py \
	tests/test_spec_bakeoff_corpus.py \
	tests/test_glm5_next_rows_kernels_host.py \
	tests/test_head_sampling_host.py \
	tests/test_skinny_grouped_host.py \
	tests/test_skinny_mxfp4_host.py \
	tests/test_skinny_scale_host.py \
	tests/test_release_rollout.py \
	tests/test_release_build.py \
	tests/test_hub_paths_on_workspace.py \
	tests/test_skinny_mxfp4_cuda.py \
	tests/test_kv_shard_host.py \
	tests/test_index_shard_host.py \
	tests/test_kv_shard_cuda.py \
	tests/test_gqa_shard_cuda.py \
	tests/test_expert_tail_reference.py \
	tests/test_tp_mesh_hardware_probe.py \
	tests/test_head_certified_cuda.py \
	tests/test_kv_snapshot_cuda.py \
	tests/test_latent_gather_prefill_cuda.py \
	tests/test_expanded_gather_prefill_cuda.py \
	tests/test_latent_shard_decode_cuda.py \
	tests/test_causal_conv_tiled_cuda.py \
	tests/test_glm5_next_hc_site_cuda.py \
	tests/test_poly_norm_diff_cuda.py \
	tests/test_glm5_next_pool_score_cuda.py \
	tests/test_latent_shard_sparse_cuda.py \
	tests/test_latent_shard_prefill_bits_cuda.py \
	tests/test_glm5_next_verify_cuda.py \
	tests/test_tree_slot_grain_adapters.py \
	tests/test_skinny_split.py \
	tests/test_skinny_cell_rows.py \
	tests/test_delta_rule_column_cuda.py \
	tests/test_expanded_mha_shard_cuda.py \
	tests/test_k3_streamed_moe_cuda.py \
	tests/test_k3_streamed_kda_cuda.py \
	tests/test_k3_streamed_slice_cuda.py \
	tests/test_k3_streamed_mla_cuda.py \
	tests/test_k3_streamed_kda_segments_cuda.py \
	tests/test_k3_streamed_kda_nodes_cuda.py \
	tests/test_k3_streamed_mla_nodes_cuda.py \
	tests/test_k3_shard_weights_cuda.py \
	tests/test_weight_stream_loopback.py \
	tests/test_pack_window_loopback.py \
	tests/test_index_shard_cuda.py \
	tests/test_index_score_slots_cuda.py \
	tests/test_latent_rope_heads_cuda.py \
	tests/test_latent_attention_kernel_cuda.py \
	tests/test_project_chain_cuda.py \
	tests/test_topk_warp_cuda.py \
	tests/test_topk_small_cuda.py \
	tests/test_route_nan_cuda.py \
	tests/test_bf16_convert_cuda.py \
	tests/test_rms_norm_cuda.py \
	tests/test_gpu_api_cuda.py \
	tests/test_quantise_rows_cuda.py \
	tests/test_index_select_bound_cuda.py \
	tests/test_index_score_tiles_cuda.py \
	tests/test_index_select_sampled_cuda.py \
	tests/test_index_score_fp8_cuda.py \
	tests/test_sklc.py \
	tests/test_skl2c.py \
	tests/test_moe_finalize_add_cuda.py \
	tests/test_mesh_copy_down_cuda.py \
	tests/test_k3_tp_context_cuda.py \
	tests/test_k3_index_exchange_cuda.py \
	tests/test_runner_capture_flags_cuda.py \
	tests/test_device_adopted_capture_cuda.py \
	tests/test_device_program_cuda.py \
	tests/test_stage_runner_sum_rule_cuda.py \
	tests/test_stage_runner_failed_dispatch_cuda.py \
	tests/test_stage_runner_single_gpu_cuda.py \
	tests/test_runner_verify_step_cuda.py \
	tests/test_glm_attach_kv_cuda.py \
	tests/test_glm_row_shard_host.py \
	tests/test_topk_exact_cuda.py \
	tests/test_sample_threads_cuda.py \
	tests/test_hyper_inject_cuda.py \
	tests/test_layer_norm_cuda.py \
	tests/test_hidden_transport_host_rdma_load.py \
	tests/test_skinny_dependent_cuda.py \
	tests/test_skinny_frame_rows_cuda.py \
	tests/test_grouped_experts_bands_cuda.py \
	tests/test_stream_gemm_cuda.py \
	tests/test_launch_refusals_cuda.py \
	tests/test_k3_oddrow_prefill_cuda.py \
	tests/test_tp_mesh_fast_b1_cuda.py \
	tests/test_k3_projection_shapes_cuda.py \
	tests/test_stream_k_tail_cuda.py \
	tests/test_arch_guards_cuda.py \
	tests/test_mx_gemm_cuda.py \
	tests/test_cell_mx_cuda.py \
	tests/test_shared_prefill_gemm.py \
	tests/test_attn_prefill_cuda.py \
	tests/test_attn_prefill_sparse_cuda.py \
	tests/test_score_merge.py \
	tests/test_score_export.py \
	tests/test_score_dump_cuda.py \
	tests/test_kernel_codegen_diff.py \
	tests/test_kernel_spill_audit.py \
	tests/test_stage_runner_link_rules.py \
	tests/test_host_codegen_diff.py \
	tests/test_timing_reports.py \
	tests/test_glm5_next_bench_wrap.py \
	tests/test_i27_session.py \
	tests/test_gx_gate.py \
	tests/test_gx_gate_driver.py \
	tests/test_release_rollout_gx.py \
	tests/test_qualification_bundle.py \
	tests/test_glm5_next_expert_pack_layout.py \
	tests/test_glm5_next_expert_shard_math.py \
	tests/test_glm5_next_pack_header_codec.py \
	tests/test_glm5_next_expert_graft.py \
	tests/test_exl3_expert_dequant.py \
	tests/test_glm5_next_pack_tp_all.py \
	tests/test_glm5_next_pack_tool_refusals.py \
	tests/test_glm5_next_nvfp4_spine_scale.py \
	tests/test_checkpoint_row_read.py \
	tests/test_glm5_next_pack_regions.py \
	tests/test_tp_mesh_cancel_lifetime.py \
	tests/test_clamped_up_gate.py \
	tests/test_kernel_math_bf16.py \
	tests/test_glm52_expert_graft.py \
	tests/test_glm52_spine_source_verify.py \
	tests/test_glm52_routed_parity.py \
	tests/test_glm5_next_wset_from_trace.py \
	tests/test_acc_parity_oracle.py \
	tests/test_ds4_spark_brickproof.py \
	tests/test_node_baseline_contract.py \
	tests/test_node_baseline_audit.py \
	tests/test_fleet_post_reboot.py \
	tests/test_fleet_ready_poll.py \
	tests/test_hosted_dependency_audit.py \
	tests/test_hosted_release_gate.py \
	tests/test_tailscale_join.py \
	tests/test_hosted_image.py \
	tests/test_hosted_disk_install.py \
	tests/test_dsv41_flash_geometry.py \
	tests/test_dsv41_flash_kernels.py \
	tests/test_dsv41_flash_moe_slices.py \
	tests/test_dsv41_official_harness.py \
	tests/test_dsv41_flash_layer.py \
	tests/test_dsv41_flash_landing.py \
	tests/test_dsv41_window_fold.py \
	tests/test_dsv41_exchange.py \
	tests/test_dsv41_shared_split.py \
	tests/test_dsv41_tap_paths.py \
	tests/test_dsv41_hc_mix.py \
	tests/test_dsv41_flash_fused_exact.py \
	tests/test_dsv41_rows16_moe_exact.py \
	tests/test_dsv41_tp4_verify_exact.py \
	tests/test_dsv41_prefill_opt.py \
	tests/test_skinny_rows.py \
	tests/test_dsv41_flash_layer0_anchor.py \
	tests/test_dsv41_flash_pack_contract.py \
	tests/test_dsv41_flash_rope_parity.py \
	tests/test_dsv41_flash_smoke_experts.py \
	tests/test_dsv41_flash_stagepack.py \
	tests/test_dsv41_flash_expert_placement.py \
	tests/test_dsv41_flash_engram_ranks.py \
	tests/test_stage_lane_dsv41_group.py \
	tests/test_gemma4_verify_existing.py \
	tests/test_gemma4_verify_frames.py \
	tests/test_ling_verify_frames.py \
	tests/test_qwen38_verify_frames.py \
	tests/test_glm52_verify_frames.py \
	tests/test_four_family_tap_plan.py \
	tests/test_hy4_verify_frames.py \
	tests/test_exact_grouped_experts.py \
	tests/test_exact_dense_rows.py \
	tests/test_mimo26_verify_frames.py \
	tests/test_glm52_pack_bf16_passthrough.py \
	tests/test_glm52_pack_nvfp4_passthrough.py \
	tests/test_glm53_contract.py \
	tests/test_draftd_mtp_g8.py \
	tests/test_glm53flash_mtp_reference.py \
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
	tests/test_open_webui_github_tool.py \
	tests/test_open_webui_models_opt_in.py \
	tests/test_model_swap_drain_quiet.py \
	tests/test_model_swap_force.py \
	tests/test_model_swap_deactivate.py \
	tests/test_model_swap_token.py \
	tests/test_swap_token_shell.py \
	tests/test_chat_frontend_switch_now.py \
	tests/test_chat_frontend_disconnect.py \
	tests/test_chat_frontend_piece_cache.py \
	tests/test_chat_frontend_classes.py \
	tests/test_litellm_queue_settings.py \
	tests/test_fleet_gateway.py \
	tests/test_ceph_canary.py \
	tests/test_open_webui_fleet_tool.py \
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
	tests/test_stage_lane_kv_labels.py \
	tests/test_stage_lane_stop.py \
	tests/test_stage_lane_setup.py \
	tests/test_stage_lane_dense_setup.py \
	tests/test_release_packs.py \
	tests/test_release_long_fill.py \
	tests/test_reasoning_effort_choice.py \
	tests/test_stage_lane_pack_identity.py \
	tests/test_glm53_flash_warm_identity.py \
	tests/test_lane_tools.py \
	tests/test_lane_direct_packs.py \
	tests/test_launchers_name_real_files.py \
	tests/test_node_pack_prune.py \
	tests/test_stage_lane_state_memory.py \
	tests/test_lane_records.py \
	tests/test_agent_task_eval.py \
	tests/test_agent_endpoint_stub.py \
	tests/test_chat_api_keys.py \
	tests/test_chat_frontend_object_and_channel_calls.py \
	tests/test_chat_frontend_messages.py \
	tests/test_chat_frontend_responses.py \
	tests/test_chat_frontend_client_fidelity.py \
	tests/test_count_tokens_check.py \
	tests/test_chat_frontend_fleet_api.py \
	tests/test_context_packs.py \
	tests/test_chat_frontend_interactive_first.py \
	tests/test_chat_replay_store.py \
	tests/test_draftd_kernels.py \
	tests/test_latent_block_drafter.py \
	tests/test_drafter_pack.py \
	tests/test_block_drafter_context.py \
	tests/test_tapstream_truncated.py \
	tests/test_block_draftd_latent.py \
	tests/test_dft3_tree_nodes.py \
	tests/test_block_draftd_retention.py \
	tests/test_block_draftd_reserve.py \
	tests/test_block_draftd_owner.py \
	tests/test_dspark_serving.py \
	tests/test_keyed_draft_capture.py \
	tests/test_draftd_mtp_kv.py \
	tests/test_k3_reshard_cells.py \
	tests/test_k3_reference_indexer.py \
	tests/test_k3_tp16_pack_indexer.py \
	tests/test_k3_streamed_mla_index_cuda.py \
	tests/test_laguna_reference_torch.py \
	tests/test_python_tests_registered.py \
	tests/test_spark_pack_common_extents.py \
	tests/test_spark_pack_core.py \
	tests/test_host_turn_bench.py \
	tests/test_draft_replay_server.py \
	tests/test_draftd.py \
	tests/test_roofline_meter.py \
	tests/test_tokenizer_text_prefix.py \
	tests/test_ling_verify_pack.py \
	tests/test_ling_reference_agreement.py \
	tests/test_mesh_lane_ladder_receipt.py \
	tests/test_mimo26_census.py \
	tests/test_mimo26_model_inputs.py \
	tests/test_mimo26_stagepack.py \
	tests/test_mimo26_stagepack_windows.py \
	tests/test_model_api_queue_lifetime.py \
	tests/test_model_api_accept.py \
	tests/test_model_api_cancel.py \
	tests/test_model_api_utf8.py \
	tests/test_no_python_in_production.py \
	tests/test_rtx5090_spec_node.py \
	tests/test_safetensors_subset.py \
	tests/test_serving_profile_derivation.py \
	tests/test_spark_ssh_failover.py \
	tests/test_spark_station.py \
	tests/test_spark_tiktoken_compile.py \
	tests/test_t1_reference_decoder.py \
	tests/test_t1_reference_dsa_cache.py \
	tests/test_t1_reference_dsv41.py \
	tests/test_t1_reference_engines.py \
	tests/test_t1_reference_glm53flash.py \
	tests/test_t1_reference_hy4.py \
	tests/test_t1_reference_k3.py \
	tests/test_t1_reference_mimo26.py \
	tests/test_t1_reference_minimax.py \
	tests/test_t1_reference_muse.py \
	tests/test_t1_reference_quarantine.py \
	tests/test_gen_geometry_header.py \
	tests/test_motif_schedule.py \
	tests/test_motif3_pack.py \
	tests/test_lane_run_log.py \
	tests/test_lane_streamed_prefill.py \
	tests/test_k3_dspark_drafter.py \
	tests/test_dspine_drafter.py \
	tests/test_hub_draftd_names.py \
	tests/test_spec_soak.py \
	tests/test_local_tokenizers.py \
	tests/test_no_build_defaults.py \
	tests/test_tp_cupti_trace_report.py \
	tests/test_dsv41_flash_decode_replay.py \
	tests/test_fused_kernels.py \
	tests/test_dependent_wait_audit.py \
	tests/test_weightd_map_fd_ownership.py \
	tests/test_weightd_mesh_source.py \
	tests/test_mesh_status_tool.py \
	tests/test_weightd_warm_family.py
PYTHON_TEST_BINARIES := build/test_tiktoken_compiled \
	build/host_turn_bench \
	build/logit_compare \
	build/test_child_guard_thread \
	build/weightd_lazy_consumer \
	build/sparkpipe_weightd \
	build/sparkpipe_mesh_status \
	build/sparkpipe_draftd \
	build/dsv41_flash_pack_synthesize \
	build/dsv41_flash_experts_manifest \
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
AXK2_DSPARK_DRAFTER_MODULE := build/modules/axk2_dspark_draft_stage.$(SHARED_LIBRARY_EXT)
DRAFTER_DEVICE_OBJECTS := $(patsubst %.c,build/obj/drafter/%.o,$(WEIGHTD_DEVICE_SOURCES_cuda))
DRAFTER_MODULES :=
DRAFTER_CUOBJDUMP ?= $(dir $(shell command -v $(NVCC) 2>/dev/null))cuobjdump
ifneq ($(CUDA_RUNTIME_HEADER),)
DRAFTER_MODULES := $(K31_DSPARK_DRAFTER_MODULE) $(DSV41_DSPARK_DRAFTER_MODULE) $(QWEN38_DSPINE_DRAFTER_MODULE) $(GLM53_DSPARK_DRAFTER_MODULE) $(QWEN38_MAX_DSPARK_DRAFTER_MODULE) $(KEXAONE2_DSPARK_DRAFTER_MODULE) $(GLM53_FLASH_DFLASH2_DRAFTER_MODULE) $(AXK2_DSPARK_DRAFTER_MODULE)
endif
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
.PHONY: all clean test tools drafter-modules hardware_tools hardware_cuda_tools hardware_handoff demo FORCE \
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
    build/sparkpipe_tokenizer_benchmark \
    build/test_hidden_transport \
    build/test_draft_bridge \
    build/test_tokenizer \
    build/test_tokenizer_sidecar \
    $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA)
GLM52_LINK_TARGETS := \
    $(filter build/sparkpipe_glm52_% build/test_glm52_%,$(TOOL_BINARIES) $(TEST_BINARIES)) \
    build/sparkpipe_glm52_batchplane_model \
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
HOSTED_RELEASE_ADAPTERS = $(sort $(foreach variable,$(filter-out %_METAL_SERVING_ADAPTER,$(filter %_SERVING_ADAPTER,$(.VARIABLES))),$($(variable))))
HOSTED_RELEASE_FILES ?= $(sort $(HOSTED_RELEASE_NODE_FILES) $(HOSTED_RELEASE_HUB_FILES) $(HOSTED_RELEASE_ADAPTERS) tools/fleet_node_agent.sh)
HOSTED_RELEASE_KERNELS = $(addsuffix .kernels,$(filter $(HOSTED_RELEASE_ADAPTERS),$(HOSTED_RELEASE_FILES)))
HOSTED_RELEASE_ROOT ?= build/hosted_release_root
HOSTED_RELEASE_GATE_FLAGS ?=
NVRM_SERVING_ADAPTER_SOURCES := $(AXK2_TP16_SERVING_ADAPTER) $(DSV41_FLASH_TP16_SERVING_ADAPTER) $(GEMMA4_31B_TP16_SERVING_ADAPTER) $(GLM53_FULL_BF16_TP16_SERVING_ADAPTER) $(GLM53_FULL_TP16_SERVING_ADAPTER) $(HY4_FP8_TP16_SERVING_ADAPTER) $(HY4_TP16_SERVING_ADAPTER) $(MIMO26_FLASH_TP16_SERVING_ADAPTER) $(MIMO26_PRO_TP16_SERVING_ADAPTER) $(MUSE_TP16_SERVING_ADAPTER) $(QWEN38_27B_BF16_TP16_SERVING_ADAPTER) $(QWEN38_27B_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_TP16_SERVING_ADAPTER) $(QWEN38_MAX_TP16_SERVING_ADAPTER) $(GEMMA4_26B_TP16_SERVING_ADAPTER) $(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER) $(GLM53_FLASH_TP16_SERVING_ADAPTER) $(K31_PRO_TP16_SERVING_ADAPTER) $(K3_TP16_SERVING_ADAPTER) $(KEXAONE2_TP16_SERVING_ADAPTER) $(LAGUNA_TP16_SERVING_ADAPTER) $(LING31_FLASH_TP16_SERVING_ADAPTER) $(LING32_AIR_TP16_SERVING_ADAPTER) $(LING3_FIN_TP16_SERVING_ADAPTER) $(LING3_FLASH_TP16_SERVING_ADAPTER) $(MOTIF3_TP16_SERVING_ADAPTER) $(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER) $(SAGE21_FLASH_TP16_SERVING_ADAPTER) $(SOLAR_OPEN2_TP16_SERVING_ADAPTER)
HOSTED_RELEASE_NVRM_FILES := build/sparkpipe_weightd build/weightd_warm build/weightdctl build/sparkpipe_model_residentd $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA) $(NVRM_SERVING_ADAPTER_SOURCES)
HOSTED_RELEASE_NVRM_LINKED := build/sparkpipe_model_residentd $(HIDDEN_TRANSPORT_SPARK_HOST_RDMA) $(NVRM_SERVING_ADAPTER_SOURCES)
HOSTED_RELEASE_SOURCE = $(if $(filter $(1) $(1:.kernels=),$(HOSTED_RELEASE_NVRM_FILES)),$(patsubst build/%,$(NVRM_BUILD_DIR)/%,$(1)),$(1))
DEVICE_NVRM_RUNTIME_FILES := $(DEVICE_NVRM_LIBRARY) $(DEVICE_TENSOR_MAP_IMAGE) $(DEVICE_KERNEL_DIR)/tensor_map_build.manifest $(DEVICE_PROGRAM_OPS_IMAGE) $(DEVICE_KERNEL_DIR)/program_ops.manifest
HOSTED_RELEASE_DEVICE_LIBRARIES = $(if $(filter $(HOSTED_RELEASE_NVRM_LINKED),$(HOSTED_RELEASE_FILES)),$(filter-out $(HOSTED_RELEASE_FILES),$(DEVICE_NVRM_RUNTIME_FILES)))
HOSTED_RELEASE_SOURCES = $(foreach file,$(HOSTED_RELEASE_FILES),$(call HOSTED_RELEASE_SOURCE,$(file))) $(HOSTED_RELEASE_DEVICE_LIBRARIES)
HOSTED_RELEASE_STAGED = $(foreach file,$(HOSTED_RELEASE_FILES) $(HOSTED_RELEASE_KERNELS),$(if $(filter $(file),$(call HOSTED_RELEASE_SOURCE,$(file))),$(file),$(call HOSTED_RELEASE_SOURCE,$(file))=$(file))) $(HOSTED_RELEASE_DEVICE_LIBRARIES)

.PHONY: hosted-release-gate
hosted-release-gate: $(HOSTED_RELEASE_SOURCES)
	python3 tools/hosted_release_gate.py check $(HOSTED_RELEASE_GATE_FLAGS) $(HOSTED_RELEASE_ROOT) --stage $(strip $(HOSTED_RELEASE_STAGED))

MODULE_KERNELS_FLAGS = --keep --keep-dir $@.kernels
ADAPTER_LIBRARIES = $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY)
ADAPTER_DEVICE_LINK = $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda
ADAPTER_NVCC_FLAGS =
define nvcc_module
rm -rf $@.kernels && mkdir -p $@.kernels && { $(NVCC) $(NVCCFLAGS)$(if $(ADAPTER_NVCC_FLAGS), $(ADAPTER_NVCC_FLAGS)) $(MODULE_KERNELS_FLAGS) $(1) -o $@ || { status=$$?; rm -rf $@ $@.kernels; exit $$status; }; } && { python3 -I tools/module_kernels.py --module $@ --nvcc $(NVCC) --flags="$(NVCCFLAGS)" --arch $(CUDA_ARCH) $(filter %.cu,$(1)) || { rm -f $@; exit 1; }; }
endef
SKL2_BUILD_DIR := build
SKL2_ALLREDUCE_POLICY_H := $(SKL2_BUILD_DIR)/skl2_allreduce_policy.h

$(SKL2_ALLREDUCE_POLICY_H): skl2/stdlib/allreduce.skl2 $(wildcard skl2/compiler/skl2c/*.py skl2/stdlib/*.skl2) | build
	python3 -I skl2/compiler/skl2c/skl2c.py --emit-policy-h $@ skl2/stdlib/allreduce.skl2

KERNEL_TEST_NVCC = $(NVCC) -std=c++17 $(NVCCFLAGS) -MMD -MP -MF $@.d -I. -Iinclude -Imodel-families/common/include
CUDA_HEADER_DEPS := $(SKL2_ALLREDUCE_POLICY_H) $(wildcard inference/kernels/*.cuh inference/kernels/*.h inference/kernels/formats/*.cuh inference/kernels/formats/*.h inference/kernels/fused/*.cuh \
	inference/runner/*.cuh inference/runner/*.h runtime/*.cuh runtime/*.h runtime/device/*.h runtime/device/cuda/*.h \
	model-families/common/include/sparkpipe/*.h model-families/common/include/sparkpipe/*.cuh \
	include/sparkpipe/*.h include/sparkpipe/family/*.h include/sparkpipe/family/*/*.h)
KERNEL_TEST_CUDA_LINK = -L$(CUDA_HOME)/lib64 -lcudart -lcuda

build:
	mkdir -p build

.PHONY: test-glm-head-offset

.PHONY: test-glm-mtp-join

.PHONY: test-glm-l2-prefetch

.PHONY: test-skinny-gemv

.PHONY: test-glm5-next-index-cp

build/test_glm5_next_index_cp_math: tests/test_glm5_next_index_cp_math.c model-families/glm5_next/include/sparkpipe/spark_glm5_next_index_cp.h | build
	$(CC) -I. -Iinclude -Imodel-families/glm5_next/include $(CFLAGS) $< -o $@

build/test_k3_tp16_expert_gemm: tests/test_k3_tp16_expert_gemm.cu runtime/gemm.cuh runtime/tensor_map.h inference/kernels/tile.cuh inference/kernels/gemm.cuh inference/kernels/tensor_map.cuh inference/kernels/formats/mxfp4.cuh $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@

.PHONY: test-k3-tp16-expert-gemm
test-k3-tp16-expert-gemm: build/test_k3_tp16_expert_gemm
	./build/test_k3_tp16_expert_gemm

build/test_k3_interleave_gemm: tests/test_k3_interleave_gemm.cu runtime/gemm.cuh inference/kernels/formats/mxfp4.cuh $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@

build/test_k3_swizzle_probe: tests/test_k3_swizzle_probe.cu runtime/gemm.cuh $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@

.PHONY: test-k3-probes
test-k3-probes: build/test_k3_interleave_gemm build/test_k3_swizzle_probe
	./build/test_k3_interleave_gemm
	./build/test_k3_swizzle_probe

.PHONY: test-glm5-next-kv-shard

.PHONY: test-glm5-next-rows-kernels

build/test_head_candidate_stage: tests/test_head_candidate_stage.cu inference/kernels/head.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-head-candidate-stage
test-head-candidate-stage: build/test_head_candidate_stage
	./build/test_head_candidate_stage --run

build/test_delta_rule_columns: tests/test_delta_rule_columns.cu inference/kernels/linear_attn.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-delta-rule-columns
test-delta-rule-columns: build/test_delta_rule_columns
	./build/test_delta_rule_columns --run

build/test_route_build_scan: tests/test_route_build_scan.cu inference/kernels/route.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-route-build-scan
test-route-build-scan: build/test_route_build_scan
	./build/test_route_build_scan --run

build/test_skinny_cell: tests/test_skinny_cell.cu inference/kernels/skinny.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-skinny-cell
test-skinny-cell: build/test_skinny_cell
	./build/test_skinny_cell --run

.PHONY: test-latent-attention-split-group

build/test_rms_norm_staged: tests/test_rms_norm_staged.cu inference/kernels/norm.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-rms-norm-staged
test-rms-norm-staged: build/test_rms_norm_staged
	./build/test_rms_norm_staged --run

build/test_causal_conv_streams: tests/test_causal_conv_streams.cu inference/kernels/linear_attn.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-causal-conv-streams
test-causal-conv-streams: build/test_causal_conv_streams
	./build/test_causal_conv_streams --run

build/test_skinny_dense_multi: tests/test_skinny_dense_multi.cu inference/kernels/skinny.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-skinny-dense-multi
test-skinny-dense-multi: build/test_skinny_dense_multi
	./build/test_skinny_dense_multi --run

build/test_skinny_rows_reference: tests/test_skinny_rows_reference.cu inference/kernels/skinny.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-skinny-rows-reference
test-skinny-rows-reference: build/test_skinny_rows_reference
	./build/test_skinny_rows_reference --run

build/test_skinny_split: tests/test_skinny_split.cu inference/kernels/skinny.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@; else echo "SKIP test_skinny_split (no nvcc on this host)"; fi
build/test_skinny_cell_rows: tests/test_skinny_cell_rows.cu inference/kernels/skinny.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@; else echo "SKIP test_skinny_cell_rows (no nvcc on this host)"; fi

build/test_skinny_grouped_reference: tests/test_skinny_grouped_reference.cu inference/kernels/skinny.cuh inference/kernels/route.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-skinny-grouped-reference
test-skinny-grouped-reference: build/test_skinny_grouped_reference
	./build/test_skinny_grouped_reference --run

build/test_expert_tail_reference: tests/test_expert_tail_reference.cu inference/kernels/moe_experts.cuh inference/kernels/skinny.cuh inference/kernels/gemm.cuh runtime/gemm.cuh runtime/launch.h inference/kernels/route.cuh | build
	$(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@

.PHONY: test-expert-tail-reference
test-expert-tail-reference: build/test_expert_tail_reference
	./build/test_expert_tail_reference --run

EXPERT_GEMM_BENCH_SHAPE := -DBENCH_EXPERTS=320u -DBENCH_TOP_K=8u -DBENCH_HIDDEN=4096u -DBENCH_INTER=80u

build/expert_gemm_bench: tools/expert_gemm_bench.cu inference/kernels/moe_experts.cuh inference/kernels/skinny.cuh inference/kernels/gemm.cuh inference/kernels/tile.cuh inference/kernels/tma.cuh runtime/gemm.cuh runtime/launch.h inference/kernels/route.cuh | build
	$(KERNEL_TEST_NVCC) $(EXPERT_GEMM_BENCH_SHAPE) $< $(KERNEL_TEST_CUDA_LINK) -o $@

WORKING_SET_NVCC = $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude

build/test_working_set_rollback: tests/test_working_set_rollback.cu runtime/spark_expert_working_set.c include/sparkpipe/spark_expert_working_set.h include/sparkpipe/spark_step_verdict.h inference/kernels/expert_cover.cuh inference/kernels/state_snapshot.cuh include/sparkpipe/spark_state_span.h | build
	$(WORKING_SET_NVCC) tests/test_working_set_rollback.cu runtime/spark_expert_working_set.c -L$(CUDA_HOME)/lib64 -lcudart -o $@

.PHONY: test-working-set-rollback
test-working-set-rollback: build/test_working_set_rollback
	./build/test_working_set_rollback

.PHONY: bench-glm5-next-batch

.PHONY: kernel-codegen-diff

build/test_modules:
	mkdir -p build/test_modules

NVRM_COMPILE_FLAGS := -DSPARKPIPE_DEVICE_NVRM $(DEVICE_NVRM_INCLUDE_FLAGS)
NVRM_RUNTIME_OBJECTS := $(patsubst %.c,$(NVRM_BUILD_DIR)/obj/%.o,$(RUNTIME_SOURCES))
NVRM_RUNTIME_LIBRARY := $(NVRM_BUILD_DIR)/libsparkpipe_runtime.a
NVRM_WEIGHTD_PROGRAMS := $(NVRM_BUILD_DIR)/sparkpipe_weightd $(NVRM_BUILD_DIR)/weightd_warm $(NVRM_BUILD_DIR)/weightdctl

$(NVRM_BUILD_DIR)/obj/%.o: %.c | build
	@mkdir -p $(@D) && $(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

$(NVRM_RUNTIME_LIBRARY): $(NVRM_RUNTIME_OBJECTS)
	@mkdir -p $(@D)
	rm -f $@ && $(AR) rcs $@ $^

$(NVRM_BUILD_DIR)/sparkpipe_weightd: node/weightd.c node/weightd_mesh.c $(DEVICE_NVRM_INPUTS) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -libverbs -lmlx5 -o $@

$(NVRM_BUILD_DIR)/weightd_warm: tools/weightd_warm.c $(DEVICE_NVRM_INPUTS) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

$(NVRM_BUILD_DIR)/weightdctl: tools/weightdctl.c $(DEVICE_NVRM_INPUTS) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

NVRM_FLAVOUR_GOALS += nvrm-weightd
.PHONY: nvrm-weightd
nvrm-weightd: $(NVRM_WEIGHTD_PROGRAMS)

build/test_nvrm_weightd_attach: tests/nvrm/weightd_attach.c $(DEVICE_NVRM_INPUTS) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) $(LDLIBS) -o $@

NVRM_MODEL_COMMON_OBJECTS := $(patsubst %.c,$(NVRM_BUILD_DIR)/obj/%.o,$(SPARKPIPE_MODEL_COMMON_SOURCES))
NVRM_MODEL_COMMON_LIBRARY := $(NVRM_BUILD_DIR)/libsparkpipe_model_common.a
NVRM_DEVICE_LINK := -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_FLAVOUR_RPATH)
NVRM_HIDDEN_TRANSPORT := $(patsubst build/%,$(NVRM_BUILD_DIR)/%,$(HIDDEN_TRANSPORT_SPARK_HOST_RDMA))
NVRM_NODE_PROGRAMS := $(NVRM_BUILD_DIR)/sparkpipe_model_residentd $(NVRM_HIDDEN_TRANSPORT)

$(NVRM_MODEL_COMMON_LIBRARY): $(NVRM_MODEL_COMMON_OBJECTS)
	@mkdir -p $(@D)
	rm -f $@ && $(AR) rcs $@ $^

$(NVRM_BUILD_DIR)/sparkpipe_model_residentd: node/model_residentd.c node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(NVRM_RUNTIME_LIBRARY) $(NVRM_MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(DEVICE_NVRM_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) node/model_residentd.c node/weightd_spawn.c $(NVRM_RUNTIME_LIBRARY) $(NVRM_MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(NVRM_DEVICE_LINK) -o $@

$(NVRM_HIDDEN_TRANSPORT): ring/transport/rdma.c ring/transport/rdma_control.c include/sparkpipe/spark_hidden_transport.h include/sparkpipe/spark_hidden_transport_rdma_control.h include/sparkpipe/spark_weightd.h $(NVRM_RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(DEVICE_NVRM_LIBRARY) | build
	@mkdir -p $(@D)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(NVRM_COMPILE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) ring/transport/rdma.c ring/transport/rdma_control.c $(NVRM_RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(NVRM_DEVICE_LINK) -libverbs -ldl -lpthread -o $@

NVRM_FLAVOUR_GOALS += nvrm-node
.PHONY: nvrm-node
nvrm-node: $(NVRM_WEIGHTD_PROGRAMS) $(NVRM_NODE_PROGRAMS)

NVRM_TWIN = $(patsubst build/%,$(NVRM_BUILD_DIR)/%,$(1))
NVRM_NVCC_DEVICE_LINK := -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm -Xlinker -rpath -Xlinker '$$ORIGIN/runtime_libs'
NVRM_SERVING_ADAPTERS := $(call NVRM_TWIN,$(NVRM_SERVING_ADAPTER_SOURCES) build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT))
$(NVRM_SERVING_ADAPTERS): ADAPTER_LIBRARIES = $(NVRM_RUNTIME_LIBRARY) $(NVRM_MODEL_COMMON_LIBRARY)
$(NVRM_SERVING_ADAPTERS): ADAPTER_DEVICE_LINK = $(NVRM_NVCC_DEVICE_LINK)
$(NVRM_SERVING_ADAPTERS): ADAPTER_NVCC_FLAGS = -cudart none -DSPARKPIPE_DEVICE_NVRM
$(NVRM_SERVING_ADAPTERS): $(NVRM_RUNTIME_LIBRARY) $(NVRM_MODEL_COMMON_LIBRARY) $(DEVICE_NVRM_LIBRARY)

NVRM_FLAVOUR_GOALS += nvrm-adapters
.PHONY: nvrm-adapters
nvrm-adapters: $(NVRM_SERVING_ADAPTERS)

build/obj/%.o: %.c | build
	@mkdir -p $(dir $@) && $(CC) $(SP_INCLUDE_FLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

$(CORE_LIBRARY): $(CORE_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(MODEL_COMMON_LIBRARY): $(MODEL_COMMON_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(TRANSPORT_LIBRARY): $(TRANSPORT_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(DEPLOYMENT_LIBRARY): $(DEPLOYMENT_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(GLM52_HOST_LIBRARY): $(GLM52_HOST_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(COMPILER_LIBRARY): $(COMPILER_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

$(RUNTIME_LIBRARY): $(RUNTIME_OBJECTS)
	$(AR) rcs $@.$$$$.tmp $^ && mv $@.$$$$.tmp $@

build/sparkpipe_module_publish: tools/sparkpipe_module_publish.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_model_compile: tools/sparkpipe_model_compile.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_driver_inspect: tools/sparkpipe_driver_inspect.c $(RUNTIME_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/spark_model_kernel_characterize: tools/hardware/spark_model_kernel_characterize.c include/sparkpipe/spark_hardware_kernel_probe.h
	@mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/spark_transport_characterize: tools/hardware/spark_transport_characterize.c include/sparkpipe/spark_hardware_transport_probe.h
	@mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/spark_topology_characterize: tools/hardware/spark_topology_characterize.c include/sparkpipe/spark_hardware_topology_probe.h
	@mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/spark_pmtu_characterize: tools/hardware/spark_pmtu_characterize.c tools/hardware/spark_probe_common.h
	@mkdir -p build
	$(CC) -Itools/hardware $(CFLAGS) $< $(LDFLAGS) -o $@

build/rdma_alltoall_probe: tools/hardware/rdma_alltoall_probe.c
	@mkdir -p build
	$(CC) $(CFLAGS) $< $(LDFLAGS) -libverbs -o $@

build/weight_stream_probe: tools/hardware/weight_stream_probe.c
	@mkdir -p build
	$(CC) $(CFLAGS) $< $(LDFLAGS) -libverbs -o $@

build/pack_window_check: tools/hardware/pack_window_check.c ring/transport/pack_window.c ring/transport/weight_stream.c include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_weight_stream.h
	@mkdir -p build
	$(CC) $(CFLAGS) -I. -Iinclude tools/hardware/pack_window_check.c ring/transport/pack_window.c ring/transport/weight_stream.c $(LDFLAGS) -libverbs -o $@

hardware_tools: build/spark_model_kernel_characterize build/spark_transport_characterize build/spark_topology_characterize build/spark_pmtu_characterize build/rdma_alltoall_probe build/weight_stream_probe build/pack_window_check

hardware_cuda_tools: $(CUDA_HEADER_DEPS)
	@if ! command -v $(NVCC) >/dev/null 2>&1; then \
		echo "hardware_cuda_tools skipped: nvcc unavailable"; \
	else \
		set -e; \
		mkdir -p build; \
		$(NVCC) -std=c++17 -O3 -arch=sm_121a -Xptxas=-v -Itools/hardware tools/hardware/spark_cuda_characterize.cu -o build/spark_cuda_characterize; \
		$(NVCC) -std=c++17 -O3 -arch=sm_121a -Xptxas=-v -Itools/hardware -Xcompiler=-pthread tools/hardware/spark_nvme_characterize.cu -o build/spark_nvme_characterize -lpthread; \
	fi

.PHONY: test-tp-f32-arithmetic-gpu
test-tp-f32-arithmetic-gpu: build/tp_f32_arithmetic
	./build/tp_f32_arithmetic

build/tp_mesh_hardware_daemon.o: tests/fixtures/tp_mesh_hardware_daemon.c tests/fixtures/tp_mesh_hardware_fixture.h node/weightd_mesh.c include/sparkpipe/spark_weightd.h | build
	$(CC) -std=c11 -D_GNU_SOURCE -Itools/mesh_probe_layout -O2 -ffunction-sections -fdata-sections $(MODEL_COMMON_INCLUDE_FLAGS) -c $< -o $@

build/tp_mesh_hardware_probe: tools/tp_mesh_hardware_probe.cu tests/fixtures/tp_mesh_hardware_fixture.h model-families/common/include/sparkpipe/spark_tp_mesh_kernels.cuh model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h build/tp_mesh_hardware_daemon.o $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 -Itools/mesh_probe_layout $(NVCCFLAGS) $(MODEL_COMMON_INCLUDE_FLAGS) -Xcompiler=-pthread $< build/tp_mesh_hardware_daemon.o -Xlinker --gc-sections -L$(CUDA_HOME)/lib64 -lcuda -libverbs -lmlx5 -o $@

build/tp_f32_arithmetic: tools/hardware/tp_f32_arithmetic.cu inference/kernels/tp_reduce.cuh inference/kernels/dtype.cuh $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. $< -o $@

build/mesh_round_bench: tools/mesh_round_bench.cu $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(RUNTIME_LIBRARY) $(DEVICE_CUDA_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) $(MODEL_COMMON_INCLUDE_FLAGS) -Xcompiler=-pthread $(filter-out $(CUDA_HEADER_DEPS) $(DEVICE_CUDA_LIBRARY),$^) $(DEVICE_CUDA_NVCC_LINK) -L$(CUDA_HOME)/lib64 -lcuda -ldl -lcudart -o $@

$(call NVRM_TWIN,build/mesh_round_bench): tools/mesh_round_bench.cu $(NVRM_MODEL_COMMON_LIBRARY) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) $(DEVICE_NVRM_LIBRARY) | build
	@mkdir -p $(dir $@)
	$(call nvcc_module,-std=c++17 -cudart none -DSPARKPIPE_DEVICE_NVRM $(MODEL_COMMON_INCLUDE_FLAGS) -Xcompiler=-pthread $< $(NVRM_MODEL_COMMON_LIBRARY) $(NVRM_RUNTIME_LIBRARY) $(CORE_LIBRARY) $(NVRM_NVCC_DEVICE_LINK) -ldl)

hardware_handoff: hardware_tools
	python3 tests/test_hardware_probe_coverage.py
	python3 tests/test_hardware_assumption_bindings.py
	python3 tests/test_hardware_policy_closure.py
	python3 tests/test_hardware_job_runner.py
	python3 tests/test_hardware_handoff_preflight.py
	python3 tests/test_hardware_runner_configs.py
	python3 tests/test_hardware_probe_source_contracts.py
	python3 tests/test_spark_model_kernel_probe.py
	python3 tests/test_spark_transport_probe.py
	python3 tests/test_spark_topology_probe.py
	python3 tests/test_spark_pmtu_probe.py

build/test_kv_page_layout: tests/test_kv_page_layout.c include/sparkpipe/spark_kv_page_store.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_kda_reference: tests/test_kda_reference.c include/sparkpipe/spark_kda_reference.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@

build/test_gdn_reference: model-families/common/validation/spark_gdn_reference.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

build/test_numerical_metrics: tests/test_numerical_metrics.c include/sparkpipe/spark_numerical_metrics.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

build/test_kv_cache: tests/test_kv_cache.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_kv_state_retention: tests/test_kv_state_retention.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_huge_pages: tests/test_huge_pages.c include/sparkpipe/spark_huge_pages.h | build
	$(CC) $(CFLAGS) -Iinclude $< $(LDFLAGS) -o $@

build/test_kv_snapshot: tests/test_kv_snapshot.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_snapshot_cuda: tests/test_kv_snapshot_cuda.c tests/test_kv_snapshot_cuda_kernels.cu $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -c tests/test_kv_snapshot_cuda_kernels.cu -o build/test_kv_snapshot_cuda_kernels.o
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) tests/test_kv_snapshot_cuda.c build/test_kv_snapshot_cuda_kernels.o $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -L$(CUDA_HOME)/lib64 -lcudart -lstdc++ -o $@

.PHONY: test-kv-snapshot-cuda
test-kv-snapshot-cuda: build/test_kv_snapshot_cuda
	./build/test_kv_snapshot_cuda $(CURDIR)/build

.PHONY: hosted-disk-dryrun
hosted-disk-dryrun:
	@[ -n "$(IMAGE)" ] && [ -n "$(DIR)" ] || { echo "usage: sudo make hosted-disk-dryrun IMAGE=BUILD_DIR DIR=NEW_DIR" >&2; exit 2; }
	bash tools/hosted_image/dryrun_install_disk.sh --image "$(IMAGE)" --dir "$(DIR)"

build/test_k3_kv_cache: tests/test_k3_kv_cache.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) -Imodel-families/k3/include $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_llm_defines: tests/test_k3_llm_defines.c model-families/k3/source/config.h model-families/k3/source/generated_config.h model-families/k3/include/sparkpipe/spark_k3_llm_defines.h | build
	$(CC) -I. -Iinclude -Imodel-families/k3/include $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

HOST_CUDA_CXX := $(shell for v in 20 19 18 17 16 15 14 13 12 11; do command -v g++-$$v >/dev/null 2>&1 && echo g++-$$v && break; done)
ifeq ($(strip $(HOST_CUDA_CXX)),)
HOST_CUDA_CXX := g++
endif

build/test_k3_attach_contract: tests/test_k3_attach_contract.c include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_status.h $(K3_TP16_SERVING_ADAPTER) | build
	@if [ -f "$(K3_TP16_SERVING_ADAPTER)" ]; then $(CC) $(CPPFLAGS) -I. -Iinclude -Imodules/k3_resident_decode_stage/include -DTEST_K3_SERVING_ADAPTER_PATH=\"$(K3_TP16_SERVING_ADAPTER)\" $(CFLAGS) $< $(LDFLAGS) -ldl -o $@; else echo "SKIP $@ ($(K3_TP16_SERVING_ADAPTER) not built on this host; spark-gated test)"; fi

build/test_k3_pool_sizing: tests/test_k3_pool_sizing.c model-families/k3/include/sparkpipe/spark_k3_pool_sizing.h model-families/k3/include/sparkpipe/spark_k3_llm_defines.h | build
	$(CC) -I. -Iinclude -Imodel-families/k3/include -Imodules/k3_resident_decode_stage/include $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

K3_PACK_BIND_SOURCES := runtime/named_pack.c model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c

build/test_k3_pack_bind: tests/test_k3_pack_bind.c $(K3_PACK_BIND_SOURCES) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/k3/include -Imodules/k3_resident_decode_stage/include $(CFLAGS) $< $(K3_PACK_BIND_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_k3_serving_adapter: tests/test_k3_serving_adapter.c tests/test_k3_runner_stub.h modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c include/sparkpipe/spark_stage_serving_adapter.h modules/k3_resident_decode_stage/configs/model_resident.json $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests/cuda_stub -Imodules/k3_resident_decode_stage/include $(CFLAGS) -Wno-unused-function -DSPARK_K3_SERVING_INDEXER=0 $< $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_k3_kv_binding: tests/test_k3_kv_binding.c tests/test_k3_runner_stub.h tests/test_weightd_kv_server.h modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c include/sparkpipe/spark_stage_serving_adapter.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -Itests/cuda_stub -Imodules/k3_resident_decode_stage/include $(CFLAGS) -Wno-unused-function -DSPARK_K3_SERVING_INDEXER=0 $< $(DEVICE_CUDA_STUB_TEST_SOURCES) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_k3_run_equivalence: tests/host_cuda/k3_run_equivalence.cu tests/host_cuda/lm_host_cuda.cuh inference/kernels/linear_attn.cuh inference/kernels/norm.cuh inference/kernels/dtype.cuh
	$(HOST_CUDA_CXX) -std=c++17 -O0 -Itests/host_cuda/shim -I. -Itests/host_cuda -Imodel-families/common/include -Iinclude -x c++ $< -o $@

build/test_kv_model_table: tests/test_kv_model_table.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/sparkpipe_glm52_batchplane_model: tests/studies/sparkpipe_glm52_batchplane_model.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -lm -o $@

build/sparkpipe_glm52_tokenize: tools/sparkpipe_glm52_tokenize.c $(GLM52_HOST_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(GLM52_INCLUDE_FLAGS) $(CFLAGS) $< $(GLM52_HOST_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_tokenize_prompt: tools/sparkpipe_tokenize_prompt.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_quant_arm: tools/sparkpipe_quant_arm.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_nfc: tools/sparkpipe_nfc.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_split: tools/sparkpipe_split.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_tokenizer_benchmark: tools/sparkpipe_tokenizer_benchmark.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_release_manager: deployment/tools/sparkpipe_release_manager.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_model_residentd: node/model_residentd.c node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) node/model_residentd.c node/weightd_spawn.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/sparkpipe_model_batch: node/model_batch.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) node/model_batch.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/debug/sparkpipe_model_batch: node/model_batch.c runtime/model_batch_engine.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	@mkdir -p $(dir $@)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) -DDEBUG node/model_batch.c runtime/model_batch_engine.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_registrar: tools/sparkpipe_registrar.c | build
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE tools/sparkpipe_registrar.c $(LDFLAGS) -o $@

build/sparkpipe_model_api: node/model_api.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) node/model_api.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

$(HIDDEN_TRANSPORT_SPARK_HOST_RDMA): ring/transport/rdma.c ring/transport/rdma_control.c include/sparkpipe/spark_hidden_transport.h include/sparkpipe/spark_hidden_transport_rdma_control.h include/sparkpipe/spark_weightd.h $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(DEVICE_FLAVOUR_LIBRARY)
	@if [ ! -f "/usr/include/infiniband/verbs.h" ]; then \
		echo "hidden_transport_spark_host_rdma_verbs failed: libibverbs headers unavailable" >&2; exit 1; \
	else \
		$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) ring/transport/rdma.c ring/transport/rdma_control.c $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(DEVICE_FLAVOUR_LINK) -libverbs -ldl -lpthread -o $@; \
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

build/test_modules/module_affine.a: build/test_modules/module_affine_entry.o build/test_modules/module_affine_helper.o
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

build/host_turn_bench: tests/host_turn_bench.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/sparkpipe_model_residentd $(HOST_TURN_BENCH_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) -DHOST_TURN_BENCH_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DHOST_TURN_BENCH_ADAPTER_PATH=\"$(HOST_TURN_BENCH_ADAPTER_MODULE)\" -DHOST_TURN_BENCH_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/host_turn_bench.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_VALIDATOR): tests/fixtures/module_validator.c | build
	$(CC) $(CFLAGS) $< -o $@

$(TEST_VALIDATOR_CHANGED): tests/fixtures/module_validator.c | build
	$(CC) $(CFLAGS) -DSPARK_TEST_MODULE_VALIDATOR_IDENTITY=1u $< -o $@

build/test_arena: tests/test_arena.c runtime/arena.h
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_arena.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_status: tests/test_status.c $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_status.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_score_dump_keys: tests/test_score_dump_keys.c src/spark_score_dump.c include/sparkpipe/spark_score_dump.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_score_dump_keys.c src/spark_score_dump.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_serving_cache_admission: tests/test_serving_cache_admission.c include/sparkpipe/spark_serving_cache_admission.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_serving_adapter: tests/test_model_serving_adapter.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(TEST_MODEL_SERVING_ADAPTER_MODULE)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_MODULE_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" $(CFLAGS) tests/test_model_serving_adapter.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/probe_adapter: tools/devcycle/probe_adapter.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_deployment: tests/test_model_resident_deployment.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_model_resident_deployment.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_ipc: tests/test_model_resident_ipc.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_model_resident_ipc.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_deadline: tests/test_model_resident_deadline.c node/model_residentd.c node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_deadline.c node/weightd_spawn.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_model_resident_adapter_budget: tests/test_model_resident_adapter_budget.c node/model_residentd.c node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_adapter_budget.c node/weightd_spawn.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

$(DEVICE_HOST_LIBRARY): $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_HOST_SOURCES) $(LDLIBS) -o $@

$(DEVICE_CUDA_LIBRARY): $(DEVICE_CORE_SOURCES) runtime/device/cuda/device_cuda.c $(DEVICE_HEADERS) | build
	@mkdir -p $(dir $@)
	@if [ -f "$(CUDA_HOME)/include/cuda_runtime.h" ]; then $(CC) $(CORE_INCLUDE_FLAGS) -I$(CUDA_HOME)/include $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_CORE_SOURCES) runtime/device/cuda/device_cuda.c -L$(CUDA_HOME)/lib64 -lcudart $(LDLIBS) -o $@; else echo "SKIP $(notdir $@) (no CUDA runtime headers on this host)"; fi
$(STAGE_RUNNER_BINARIES): $(DEVICE_CUDA_LIBRARY)

build/test_tensor_map_build_cuda: tests/cuda/tensor_map_build_cuda.cu runtime/device/nvrm/tensor_map_build.cuh runtime/gemm.cuh runtime/tensor_map.h $(DEVICE_CUDA_LIBRARY) | build
	@if [ -f "$(DEVICE_CUDA_LIBRARY)" ] && command -v $(NVCC) > /dev/null; then $(NVCC) -std=c++17 $(NVCCFLAGS) --cudart shared $(CORE_INCLUDE_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda -Xlinker -rpath -Xlinker '$$ORIGIN/runtime_libs' -L$(CUDA_HOME)/lib64 -lcuda -o $@; else echo "SKIP test_tensor_map_build_cuda (no CUDA toolkit)"; fi

build/test_device_capture_cuda: tests/cuda/device_capture_cuda.cu $(DEVICE_CUDA_LIBRARY) | build
	@if [ -f "$(DEVICE_CUDA_LIBRARY)" ] && command -v $(NVCC) > /dev/null; then $(NVCC) $(NVCCFLAGS) --cudart shared $(CORE_INCLUDE_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda -Xlinker -rpath -Xlinker '$$ORIGIN/runtime_libs' -o $@; else echo "SKIP test_device_capture_cuda (no CUDA toolkit)"; fi

build/test_device_contract_cuda: tests/test_device_contract.c $(DEVICE_CUDA_LIBRARY) | build
	@if [ -f "$(DEVICE_CUDA_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(METAL_TEST_KERNEL_LIBRARY)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP test_device_contract_cuda (no CUDA device library)"; fi

build/test_device_shared_memory_cuda: tests/test_device_shared_memory.c $(DEVICE_CUDA_LIBRARY) | build
	@if [ -f "$(DEVICE_CUDA_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP test_device_shared_memory_cuda (no CUDA device library)"; fi

$(NVRM_RELEASE_STAMP): FORCE | build
	@if [ "$$(cat $@ 2>/dev/null)" != "$(NVRM_MODULE_RELEASE)" ]; then echo "$(NVRM_MODULE_RELEASE)" > $@; fi

$(DEVICE_NVRM_LIBRARY): $(DEVICE_NVRM_INPUTS) | build
	@mkdir -p $(dir $@)
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_NVRM_SOURCES) $(LDLIBS) -o $@

NVRM_FLAVOUR_GOALS += nvrm-device
.PHONY: nvrm-device nvrm-first-light test-nvrm
nvrm-device: $(DEVICE_NVRM_LIBRARY)

$(DEVICE_TENSOR_MAP_IMAGE): runtime/device/nvrm/tensor_map_build.cu runtime/device/nvrm/tensor_map_build.cuh include/sparkpipe/spark_device.h tools/nvrm_kernel_manifest.py | build
	@command -v $(NVCC) > /dev/null || { echo "FAIL $@ needs $(NVCC): the device layer builds tensor maps with this kernel"; exit 1; }
	@mkdir -p $(dir $@) build/tensor_map_build.keep
	$(NVCC) $(NVCCFLAGS) -cudart none $(CORE_INCLUDE_FLAGS) -Xptxas -v -keep -keep-dir build/tensor_map_build.keep -cubin $< -o $@ > build/tensor_map_build.ptxas.log 2>&1 || { cat build/tensor_map_build.ptxas.log; exit 1; }
	python3 -I tools/nvrm_kernel_manifest.py --cubin $@ --ptx build/tensor_map_build.keep/tensor_map_build.ptx --ptxas-log build/tensor_map_build.ptxas.log --nvcc $(NVCC) --flags "$(NVCCFLAGS)" --source $< --arch $(CUDA_ARCH) --output $(DEVICE_KERNEL_DIR)/tensor_map_build.manifest

$(DEVICE_PROGRAM_OPS_IMAGE): runtime/device/nvrm/program_ops.cu tools/nvrm_kernel_manifest.py | build
	@command -v $(NVCC) > /dev/null || { echo "FAIL $@ needs $(NVCC): nvrm programs run their copies and fills with these kernels"; exit 1; }
	@mkdir -p $(dir $@) build/program_ops.keep
	$(NVCC) $(NVCCFLAGS) -cudart none $(CORE_INCLUDE_FLAGS) -Xptxas -v -keep -keep-dir build/program_ops.keep -cubin $< -o $@ > build/program_ops.ptxas.log 2>&1 || { cat build/program_ops.ptxas.log; exit 1; }
	python3 -I tools/nvrm_kernel_manifest.py --cubin $@ --ptx build/program_ops.keep/program_ops.ptx --ptxas-log build/program_ops.ptxas.log --nvcc $(NVCC) --flags "$(NVCCFLAGS)" --source $< --arch $(CUDA_ARCH) --output $(DEVICE_KERNEL_DIR)/program_ops.manifest

NVRM_FLAVOUR_GOALS += nvrm-device-kernels
.PHONY: nvrm-device-kernels
nvrm-device-kernels: $(DEVICE_TENSOR_MAP_IMAGE) $(DEVICE_PROGRAM_OPS_IMAGE)

$(DEVICE_KERNEL_DIR)/tensor_map_build.manifest: $(DEVICE_TENSOR_MAP_IMAGE) ;
$(DEVICE_KERNEL_DIR)/program_ops.manifest: $(DEVICE_PROGRAM_OPS_IMAGE) ;

build/nvrm_first_light: tools/nvrm_first_light.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

NVRM_FLAVOUR_GOALS += nvrm-first-light
nvrm-first-light: build/nvrm_first_light

build/nvrm_first_light_static: tools/nvrm_first_light.c $(DEVICE_NVRM_INPUTS) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) -static $< $(DEVICE_NVRM_SOURCES) -pthread -o $@

NVRM_FLAVOUR_GOALS += nvrm-first-light-static
.PHONY: nvrm-first-light-static
nvrm-first-light-static: build/nvrm_first_light_static

build/nvrm_memory_bandwidth: tools/nvrm_memory_bandwidth.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_NVRM_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

NVRM_FLAVOUR_GOALS += nvrm-memory-bandwidth
.PHONY: nvrm-memory-bandwidth
nvrm-memory-bandwidth: build/nvrm_memory_bandwidth

build/device_transfers_nvrm: tools/device_transfers.c $(DEVICE_NVRM_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

NVRM_FLAVOUR_GOALS += nvrm-device-transfers
.PHONY: nvrm-device-transfers
nvrm-device-transfers: build/device_transfers_nvrm

build/device_transfers_cuda: tools/device_transfers.c $(DEVICE_CUDA_LIBRARY) | build
	@if [ -f "$(DEVICE_CUDA_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_cuda $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP device_transfers_cuda (no CUDA device library)"; fi

build/cuda_memory_bandwidth: tools/cuda_memory_bandwidth.cu tests/nvrm/fixture_kernels.cu tests/nvrm/fixture_kernels.h | build
	@if command -v $(NVCC) > /dev/null; then $(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@; else echo "SKIP cuda_memory_bandwidth (no CUDA toolkit)"; fi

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

NVRM_FLAVOUR_GOALS += nvrm-large-transfers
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

NVRM_HOSTED_HEADERS := runtime/device/nvrm/launch_nvrm.h runtime/device/nvrm/spark_gpu_nvrm.h include/sparkpipe/spark_gpu.h runtime/launch.h

define NVRM_HOSTED_MODULE
@command -v $(NVCC) > /dev/null || { echo "FAIL $@ needs $(NVCC): it compiles a module with nvcc -cudart none"; exit 1; }
mkdir -p $@.kernels $@.keep
$(NVCC) $(NVCCFLAGS) -cudart none -DSPARKPIPE_DEVICE_NVRM $(CORE_INCLUDE_FLAGS) -Xptxas -v -keep -keep-dir $@.keep -c $< -o $@.o > $@.ptxas.log 2>&1 || { cat $@.ptxas.log; exit 1; }
cp $@.keep/$(basename $(notdir $<)).cubin $@.kernels/$(basename $(notdir $<)).cubin
python3 -I tools/nvrm_kernel_manifest.py --cubin $@.kernels/$(basename $(notdir $<)).cubin --ptx $@.keep/$(basename $(notdir $<)).ptx --ptxas-log $@.ptxas.log --nvcc $(NVCC) --flags "$(NVCCFLAGS)" --source $< --arch $(CUDA_ARCH) --output $@.kernels/$(basename $(notdir $<)).manifest
$(CXX) $@.o -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_nvrm $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@
endef

build/test_nvrm_hosted_launch: tests/nvrm/hosted_launch.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)
build/test_nvrm_launch_arguments: tests/nvrm/launch_arguments.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)
build/nvrm_launch_single_eval: tests/nvrm/launch_single_eval.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)
build/cuda_launch_single_eval: tests/nvrm/launch_single_eval.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@
NVRM_FLAVOUR_GOALS += test-nvrm-launch
.PHONY: test-nvrm-launch
test-nvrm-launch: build/test_nvrm_launch_arguments
	./build/test_nvrm_launch_arguments
.PHONY: test-launch-single-eval
test-launch-single-eval: nvrm-gpu-present build/nvrm_launch_single_eval build/cuda_launch_single_eval
	./build/cuda_launch_single_eval && ./build/nvrm_launch_single_eval

build/nvrm_occupancy_ab: tests/nvrm/occupancy_ab.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_occupancy_ab: tests/nvrm/occupancy_ab.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@

NVRM_FLAVOUR_GOALS += nvrm-occupancy-ab
.PHONY: nvrm-occupancy-ab
nvrm-occupancy-ab: nvrm-gpu-present build/nvrm_occupancy_ab build/cuda_occupancy_ab
	@./build/cuda_occupancy_ab > build/occupancy_ab.cuda.txt && ./build/nvrm_occupancy_ab > build/occupancy_ab.nvrm.txt && \
		diff build/occupancy_ab.cuda.txt build/occupancy_ab.nvrm.txt && \
		echo "PASS occupancy over nvrm equals the CUDA flavour's on $$(grep -c '^occupancy' build/occupancy_ab.cuda.txt) cases"

build/nvrm_launch_latency: tests/nvrm/launch_latency.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_launch_latency: tests/nvrm/launch_latency.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@

NVRM_FLAVOUR_GOALS += nvrm-launch-latency
.PHONY: nvrm-launch-latency
nvrm-launch-latency: nvrm-gpu-present build/nvrm_launch_latency build/cuda_launch_latency
	@for pass in 1 2 3; do ./build/cuda_launch_latency cuda && ./build/nvrm_launch_latency nvrm; done

build/nvrm_step_chain: tests/nvrm/step_chain.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_step_chain: tests/nvrm/step_chain.cu $(DEVICE_CUDA_LIBRARY) | build
	$(NVCC) $(NVCCFLAGS) --cudart shared $(CORE_INCLUDE_FLAGS) $< $(LDFLAGS) -Xcompiler -pthread $(DEVICE_CUDA_NVCC_LINK) -o $@

build/nvrm_chain_gap: tests/nvrm/chain_gap.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_chain_gap: tests/nvrm/chain_gap.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@

NVRM_FLAVOUR_GOALS += nvrm-chain-gap
.PHONY: nvrm-chain-gap
nvrm-chain-gap: nvrm-gpu-present build/nvrm_chain_gap build/cuda_chain_gap
	@./build/cuda_chain_gap cuda && ./build/nvrm_chain_gap nvrm

NVRM_FLAVOUR_GOALS += nvrm-step-chain
.PHONY: nvrm-step-chain
nvrm-step-chain: nvrm-gpu-present build/nvrm_step_chain build/cuda_step_chain
	@./build/cuda_step_chain cuda && ./build/nvrm_step_chain nvrm

build/test_nvrm_program_steps: tests/nvrm/program_steps.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_program_steps: tests/nvrm/program_steps.cu $(DEVICE_CUDA_LIBRARY) | build
	$(NVCC) $(NVCCFLAGS) --cudart shared $(CORE_INCLUDE_FLAGS) $< $(LDFLAGS) -Xcompiler -pthread $(DEVICE_CUDA_NVCC_LINK) -o $@

NVRM_FLAVOUR_GOALS += nvrm-program-steps
.PHONY: nvrm-program-steps
nvrm-program-steps: nvrm-gpu-present build/test_nvrm_program_steps build/cuda_program_steps
	@./build/cuda_program_steps cuda > build/program_steps.cuda.txt; cuda=$$?; ./build/test_nvrm_program_steps nvrm > build/program_steps.nvrm.txt; nvrm=$$?; \
		cat build/program_steps.cuda.txt build/program_steps.nvrm.txt; [ $$cuda -eq 0 ] && [ $$nvrm -eq 0 ] && \
		grep '^digest' build/program_steps.cuda.txt > build/program_steps.cuda.digests && grep '^digest' build/program_steps.nvrm.txt > build/program_steps.nvrm.digests && \
		diff build/program_steps.cuda.digests build/program_steps.nvrm.digests && \
		echo "PASS nvrm-program-steps: a program run over nvrm writes the bytes the same program writes as a CUDA graph"

build/test_nvrm_shared_coherence: tests/nvrm/shared_coherence.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/test_nvrm_queue_channels: tests/nvrm/queue_channels.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

MESH_RECORDS_HEADERS := model-families/common/include/sparkpipe/spark_tp_mesh_kernels.cuh model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h
MESH_RECORDS_EXPECTED := MESH-ROUNDLOOP-TIMEOUT rank=0 phase=ship-ack want=4660 got=4608|MESH-ROUNDLOOP-TIMEOUT rank=0 hits=2|MESH-GUARD-POISON rank=0|MESH-GUARD-POISON rank=0 hits=2

build/test_nvrm_mesh_records: CORE_INCLUDE_FLAGS += -Imodel-families/common/include
build/test_nvrm_mesh_records: tests/nvrm/mesh_records.cu $(MESH_RECORDS_HEADERS) tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_mesh_records: tests/nvrm/mesh_records.cu $(MESH_RECORDS_HEADERS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include $< -o $@

NVRM_FLAVOUR_GOALS += nvrm-mesh-records
.PHONY: nvrm-mesh-records
nvrm-mesh-records: nvrm-gpu-present build/test_nvrm_mesh_records build/cuda_mesh_records
	@./build/cuda_mesh_records cuda > build/mesh_records.cuda.txt; cuda=$$?; ./build/test_nvrm_mesh_records nvrm > build/mesh_records.nvrm.txt; nvrm=$$?; \
	if [ $$cuda -ne 0 ] || [ $$nvrm -ne 0 ]; then echo "FAIL nvrm-mesh-records: the CUDA flavour exited $$cuda and the nvrm flavour $$nvrm"; exit 1; fi; \
	if [ "$$(tr '\n' '|' < build/mesh_records.cuda.txt)" != "$(MESH_RECORDS_EXPECTED)|" ]; then echo "FAIL nvrm-mesh-records: the CUDA flavour printed:"; cat build/mesh_records.cuda.txt; exit 1; fi; \
	if ! cmp -s build/mesh_records.cuda.txt build/mesh_records.nvrm.txt; then echo "FAIL nvrm-mesh-records: the flavours printed different records"; diff build/mesh_records.cuda.txt build/mesh_records.nvrm.txt; exit 1; fi; \
	echo "PASS nvrm-mesh-records: each record line once with its values, identical on both flavours"

build/test_nvrm_tensor_map_gemm: tests/nvrm/tensor_map_gemm.cu tests/nvrm/tensor_map_gemms.cuh runtime/gemm.cuh runtime/tensor_map.h tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) $(DEVICE_TENSOR_MAP_IMAGE) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_tensor_map_gemm: tests/nvrm/tensor_map_gemm.cu tests/nvrm/tensor_map_gemms.cuh runtime/gemm.cuh runtime/tensor_map.h | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -L$(CUDA_HOME)/lib64 -lcuda -o $@

NVRM_FLAVOUR_GOALS += nvrm-tensor-maps
.PHONY: nvrm-tensor-maps
nvrm-tensor-maps: nvrm-gpu-present build/test_nvrm_tensor_map_gemm build/cuda_tensor_map_gemm
	@./build/cuda_tensor_map_gemm cuda > build/tensor_map_gemm.cuda.txt; cuda=$$?; ./build/test_nvrm_tensor_map_gemm nvrm > build/tensor_map_gemm.nvrm.txt; nvrm=$$?; \
	if [ $$cuda -ne 0 ] || [ $$nvrm -ne 0 ]; then echo "FAIL nvrm-tensor-maps: the CUDA flavour exited $$cuda and the nvrm flavour $$nvrm"; exit 1; fi; \
	if ! cmp -s build/tensor_map_gemm.cuda.txt build/tensor_map_gemm.nvrm.txt; then echo "FAIL nvrm-tensor-maps: GEMM outputs differ between driver-encoded maps (CUDA flavour) and GPU-built maps (nvrm flavour)"; diff build/tensor_map_gemm.cuda.txt build/tensor_map_gemm.nvrm.txt | head -20; exit 1; fi; \
	echo "PASS nvrm-tensor-maps: $$(grep -c ' ok$$' build/tensor_map_gemm.nvrm.txt) GEMMs bit-identical between the flavours, $$(grep -c ' refused ' build/tensor_map_gemm.nvrm.txt) identical refusals"

build/test_nvrm_adapter_tensor_map_gemm: tests/nvrm/adapter_tensor_map_gemm.cu tests/nvrm/tensor_map_gemms.cuh runtime/gemm.cuh runtime/tensor_map.h tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) $(DEVICE_TENSOR_MAP_IMAGE) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_adapter_tensor_map_gemm: tests/nvrm/adapter_tensor_map_gemm.cu tests/nvrm/tensor_map_gemms.cuh runtime/gemm.cuh runtime/tensor_map.h | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -L$(CUDA_HOME)/lib64 -lcuda -o $@

NVRM_FLAVOUR_GOALS += nvrm-adapter-tensor-maps
.PHONY: nvrm-adapter-tensor-maps
nvrm-adapter-tensor-maps: nvrm-gpu-present build/test_nvrm_adapter_tensor_map_gemm build/cuda_adapter_tensor_map_gemm
	@./build/cuda_adapter_tensor_map_gemm cuda > build/adapter_tensor_map_gemm.cuda.txt; cuda=$$?; ./build/test_nvrm_adapter_tensor_map_gemm nvrm > build/adapter_tensor_map_gemm.nvrm.txt; nvrm=$$?; \
	if [ $$cuda -ne 0 ] || [ $$nvrm -ne 0 ]; then echo "FAIL nvrm-adapter-tensor-maps: the CUDA flavour exited $$cuda and the nvrm flavour $$nvrm"; exit 1; fi; \
	if grep -q ' refused ' build/adapter_tensor_map_gemm.cuda.txt build/adapter_tensor_map_gemm.nvrm.txt; then echo "FAIL nvrm-adapter-tensor-maps: a launcher refused an adapter shape"; grep -h ' refused ' build/adapter_tensor_map_gemm.cuda.txt | head -5; exit 1; fi; \
	if ! cmp -s build/adapter_tensor_map_gemm.cuda.txt build/adapter_tensor_map_gemm.nvrm.txt; then echo "FAIL nvrm-adapter-tensor-maps: GEMM outputs differ between driver-encoded maps (CUDA flavour) and GPU-built maps (nvrm flavour)"; diff build/adapter_tensor_map_gemm.cuda.txt build/adapter_tensor_map_gemm.nvrm.txt | head -20; exit 1; fi; \
	echo "PASS nvrm-adapter-tensor-maps: $$(grep -c ' ok$$' build/adapter_tensor_map_gemm.nvrm.txt) adapter GEMMs bit-identical between the flavours"

build/nvrm_cross_process_copy: tests/nvrm/cross_process_copy.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_cross_process_copy: tests/nvrm/cross_process_copy.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@

NVRM_FLAVOUR_GOALS += nvrm-cross-process-copy
.PHONY: nvrm-cross-process-copy
nvrm-cross-process-copy: nvrm-gpu-present build/nvrm_cross_process_copy build/cuda_cross_process_copy
	@./build/cuda_cross_process_copy cuda && ./build/nvrm_cross_process_copy nvrm

build/nvrm_fault_reports: tests/nvrm/fault_reports.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

NVRM_FLAVOUR_GOALS += nvrm-fault-reports
.PHONY: nvrm-fault-reports
nvrm-fault-reports: nvrm-gpu-present build/nvrm_fault_reports
	@set -e; status=0; for case in trap:13 address:31 stall:; do mode=$${case%%:*}; expected=$${case#*:}; \
		mark=$$(tools/nvrm_kernel_log.sh mark); echo "RUN fault $$mode"; ./build/nvrm_fault_reports $$mode || status=1; sleep 1; \
		logged=$$(tools/nvrm_kernel_log.sh xids $$mark | tr '\n' ' ' | sed 's/ *$$//'); \
		if [ "$$logged" != "$$expected" ]; then echo "FAIL fault $$mode logged Xid [$$logged], expected [$$expected]"; status=1; fi; \
		mark=$$(tools/nvrm_kernel_log.sh mark); echo "RUN a plain kernel after the $$mode fault"; ./build/nvrm_fault_reports plain || status=1; \
		tools/nvrm_kernel_log.sh check $$mark || status=1; done; exit $$status

build/test_nvrm_cluster_launch: tests/nvrm/cluster_launch.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_cluster_launch: tests/nvrm/cluster_launch.cu | build
	$(NVCC) $(NVCCFLAGS) $(CORE_INCLUDE_FLAGS) $< -o $@

build/test_nvrm_latch_segments: tests/nvrm/latch_segments.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

NVRM_FLAVOUR_GOALS += nvrm-latch-segments
.PHONY: nvrm-latch-segments
nvrm-latch-segments: nvrm-gpu-present build/test_nvrm_latch_segments
	@set -e; mark=$$(tools/nvrm_kernel_log.sh mark); status=0; \
	./build/test_nvrm_latch_segments chain 100000 1 || status=1; \
	./build/test_nvrm_latch_segments chain 100000 32 || status=1; \
	./build/test_nvrm_latch_segments chain-seconds 6 32 & chain=$$!; sleep 0.5; \
	./build/test_nvrm_latch_segments compete 5 1 || status=1; wait $$chain || status=1; \
	./build/test_nvrm_latch_segments chain 1000 32 5000 & chain=$$!; sleep 0.5; \
	./build/test_nvrm_latch_segments compete 2 165 || status=1; wait $$chain || status=1; \
	./build/test_nvrm_latch_segments program 100000 32 || status=1; \
	./build/test_nvrm_latch_segments trigger 200 20 || status=1; \
	./build/test_nvrm_latch_segments stale 200 20 || status=1; \
	./build/test_nvrm_latch_segments program 1024 32 5000 & chain=$$!; sleep 0.5; \
	./build/test_nvrm_latch_segments compete 2 165 || status=1; wait $$chain || status=1; \
	tools/nvrm_kernel_log.sh check $$mark || status=1; \
	if [ $$status -eq 0 ]; then echo "PASS nvrm-latch-segments: dependent chains run in segments of one and of 32 launches, a plain launch in a program never reads a line cached before its parent wrote it, \
a second process keeps running beside a 32-launch chain, and beside a chain of 5 ms kernels, eager or in a program, it waits at most one segment"; fi; exit $$status

NVRM_FLAVOUR_GOALS += nvrm-cluster-launch
.PHONY: nvrm-cluster-launch
nvrm-cluster-launch: nvrm-gpu-present build/test_nvrm_cluster_launch build/cuda_cluster_launch
	@./build/cuda_cluster_launch cuda > build/cluster_launch.cuda.txt; cuda=$$?; ./build/test_nvrm_cluster_launch nvrm > build/cluster_launch.nvrm.txt; nvrm=$$?; \
		cat build/cluster_launch.cuda.txt build/cluster_launch.nvrm.txt; [ $$cuda -eq 0 ] && [ $$nvrm -eq 0 ] && \
		grep '^digest' build/cluster_launch.cuda.txt > build/cluster_launch.cuda.digests && grep '^digest' build/cluster_launch.nvrm.txt > build/cluster_launch.nvrm.digests && \
		diff build/cluster_launch.cuda.digests build/cluster_launch.nvrm.digests && \
		echo "PASS cluster and dependent launches over nvrm write the CUDA flavour's bytes in $$(wc -l < build/cluster_launch.cuda.digests) cases"

build/test_nvrm_host_visibility: tests/nvrm/host_visibility.cu tools/nvrm_kernel_manifest.py $(NVRM_HOSTED_HEADERS) $(DEVICE_NVRM_LIBRARY) | build
	$(NVRM_HOSTED_MODULE)

build/cuda_host_visibility: tests/nvrm/host_visibility.cu $(DEVICE_CUDA_LIBRARY) | build
	$(NVCC) $(NVCCFLAGS) --cudart shared $(CORE_INCLUDE_FLAGS) $< $(LDFLAGS) -Xcompiler -pthread $(DEVICE_CUDA_NVCC_LINK) -o $@

NVRM_FLAVOUR_GOALS += nvrm-host-visibility
.PHONY: nvrm-host-visibility
nvrm-host-visibility: nvrm-gpu-present build/test_nvrm_host_visibility build/cuda_host_visibility
	@set -e; mark=$$(tools/nvrm_kernel_log.sh mark); status=0; \
	./build/cuda_host_visibility cuda || status=1; \
	./build/test_nvrm_host_visibility nvrm || status=1; \
	tools/nvrm_kernel_log.sh check $$mark || status=1; exit $$status

NVRM_GPU_TEST_BINARIES := build/test_nvrm_launch_dimensions build/test_nvrm_memory build/test_nvrm_queue_order build/test_device_contract_nvrm build/test_nvrm_module_state build/test_nvrm_register_gpu build/test_nvrm_hosted_launch build/test_nvrm_gpu_api build/test_device_shared_memory_nvrm build/test_nvrm_shared_coherence build/test_nvrm_queue_channels build/test_nvrm_cluster_launch build/test_nvrm_program_steps build/test_nvrm_large_transfers build/test_nvrm_weightd_attach build/test_nvrm_host_visibility
NVRM_CONTROL_DEVICE := /dev/nvidiactl

NVRM_FLAVOUR_GOALS += nvrm-gpu-present
.PHONY: test-nvrm-gpu nvrm-gpu-present
nvrm-gpu-present:
	@if [ ! -e $(NVRM_CONTROL_DEVICE) ]; then echo "FAIL test-nvrm-gpu: $(NVRM_CONTROL_DEVICE) is missing; the GPU gate runs only where the open kernel module is loaded"; exit 1; fi

NVRM_FLAVOUR_GOALS += test-nvrm-gpu
test-nvrm-gpu: nvrm-gpu-present $(NVRM_GPU_TEST_BINARIES) build/nvrm_first_light
	@set -e; mark=$$(tools/nvrm_kernel_log.sh mark); status=0; output=build/test-nvrm-gpu.output; \
	for test_binary in $(NVRM_GPU_TEST_BINARIES) build/nvrm_first_light; do echo "RUN $$test_binary"; \
		case $$test_binary in build/nvrm_first_light) arguments="--cubin $(NVRM_GPU_FIXTURE).cubin" ;; *) arguments="" ;; esac; \
		./$$test_binary $$arguments > $$output 2>&1 || status=1; cat $$output; \
		if grep -q '^SKIP' $$output; then echo "FAIL $$test_binary skipped part of the GPU gate"; status=1; fi; done; \
	tools/nvrm_kernel_log.sh check $$mark || status=1; exit $$status
NVRM_FLAVOUR_GOALS += test-nvrm
test-nvrm: $(NVRM_TEST_BINARIES)
	@set -e; for test_binary in $(NVRM_TEST_BINARIES); do echo "RUN $$test_binary"; ./$$test_binary; done

$(DEVICE_METAL_LIBRARY): $(DEVICE_CORE_SOURCES) runtime/device/metal/device_metal.m $(DEVICE_HEADERS) | build
	@mkdir -p $(dir $@)
	@if [ "$(UNAME_S)" = Darwin ] && xcrun --find metal >/dev/null 2>&1; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fobjc-arc -fPIC $(SHARED_LIBRARY_FLAGS) $(DEVICE_LIBRARY_NAME_FLAGS) $(DEVICE_CORE_SOURCES) runtime/device/metal/device_metal.m -framework Metal -framework Foundation -framework IOKit -framework CoreGraphics $(LDLIBS) -o $@; else echo "SKIP $(notdir $@) (no Metal toolchain on this host)"; fi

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
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(METAL_TEST_KERNEL_LIBRARY)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP test_device_contract_metal (no Metal device library)"; fi

DEVICE_OPS_SOURCES := inference/runner/device_ops.c inference/runner/device_indexer.c
DEVICE_OPS_HEADERS := inference/runner/device_ops.h inference/runner/device_indexer.h inference/kernels/metal/kernel_params.h

.PHONY: test-metal-kernels
test-metal-kernels: build/test_metal_kernels
	python3 tests/test_metal_kernels.py

build/metal_linear_bench: tools/metal_linear_bench.c $(DEVICE_OPS_SOURCES) $(DEVICE_OPS_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/metal_linear_bench.c $(DEVICE_OPS_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP metal_linear_bench (no Metal device or kernel library)"; fi

build/test_metal_kernels: tests/test_metal_kernels.c $(DEVICE_OPS_SOURCES) $(DEVICE_OPS_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_KERNEL_LIBRARY='"$(METAL_KERNEL_LIBRARY)"' tests/test_metal_kernels.c $(DEVICE_OPS_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lm -o $@; else echo "SKIP test_metal_kernels (no Metal device or kernel library)"; fi

DEVICE_RUNNER_SOURCES := inference/runner/device_stage_runner.c inference/runner/device_stage_model.c inference/runner/device_layers.c inference/runner/device_collective.c inference/runner/device_collective_tcp.c $(DEVICE_OPS_SOURCES) runtime/named_pack.c runtime/json.c runtime/filesystem.c src/spark_sha256.c
DEVICE_RUNNER_INCLUDE_FLAGS := -Imodel-families/common/include
DEVICE_RUNNER_HEADERS := inference/runner/device_stage_runner.h inference/runner/device_stage_model.h inference/runner/device_stage_cxx.h inference/runner/device_layers.h inference/runner/device_collective.h $(DEVICE_OPS_HEADERS) include/sparkpipe/spark_stage_runner_model.h model-families/common/include/sparkpipe/spark_rope_plan.h
DEVICE_SERVING_SOURCES := inference/runner/stage_serving_adapter.c inference/runner/device_serving_runner.c runtime/stage_kv_binding.c runtime/kv_device_copy.c \
	runtime/stage_module_claims.c runtime/model_serving_adapter.c runtime/spark_weightd_memory.c runtime/spark_weightd_absent.c \
	ring/transport/tp_device_collective_absent.c cache/kv_ledger.c cache/kv_snapshot_purge.c $(SPARKPIPE_CACHE_SOURCES)
QWEN38_DEVICE_SOURCES := model-families/qwen38/device/qwen38_device_stage.cpp
QWEN38_DEVICE_HEADERS := model-families/qwen38/include/sparkpipe/spark_qwen38_family.h model-families/qwen38/include/sparkpipe/spark_qwen38_device_stage.h \
	model-families/qwen38/include/sparkpipe/spark_qwen35_small_geometry.h \
	modules/qwen38_27b_resident_decode_stage/include/sparkpipe/spark_qwen38_27b_stage_model.h \
	modules/qwen38_flash_resident_decode_stage/include/sparkpipe/spark_qwen38_flash_stage_model.h \
	modules/qwen38_max_resident_decode_stage/include/sparkpipe/spark_qwen38_max_stage_model.h
QWEN38_DEVICE_INCLUDE_FLAGS := -Imodel-families/qwen38/include -Imodules/qwen38_27b_resident_decode_stage/include \
	-Imodules/qwen38_flash_resident_decode_stage/include -Imodules/qwen38_max_resident_decode_stage/include
QWEN38_DEVICE_OBJECT := build/metal/qwen38_device_stage.o

$(QWEN38_DEVICE_OBJECT): $(QWEN38_DEVICE_SOURCES) $(QWEN38_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(QWEN38_DEVICE_SOURCES) -o $@
QWEN38_27B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen38_27b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN38_27B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN38_27B_TP16_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN38_27B_BF16=1 -DQWEN38_27B_DEVICE_STAGE=1 -DQWEN38_27B_CONTRACT_SHA256=\"$(QWEN38_27B_TP16_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lc++ -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
QWEN35_4B_CONTRACT := model_contracts/qwen35_4b_authoritative.json
QWEN35_4B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN35_4B_CONTRACT)"; else shasum -a 256 "$(QWEN35_4B_CONTRACT)"; fi | awk '{print $$1}')
QWEN35_4B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen35_4b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN35_4B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen35_small_stage/source/spark_qwen35_small_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN35_4B_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN35_4B=1 -DQWEN35_SMALL_CONTRACT_SHA256=\"$(QWEN35_4B_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lc++ -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
QWEN35_2B_CONTRACT := model_contracts/qwen35_2b_authoritative.json
QWEN35_2B_CONTRACT_SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then sha256sum "$(QWEN35_2B_CONTRACT)"; else shasum -a 256 "$(QWEN35_2B_CONTRACT)"; fi | awk '{print $$1}')
QWEN35_2B_BF16_TP1_METAL_SERVING_ADAPTER := build/libqwen35_2b_bf16_tp1_metal_serving_adapter.$(SHARED_LIBRARY_EXT)

$(QWEN35_2B_BF16_TP1_METAL_SERVING_ADAPTER): modules/qwen35_small_stage/source/spark_qwen35_small_stage_serving.c $(DEVICE_SERVING_SOURCES) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(QWEN38_DEVICE_OBJECT) $(QWEN35_2B_CONTRACT) $(CORE_LIBRARY) $(DEVICE_METAL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) -DQWEN35_2B=1 -DQWEN35_SMALL_CONTRACT_SHA256=\"$(QWEN35_2B_CONTRACT_SHA256)\" $(filter %.c,$^) $(QWEN38_DEVICE_OBJECT) $(CORE_LIBRARY) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lc++ -lm -o $@; else echo "SKIP $(notdir $@) (no Metal device library)"; fi
GEMMA4_DEVICE_SOURCES := model-families/gemma4/device/gemma4_device_stage.cpp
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
	$(CXX) $(CORE_INCLUDE_FLAGS) $(GEMMA4_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(GEMMA4_DEVICE_SOURCES) -o $@

MIMO26_DEVICE_SOURCES := model-families/mimo26/device/mimo26_device_stage.cpp
MIMO26_DEVICE_HEADERS := model-families/mimo26/include/sparkpipe/spark_mimo26_family.h model-families/mimo26/include/sparkpipe/spark_mimo26_device_stage.h \
	modules/mimo26_flash_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_flash_tp16_stage_model.h \
	modules/mimo26_pro_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_pro_tp16_stage_model.h
MIMO26_DEVICE_INCLUDE_FLAGS := -Imodel-families/mimo26/include -Imodules/mimo26_flash_tp16_resident_decode_stage/include \
	-Imodules/mimo26_pro_tp16_resident_decode_stage/include
MIMO26_DEVICE_OBJECT := build/metal/mimo26_device_stage.o

$(MIMO26_DEVICE_OBJECT): $(MIMO26_DEVICE_SOURCES) $(MIMO26_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(MIMO26_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(MIMO26_DEVICE_SOURCES) -o $@

LING_DEVICE_SOURCES := model-families/ling/device/ling_device_stage.cpp
LING_DEVICE_HEADERS := model-families/ling/include/sparkpipe/spark_ling_family.h model-families/ling/include/sparkpipe/spark_ling_device_stage.h \
	modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h \
	modules/solar_open2_tp16_resident_decode_stage/include/sparkpipe/spark_solar_open2_tp16_stage_model.h
LING_DEVICE_INCLUDE_FLAGS := -Imodel-families/ling/include -Imodules/ling3_resident_decode_stage/include -Imodules/solar_open2_tp16_resident_decode_stage/include
LING_DEVICE_OBJECT := build/metal/ling_device_stage.o

$(LING_DEVICE_OBJECT): $(LING_DEVICE_SOURCES) $(LING_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(LING_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(LING_DEVICE_SOURCES) -o $@

HY4_DEVICE_SOURCES := model-families/hy4/device/hy4_device_stage.cpp
HY4_DEVICE_HEADERS := model-families/hy4/include/sparkpipe/spark_hy4_family.h model-families/hy4/include/sparkpipe/spark_hy4_device_stage.h \
	modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h
HY4_DEVICE_INCLUDE_FLAGS := -Imodel-families/hy4/include -Imodules/hy4_tp16_resident_decode_stage/include
HY4_DEVICE_OBJECT := build/metal/hy4_device_stage.o

$(HY4_DEVICE_OBJECT): $(HY4_DEVICE_SOURCES) $(HY4_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(HY4_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(HY4_DEVICE_SOURCES) -o $@

GLM5_NEXT_DEVICE_SOURCES := model-families/glm5_next/device/glm5_next_device_stage.cpp
GLM5_NEXT_DEVICE_HEADERS := model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h \
	model-families/glm5_next/include/sparkpipe/spark_glm5_next_device_stage.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_model.h \
	modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h
GLM5_NEXT_DEVICE_INCLUDE_FLAGS := -Imodel-families/glm5_next/include -Imodules/glm53_flash_tp16_resident_decode_stage/include
GLM5_NEXT_DEVICE_OBJECT := build/metal/glm5_next_device_stage.o

$(GLM5_NEXT_DEVICE_OBJECT): $(GLM5_NEXT_DEVICE_SOURCES) $(GLM5_NEXT_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(GLM5_NEXT_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(GLM5_NEXT_DEVICE_SOURCES) -o $@

GLM52_DEVICE_SOURCES := model-families/glm52/device/glm52_device_stage.cpp
GLM52_DEVICE_HEADERS := model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/include/sparkpipe/spark_glm52_device_stage.h \
	model-families/glm52/include/sparkpipe/spark_glm52_model.h modules/axk2_tp16_resident_decode_stage/include/sparkpipe/spark_axk2_tp16_stage_model.h
GLM52_DEVICE_INCLUDE_FLAGS := -Imodel-families/glm52/include -Imodules/axk2_tp16_resident_decode_stage/include
GLM52_DEVICE_OBJECT := build/metal/glm52_device_stage.o

$(GLM52_DEVICE_OBJECT): $(GLM52_DEVICE_SOURCES) $(GLM52_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(GLM52_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(GLM52_DEVICE_SOURCES) -o $@

DSV41_DEVICE_SOURCES := model-families/dsv41_flash/device/dsv41_flash_device_stage.cpp
DSV41_DEVICE_HEADERS := model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_family.h \
	model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_device_stage.h model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_model.h \
	model-families/dsv41_flash/include/sparkpipe/llm_defines.h
DSV41_DEVICE_INCLUDE_FLAGS := -Imodel-families/dsv41_flash/include
DSV41_DEVICE_OBJECT := build/metal/dsv41_flash_device_stage.o

$(DSV41_DEVICE_OBJECT): $(DSV41_DEVICE_SOURCES) $(DSV41_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(DSV41_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CXXFLAGS) -c $(DSV41_DEVICE_SOURCES) -o $@

K3_DEVICE_SOURCES := model-families/k3/device/k3_device_stage.cpp
K3_DEVICE_HEADERS := model-families/k3/include/sparkpipe/spark_k3_family.h model-families/k3/include/sparkpipe/spark_k3_device_stage.h \
	model-families/k3/source/config.h
K3_DEVICE_INCLUDE_FLAGS := -Imodel-families/k3/include
K3_DEVICE_OBJECT := build/metal/k3_device_stage.o

$(K3_DEVICE_OBJECT): $(K3_DEVICE_SOURCES) $(K3_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(K3_DEVICE_INCLUDE_FLAGS) $(CXXFLAGS) -c $(K3_DEVICE_SOURCES) -o $@

MOTIF_DEVICE_SOURCES := model-families/motif/device/motif_device_stage.cpp
MOTIF_DEVICE_HEADERS := model-families/motif/include/sparkpipe/spark_motif_family.h model-families/motif/include/sparkpipe/spark_motif_device_stage.h \
	model-families/motif/include/sparkpipe/spark_motif_model.h modules/motif3_tp16_resident_decode_stage/include/sparkpipe/spark_motif3_tp16_stage_model.h
MOTIF_DEVICE_INCLUDE_FLAGS := -Imodel-families/motif/include -Imodules/motif3_tp16_resident_decode_stage/include
MOTIF_DEVICE_OBJECT := build/metal/motif_device_stage.o

$(MOTIF_DEVICE_OBJECT): $(MOTIF_DEVICE_SOURCES) $(MOTIF_DEVICE_HEADERS) $(DEVICE_RUNNER_HEADERS) | build
	@mkdir -p $(dir $@)
	$(CXX) $(CORE_INCLUDE_FLAGS) $(MOTIF_DEVICE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CXXFLAGS) -c $(MOTIF_DEVICE_SOURCES) -o $@

build/metal_stage_run: tools/metal_stage_run.c tools/token_prompts.c src/spark_speculation_lookup_draft.c src/spark_speculation_frame.c src/spark_speculation_tree_frame.c $(QWEN38_DEVICE_OBJECT) $(GEMMA4_DEVICE_OBJECT) $(MIMO26_DEVICE_OBJECT) $(LING_DEVICE_OBJECT) $(GLM5_NEXT_DEVICE_OBJECT) $(HY4_DEVICE_OBJECT) $(GLM52_DEVICE_OBJECT) $(DSV41_DEVICE_OBJECT) $(K3_DEVICE_OBJECT) $(MOTIF_DEVICE_OBJECT) $(DEVICE_RUNNER_SOURCES) $(DEVICE_RUNNER_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(QWEN38_DEVICE_INCLUDE_FLAGS) $(GEMMA4_DEVICE_INCLUDE_FLAGS) $(MIMO26_DEVICE_INCLUDE_FLAGS) $(LING_DEVICE_INCLUDE_FLAGS) $(GLM5_NEXT_DEVICE_INCLUDE_FLAGS) $(HY4_DEVICE_INCLUDE_FLAGS) $(GLM52_DEVICE_INCLUDE_FLAGS) $(DSV41_DEVICE_INCLUDE_FLAGS) $(K3_DEVICE_INCLUDE_FLAGS) $(MOTIF_DEVICE_INCLUDE_FLAGS) $(CFLAGS) tools/metal_stage_run.c tools/token_prompts.c src/spark_speculation_lookup_draft.c src/spark_speculation_frame.c src/spark_speculation_tree_frame.c $(QWEN38_DEVICE_OBJECT) $(GEMMA4_DEVICE_OBJECT) $(MIMO26_DEVICE_OBJECT) $(LING_DEVICE_OBJECT) $(GLM5_NEXT_DEVICE_OBJECT) $(HY4_DEVICE_OBJECT) $(GLM52_DEVICE_OBJECT) $(DSV41_DEVICE_OBJECT) $(K3_DEVICE_OBJECT) $(MOTIF_DEVICE_OBJECT) $(DEVICE_RUNNER_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -lc++ -lm -o $@; else echo "SKIP metal_stage_run (no Metal device or kernel library)"; fi

build/qwen38_27b_reference: tools/qwen38_27b_reference.c tools/token_prompts.c runtime/json.c runtime/filesystem.c | build
	@if [ "$(UNAME_S)" = Darwin ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fblocks -DACCELERATE_NEW_LAPACK tools/qwen38_27b_reference.c tools/token_prompts.c runtime/json.c runtime/filesystem.c -framework Accelerate $(LDLIBS) -lm -o $@; else echo "SKIP qwen38_27b_reference (it uses the Accelerate BLAS)"; fi

build/device_bandwidth: tools/device_bandwidth.c $(DEVICE_OPS_SOURCES) $(DEVICE_OPS_HEADERS) $(DEVICE_METAL_LIBRARY) $(METAL_KERNEL_LIBRARY) | build
	@if [ -f "$(DEVICE_METAL_LIBRARY)" ] && [ -f "$(METAL_KERNEL_LIBRARY)" ]; then $(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/device_bandwidth.c $(DEVICE_OPS_SOURCES) -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_metal $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@; else echo "SKIP device_bandwidth (no Metal device or kernel library)"; fi

build/logit_compare: tools/logit_compare.c tools/token_prompts.c runtime/json.c runtime/filesystem.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tools/logit_compare.c tools/token_prompts.c runtime/json.c runtime/filesystem.c $(LDLIBS) -lm -o $@

build/test_device_contract: tests/test_device_contract.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_DEVICE_TEST_LIBRARY='"$(METAL_TEST_KERNEL_LIBRARY)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_shared_memory: tests/test_device_shared_memory.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_serving_runner: tests/test_device_serving_runner.c inference/runner/device_serving_runner.c $(DEVICE_RUNNER_HEADERS) $(DEVICE_HOST_SOURCES) $(DEVICE_HEADERS) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(DEVICE_RUNNER_INCLUDE_FLAGS) $(CFLAGS) tests/test_device_serving_runner.c inference/runner/device_serving_runner.c $(DEVICE_HOST_SOURCES) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_device_instance_a.$(SHARED_LIBRARY_EXT) build/test_device_instance_b.$(SHARED_LIBRARY_EXT): tests/device_instance_module.c $(DEVICE_HOST_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -fPIC $(SHARED_LIBRARY_FLAGS) $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_device_instance: tests/test_device_instance.c $(DEVICE_HOST_LIBRARY) build/test_device_instance_a.$(SHARED_LIBRARY_EXT) build/test_device_instance_b.$(SHARED_LIBRARY_EXT) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) -DSPARK_TEST_MODULE_EXT='"$(SHARED_LIBRARY_EXT)"' $< -L$(DEVICE_RUNTIME_DIR) -lsparkpipe_device_host $(DEVICE_RPATH_FLAGS) $(LDLIBS) -o $@

build/test_model_resident_session: tests/test_model_resident_session.c node/model_residentd.c node/weightd_spawn.c node/weightd_spawn.h runtime/model_resident_socket.h $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) tests/test_model_resident_session.c node/weightd_spawn.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/test_model_pipeline_client: tests/test_model_pipeline_client.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/sparkpipe_model_residentd build/sparkpipe_model_batch $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_BATCH_PATH=\"build/sparkpipe_model_batch\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_pipeline_client.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_batch_engine_mock: tests/test_model_batch_engine_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_ADAPTER_VARIANT_MODULES) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH=\"$(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_batch_engine_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_batch_engine_mock_debug: tests/test_model_batch_engine_mock.c runtime/model_batch_engine.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_ADAPTER_VARIANT_MODULES) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_PATH=\"$(TEST_MODEL_SERVING_WITHOUT_PREFIX_REUSE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_INLINE_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_INLINE_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_DEFERRED_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_DEFERRED_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_PATH=\"$(TEST_MODEL_SERVING_SPECULATIVE_LONG_VERIFY_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) -DDEBUG tests/test_model_batch_engine_mock.c runtime/model_batch_engine.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_chain_graph: tests/test_tp_chain_graph.c include/sparkpipe/spark_tp_chain_graph.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_chain_graph.c $(LDFLAGS) -o $@

build/test_pass_plan: tests/test_pass_plan.c include/sparkpipe/spark_pass_plan.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_pass_plan.c $(LDFLAGS) -o $@

build/test_tp_mesh_pipeline_boundaries: tests/test_tp_mesh_pipeline_boundaries.c model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h include/sparkpipe/spark_weightd.h | build
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_mesh_pipeline_boundaries.c $(LDFLAGS) -o $@

build/test_upload_ordering: tests/test_upload_ordering.c tests/cuda_stub/cuda_runtime_stub.c tests/cuda_stub/cuda_runtime_api.h runtime/device/cuda/spark_gpu_cuda.h include/sparkpipe/spark_gpu.h
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_upload_ordering.c tests/cuda_stub/cuda_runtime_stub.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_device_collective_mock: tests/test_tp_device_collective_mock.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) include/sparkpipe/spark_weightd.h include/sparkpipe/spark_tp_device_collective.h model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_device_collective_mock.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tp_allreduce_fuzz: tests/test_tp_allreduce_fuzz.c ring/transport/tp_device_collective.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) include/sparkpipe/spark_weightd.h include/sparkpipe/spark_tp_device_collective.h model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h
	$(CC) $(CPPFLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) tests/test_tp_allreduce_fuzz.c tests/cuda_stub/cuda_runtime_stub.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_lane_fuzz build/test_kv_page_cache_lru build/test_kv_shared_index: build/test_%: tests/test_%.c build/libsparkpipe_model_common.a build/libsparkpipe_core.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $< build/libsparkpipe_model_common.a build/libsparkpipe_core.a $(LDFLAGS) $(LDLIBS) -o $@

build/test_serving_fault_fuzz: tests/test_serving_fault_fuzz.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_serving_fault_fuzz.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_pipeline_client_mock: tests/test_model_pipeline_client_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_pipeline_client_mock.c tests/mock_model_resident_client.c tests/fixtures/model_resident_deployment_fixture.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_child_guard_thread: tests/test_child_guard_thread.c tests/fixtures/test_child_guard.c tests/fixtures/test_child_guard.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_child_guard_thread.c tests/fixtures/test_child_guard.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_steploop_admission: tests/test_steploop_admission.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json tests/fixtures/model_serving_adapter_config_hold.json build/sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_steploop_admission.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_pipeline_runtime: tests/test_pipeline_runtime.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_pipeline_runtime.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/device_adopted_capture_cuda: tests/cuda/device_adopted_capture_cuda.cu $(DEVICE_CUDA_LIBRARY) | build
	$(NVCC) $(NVCCFLAGS) --cudart shared -I. -Iinclude tests/cuda/device_adopted_capture_cuda.cu $(LDFLAGS) -Xcompiler -pthread $(DEVICE_CUDA_NVCC_LINK) -lcuda -o $@

build/device_program_cuda: tests/cuda/device_program_cuda.cu $(DEVICE_CUDA_LIBRARY) | build
	$(NVCC) $(NVCCFLAGS) --cudart shared -I. -Iinclude tests/cuda/device_program_cuda.cu $(LDFLAGS) -Xcompiler -pthread $(DEVICE_CUDA_NVCC_LINK) -o $@
build/runner_capture_flags_cuda: tests/cuda/runner_capture_flags_cuda.cu inference/runner/stage_runner.cu $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include tests/cuda/runner_capture_flags_cuda.cu runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -o $@
build/runner_verify_step_cuda: tests/cuda/runner_verify_step_cuda.cu inference/runner/stage_runner.cu $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include tests/cuda/runner_verify_step_cuda.cu runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -o $@

build/stage_runner_sum_rule_cuda: tests/cuda/stage_runner_sum_rule_cuda.cu inference/runner/stage_runner.cu $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include tests/cuda/stage_runner_sum_rule_cuda.cu runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -o $@

build/stage_runner_failed_dispatch_cuda: tests/cuda/stage_runner_failed_dispatch_cuda.cu inference/runner/stage_runner.cu $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include tests/cuda/stage_runner_failed_dispatch_cuda.cu runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -o $@

build/stage_runner_single_gpu_cuda: tests/cuda/stage_runner_single_gpu_cuda.cu inference/runner/stage_runner.cu $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include tests/cuda/stage_runner_single_gpu_cuda.cu runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -o $@

SKL2_K3_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_k3_embedded.h
SKL2_K3_SOURCES := skl2/kernels/moe_mma.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/linear.skl2 skl2/kernels/indexer.skl2 skl2/kernels/attention.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2
SKL2_K3_KERNELS := k3_splitk_mma_32x32 k3_splitk_mma_64x32 k3_splitk_reduce_256 k3_splitk_reduce_situ_256 \
	k3_wide_mma_32x32 k3_wide_mma_64x32 k3_kda_proj_mma_32x32 k3_kda_proj_mma_64x32 \
	k3_index_head_mma_skip_32x32 k3_index_q_mma_wide_skip_64x128 k3_index_q_mma_wide_skip_128x128 \
	k3_kda_proj_prefill_mma_128x128 k3_moe_down_route_prefill_mma_64x64 \
	k3_shared_w1_situ_prefill_mma_64x128 k3_shared_w1_situ_prefill_mma_128x128 k3_routed_up_add_prefill_mma_128x128 \
	k3_topk_route_build_row1_256 k3_route_build_fast_256 \
	k3_attnres_score_add_256 k3_attnres_mix_norm_256 k3_partial_add_attnres_norm_256 k3_partial_add_attnres_slice_256 \
	k3_moe_finalize_warp_slice_128 k3_moe_finalize_token224_224 k3_index_head_skip_128 k3_index_q_exact_skip_128 \
	k3_shared_w1_situ_skinny_r1 k3_shared_w1_situ_skinny_r4 k3_shared_w1_situ_skinny_r8 k3_shared_w1_situ_skinny_r12 \
	k3_kda_norm_gate_out_r1 k3_kda_norm_gate_out_r4 k3_kda_norm_gate_out_r8 k3_kda_norm_gate_out_r12 \
	k3_mla_gate_out_r1 k3_mla_gate_out_r4 k3_mla_gate_out_r8 k3_mla_gate_out_r12 \
	k3_cell_mma_w1_situ_c2 k3_cell_mma_w1_situ_c4 k3_cell_mma_w2_slice_c2 k3_cell_mma_w2_slice_c4 k3_cell_mma_w2_slice_c4_stream \
	k3_cell_skinny_w1_situ_b1 k3_cell_skinny_w1_situ_b4 k3_cell_skinny_w2_finalize_row1 k3_cell_skinny_w2_b4 \
	k3_runner_fused_pack_256 k3_runner_mla_down_rows_256 k3_runner_latent_logits_256 k3_identity_pages_256 k3_fold_l2_norm_128 \
	k3_streamed_state_identity_256 k3_streamed_state_compose_256 k3_streamed_conv_seed_256 k3_streamed_conv_tail_256 k3_streamed_conv_end_256 \
	k3_streamed_pad_rows_128 k3_streamed_fold_records_256 \
	k3_exact_split_8x4_256 k3_split_fused_proj_256 k3_kda_prep_finish_128 k3_kda_norm_gate_128 \
	k3_rms_norm_slice_256 k3_unpack_prior_kv_128 k3_fill_dense_selected_256 \
	k3_rms_norm_kv_shard_store_64 k3_layer_norm_kv_shard_store_32 k3_sparse_score_slots_256 \
	k3_mla_gather_prefill_sparse_256 k3_mla_gather_prefill_6head_256

$(SKL2_K3_EMBEDDED): $(SKL2_K3_SOURCES) $(wildcard skl2/compiler/skl2c/*.py skl2/compiler/sklc/*.py skl2/stdlib/*.skl2) | build
	python3 -I skl2/compiler/skl2c/skl2c.py --arch $(CUDA_ARCH) $(foreach k,$(SKL2_K3_KERNELS),--only $(k)) --prefix K3Skl2 --emit-embedded-h $@ $(SKL2_K3_SOURCES)

build/k3_tp_context_cuda: tests/cuda/k3_tp_context_cuda.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_stage.cuh model-families/k3/source/k3_streamed_prefill.cuh model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu $(SKL2_K3_EMBEDDED) $(K3_PACK_BIND_SOURCES) ring/transport/weight_stream.c ring/transport/pack_window.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(DEVICE_CUDA_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -DSPARK_K3_SERVING_INDEXER=0 -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include tests/cuda/k3_tp_context_cuda.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda ring/transport/weight_stream.c ring/transport/pack_window.c -libverbs $(DEVICE_CUDA_NVCC_LINK) -o $@

build/k3_index_exchange_cuda: tests/cuda/k3_index_exchange_cuda.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_stage.cuh model-families/k3/source/k3_streamed_prefill.cuh model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu $(SKL2_K3_EMBEDDED) $(K3_PACK_BIND_SOURCES) ring/transport/weight_stream.c ring/transport/pack_window.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(DEVICE_CUDA_LIBRARY) $(CUDA_HEADER_DEPS) | build
	$(NVCC) $(NVCCFLAGS) -DSPARK_K3_SERVING_INDEXER=0 -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include tests/cuda/k3_index_exchange_cuda.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda ring/transport/weight_stream.c ring/transport/pack_window.c -libverbs $(DEVICE_CUDA_NVCC_LINK) -o $@

$(K3_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(K3_TP16_SERVING_ADAPTER)): modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu modules/k3_resident_decode_stage/include/sparkpipe/spark_k3_serving_adapter.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h ring/transport/weight_stream.c ring/transport/pack_window.c include/sparkpipe/spark_weight_stream.h include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_pass_plan.h inference/runner/pass_prefill.cuh $(wildcard model-families/k3/source/*.cu model-families/k3/source/*.cuh model-families/k3/source/*.h inference/kernels/*.cuh inference/kernels/*.h modules/k3_resident_decode_stage/source/*.c modules/k3_resident_decode_stage/source/*.h modules/k3_resident_decode_stage/include/sparkpipe/*.h model-families/k3/src/*.c model-families/k3/include/sparkpipe/*.h) $(SKL2_K3_EMBEDDED) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DSPARK_K3_SERVING_INDEXER=0 -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c ring/transport/weight_stream.c ring/transport/pack_window.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -libverbs); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(K31_PRO_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(K31_PRO_TP16_SERVING_ADAPTER)): modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu modules/k3_resident_decode_stage/include/sparkpipe/spark_k3_serving_adapter.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h ring/transport/weight_stream.c ring/transport/pack_window.c include/sparkpipe/spark_weight_stream.h include/sparkpipe/spark_pack_window.h include/sparkpipe/spark_pass_plan.h inference/runner/pass_prefill.cuh $(wildcard model-families/k3/source/*.cu model-families/k3/source/*.cuh model-families/k3/source/*.h inference/kernels/*.cuh inference/kernels/*.h modules/k3_resident_decode_stage/source/*.c modules/k3_resident_decode_stage/source/*.h modules/k3_resident_decode_stage/include/sparkpipe/*.h model-families/k3/src/*.c model-families/k3/include/sparkpipe/*.h) $(SKL2_K3_EMBEDDED) $(K31_PRO_TP16_CONTRACT) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DSPARK_K3_SERVING_INDEXER=1 -DK31_PRO_CONTRACT_SHA256=\"$(K31_PRO_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/k3_resident_decode_stage/include -Imodel-families/common/include -Imodel-families/k3/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) modules/k3_resident_decode_stage/source/spark_k3_serving_adapter.c inference/runner/stage_serving_adapter.c inference/runner/stage_runner.cu modules/k3_resident_decode_stage/source/spark_k3_stage_model.cu model-families/k3/source/k3_resident_decode_stage_cuda.cu model-families/k3/source/bind.cu model-families/k3/source/unity.cu model-families/k3/src/spark_k3_pack_load.c model-families/k3/src/spark_k3_bind.c model-families/k3/src/spark_k3_resident_decode_stage_module.c runtime/json.c runtime/filesystem.c src/spark_status.c ring/transport/weight_stream.c ring/transport/pack_window.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK) -libverbs); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

SKL2_QWEN38_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_qwen38_embedded.h
SKL2_QWEN38_SOURCES := skl2/kernels/mma_gemm.skl2 skl2/kernels/recurrent.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/attention.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/moe_route.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/indexer.skl2
SKL2_QWEN38_KERNELS := qwen_exact_bf16_multi_w1x4_r4_n4 qwen_exact_bf16_multi_w2x4_r4_n4 qwen_exact_bf16_multi_w4x2_r4_n4 qwen_exact_bf16_multi_w4x2_r8_n2 \
	qwen_exact_bf16_gate_up_swiglu_w1x4_r4_n4 qwen_exact_bf16_gate_up_swiglu_w2x4_r4_n4 qwen_exact_bf16_gate_up_swiglu_w4x2_r4_n4 qwen_exact_bf16_gate_up_swiglu_w4x2_r8_n2 \
	qwen_bf16_dense_mma_16x64 qwen_bf16_dense_mma_32x64 qwen_bf16_dense_mma_64x64 qwen_bf16_dense_mma_128x64 \
	qwen_bf16_fused_swiglu_mma_16x64 qwen_bf16_fused_swiglu_mma_32x64 qwen_bf16_fused_swiglu_mma_64x32 qwen_bf16_fused_swiglu_mma_128x64 \
	qwen_bf16_smalln_mma_16 qwen_bf16_smalln_mma_wide_32 qwen_shared_gate_up_swiglu_wide_16 qwen_shared_gate_up_swiglu_wide_32 \
	qwen_hc_down_gate_mma_32x32 qwen_hc_down_gate_inject_mma_32x32 qwen_hc_down_gate_mma_64x64 qwen_hc_down_gate_inject_mma_64x64 \
	qwen_hc_up_mix_mma_16 qwen_hc_up_mix_mma_32 qwen_hc_up_mix_mma_64 qwen_hc_up_mix_mma_128 \
	qwen_gdn_conv_split_serial_4_128_pdl gdn_conv_split_tiled_4_128_pdl qwen_gdn_conv_prefill_2d_4_128_pdl qwen_gdn_conv_window_commit_4_pdl \
	qwen_gdn_gate_only_128_pdl qwen_gdn_split_expand_gate_256_128_pdl \
	head_rmsnorm_silu_gate_pdl_exact_128_bf16 head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16 \
	qwen_gdn_exact_edge_pre_128_128_pdl qwen_gdn_exact_edge_post_128_128_pdl qwen_gdn_scalar_chunk_128_128_128_pdl \
	rmsnorm_pdl_exact_5120_bf16x8 fused_residual_rmsnorm_pdl_exact_5120_bf16x8 fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8 \
	swiglu_pdl_exact_bf16x8 stage_row_dot_pdl_bf16x8 \
	qwen_pack_local_kv_256 qwen_pack_local_qkv_no_gate_256 qwen_hybrid_attn_prep_gen qwen_attn_prep_local_gen \
	qwen_prior_kv_direct_gen qwen_prior_kv_pack_gen qwen_prior_kv_unpack_gen qwen_local_prefill_attn_gen_256 \
	qwen_gqa_split_decode_gen_128 qwen_gqa_split_decode_gen_192 qwen_gqa_split_decode_gen_512 \
	qwen_gqa_direct_decode_gate_gen_128 qwen_gqa_direct_decode_gate_gen_192 qwen_gqa_direct_decode_gate_gen_512 \
	qwen_gqa_split_reduce_gate_gen qwen_hybrid_tp1_merge_gate_gen qwen_hybrid_multi_merge_gate_gen \
	hc_inject_norm_256_w2048 hc_inject_norm_256_w4096 hc_inject_norm_256_w8192 \
	ple_key_query_gate_norm_256_w2048 ple_key_query_gate_norm_256_w4096 ple_key_query_gate_norm_256_w8192 \
	hc_down_gate_inject_skinny_t256_r1 hc_down_gate_inject_skinny_t256_r4 hc_down_gate_inject_skinny_t256_r8 \
	hc_down_gate_inject_skinny_t128_r1 hc_down_gate_inject_skinny_t128_r4 hc_down_gate_inject_skinny_t128_r8 \
	hc_down_gate_inject_skinny_t32_r1 hc_down_gate_inject_skinny_t32_r4 hc_down_gate_inject_skinny_t32_r8 \
	hc_up_mix_skinny_r1_l8 hc_up_mix_skinny_r1_l16 hc_up_mix_skinny_r1_l32 \
	hc_up_mix_skinny_r4_l8 hc_up_mix_skinny_r4_l16 hc_up_mix_skinny_r4_l32 \
	hc_mix_vec_256 hc_inject_weights_vec_256 \
	moe_route_small_256 moe_softmax_topk_local_256 moe_route_build_packed_256 \
	moe_swiglu_packed_256 moe_local_finalize_gated_256 moe_shared_down_finalize_l8 moe_shared_down_finalize_l16 \
	moe_bf16_skinny_w1w3_single moe_bf16_skinny_w1w3_batched \
	moe_bf16_skinny_w2_single_l8 moe_bf16_skinny_w2_single_l16 moe_bf16_skinny_w2_single_l32 \
	moe_bf16_skinny_w2_batched_l8 moe_bf16_skinny_w2_batched_l16 moe_bf16_skinny_w2_batched_l32 \
	moe_nvfp4_skinny_w1w3_single_l8 moe_nvfp4_skinny_w1w3_single_l16 moe_nvfp4_skinny_w1w3_single_l32 \
	moe_nvfp4_skinny_w1w3_batched_l8 moe_nvfp4_skinny_w1w3_batched_l16 moe_nvfp4_skinny_w1w3_batched_l32 \
	moe_nvfp4_skinny_w2_single_l8 moe_nvfp4_skinny_w2_single_l16 moe_nvfp4_skinny_w2_single_l32 \
	moe_nvfp4_skinny_w2_batched_l8 moe_nvfp4_skinny_w2_batched_l16 moe_nvfp4_skinny_w2_batched_l32 \
	moe_bf16_mma_w1w3_16x64 moe_bf16_mma_w1w3_32x64 moe_bf16_mma_w1w3_64x64 \
	moe_bf16_mma_w2_16x64 moe_bf16_mma_w2_32x64 moe_bf16_mma_w2_64x128 \
	moe_nvfp4_w1w3_m16 moe_nvfp4_w2_m16 moe_nvfp4_w1w3_m32 moe_nvfp4_w2_m32 moe_nvfp4_w1w3_m48 moe_nvfp4_w2_m48 \
	index_qk_exact_skip_128 index_q_mma_skip_32x64 index_q_mma_skip_64x64 \
	index_q_prep_qonly_128 index_q_prep_qonly_256 index_q_prep_256 \
	index_block_store_128 index_block_store_64 index_tail_128 index_pack_local_keys_256 \
	index_score_sharded_h4_256 index_score_sharded_gen_256 index_gathered_score_h4_256 index_gathered_score_gen_256 \
	index_local_topk_pack_256 index_local_mask_from_scores_256 index_gathered_select_mask_256

$(SKL2_QWEN38_EMBEDDED): $(SKL2_QWEN38_SOURCES) $(wildcard skl2/compiler/skl2c/*.py skl2/compiler/sklc/*.py skl2/stdlib/*.skl2) | build
	python3 -I skl2/compiler/skl2c/skl2c.py --arch $(CUDA_ARCH) $(foreach k,$(SKL2_QWEN38_KERNELS),--only $(k)) --prefix QwenSkl2 --emit-embedded-h $@ $(SKL2_QWEN38_SOURCES)

SKL2_DSV41_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_dsv41_embedded.h
SKL2_DSV41_SOURCES := skl2/kernels/moe_route.skl2 skl2/kernels/route_quant.skl2 skl2/kernels/linear.skl2 skl2/kernels/indexer.skl2 \
	skl2/kernels/hyperconn.skl2 skl2/kernels/attention.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2
SKL2_DSV41_KERNELS := d41_exchange_pack_256 d41_exchange_unpack_r4 d41_exchange_unpack_r16 \
	d41_record_place_r4 d41_record_place_r16 d41_exchange_finalize_r4 d41_exchange_finalize_r16 \
	d41_finalize_map_r4 d41_finalize_map_r16 d41_shuffle_pack_256 d41_shuffle_unpack_r4 d41_shuffle_unpack_r16 \
	d41_shuffle_sum_r4 d41_shuffle_sum_r16 d41_shuffle_finish_256 d41_direct_finish_r4 d41_direct_finish_r16 \
	d41_window_assemble_256 d41_tail_pack_256 d41_tail_unpack_256 d41_tail_rows_pack_256 d41_tail_rows_unpack_256 \
	d41_exchange_totals_r4_e384 d41_exchange_totals_r16_e384 \
	d41_swiglu_rows_256 d41_swiglu_qdq_rows_256 d41_swiglu_mx_256 d41_rank_major_qdq_256 d41_rank_major_mx_256 \
	d41_hc_post_fused_m1_256 d41_hc_post_fused_m2_256 d41_hc_post_fused_m3_256 \
	d41_index_pack_256 d41_index_unpack_256 d41_moe_send_256 d41_moe_send_vec_256 \
	d41_act_assemble_mx_256 d41_act_assemble_qdq_256 d41_act_assemble_qdq_vec_256 d41_act_assemble_codes_256 \
	d41_shared_send_256 d41_shared_dequant_all_256 d41_shared_dequant_256 \
	d41_ffn_pack_256 d41_ffn_unpack_256 d41_unpack_q_codes_128 \
	d41_finalize_slice_256 d41_slice_gather_256 d41_expert_act_256 \
	d41_moe_finalize_f32_256 d41_moe_finalize_f32_bf16_256 d41_sum_sources_f32_256 d41_sum_gathered_256 \
	d41_fp8_slice_256 d41_compressor_save_256 d41_compressed_tree_map_256 d41_compressed_emit_position_256 \
	d41_compressed_length_256 d41_gather_plan_32 d41_ring_pack_256 d41_init_records_256 \
	d41_whole_block_max_256 d41_whole_block_apply_256 d41_whole_block_mask_256 d41_compact_active_experts_256 \
	d41_compressor_rows_256 d41_compressed_path_move_256 d41_store_compressed_256 \
	d41_window_fold_256 d41_window_fold_whole_256 d41_window_fold_whole_tiled4_256 d41_window_fold_spread_256 \
	d41_l2_prefetch_64 d41_wave_row_indices_256 d41_rms_norm_qdq_256 d41_qkv_norm_rope_qdq_256 \
	d41_exchange_counts_r4_e384 d41_exchange_counts_r16_e384 d41_exchange_slots_r4_e384 d41_exchange_slots_r16_e384 \
	d41_engram_slots_r4 d41_engram_slots_r16 d41_engram_pack_256 d41_engram_unpack_256 \
	d41_pack_index_queries_mxfp4_256 d41_pack_index_keys_mxfp4_256 d41_index_score_direct_256 \
	d41_shared_partials_r1_256 d41_shared_partials_r8_256 \
	d41_cell_fp4_gemv_c4_m0 d41_cell_fp4_gemv_c4_m1 d41_cell_fp4_gemv_c8_m0 d41_cell_fp4_gemv_c8_m1 \
	d41_topk_exact_fast_256 d41_topk_exact_chunk_reg_256 d41_topk_exact_gather_reg_256 \
	d41_kv_fp4_qdq_vec_256 d41_kv_fp4_qdq_256 d41_engram_gate_256 d41_candidate_mask_256 \
	d41_shard_block_max_256 d41_shard_block_mask_256 d41_shard_block_apply_256 \
	d41_act_quant_256 d41_fp8_block_linear_256 d41_rms_norm_256 d41_rope_op_256 d41_fp8_qdq_256 \
	d41_sink_attention_256 d41_grouped_fp8_linear_256 d41_gate_256 d41_mxfp4_linear_256 \
	d41_swiglu_256 d41_accumulate_256 d41_narrow_256 d41_bf16_linear_256 d41_compress_pool_256 \
	d41_fp4_pow2_qdq_vec_256 d41_fp4_pow2_qdq_256 d41_index_score_ref_256 \
	d41_compress_finish_store_256 d41_index_query_prep_64 d41_window_ring_store_256 d41_merge_sink_256 \
	d41_columns_256 d41_route_local_256 d41_rope_table_32 d41_rope_rows_32 \
	d41_spread_output_256 d41_spread_output_ring_256 \
	d41_balance_route_256 d41_topk_balance_route_256 d41_topk_route_packed_256 \
	d41_fused_router_balance_r1_256 d41_fused_router_balance_r4_256 d41_fused_router_balance_r8_256 d41_fused_router_balance_r12_256 \
	d41_fused_router_packed_r1_256 d41_fused_router_packed_r4_256 d41_fused_router_packed_r8_256 \
	d41_hc_mix_norm_r1_128 d41_hc_mix_norm_r8_128 \
	d41_hc_mix_norm_staged_r4_256 d41_hc_mix_norm_staged_r8_256 d41_hc_mix_norm_staged_r16_256 \
	d41_hc_mix_norm_ksplit_r1_256 d41_hc_mix_norm_ksplit_r4_256 d41_hc_mix_norm_ksplit_r8_256 d41_hc_mix_norm_ksplit_r16_256

$(SKL2_DSV41_EMBEDDED): $(SKL2_DSV41_SOURCES) $(wildcard skl2/compiler/skl2c/*.py skl2/compiler/sklc/*.py skl2/stdlib/*.skl2) | build
	python3 -I skl2/compiler/skl2c/skl2c.py --arch $(CUDA_ARCH) $(foreach k,$(SKL2_DSV41_KERNELS),--only $(k)) --prefix D41Skl2 --emit-embedded-h $@ $(SKL2_DSV41_SOURCES)

SKL2_GLM5NEXT_EMBEDDED := $(SKL2_BUILD_DIR)/skl2_glm5next_embedded.h
SKL2_GLM5NEXT_SOURCES := skl2/kernels/moe_route.skl2 skl2/kernels/moe_mma.skl2 skl2/kernels/norm_rope.skl2 skl2/kernels/stage_mem.skl2 skl2/kernels/linear.skl2 skl2/kernels/indexer.skl2 skl2/kernels/mma_gemm.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/attention.skl2 skl2/kernels/recurrent.skl2
SKL2_GLM5NEXT_KERNELS := g5n_build_tile_prefix_32 \
	g5n_moe_exact_w1_act_fp8 g5n_moe_exact_w1_act_bf16 g5n_moe_exact_w2_fp8 g5n_moe_exact_w2_bf16 \
	g5n_shared_w1_act_tile_r4 g5n_shared_w1_act_tile_r8 \
	g5n_moe_small_w2_finalize_fp8 g5n_moe_small_w2_finalize_bf16 g5n_shared_down_finalize_exact_r8 \
	g5n_moe_b1_w1_act_fp8 g5n_moe_b1_w1_act_bf16 g5n_moe_b1_w2_finalize_fp8 g5n_moe_b1_w2_finalize_bf16 \
	g5n_clamped_up_gate_packed128_256 g5n_moe_finalize_add_256 \
	g5n_moe_mma_w1_act_fp8_m16 g5n_moe_mma_w1_act_fp8_m32 g5n_moe_mma_w1_act_fp8_m64 \
	g5n_moe_mma_w1_act_bf16_m16 g5n_moe_mma_w1_act_bf16_m32 g5n_moe_mma_w1_act_bf16_m64 \
	g5n_moe_mma_w2_k128_fp8_m16 g5n_moe_mma_w2_k128_fp8_m32 g5n_moe_mma_w2_k128_fp8_m64 g5n_moe_mma_w2_k128_fp8_m128 \
	g5n_moe_mma_w2_k128_bf16_m16 g5n_moe_mma_w2_k128_bf16_m32 g5n_moe_mma_w2_k128_bf16_m64 g5n_moe_mma_w2_k128_bf16_m128 \
	g5n_shared_mma_w1_act_m16 g5n_shared_mma_w1_act_m32 \
	g5n_shared_down_finalize_add_mma_m32 g5n_shared_down_finalize_add_mma_m64 \
	g5n_exact_linear_l32_r8 g5n_exact_linear_l16_r4 g5n_exact_split_linear_256 \
	g5n_index_pack_256 g5n_pool_permute_256 g5n_pool_expand_256 \
	g5n_kda_causal_conv_prefill_128 g5n_kda_conv_window_commit_128 g5n_kda_decay_beta_256 \
	g5n_copy_new_kv_256 g5n_gather_meta_32 g5n_unpack_prior_kv_64 g5n_pad_floats_256 g5n_pad_candidates_256 \
	g5n_kda_norm_gate_prefill_256 g5n_dsa_pre_store_256 \
	g5n_kda_norm_gate_out_r1 g5n_kda_norm_gate_out_r4 g5n_kda_norm_gate_out_r8 g5n_kda_up_decay_beta_128 \
	g5n_index_head_skip_32 g5n_index_q_exact_skip_128 g5n_index_q_mma_skip_32x64 g5n_index_q_mma_skip_64x128 \
	g5n_pool_key_build_128 g5n_pool_score_256 g5n_pool_score_stride_256 g5n_pool_score_rows_256 g5n_pool_score_cached_256 g5n_pool_score_mma_256 \
	g5n_multipart_mma_32x64 g5n_multipart_mma_64x64 g5n_multipart_mma_64x128 g5n_kda_up_decay_beta_mma_256 \
	g5n_hc_multi_dot24_plain g5n_hc_multi_dot24_fuse_post \
	g5n_mla_gather_prefill_dense_256 g5n_mla_gather_prefill_sparse_256 \
	g5n_kda_wy_prepare_256 g5n_kda_wy_state_256

$(SKL2_GLM5NEXT_EMBEDDED): $(SKL2_GLM5NEXT_SOURCES) $(wildcard skl2/compiler/skl2c/*.py skl2/compiler/sklc/*.py skl2/stdlib/*.skl2) | build
	python3 -I skl2/compiler/skl2c/skl2c.py --arch $(CUDA_ARCH) $(foreach k,$(SKL2_GLM5NEXT_KERNELS),--only $(k)) --prefix Glm5NextSkl2 --emit-embedded-h $@ $(SKL2_GLM5NEXT_SOURCES)

QWEN38_27B_ADAPTER_DEPS := $(QWEN38_27B_TP16_SOURCES) $(QWEN38_27B_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_27b_resident_decode_stage/include/sparkpipe/spark_qwen38_27b_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.cuh model-families/qwen38/include/sparkpipe/spark_qwen38_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build

define QWEN38_27B_LINK
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DQWEN38_27B_LINEAR_CODEC=$(1) -DQWEN38_27B_TP_DEGREE=$(2) -DQWEN38_27B_ADAPTER_ID=\"$(3)\" -DQWEN38_27B_MODULE_TAG=\"$(4)\" -DQWEN38_27B_CONTRACT_SHA256=\"$(QWEN38_27B_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_27b_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(QWEN38_27B_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(QWEN38_27B_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(QWEN38_27B_TP16_SERVING_ADAPTER)): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,16u,qwen38_27b-tp16,qwen38_27b_fp8_stage)

$(QWEN38_27B_BF16_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(QWEN38_27B_BF16_TP16_SERVING_ADAPTER)): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,16u,qwen38_27b-bf16-tp16,qwen38_27b_stage)

build/libqwen38_27b_tp8_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,8u,qwen38_27b-tp8,qwen38_27b_fp8_tp8_stage)

build/libqwen38_27b_bf16_tp8_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,8u,qwen38_27b-bf16-tp8,qwen38_27b_tp8_stage)

build/libqwen38_27b_tp4_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,4u,qwen38_27b-tp4,qwen38_27b_fp8_tp4_stage)

build/libqwen38_27b_bf16_tp4_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,4u,qwen38_27b-bf16-tp4,qwen38_27b_tp4_stage)

build/libqwen38_27b_tp2_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,2u,qwen38_27b-tp2,qwen38_27b_fp8_tp2_stage)

build/libqwen38_27b_bf16_tp2_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,2u,qwen38_27b-bf16-tp2,qwen38_27b_tp2_stage)

build/libqwen38_27b_tp1_serving_adapter.$(SHARED_LIBRARY_EXT): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_FP8_E4M3,1u,qwen38_27b-tp1,qwen38_27b_fp8_tp1_stage)

build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT) $(call NVRM_TWIN,build/libqwen38_27b_bf16_tp1_serving_adapter.$(SHARED_LIBRARY_EXT)): $(QWEN38_27B_ADAPTER_DEPS)
	$(call QWEN38_27B_LINK,SPARK_WEIGHT_CODEC_BF16,1u,qwen38_27b-bf16-tp1,qwen38_27b_tp1_stage)

$(QWEN38_MAX_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(QWEN38_MAX_TP16_SERVING_ADAPTER)): $(QWEN38_MAX_TP16_SOURCES) $(QWEN38_MAX_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_max_resident_decode_stage/include/sparkpipe/spark_qwen38_max_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.cuh model-families/qwen38/include/sparkpipe/spark_qwen38_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DQWEN38_MAX_CONTRACT_SHA256=\"$(QWEN38_MAX_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_max_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(QWEN38_MAX_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

define QWEN38_FLASH_ADAPTER_RECIPE
@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DQWEN38_FLASH_CONTRACT_SHA256=\"$(QWEN38_FLASH_TP16_CONTRACT_SHA256)\" -DQWEN38_FLASH_EXPERT_CODEC=$(1) -DQWEN38_FLASH_PLE_TABLE_CODEC=$(2) -DQWEN38_FLASH_ADAPTER_ID=\"$(3)\" -DQWEN38_FLASH_MODULE_TAG=\"$(4)\" -I. -Ibuild -Iinclude -Isrc -Imodules/qwen38_flash_resident_decode_stage/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(QWEN38_FLASH_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(QWEN38_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(QWEN38_FLASH_TP16_SERVING_ADAPTER)): $(QWEN38_FLASH_TP16_SOURCES) $(QWEN38_FLASH_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_flash_resident_decode_stage/include/sparkpipe/spark_qwen38_flash_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.cuh model-families/qwen38/include/sparkpipe/spark_qwen38_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call QWEN38_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_NVFP4_E2M1,SPARK_WEIGHT_CODEC_FP8_E4M3,qwen38_flash-tp16,qwen38_flash_stage)

$(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(QWEN38_FLASH_BF16_TP16_SERVING_ADAPTER)): $(QWEN38_FLASH_TP16_SOURCES) $(QWEN38_FLASH_TP16_CONTRACT) $(SKL2_QWEN38_EMBEDDED) modules/qwen38_flash_resident_decode_stage/include/sparkpipe/spark_qwen38_flash_stage_model.h model-families/qwen38/source/qwen38_hybrid_stage.cuh model-families/qwen38/include/sparkpipe/spark_qwen38_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call QWEN38_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_BF16,qwen38_flash-bf16-tp16,qwen38_flash_bf16_stage)

$(GEMMA4_31B_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GEMMA4_31B_TP16_SERVING_ADAPTER)): $(GEMMA4_31B_TP16_SOURCES) $(GEMMA4_31B_TP16_CONTRACT) modules/gemma4_31b_resident_decode_stage/include/sparkpipe/spark_gemma4_31b_stage_model.h model-families/gemma4/source/gemma4_stage.cuh model-families/gemma4/include/sparkpipe/spark_gemma4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DGEMMA4_31B_CONTRACT_SHA256=\"$(GEMMA4_31B_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/gemma4_31b_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(GEMMA4_31B_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(MUSE_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(MUSE_TP16_SERVING_ADAPTER)): $(MUSE_TP16_SOURCES) $(MUSE_TP16_CONTRACT) modules/muse_glimmer_tp16_resident_decode_stage/include/sparkpipe/spark_muse_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.cuh model-families/gemma4/include/sparkpipe/spark_gemma4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DMUSE_TP16_CONTRACT_SHA256=\"$(MUSE_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/muse_glimmer_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(MUSE_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
define GLM53_FLASH_ADAPTER_RECIPE
@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,$(6) -DGLM53_FLASH_TP16_CONTRACT_SHA256=\"$(GLM53_FLASH_TP16_CONTRACT_SHA256)\" -DGLM53_FLASH_EXPERT_CODEC=$(1) -DGLM53_FLASH_ADAPTER_ID=\"$(2)\" -DGLM53_FLASH_MODULE_TAG=\"$(3)\" -DGLM53_FLASH_MODEL_ID=\"$(4)\" -DGLM53_FLASH_MODEL_REVISION=\"$(5)\" -I. -Ibuild -Iinclude -Isrc -Imodules/glm53_flash_tp16_resident_decode_stage/include -Imodel-families/glm5_next/source -Imodel-families/glm5_next/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(GLM53_FLASH_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(GLM53_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GLM53_FLASH_TP16_SERVING_ADAPTER)): $(GLM53_FLASH_TP16_SOURCES) $(GLM53_FLASH_TP16_CONTRACT) $(SKL2_GLM5NEXT_EMBEDDED) modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h model-families/glm5_next/source/glm5_next_stage.cuh model-families/glm5_next/source/glm5_next_moe.cuh model-families/glm5_next/source/glm5_next_stage_model.cuh model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_FP8_E4M3,glm53_flash-tp16,glm53_flash_stage,zai-org/GLM-5.3-Flash,84c6a6aa9497188e15a635ba793b0f95a79b1033,-DGLM53_FLASH_PROGRAM=\"glm53_flash\")

$(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GLM53_FLASH_BF16_TP16_SERVING_ADAPTER)): $(GLM53_FLASH_TP16_SOURCES) $(GLM53_FLASH_TP16_CONTRACT) $(SKL2_GLM5NEXT_EMBEDDED) modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h model-families/glm5_next/source/glm5_next_stage.cuh model-families/glm5_next/source/glm5_next_moe.cuh model-families/glm5_next/source/glm5_next_stage_model.cuh model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_BF16,glm53_flash-bf16-tp16,glm53_flash_bf16_stage,zai-org/GLM-5.3-Flash-BF16,f12e0fe1f6b2ea274c11a569582edfd99d993c5e,-DGLM53_FLASH_PROGRAM=\"glm53_flash\")

$(SAGE21_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(SAGE21_FLASH_TP16_SERVING_ADAPTER)): $(GLM53_FLASH_TP16_SOURCES) $(GLM53_FLASH_TP16_CONTRACT) $(SKL2_GLM5NEXT_EMBEDDED) modules/glm53_flash_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_flash_tp16_stage_model.h model-families/glm5_next/source/glm5_next_stage.cuh model-families/glm5_next/source/glm5_next_moe.cuh model-families/glm5_next/source/glm5_next_stage_model.cuh model-families/glm5_next/include/sparkpipe/spark_glm5_next_family.h model-families/glm5_next/include/sparkpipe/spark_glm5_next_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call GLM53_FLASH_ADAPTER_RECIPE,SPARK_WEIGHT_CODEC_FP8_E4M3,sage21_flash-tp16,sage21_flash_stage,internlm/Sage-S2.1-Flash-FP8,716e6436905650b7be93e1b7dedfb0bb95afd3a3,-DSAGE21_FLASH=1 -DGLM53_FLASH_PROGRAM=\"sage21_flash\")

$(MOTIF3_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(MOTIF3_TP16_SERVING_ADAPTER)): $(MOTIF3_TP16_SOURCES) $(MOTIF3_TP16_CONTRACT) modules/motif3_tp16_resident_decode_stage/include/sparkpipe/spark_motif3_tp16_stage_model.h model-families/motif/source/motif_stage.cuh model-families/motif/include/sparkpipe/spark_motif_family.h model-families/motif/include/sparkpipe/spark_motif_model.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DMOTIF3_TP16_CONTRACT_SHA256=\"$(MOTIF3_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/motif3_tp16_resident_decode_stage/include -Imodel-families/motif/source -Imodel-families/motif/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(MOTIF3_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(LAGUNA_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(LAGUNA_TP16_SERVING_ADAPTER)): $(LAGUNA_TP16_SOURCES) $(LAGUNA_TP16_CONTRACT) modules/laguna_tp16_resident_decode_stage/include/sparkpipe/spark_laguna_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.cuh model-families/gemma4/include/sparkpipe/spark_gemma4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DLAGUNA_TP16_CONTRACT_SHA256=\"$(LAGUNA_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/laguna_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(LAGUNA_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(KEXAONE2_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(KEXAONE2_TP16_SERVING_ADAPTER)): $(KEXAONE2_TP16_SOURCES) $(KEXAONE2_TP16_CONTRACT) modules/kexaone2_tp16_resident_decode_stage/include/sparkpipe/spark_kexaone2_tp16_stage_model.h model-families/gemma4/source/gemma4_stage.cuh model-families/gemma4/include/sparkpipe/spark_gemma4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DKEXAONE2_TP16_CONTRACT_SHA256=\"$(KEXAONE2_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/kexaone2_tp16_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(KEXAONE2_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(MIMO26_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(MIMO26_FLASH_TP16_SERVING_ADAPTER)): $(MIMO26_FLASH_TP16_SOURCES) $(MIMO26_FLASH_TP16_CONTRACT) modules/mimo26_flash_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_flash_tp16_stage_model.h model-families/mimo26/source/mimo26_stage.cuh model-families/mimo26/include/sparkpipe/spark_mimo26_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DMIMO26_FLASH_TP16_CONTRACT_SHA256=\"$(MIMO26_FLASH_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/mimo26_flash_tp16_resident_decode_stage/include -Imodel-families/mimo26/source -Imodel-families/mimo26/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(MIMO26_FLASH_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(MIMO26_PRO_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(MIMO26_PRO_TP16_SERVING_ADAPTER)): $(MIMO26_PRO_TP16_SOURCES) $(MIMO26_PRO_TP16_CONTRACT) modules/mimo26_pro_tp16_resident_decode_stage/include/sparkpipe/spark_mimo26_pro_tp16_stage_model.h model-families/mimo26/source/mimo26_stage.cuh model-families/mimo26/include/sparkpipe/spark_mimo26_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DMIMO26_PRO_TP16_CONTRACT_SHA256=\"$(MIMO26_PRO_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/mimo26_pro_tp16_resident_decode_stage/include -Imodel-families/mimo26/source -Imodel-families/mimo26/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(MIMO26_PRO_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

define HY4_TP16_LINK
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,$(1) -DHY4_TP16_CONTRACT_SHA256=\"$(HY4_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/hy4_tp16_resident_decode_stage/include -Imodel-families/hy4/source -Imodel-families/hy4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(HY4_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(HY4_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(HY4_TP16_SERVING_ADAPTER)): $(HY4_TP16_SOURCES) $(HY4_TP16_CONTRACT) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h model-families/hy4/source/hy4_stage.cuh model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,)

$(HY4_FP8_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(HY4_FP8_TP16_SERVING_ADAPTER)): $(HY4_TP16_SOURCES) $(HY4_TP16_CONTRACT) modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h model-families/hy4/source/hy4_stage.cuh model-families/hy4/include/sparkpipe/spark_hy4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call HY4_TP16_LINK,-DHY4_FP8=1)

define GLM53_FULL_ADAPTER_RECIPE
@test -n "$(2)" -a -n "$(6)" || { echo "glm53_full: tools/glm52_model_contract.py gave no $(8) build identity" >&2; exit 1; }
@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DGLM53_FULL_CONTRACT_SHA256=\"$(2)\" -DGLM53_FULL_MODEL_REVISION=\"$(1)\" -DGLM53_FULL_LINEAR_CODEC=$(3) -DGLM53_FULL_EXPERT_CODEC=$(4) -DGLM53_FULL_ADAPTER_ID=\"$(5)\" -DGLM53_FULL_MODEL_ID=\"$(6)\" -DGLM53_FULL_MODULE_TAG=\"$(7)\" -I. -Iinclude -Isrc -Imodules/glm53_full_tp16_resident_decode_stage/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(GLM53_FULL_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(GLM53_FULL_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GLM53_FULL_TP16_SERVING_ADAPTER)): $(GLM53_FULL_TP16_SOURCES) model_contracts/glm52.json tools/glm52_model_contract.py modules/glm53_full_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_full_tp16_stage_model.h model-families/glm52/source/glm52_stage.cuh model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/source/glm52_row_shard.cuh model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call GLM53_FULL_ADAPTER_RECIPE,$(GLM53_FULL_TP16_REVISION),$(GLM53_FULL_TP16_CONTRACT_SHA256),SPARK_WEIGHT_CODEC_FP8_E4M3,SPARK_WEIGHT_CODEC_FP8_E4M3,glm53-full-tp16,zai-org/GLM-5.3,glm53_full_tp16_stage,fp8)

$(GLM53_FULL_BF16_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GLM53_FULL_BF16_TP16_SERVING_ADAPTER)): $(GLM53_FULL_TP16_SOURCES) model_contracts/glm52.json tools/glm52_model_contract.py modules/glm53_full_tp16_resident_decode_stage/include/sparkpipe/spark_glm53_full_tp16_stage_model.h model-families/glm52/source/glm52_stage.cuh model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/source/glm52_row_shard.cuh model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call GLM53_FULL_ADAPTER_RECIPE,$(GLM53_FULL_BF16_TP16_REVISION),$(GLM53_FULL_BF16_TP16_CONTRACT_SHA256),SPARK_WEIGHT_CODEC_BF16,SPARK_WEIGHT_CODEC_BF16,glm53-full-bf16-tp16,$(GLM53_FULL_BF16_TP16_MODEL_ID),glm53_full_bf16_tp16_stage,bf16)

$(AXK2_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(AXK2_TP16_SERVING_ADAPTER)): $(AXK2_TP16_SOURCES) $(AXK2_TP16_CONTRACT) modules/axk2_tp16_resident_decode_stage/include/sparkpipe/spark_axk2_tp16_stage_model.h model-families/glm52/source/glm52_stage.cuh model-families/glm52/include/sparkpipe/spark_glm52_family.h model-families/glm52/source/glm52_row_shard.cuh model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@test -n "$(AXK2_TP16_REVISION)" || { echo "axk2: $(AXK2_TP16_CONTRACT) names no revision" >&2; exit 1; }
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DAXK2_CONTRACT_SHA256=\"$(AXK2_TP16_CONTRACT_SHA256)\" -DAXK2_MODEL_REVISION=\"$(AXK2_TP16_REVISION)\" -I. -Iinclude -Isrc -Imodules/axk2_tp16_resident_decode_stage/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(AXK2_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

$(GEMMA4_26B_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(GEMMA4_26B_TP16_SERVING_ADAPTER)): $(GEMMA4_26B_TP16_SOURCES) $(GEMMA4_26B_TP16_CONTRACT) modules/gemma4_26b_resident_decode_stage/include/sparkpipe/spark_gemma4_26b_stage_model.h model-families/gemma4/source/gemma4_stage.cuh model-families/gemma4/include/sparkpipe/spark_gemma4_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DGEMMA4_26B_CONTRACT_SHA256=\"$(GEMMA4_26B_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/gemma4_26b_resident_decode_stage/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(GEMMA4_26B_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

define LING3_TP16_LINK
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,$(1) -I. -Iinclude -Isrc -Imodules/ling3_resident_decode_stage/include -Imodel-families/ling/source -Imodel-families/ling/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(LING3_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(LING3_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(LING3_FLASH_TP16_SERVING_ADAPTER)): $(LING3_FLASH_TP16_CONTRACT) $(LING3_TP16_SOURCES) modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h model-families/ling/source/ling_stage.cuh model-families/ling/include/sparkpipe/spark_ling_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call LING3_TP16_LINK,-DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\")

$(LING3_FIN_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(LING3_FIN_TP16_SERVING_ADAPTER)): $(LING3_FIN_TP16_CONTRACT) $(LING3_TP16_SOURCES) modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h model-families/ling/source/ling_stage.cuh model-families/ling/include/sparkpipe/spark_ling_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call LING3_TP16_LINK,-DLING3_FIN=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FIN_TP16_CONTRACT_SHA256)\")

$(LING31_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(LING31_FLASH_TP16_SERVING_ADAPTER)): $(LING3_FLASH_TP16_CONTRACT) $(LING3_TP16_SOURCES) modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h model-families/ling/source/ling_stage.cuh model-families/ling/include/sparkpipe/spark_ling_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call LING3_TP16_LINK,-DLING31_FLASH=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\")

$(LING32_AIR_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(LING32_AIR_TP16_SERVING_ADAPTER)): $(LING3_FLASH_TP16_CONTRACT) $(LING3_TP16_SOURCES) modules/ling3_resident_decode_stage/include/sparkpipe/spark_ling3_stage_model.h model-families/ling/source/ling_stage.cuh model-families/ling/include/sparkpipe/spark_ling_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	$(call LING3_TP16_LINK,-DLING32_AIR=1 -DLING3_CONTRACT_SHA256=\"$(LING3_FLASH_TP16_CONTRACT_SHA256)\")

$(SOLAR_OPEN2_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(SOLAR_OPEN2_TP16_SERVING_ADAPTER)): $(SOLAR_OPEN2_TP16_CONTRACT) $(SOLAR_OPEN2_TP16_SOURCES) modules/solar_open2_tp16_resident_decode_stage/include/sparkpipe/spark_solar_open2_tp16_stage_model.h model-families/ling/source/ling_stage.cuh model-families/ling/include/sparkpipe/spark_ling_family.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,-DSOLAR_OPEN2_CONTRACT_SHA256=\"$(SOLAR_OPEN2_TP16_CONTRACT_SHA256)\" -I. -Iinclude -Isrc -Imodules/solar_open2_tp16_resident_decode_stage/include -Imodel-families/ling/source -Imodel-families/ling/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(SOLAR_OPEN2_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi

DSV41_FLASH_ADAPTER_DEPS := $(DSV41_FLASH_TP16_SOURCES) $(DSV41_FLASH_TP16_CONTRACT) $(SKL2_DSV41_EMBEDDED) modules/dsv41_flash_resident_decode_stage/include/sparkpipe/spark_dsv41_flash_stage_model.h model-families/dsv41_flash/source/dsv41_flash_stage.cuh model-families/dsv41_flash/source/dsv41_flash_fused.cuh model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_stagepack.h include/sparkpipe/spark_stage_runner.h include/sparkpipe/spark_stage_runner_model.h include/sparkpipe/spark_stage_serving_adapter.h $(CUDA_HEADER_DEPS) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_family.h include/sparkpipe/spark_row_file.h
define DSV41_FLASH_LINK
	@if command -v $(NVCC) >/dev/null 2>&1; then $(call nvcc_module,$(4) -DDSV41_FLASH_TP_DEGREE=$(1) -DDSV41_FLASH_ADAPTER_ID=\"$(2)\" -DDSV41_FLASH_MODULE_TAG=\"$(3)\" -DDSV41_FLASH_CONTRACT_SHA256=\"$(DSV41_FLASH_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/dsv41_flash_resident_decode_stage/include -Imodel-families/dsv41_flash/source -Imodel-families/dsv41_flash/include -Imodel-families/common/include -Xcompiler -fPIC $(SHARED_LIBRARY_FLAGS) $(DSV41_FLASH_TP16_SOURCES) runtime/json.c runtime/filesystem.c src/spark_status.c $(ADAPTER_LIBRARIES) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(ADAPTER_DEVICE_LINK)); else echo "SKIP $@ (nvcc unavailable on this host; spark-gated artifact)"; fi
endef

$(DSV41_FLASH_TP16_SERVING_ADAPTER) $(call NVRM_TWIN,$(DSV41_FLASH_TP16_SERVING_ADAPTER)): $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(call DSV41_FLASH_LINK,16u,dsv41_flash-tp16,dsv41_flash_stage)

build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT) $(call NVRM_TWIN,build/libdsv41_flash_tp4_serving_adapter.$(SHARED_LIBRARY_EXT)): $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(call DSV41_FLASH_LINK,4u,dsv41_flash-tp4,dsv41_flash_tp4_stage)

build/libdsv41_flash_rows16_serving_adapter.$(SHARED_LIBRARY_EXT): $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(call DSV41_FLASH_LINK,16u,dsv41_flash-rows16,dsv41_flash_rows16_stage,-DDSV41_FLASH_ROWS=1)

DSV41_DECODE_REPLAY_SOURCES := tools/dsv41_flash_decode_replay.cu runtime/json.c runtime/filesystem.c src/spark_status.c

build/dsv41_flash_decode_replay: $(DSV41_DECODE_REPLAY_SOURCES) $(DSV41_FLASH_ADAPTER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -DDSV41_FLASH_TP_DEGREE=4u -DDSV41_FLASH_ADAPTER_ID=\"dsv41_flash-tp4\" -DDSV41_FLASH_MODULE_TAG=\"dsv41_flash_tp4_stage\" \
		-DDSV41_FLASH_CONTRACT_SHA256=\"$(DSV41_FLASH_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/dsv41_flash_resident_decode_stage/include \
		-Imodel-families/dsv41_flash/source -Imodel-families/dsv41_flash/include -Imodel-families/common/include -Xcompiler -pthread \
		$(DSV41_DECODE_REPLAY_SOURCES) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@

DSV41_FUSED_EXACT_SOURCES := tests/cuda/dsv41_flash_fused_exact.cu runtime/json.c runtime/filesystem.c src/spark_status.c

build/test_dsv41_flash_fused_exact: $(DSV41_FUSED_EXACT_SOURCES) $(DSV41_FLASH_ADAPTER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -DDSV41_FLASH_TP_DEGREE=4u -DDSV41_FLASH_ADAPTER_ID=\"dsv41_flash-tp4\" -DDSV41_FLASH_MODULE_TAG=\"dsv41_flash_tp4_stage\" \
		-DDSV41_FLASH_CONTRACT_SHA256=\"$(DSV41_FLASH_TP16_CONTRACT_SHA256)\" -I. -Ibuild -Iinclude -Isrc -Imodules/dsv41_flash_resident_decode_stage/include \
		-Imodel-families/dsv41_flash/source -Imodel-families/dsv41_flash/include -Imodel-families/common/include -Xcompiler -pthread \
		$(DSV41_FUSED_EXACT_SOURCES) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -ldl $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; \
	else echo "SKIP test_dsv41_flash_fused_exact (no nvcc on this host)"; fi

build/test_model_resident_reconnect: tests/test_model_resident_reconnect.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_resident_reconnect.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_resident_end_to_end: tests/test_model_resident_end_to_end.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c build/sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_resident_end_to_end.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_gemm_descriptor_cache: tests/test_gemm_descriptor_cache.cpp tests/cuda_driver_stub/stub.c runtime/gemm_descriptor_cache.h | build
	$(CXX) -x c++ -Itests/cuda_driver_stub -O2 -Wall -Wextra -c tests/cuda_driver_stub/stub.c -o build/test_gemm_descriptor_cache_stub.o
	$(CXX) $(CPPFLAGS) -I. -Itests/cuda_driver_stub $(CXXFLAGS) tests/test_gemm_descriptor_cache.cpp build/test_gemm_descriptor_cache_stub.o $(LDFLAGS) $(LDLIBS) -o $@

build/test_tensor_map_encode: tests/test_tensor_map_encode.c tests/cuda_driver_stub/stub.c runtime/tensor_map.h inference/kernels/tensor_map.cuh | build
	$(CXX) -x c++ -Itests/cuda_driver_stub -O2 -Wall -Wextra -c tests/cuda_driver_stub/stub.c -o build/test_tensor_map_encode_stub.o
	$(CXX) -x c++ -D__host__= -D__device__= -D__forceinline__=inline $(CORE_INCLUDE_FLAGS) -Itests/cuda_driver_stub $(CXXFLAGS) -Wno-unused-function tests/test_tensor_map_encode.c -x none build/test_tensor_map_encode_stub.o $(LDFLAGS) $(LDLIBS) -o $@

build/test_kv_geometry: tests/test_kv_geometry.cc inference/kernels/kv.cuh | build
	$(CXX) $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/glm52/include $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_mma_fragment_mapping: tests/test_mma_fragment_mapping.c tests/host_cuda/lm_host_cuda.cuh inference/kernels/mma.cuh inference/kernels/layout.cuh inference/kernels/dtype.cuh | build
	$(HOST_CUDA_CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function -Wno-unknown-pragmas -Itests/host_cuda/shim -I. -Itests/host_cuda -Imodel-families/common/include -Iinclude -x c++ $< -o $@

build/test_launch: tests/test_launch.c runtime/launch.h inference/kernels/layout.cuh | build
	$(CXX) -x c++ -D__host__= -D__device__= $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_tensor_map_geometry: tests/test_tensor_map_geometry.c inference/kernels/tensor_map.cuh | build
	$(CC) $(CPPFLAGS) -I. $(CFLAGS) tests/test_tensor_map_geometry.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_json: tests/test_json.c $(COMPILER_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_quant_arm: tests/test_quant_arm.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_fabric_topology: tests/test_fabric_topology.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_hidden_transport: tests/test_hidden_transport.c $(COMMON_LIBRARY) $(TEST_HIDDEN_TRANSPORT_MODULE)
	$(CC) $(CPPFLAGS) -Itests -DSPARK_TEST_HIDDEN_TRANSPORT_MODULE_PATH=\"$(TEST_HIDDEN_TRANSPORT_MODULE)\" $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_hidden_transport_rdma_control: tests/test_hidden_transport_rdma_control.c ring/transport/rdma_control.c include/sparkpipe/spark_hidden_transport_rdma_control.h
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_hidden_transport_rdma_control.c ring/transport/rdma_control.c $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_draft_bridge: tests/test_draft_bridge.c ring/transport/draft_bridge.c include/sparkpipe/spark_draft_bridge.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_draft_bridge.c ring/transport/draft_bridge.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_draft_server: tests/test_draft_server.c include/sparkpipe/spark_draft_server.h include/sparkpipe/spark_draft_bridge.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_draft_server.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lpthread -o $@

build/test_tap_stream_reader: tests/test_tap_stream_reader.c include/sparkpipe/spark_tap_stream_reader.h include/sparkpipe/spark_tap_stream.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_tap_stream_reader.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_draftd: node/draftd.c include/sparkpipe/spark_draft_server.h include/sparkpipe/spark_tap_stream_reader.h $(CORE_LIBRARY) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) node/draftd.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_row_layout_round_span: tests/test_row_layout_round_span.c include/sparkpipe/spark_row_layout.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_row_layout_round_span.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_release: tests/test_release.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/libdsv41_flash_kernels.so: tests/dsv41_flash_kernel_lib.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_kernels.cuh tests/cuda/dsv41_flash_hc_reference.cuh inference/kernels/dtype.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Xcompiler -fPIC -shared $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP libdsv41_flash_kernels (no nvcc on this host)"; fi

build/test_dsv41_flash_layer: tests/test_dsv41_flash_layer.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_kernels.cuh tests/cuda/dsv41_flash_hc_reference.cuh inference/kernels/dtype.cuh include/sparkpipe/spark_kv_shard.h $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_flash_layer (no nvcc on this host)"; fi

build/test_dsv41_flash_kernels: tests/test_dsv41_flash_kernels.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_kernels.cuh inference/kernels/dtype.cuh inference/kernels/topk_exact.cuh inference/kernels/index_shard.cuh include/sparkpipe/spark_kv_shard.h $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_flash_kernels (no nvcc on this host)"; fi

build/test_dsv41_flash_moe_slices: tests/test_dsv41_flash_moe_slices.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh inference/kernels/moe_local.cuh inference/kernels/route.cuh inference/kernels/skinny.cuh inference/kernels/cell_mma.cuh inference/kernels/cell_pack.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_flash_moe_slices (no nvcc on this host)"; fi

build/test_dsv41_flash_landing: tests/test_dsv41_flash_landing.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh inference/kernels/attn_shard.cuh inference/kernels/kv_shard.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_flash_landing (no nvcc on this host)"; fi
build/test_grouped_experts_bands_cuda: tests/cuda/grouped_experts_bands_cuda.cu $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(KERNEL_TEST_NVCC) $< $(KERNEL_TEST_CUDA_LINK) -o $@; else echo "SKIP test_grouped_experts_bands_cuda (no nvcc on this host)"; fi
build/test_dsv41_window_fold: tests/test_dsv41_window_fold.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_attend.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_window_fold (no nvcc on this host)"; fi
build/test_dsv41_shared_split: tests/test_dsv41_shared_split.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_shared_split (no nvcc on this host)"; fi
build/test_dsv41_exchange: tests/test_dsv41_exchange.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_exchange (no nvcc on this host)"; fi
build/test_dsv41_hc_mix: tests/test_dsv41_hc_mix.cu $(SKL2_DSV41_EMBEDDED) inference/kernels/hc.cuh model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_hc_mix (no nvcc on this host)"; fi
build/test_skinny_rows: tests/test_skinny_rows.cu inference/kernels/skinny.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@; else echo "SKIP test_skinny_rows (no nvcc on this host)"; fi
build/test_gemma4_verify_frames: tests/test_gemma4_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/gemma4/source/gemma4_stage.cuh $(wildcard modules/gemma4_31b_resident_decode_stage/source/*.cu modules/gemma4_26b_resident_decode_stage/source/*.cu modules/muse_glimmer_tp16_resident_decode_stage/source/*.cu modules/laguna_tp16_resident_decode_stage/source/*.cu modules/kexaone2_tp16_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/gemma4/include -Imodel-families/gemma4/source -Imodules/gemma4_31b_resident_decode_stage/include -Imodules/gemma4_26b_resident_decode_stage/include -Imodules/muse_glimmer_tp16_resident_decode_stage/include -Imodules/laguna_tp16_resident_decode_stage/include -Imodules/kexaone2_tp16_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_gemma4_verify_frames (no nvcc on this host)"; fi
build/test_ling_verify_frames: tests/test_ling_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/ling/source/ling_stage.cuh $(wildcard modules/solar_open2_tp16_resident_decode_stage/source/*.cu modules/ling3_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/ling/include -Imodel-families/ling/source -Imodules/solar_open2_tp16_resident_decode_stage/include -Imodules/ling3_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_ling_verify_frames (no nvcc on this host)"; fi
build/test_qwen38_verify_frames: tests/test_qwen38_verify_frames.cu tests/cuda/verify_frames_common.cuh $(SKL2_QWEN38_EMBEDDED) model-families/qwen38/source/qwen38_hybrid_stage.cuh $(wildcard modules/qwen38_27b_resident_decode_stage/source/*.cu modules/qwen38_max_resident_decode_stage/source/*.cu modules/qwen38_flash_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -DQWEN38_27B_TP_DEGREE=16u -DQWEN38_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_NVFP4_E2M1 -DQWEN38_FLASH_PLE_TABLE_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -I. -Ibuild -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodules/qwen38_27b_resident_decode_stage/include -Imodules/qwen38_max_resident_decode_stage/include -Imodules/qwen38_flash_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_qwen38_verify_frames (no nvcc on this host)"; fi
build/test_qwen38_verify_frames_bf16: tests/test_qwen38_verify_frames.cu tests/cuda/verify_frames_common.cuh $(SKL2_QWEN38_EMBEDDED) model-families/qwen38/source/qwen38_hybrid_stage.cuh $(wildcard modules/qwen38_27b_resident_decode_stage/source/*.cu modules/qwen38_max_resident_decode_stage/source/*.cu modules/qwen38_flash_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -DQWEN38_27B_TP_DEGREE=16u -DQWEN38_FLASH_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16 -DQWEN38_FLASH_PLE_TABLE_CODEC=SPARK_WEIGHT_CODEC_BF16 -I. -Ibuild -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/qwen38/source -Imodel-families/qwen38/include -Imodules/qwen38_27b_resident_decode_stage/include -Imodules/qwen38_max_resident_decode_stage/include -Imodules/qwen38_flash_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_qwen38_verify_frames_bf16 (no nvcc on this host)"; fi
build/test_glm52_verify_frames: tests/test_glm52_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/glm52/source/glm52_stage.cuh $(wildcard modules/glm53_full_tp16_resident_decode_stage/source/*.cu modules/axk2_tp16_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -DGLM53_FULL_LINEAR_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -DGLM53_FULL_EXPERT_CODEC=SPARK_WEIGHT_CODEC_FP8_E4M3 -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodules/glm53_full_tp16_resident_decode_stage/include -Imodules/axk2_tp16_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_glm52_verify_frames (no nvcc on this host)"; fi
build/test_glm52_verify_frames_bf16: tests/test_glm52_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/glm52/source/glm52_stage.cuh $(wildcard modules/glm53_full_tp16_resident_decode_stage/source/*.cu modules/axk2_tp16_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -DGLM53_FULL_LINEAR_CODEC=SPARK_WEIGHT_CODEC_BF16 -DGLM53_FULL_EXPERT_CODEC=SPARK_WEIGHT_CODEC_BF16 -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodules/glm53_full_tp16_resident_decode_stage/include -Imodules/axk2_tp16_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_glm52_verify_frames_bf16 (no nvcc on this host)"; fi
build/test_four_family_tap_plan: tests/test_four_family_tap_plan.cu tests/cuda/verify_frames_common.cuh $(SKL2_GLM5NEXT_EMBEDDED) model-families/glm52/source/glm52_stage.cuh model-families/glm5_next/source/glm5_next_stage.cuh model-families/glm5_next/source/glm5_next_moe.cuh model-families/glm5_next/source/glm5_next_stage_model.cuh model-families/gemma4/source/gemma4_stage.cuh $(wildcard modules/glm53_full_tp16_resident_decode_stage/source/*.cu modules/axk2_tp16_resident_decode_stage/source/*.cu modules/glm53_flash_tp16_resident_decode_stage/source/*.cu modules/kexaone2_tp16_resident_decode_stage/source/*.cu modules/gemma4_31b_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/glm52/source -Imodel-families/glm52/include -Imodel-families/glm5_next/source -Imodel-families/glm5_next/include -Imodel-families/gemma4/source -Imodel-families/gemma4/include -Imodules/glm53_full_tp16_resident_decode_stage/include -Imodules/axk2_tp16_resident_decode_stage/include -Imodules/glm53_flash_tp16_resident_decode_stage/include -Imodules/kexaone2_tp16_resident_decode_stage/include -Imodules/gemma4_31b_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_four_family_tap_plan (no nvcc on this host)"; fi
build/test_hy4_verify_frames: tests/test_hy4_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/hy4/source/hy4_stage.cuh $(wildcard modules/hy4_tp16_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/hy4/include -Imodel-families/hy4/source -Imodules/hy4_tp16_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_hy4_verify_frames (no nvcc on this host)"; fi
build/test_exact_grouped_experts: tests/test_exact_grouped_experts.cu tests/cuda/verify_frames_common.cuh inference/kernels/skinny.cuh inference/kernels/weight_codec.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@; else echo "SKIP test_exact_grouped_experts (no nvcc on this host)"; fi
build/test_exact_dense_rows: tests/test_exact_dense_rows.cu tests/cuda/verify_frames_common.cuh inference/kernels/skinny.cuh inference/kernels/weight_codec.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@; else echo "SKIP test_exact_dense_rows (no nvcc on this host)"; fi
build/exact_dense_rows_bench: tools/exact_dense_rows_bench.cu inference/kernels/skinny.cuh inference/kernels/weight_codec.cuh model-families/glm52/include/sparkpipe/spark_glm52_model.h modules/hy4_tp16_resident_decode_stage/include/sparkpipe/spark_hy4_tp16_stage_model.h $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include -Imodel-families/glm52/include -Imodel-families/hy4/include -Imodules/hy4_tp16_resident_decode_stage/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@
build/exact_grouped_experts_bench: tools/exact_grouped_experts_bench.cu inference/kernels/skinny.cuh inference/kernels/weight_codec.cuh model-families/glm52/include/sparkpipe/spark_glm52_model.h $(CUDA_HEADER_DEPS) | build
	$(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Imodel-families/common/include -Imodel-families/glm52/include $< -L$(CUDA_HOME)/lib64 -lcudart -o $@
build/test_mimo26_verify_frames: tests/test_mimo26_verify_frames.cu tests/cuda/verify_frames_common.cuh model-families/mimo26/source/mimo26_stage.cuh $(wildcard modules/mimo26_flash_tp16_resident_decode_stage/source/*.cu modules/mimo26_pro_tp16_resident_decode_stage/source/*.cu) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/mimo26/include -Imodel-families/mimo26/source -Imodules/mimo26_flash_tp16_resident_decode_stage/include -Imodules/mimo26_pro_tp16_resident_decode_stage/include $< runtime/json.c runtime/filesystem.c src/spark_status.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) -Xcompiler -pthread -ldl $(DEVICE_CUDA_NVCC_LINK) $(SPARKPIPE_CUDA_RUNTIME_LINK) -lcuda -o $@; else echo "SKIP test_mimo26_verify_frames (no nvcc on this host)"; fi

build/test_dsv41_flash_rope_parity: tests/test_dsv41_flash_rope_parity.cu $(SKL2_DSV41_EMBEDDED) model-families/dsv41_flash/source/dsv41_flash_stage_kernels.cuh model-families/dsv41_flash/source/dsv41_flash_kernels.cuh inference/kernels/dtype.cuh $(CUDA_HEADER_DEPS) | build
	@if command -v $(NVCC) >/dev/null 2>&1; then $(NVCC) -std=c++17 $(NVCCFLAGS) -I. -Ibuild -Iinclude -Imodel-families/common/include $< -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $@; else echo "SKIP test_dsv41_flash_rope_parity (no nvcc on this host)"; fi

build/test_rope_plan: tests/test_rope_plan.c model-families/common/include/sparkpipe/spark_rope_plan.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -Imodel-families/common/include $< -lm -o $@

build/test_glm52_stagepack: tests/test_glm52_stagepack.c model-families/glm52/include/sparkpipe/spark_glm52_stagepack.h
	$(CC) $(GLM52_INCLUDE_FLAGS) \
		$(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_gemm_tile_k_fallback: tests/test_gemm_tile_k_fallback.c runtime/launch.h inference/kernels/layout.cuh | build
	$(CXX) -x c++ -D__host__= -D__device__= $(CPPFLAGS) $(CXXFLAGS) -Wno-unused-function $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_serial_tp_replay: tests/test_serial_tp_replay.c tests/serial_tp_replay.c tests/serial_tp_replay.h | build
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) tests/test_serial_tp_replay.c tests/serial_tp_replay.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_tokenizer: tests/test_tokenizer.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tiktoken_compiled: tests/test_tiktoken_compiled.c $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_tokenizer_sidecar: tests/test_tokenizer_sidecar.c $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_api_text: tests/test_model_api_text.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/sparkpipe_model_api build/sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_API_PATH=\"build/sparkpipe_model_api\" -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_PATH=\"$(TEST_MODEL_SERVING_RECURRENT_CHECKPOINTS_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_model_api_text.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_system_loopback: tests/test_system_loopback.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c tests/fixtures/model_serving_adapter_config.json build/sparkpipe_model_api build/sparkpipe_model_residentd $(TEST_MODEL_SERVING_ADAPTER_MODULE) $(TEST_MODEL_RESIDENT_TRANSPORT_MODULE) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) -DTEST_MODEL_API_PATH=\"build/sparkpipe_model_api\" -DTEST_MODEL_RESIDENTD_PATH=\"build/sparkpipe_model_residentd\" -DTEST_MODEL_SERVING_ADAPTER_PATH=\"$(TEST_MODEL_SERVING_ADAPTER_MODULE)\" -DTEST_MODEL_RESIDENT_TRANSPORT_PATH=\"$(TEST_MODEL_RESIDENT_TRANSPORT_MODULE)\" $(CFLAGS) tests/test_system_loopback.c tests/fixtures/model_resident_deployment_fixture.c tests/fixtures/test_child_guard.c tests/fixtures/test_tcp_port.c $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_model_description: tests/test_model_description.c $(COMPILER_LIBRARY) $(CORE_LIBRARY)
	$(CC) $(CORE_INCLUDE_FLAGS) -Itests $(CFLAGS) $< $(COMPILER_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_stage_module_claims: tests/test_stage_module_claims.c runtime/stage_module_claims.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_stage_module_claims.c runtime/stage_module_claims.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES := tests/test_stage_kv_layout_digest.c runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c
build/test_stage_kv_layout_digest: $(STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $(STAGE_KV_LAYOUT_DIGEST_TEST_SOURCES) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_BINDING_TEST_SOURCES := tests/test_stage_kv_binding.c runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c $(SPARKPIPE_WEIGHTD_SOURCES)
build/test_stage_kv_binding: $(STAGE_KV_BINDING_TEST_SOURCES) tests/test_weightd_kv_server.h tests/test_stderr_capture.h $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Imodel-families/common/include $(CFLAGS) $(STAGE_KV_BINDING_TEST_SOURCES) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_SHARED_PREFIX_TEST_SOURCES := tests/test_stage_kv_shared_prefix.c runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c $(SPARKPIPE_WEIGHTD_SOURCES)
build/test_stage_kv_shared_prefix: $(STAGE_KV_SHARED_PREFIX_TEST_SOURCES) tests/test_weightd_kv_server.h tests/test_stderr_capture.h $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Imodel-families/common/include $(CFLAGS) $(STAGE_KV_SHARED_PREFIX_TEST_SOURCES) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

STAGE_KV_POOL_RESIZE_TEST_SOURCES := tests/test_stage_kv_pool_resize.c runtime/stage_kv_binding.c runtime/kv_device_copy.c runtime/stage_module_claims.c $(DEVICE_CUDA_STUB_TEST_SOURCES) cache/kv_cache.c cache/kv_page_cache.c cache/kv_page_store.c cache/kv_snapshot.c cache/kv_model_table.c $(SPARKPIPE_WEIGHTD_SOURCES)
build/test_stage_kv_pool_resize: $(STAGE_KV_POOL_RESIZE_TEST_SOURCES) tests/test_weightd_kv_server.h tests/test_stderr_capture.h $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Imodel-families/common/include $(CFLAGS) $(STAGE_KV_POOL_RESIZE_TEST_SOURCES) $(SPARKPIPE_TP_DEVICE_TEST_CUDA_STUB_SOURCE) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/sparkpipe_weightd: node/weightd.c node/weightd_mesh.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -libverbs -lmlx5 -o $@

build/sparkpipe_weightsd: node/weightd.c node/weightd_mesh.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -libverbs -lmlx5 -o $@

build/glm5_next_experts_manifest: tools/glm5_next_experts_manifest.c runtime/spark_weightd_manifest.c include/sparkpipe/spark_weightd_manifest.h include/sparkpipe/spark_expert_planes.h $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Imodel-families/glm5_next/include $(CFLAGS) tools/glm5_next_experts_manifest.c runtime/spark_weightd_manifest.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

DSV41_FLASH_PACK_TOOL_FLAGS := $(CORE_INCLUDE_FLAGS) -Imodel-families/common/include -Imodel-families/dsv41_flash/include -D_FILE_OFFSET_BITS=64
DSV41_FLASH_PACK_FORMAT_HEADER := model-families/dsv41_flash/include/sparkpipe/spark_dsv41_flash_stagepack.h

build/dsv41_flash_pack_synthesize: tools/dsv41_flash_pack_synthesize.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/dsv41_flash_experts_manifest: tools/dsv41_flash_experts_manifest.c src/spark_ck128.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< src/spark_ck128.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_dsv41_flash_pack_contract: tests/test_dsv41_flash_pack_contract.c src/spark_ck128.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< src/spark_ck128.c $(LDFLAGS) $(LDLIBS) -o $@

build/test_dsv41_flash_pack_directory: tests/test_dsv41_flash_pack_directory.c $(DSV41_FLASH_PACK_FORMAT_HEADER) | build
	$(CC) $(DSV41_FLASH_PACK_TOOL_FLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/test_row_file: tests/test_row_file.c runtime/row_file.c include/sparkpipe/spark_row_file.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) tests/test_row_file.c runtime/row_file.c src/spark_status.c $(LDLIBS) -o $@

build/test_named_pack_bind: tests/test_named_pack_bind.c include/sparkpipe/spark_named_pack_bind.h $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $< $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(MODEL_COMMON_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightd_lazy_consumer: tools/weightd_lazy_consumer.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightd_receipt: tools/weightd_receipt.c runtime/spark_weightd_receipt.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/sparkpipe_mesh_status: tools/mesh_status.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightdctl: tools/weightdctl.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightd_execute_probe: tools/weightd_execute_probe.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightd_route_probe: tools/weightd_route_probe.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/multi_dev_smoke: tools/multi_dev_smoke.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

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

build/obj/drafter/%.o: %.c | build
	@mkdir -p $(dir $@) && $(CC) $(CORE_INCLUDE_FLAGS) -I$(CUDA_HOME)/include -Imodel-families/common/include $(CFLAGS) -fPIC -c $< -o $@

$(K31_DSPARK_DRAFTER_MODULE): modules/k31_dspark_draft_stage/source/spark_k31_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(DSV41_DSPARK_DRAFTER_MODULE): modules/dsv41_dspark_draft_stage/source/spark_dsv41_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(QWEN38_DSPINE_DRAFTER_MODULE): modules/qwen38_dspine_draft_stage/source/spark_qwen38_dspine_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(GLM53_DSPARK_DRAFTER_MODULE): modules/glm53_dspark_draft_stage/source/spark_glm53_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh inference/kernels/dspark_standard_transformer.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/glm52/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(QWEN38_MAX_DSPARK_DRAFTER_MODULE): modules/qwen38_max_dspark_draft_stage/source/spark_qwen38_max_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh inference/kernels/dspark_standard_transformer.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(KEXAONE2_DSPARK_DRAFTER_MODULE): modules/kexaone2_dspark_draft_stage/source/spark_kexaone2_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh inference/kernels/dspark_standard_transformer.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(GLM53_FLASH_DFLASH2_DRAFTER_MODULE): modules/glm53_flash_dflash2_draft_stage/source/spark_glm53_flash_dflash2_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h model-families/glm52/include/sparkpipe/spark_glm52_model.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include -Imodel-families/glm52/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(AXK2_DSPARK_DRAFTER_MODULE): modules/axk2_dspark_draft_stage/source/spark_axk2_dspark_module.cu inference/kernels/drafter_blackwell.cuh inference/kernels/dspark_draft_stage_common.cuh inference/kernels/dspark_standard_transformer.cuh include/sparkpipe/spark_drafter_module.h include/sparkpipe/spark_draft_tree_pack.h $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 $(NVCCFLAGS) -cudart shared -Xcompiler -fPIC -shared -I. -Iinclude -Isrc -Imodel-families/common/include $< $(DRAFTER_DEVICE_OBJECTS) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath,$(CUDA_HOME)/lib64 -Xlinker --no-undefined -o $@.tmp
	python3 -I skl2/tools/kernel_spill_audit.py --cuobjdump $(DRAFTER_CUOBJDUMP) --kernel '' $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

drafter-modules: $(DRAFTER_MODULES)

build/k31_dspark_context_probe: tools/k31_dspark_context_probe.c include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/k31_dspark_block_probe: tools/k31_dspark_block_probe.c tools/drafter_block_probe_common.h include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/dsv41_dspark_block_probe: tools/dsv41_dspark_block_probe.c tools/drafter_block_probe_common.h include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

build/qwen38_dspine_block_probe: tools/qwen38_dspine_block_probe.c tools/drafter_block_probe_common.h include/sparkpipe/spark_drafter_module.h | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< -ldl -o $@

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

build/drafter_module_replay: tools/drafter_module_replay.c include/sparkpipe/spark_drafter_module.h $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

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

build/test_weightd: tests/test_weightd.c tests/fixtures/test_child_guard.c tests/test_stderr_capture.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build build/sparkpipe_weightd
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -DSPARK_TEST_WEIGHTD_BINARY=\"build/sparkpipe_weightd\" $(CFLAGS) $(filter-out %.h,$^) $(LDFLAGS) -o $@

build/test_weightd_receipt: tests/test_weightd_receipt.c runtime/spark_weightd_receipt.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_attach: tests/test_weightd_attach.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@
build/test_weightd_expert: tests/test_weightd_expert.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_expert_working_set: tests/test_expert_working_set.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

.PHONY: test-graph-reloc-gpu

build/test_weightd_map: tests/test_weightd_map.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_mesh_mock: tests/test_weightd_mesh_mock.c node/weightd_mesh.c tests/ibv_stub/verbs.c tests/cuda_stub/cuda_runtime_stub.c tests/ibv_stub/infiniband/verbs.h tests/ibv_stub/sys/mman.h $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) -Itests/ibv_stub -DSPARK_WEIGHTD_MESH_DIR=\"/tmp/spark-weightd-mesh-mock\" $(CFLAGS) tests/test_weightd_mesh_mock.c tests/ibv_stub/verbs.c tests/cuda_stub/cuda_runtime_stub.c $(DEVICE_CUDA_STUB_TEST_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weight_stream_links: tests/test_weight_stream_links.c ring/transport/weight_stream.c tests/ibv_stub/verbs.c tests/ibv_stub/infiniband/verbs.h $(RUNTIME_LIBRARY) $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) -Itests/ibv_stub $(CFLAGS) tests/test_weight_stream_links.c tests/ibv_stub/verbs.c $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_module_library: tests/test_module_library.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(TEST_VALIDATOR_CHANGED) $(COMPILER_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@
build/test_speculation_lookup_draft: tests/test_speculation_lookup_draft.c include/sparkpipe/spark_speculation_lookup_draft.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_lookup_draft.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_topk_exact_plan: tests/test_topk_exact_plan.c inference/kernels/topk_exact_plan.h
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_topk_exact_plan.c $(LDFLAGS) -o $@

build/test_speculation_frame: tests/test_speculation_frame.c include/sparkpipe/spark_speculation_frame.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_frame.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@

build/test_speculation_tree_frame: tests/test_speculation_tree_frame.c include/sparkpipe/spark_speculation_tree_frame.h include/sparkpipe/spark_speculation_frame.h include/sparkpipe/spark_draft_tree_pack.h $(CORE_LIBRARY)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_speculation_tree_frame.c $(CORE_LIBRARY) $(LDFLAGS) $(LDLIBS) -lm -o $@


build/test_driver_compiler: tests/test_driver_compiler.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_orchestrator: tests/test_orchestrator.c $(TEST_SUPPORT_OBJECT) $(TEST_MODULE_LINK_UNITS) $(TEST_VALIDATOR) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY)
	$(CC) $(CPPFLAGS) -Itests $(CFLAGS) $< $(TEST_SUPPORT_OBJECT) $(COMPILER_LIBRARY) $(RUNTIME_LIBRARY) $(COMMON_LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

build/test_weight_codec: tests/test_weight_codec.c include/sparkpipe/spark_weight_codec.h
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

TEST_EXCLUDE ?=

stray-fixtures:
	python3 tools/stray_fixture_processes.py $(if $(STRAY_UNDER),--under $(STRAY_UNDER))

.PHONY: stray-fixtures

test: all $(TEST_BINARIES) $(PYTHON_TEST_BINARIES)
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

NVRM_FLAVOUR_GOALS += clean
clean:
	rm -rf build

-include $(ALL_HOST_OBJECTS:.o=.d) $(TEST_SUPPORT_OBJECT:.o=.d) \
    $(TEST_MODULE_DEPENDENCIES) $(wildcard build/*.d)

build/test_weightd_direct: tests/test_weightd_direct.c runtime/spark_weightd_direct.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/pack_stream_bench: tools/pack_stream_bench.c runtime/spark_weightd_direct.c runtime/spark_weightd_manifest.c $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_weightd_worker: tests/test_weightd_worker.c runtime/spark_weightd_worker.c $(DEVICE_CUDA_STUB_TEST_SOURCES) tests/cuda_stub/cuda_runtime_stub.c | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CUDA_STUB_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

build/test_weightd_pacer: tests/test_weightd_pacer.c runtime/spark_weightd_pacer.c include/sparkpipe/spark_weightd_pacer.h $(CORE_LIBRARY) | build
	$(CC) $(CORE_INCLUDE_FLAGS) $(CFLAGS) $(filter %.c %.a,$^) $(LDFLAGS) -o $@

build/weightd_peer_route_probe: tools/weightd_peer_route_probe.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/weightd_warm: tools/weightd_warm.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

build/mesh_register_attach_repro: tools/mesh_register_attach_repro.c $(WEIGHTD_DEVICE_SOURCES) $(RUNTIME_LIBRARY) $(CORE_LIBRARY) $(SPARKPIPE_HOST_CUDA_STUB_SOURCE) | build
	$(CC) $(MODEL_COMMON_INCLUDE_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(LDLIBS) $(SPARKPIPE_CUDA_RUNTIME_LINK) -o $@

.PHONY: test_station
test_station: build/test_tiktoken_compiled  $(RUNTIME_LIBRARY)
	python3 tests/test_spark_station.py
	python3 tests/test_spark_tiktoken_compile.py
	python3 tests/test_kv_failure_host.py
	python3 tests/test_frame_error_host.py

ifeq ($(SPARKPIPE_DEVICE),nvrm)
NVRM_UNPORTED_GOALS := $(filter-out $(NVRM_FLAVOUR_GOALS),$(or $(MAKECMDGOALS),all))
ifneq ($(NVRM_UNPORTED_GOALS),)
$(error SPARKPIPE_DEVICE=nvrm builds $(strip $(NVRM_FLAVOUR_GOALS)); $(NVRM_UNPORTED_GOALS) still call the CUDA runtime)
endif
endif

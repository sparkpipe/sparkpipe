#pragma once
#include <stdint.h>
#include "sparkpipe/spark_weightd_manifest.h"

typedef SparkStatus (*SparkWeightdSpinePace)(void *context, uint64_t bytes);
typedef SparkStatus (*SparkWeightdSpineEnsure)(void *context, uint64_t offset, uint64_t bytes);

typedef struct SparkWeightdSpineRequest {
	const char *pack_path;
	int32_t fd;
	const SparkWeightdManifest *manifest;
	uint64_t pack_bytes;
	const char *sha256;
	void *destination;
	uint64_t capacity;
	SparkWeightdSpineEnsure ensure;
	void *ensure_context;
} SparkWeightdSpineRequest;

#ifdef __cplusplus
extern "C" {
#endif

SparkStatus SparkWeightdSpineRun(const SparkWeightdSpineRequest *request);
SparkStatus SparkWeightdSpinePreload(
	int32_t fd,
	const SparkWeightdManifest *manifest,
	void *device_base,
	SparkWeightdSpinePace pace,
	void *pace_context);

#ifdef __cplusplus
}
#endif

#define SparkWeightdSpineLoadEnsured(path, fd, manifest, pbytes, sha, dst, cap, ens, ctx) \
	SparkWeightdSpineRun(&(const SparkWeightdSpineRequest){ \
		(path), (fd), (manifest), (pbytes), (sha), (dst), (cap), (ens), (ctx) })

#define SparkWeightdSpineLoad(path, fd, manifest, pbytes, sha, dst, cap) \
	SparkWeightdSpineRun(&(const SparkWeightdSpineRequest){ \
		(path), (fd), (manifest), (pbytes), (sha), (dst), (cap), 0, 0 })

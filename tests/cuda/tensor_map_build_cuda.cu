#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "sparkpipe/spark_device.h"
#include "inference/kernels/tma.cuh"

#define BUILD_HOST 0
#define BUILD_DEVICE 1
#define BUILD_STRIDES_SHIFTED 2

static int build_mode;
static unsigned build_failures;
static FILE *build_out;
static CUmodule build_module;
static CUfunction build_function;

static uint64_t BuildHash(uint64_t value)
{
	value ^= value >> 33;
	value *= 0xff51afd7ed558ccdull;
	value ^= value >> 33;
	value *= 0xc4ceb9fe1a85ec53ull;
	value ^= value >> 33;
	return(value);
}

static void BuildEmit(const char *what, const void *bytes, uint64_t count)
{
	uint64_t digest = 1469598103934665603ull;
	for ( uint64_t index = 0u; index < count; ++index )
		digest = (digest ^ ((const uint8_t *)bytes)[index]) * 1099511628211ull;
	fprintf(build_out,"%s %llu %016llx ok\n",what,(unsigned long long)count,(unsigned long long)digest);
}

static __global__ void TestTmaLoadKernel(const __grid_constant__ CUtensorMap map, uint8_t *out, uint32_t rank, uint32_t bytes, int32_t cx, int32_t cy, int32_t cz)
{
	__shared__ __align__(128) uint8_t tile[4096];
	__shared__ __align__(8) uint64_t bar;
	if ( threadIdx.x == 0u )
	{
		LmMbarrierInit(&bar,1u);
		LmMbarrierInitFence();
		LmMbarrierArriveExpect(&bar,bytes);
		if ( rank == 2u )
			LmTmaLoad2d(tile,&map,&bar,cx,cy);
		else
			LmTmaLoad3d(tile,&map,&bar,cx,cy,cz);
		LmMbarrierWait(&bar,0u);
		LmMbarrierInvalidate(&bar);
		for ( uint32_t i = 0u; i < bytes; ++i )
			out[i] = tile[i];
	}
}

static CUresult TestLaunchSkl2TensorMapBuild(const SparkDeviceTensorMapRequest *request, CUtensorMap *map)
{
	SparkDeviceTensorMapRequest *d_req = 0;
	uint64_t *d_map = 0;
	uint32_t count = 1u;
	if ( build_function == 0 )
	{
		CUresult loaded = cuModuleLoad(&build_module,"build/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin");
		if ( loaded != CUDA_SUCCESS )
			return(loaded);
		loaded = cuModuleGetFunction(&build_function,build_module,"SparkDeviceTensorMapBuild");
		if ( loaded != CUDA_SUCCESS )
			return(loaded);
	}
	if ( cudaMalloc(&d_req,sizeof(*d_req)) != cudaSuccess || cudaMalloc(&d_map,SPARK_DEVICE_TENSOR_MAP_BYTES) != cudaSuccess )
	{
		cudaFree(d_req);
		cudaFree(d_map);
		return(CUDA_ERROR_OUT_OF_MEMORY);
	}
	cudaError_t err = cudaMemcpy(d_req,request,sizeof(*d_req),cudaMemcpyHostToDevice);
	if ( err == cudaSuccess )
	{
		void *args[3] = { &d_req, &d_map, &count };
		CUresult launched = cuLaunchKernel(build_function,1u,1u,1u,64u,1u,1u,0u,0,args,0);
		if ( launched != CUDA_SUCCESS )
		{
			cudaFree(d_req);
			cudaFree(d_map);
			return(launched);
		}
		err = cudaDeviceSynchronize();
		if ( err == cudaSuccess )
			err = cudaMemcpy(map,d_map,SPARK_DEVICE_TENSOR_MAP_BYTES,cudaMemcpyDeviceToHost);
	}
	cudaFree(d_req);
	cudaFree(d_map);
	return(err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN);
}

static CUresult TestEncodeRequest(const SparkDeviceTensorMapRequest *in_request, CUtensorMap *map)
{
	SparkDeviceTensorMapRequest request = *in_request;
	if ( build_mode == BUILD_HOST )
	{
		alignas(64) SparkDeviceTensorMap encoded;
		if ( SparkDeviceTensorMapEncode(&request,1u,&encoded,"tensor map test") != SPARK_STATUS_OK )
			return(CUDA_ERROR_INVALID_VALUE);
		memcpy(map,&encoded,sizeof(*map));
		return(CUDA_SUCCESS);
	}
	if ( build_mode == BUILD_STRIDES_SHIFTED )
	{
		request.stride_bytes[0] += 16ull;
		if ( request.rank == 3u )
			request.stride_bytes[1] += 256ull;
	}
	return(TestLaunchSkl2TensorMapBuild(&request,map));
}

static void RunTmaCases(cudaStream_t stream)
{
	struct TmaCase
	{
		uint32_t rank,swizzle,d0,d1,d2,b0,b1,b2,es0,es1,es2,cy,cz;
	};
	static const TmaCase cases[32] = {
		{2u, 0u,   256u, 16u, 1u,  16u,  4u, 1u, 1u, 1u, 1u, 3u, 0u},
		{2u, 0u,   256u, 16u, 1u,  32u,  8u, 1u, 1u, 1u, 1u, 5u, 0u},
		{2u, 0u,   512u, 24u, 1u,  64u,  8u, 1u, 1u, 1u, 1u, 7u, 0u},
		{2u, 0u,   512u, 24u, 1u, 128u, 16u, 1u, 1u, 1u, 1u, 4u, 0u},
		{2u, 32u,  256u, 16u, 1u,  16u,  8u, 1u, 1u, 1u, 1u, 2u, 0u},
		{2u, 32u,  256u, 20u, 1u,  32u,  8u, 1u, 1u, 1u, 1u, 6u, 0u},
		{2u, 32u,  384u, 24u, 1u,  32u, 16u, 1u, 1u, 1u, 1u, 5u, 0u},
		{2u, 32u,  512u, 32u, 1u,  32u, 16u, 1u, 1u, 2u, 1u, 4u, 0u},
		{2u, 64u,  256u, 16u, 1u,  32u,  8u, 1u, 1u, 1u, 1u, 3u, 0u},
		{2u, 64u,  256u, 24u, 1u,  64u,  8u, 1u, 1u, 1u, 1u, 7u, 0u},
		{2u, 64u,  512u, 24u, 1u,  64u, 16u, 1u, 1u, 1u, 1u, 5u, 0u},
		{2u, 64u,  512u, 32u, 1u,  64u, 16u, 1u, 1u, 2u, 1u, 6u, 0u},
		{2u, 128u, 256u, 16u, 1u,  32u,  8u, 1u, 1u, 1u, 1u, 4u, 0u},
		{2u, 128u, 256u, 24u, 1u,  64u,  8u, 1u, 1u, 1u, 1u, 6u, 0u},
		{2u, 128u, 512u, 24u, 1u, 128u,  8u, 1u, 1u, 1u, 1u, 3u, 0u},
		{2u, 128u, 512u, 32u, 1u, 128u, 16u, 1u, 1u, 2u, 1u, 7u, 0u},
		{3u, 0u,   256u, 16u, 4u,  16u,  4u, 1u, 1u, 1u, 1u, 3u, 1u},
		{3u, 0u,   256u, 16u, 4u,  32u,  8u, 1u, 1u, 1u, 1u, 5u, 2u},
		{3u, 0u,   512u, 16u, 4u,  64u,  8u, 2u, 1u, 1u, 1u, 4u, 1u},
		{3u, 0u,   512u, 24u, 3u, 128u,  8u, 2u, 1u, 1u, 1u, 6u, 1u},
		{3u, 32u,  256u, 16u, 4u,  16u,  8u, 1u, 1u, 1u, 1u, 2u, 1u},
		{3u, 32u,  256u, 16u, 4u,  32u,  8u, 1u, 1u, 1u, 1u, 4u, 2u},
		{3u, 32u,  384u, 20u, 4u,  32u,  8u, 2u, 1u, 1u, 1u, 5u, 1u},
		{3u, 32u,  512u, 24u, 4u,  32u, 16u, 2u, 1u, 2u, 1u, 3u, 2u},
		{3u, 64u,  256u, 16u, 4u,  32u,  8u, 1u, 1u, 1u, 1u, 3u, 1u},
		{3u, 64u,  256u, 20u, 4u,  64u,  8u, 1u, 1u, 1u, 1u, 5u, 2u},
		{3u, 64u,  512u, 20u, 4u,  64u,  8u, 2u, 1u, 1u, 1u, 4u, 1u},
		{3u, 64u,  512u, 24u, 4u,  64u, 16u, 2u, 1u, 2u, 1u, 6u, 2u},
		{3u, 128u, 256u, 16u, 4u,  64u,  8u, 1u, 1u, 1u, 1u, 3u, 1u},
		{3u, 128u, 256u, 20u, 4u, 128u,  8u, 1u, 1u, 1u, 1u, 5u, 2u},
		{3u, 128u, 512u, 20u, 4u, 128u,  8u, 2u, 1u, 1u, 1u, 4u, 1u},
		{3u, 128u, 512u, 24u, 4u, 128u, 16u, 2u, 1u, 2u, 1u, 6u, 2u}
	};
	const size_t src_bytes = 640u * 40u * 5u;
	std::vector<uint8_t> h_src(src_bytes),h_out(4096u);
	for ( size_t i = 0u; i < src_bytes; ++i )
		h_src[i] = (uint8_t)BuildHash(i ^ 0x51a7c0deull);
	uint8_t *d_src = 0,*d_out = 0;
	if ( cudaMalloc(&d_src,src_bytes) != cudaSuccess || cudaMalloc(&d_out,4096u) != cudaSuccess ||
		cudaMemcpy(d_src,h_src.data(),src_bytes,cudaMemcpyHostToDevice) != cudaSuccess )
	{
		printf("FAIL alloc/copy\n");
		build_failures++;
		return;
	}
	for ( uint32_t idx = 0u; idx < 32u; ++idx )
	{
		const TmaCase &c = cases[idx];
		SparkDeviceTensorMapRequest req;
		memset(&req,0,sizeof(req));
		req.address = (SparkDeviceAddress)(uintptr_t)d_src;
		req.rank = c.rank;
		req.swizzle_bytes = c.swizzle;
		req.dimension[0] = c.d0;
		req.dimension[1] = c.d1;
		req.dimension[2] = c.d2;
		req.stride_bytes[0] = c.d0;
		req.stride_bytes[1] = (uint64_t)c.d0 * c.d1;
		req.box[0] = c.b0;
		req.box[1] = c.b1;
		req.box[2] = c.b2;
		req.element_stride[0] = c.es0;
		req.element_stride[1] = c.es1;
		req.element_stride[2] = c.es2;
		alignas(64) CUtensorMap tmap;
		memset(&tmap,0,sizeof(tmap));
		const uint32_t n0 = (c.b0 + c.es0 - 1u) / c.es0;
		const uint32_t n1 = (c.b1 + c.es1 - 1u) / c.es1;
		const uint32_t n2 = (c.b2 + c.es2 - 1u) / c.es2;
		const uint32_t tile_bytes = n0 * n1 * n2;
		char what[128];
		snprintf(what,sizeof(what),"tma case%u r%u swz%u b%ux%ux%u",idx,c.rank,c.swizzle,c.b0,c.b1,c.b2);
		if ( TestEncodeRequest(&req,&tmap) != CUDA_SUCCESS )
		{
			printf("FAIL encode %s\n",what);
			build_failures++;
			continue;
		}
		cudaMemsetAsync(d_out,0,tile_bytes,stream);
		TestTmaLoadKernel<<<1,32,0,stream>>>(tmap,d_out,c.rank,tile_bytes,0,(int32_t)c.cy,(int32_t)c.cz);
		if ( cudaStreamSynchronize(stream) != cudaSuccess || cudaMemcpy(h_out.data(),d_out,tile_bytes,cudaMemcpyDeviceToHost) != cudaSuccess )
		{
			printf("FAIL tma load %s\n",what);
			build_failures++;
			continue;
		}
		BuildEmit(what,h_out.data(),tile_bytes);
	}
	for ( uint32_t r = 0u; r < 8u; ++r )
	{
		SparkDeviceTensorMapRequest bad;
		alignas(64) SparkDeviceTensorMap map;
		memset(&bad,0,sizeof(bad));
		bad.address = (SparkDeviceAddress)(uintptr_t)d_src + (r == 0u ? 8u : 0u);
		bad.rank = r == 1u ? 4u : 2u;
		bad.swizzle_bytes = r == 2u ? 96u : (r == 3u ? 64u : 128u);
		bad.dimension[0] = 256u;
		bad.dimension[1] = r == 4u ? 0u : 16u;
		bad.stride_bytes[0] = r == 5u ? 264u : (r == 6u ? 128u : 256u);
		bad.box[0] = r == 7u ? 24u : 128u;
		bad.box[1] = 8u;
		bad.element_stride[0] = bad.element_stride[1] = 1u;
		SparkStatus st = SparkDeviceTensorMapEncode(&bad,1u,&map,"tensor map refusal");
		if ( st != SPARK_STATUS_INVALID_ARGUMENT )
			build_failures++;
		fprintf(build_out,"refusal %u refused %d\n",r,(int)st);
	}
	cudaFree(d_src);
	cudaFree(d_out);
}

int main(int argc, char **argv)
{
	SparkDeviceConfiguration configuration;
	cudaStream_t stream = 0;
	if ( argc < 3 || (strcmp(argv[1],"host") != 0 && strcmp(argv[1],"device") != 0 && strcmp(argv[1],"strides-shifted") != 0) )
	{
		printf("usage: %s host|device|strides-shifted OUTPUT\n",argv[0]);
		return(2);
	}
	build_mode = strcmp(argv[1],"host") == 0 ? BUILD_HOST : strcmp(argv[1],"device") == 0 ? BUILD_DEVICE : BUILD_STRIDES_SHIFTED;
	memset(&configuration,0,sizeof(configuration));
	if ( (build_out = fopen(argv[2],"w")) == 0 || cudaSetDevice(0) != cudaSuccess || SparkDeviceInitialize(&configuration) != SPARK_STATUS_OK ||
		cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking) != cudaSuccess )
	{
		printf("FAIL setup: %s\n",SparkDeviceLastError()->text);
		return(1);
	}
	if ( (SparkDeviceGetProperties()->properties & SPARK_DEVICE_PROPERTY_TENSOR_MAPS) == 0u )
	{
		printf("SKIP tensor map build (this device has no tensor maps)\n");
		return(0);
	}
	RunTmaCases(stream);
	fclose(build_out);
	cudaStreamDestroy(stream);
	printf("%s tensor map build %s: %u failures\n",build_failures == 0u ? "PASS" : "FAIL",argv[1],build_failures);
	return(build_failures == 0u ? 0 : 1);
}

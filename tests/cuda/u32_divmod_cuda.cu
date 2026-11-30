#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define PROBE_DRIVER(call) do { CUresult probe_error = (call); if ( probe_error != CUDA_SUCCESS ) { const char *probe_text = 0; cuGetErrorString(probe_error,&probe_text); printf("FAIL cuda %s: %s\n",#call,probe_text != 0 ? probe_text : "unknown"); exit(1); } } while (0)

static CUdeviceptr probe_out;

static uint32_t ProbeFailures(const char *what,uint64_t detail)
{
	uint32_t host[4];

	PROBE_DRIVER(cuCtxSynchronize());
	PROBE_DRIVER(cuMemcpyDtoH(host,probe_out,sizeof(host)));
	if ( host[0] != 0u )
		printf("FAIL %s %llu: %u wrong results, such as %u / %u\n",what,(unsigned long long)detail,host[0],host[1],host[2]);
	return(host[0]);
}

int main(int argc,char **argv)
{
	const uint32_t random_grid = 4096u,sweep_grid = 65536u,iterations = 1024u;
	CUdevice device;
	CUcontext context;
	CUmodule module;
	CUfunction random_kernel,sweep_kernel;
	uint64_t pairs = 0u,divisors = 0u,base;
	uint32_t round,mode,seed,dbase,iters = iterations;
	std::vector<char> image;
	FILE *file;
	long size;

	if ( argc != 2 || (file = fopen(argv[1],"rb")) == 0 )
	{
		printf("FAIL usage: u32_divmod_cuda KERNELS.cubin\n");
		return(1);
	}
	fseek(file,0,SEEK_END);
	size = ftell(file);
	fseek(file,0,SEEK_SET);
	image.resize((size_t)size);
	if ( fread(image.data(),1u,(size_t)size,file) != (size_t)size )
	{
		printf("FAIL the kernel image could not be read\n");
		return(1);
	}
	fclose(file);
	PROBE_DRIVER(cuInit(0));
	PROBE_DRIVER(cuDeviceGet(&device,0));
	PROBE_DRIVER(cuDevicePrimaryCtxRetain(&context,device));
	PROBE_DRIVER(cuCtxSetCurrent(context));
	PROBE_DRIVER(cuModuleLoadData(&module,image.data()));
	PROBE_DRIVER(cuModuleGetFunction(&random_kernel,module,"u32_divmod_random"));
	PROBE_DRIVER(cuModuleGetFunction(&sweep_kernel,module,"u32_divmod_sweep"));
	PROBE_DRIVER(cuMemAlloc(&probe_out,64u));
	PROBE_DRIVER(cuMemsetD32(probe_out,0u,16u));
	for (mode=0u; mode<2u; mode++)
		for (round=0u; round<8u; round++)
		{
			void *parameters[] = { &probe_out,&seed,&iters,&mode };
			seed = 1000u + mode * 500009u + round * 7919u;
			PROBE_DRIVER(cuLaunchKernel(random_kernel,random_grid,1u,1u,256u,1u,1u,0u,0,parameters,0));
			if ( ProbeFailures("random pairs, seed",seed) != 0u )
				return(1);
			pairs += (uint64_t)random_grid * 256u * iterations;
		}
	for (base=0u; base<(1ull << 32u); base+=(uint64_t)sweep_grid * 256u)
	{
		void *parameters[] = { &probe_out,&dbase };
		dbase = (uint32_t)base;
		PROBE_DRIVER(cuLaunchKernel(sweep_kernel,sweep_grid,1u,1u,256u,1u,1u,0u,0,parameters,0));
		if ( (base & 0x0fffffffull) == 0u && ProbeFailures("divisors up to",base + (uint64_t)sweep_grid * 256u) != 0u )
			return(1);
		divisors += (uint64_t)sweep_grid * 256u;
	}
	if ( ProbeFailures("divisors up to",divisors) != 0u )
		return(1);
	printf("PASS u32_divmod on the device: %llu random pairs equal the bit-serial loop, division by zero included; all %llu divisors exact at 2^32-1, at the last multiple, beside it, at d-1, at d and at one scattered value\n",
		(unsigned long long)pairs,(unsigned long long)divisors);
	return(0);
}

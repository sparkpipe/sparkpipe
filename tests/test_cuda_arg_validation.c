#include "runtime/device/embedded_manifest_args.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int ExpectFailWithStderr(const SparkEmbeddedKernelLayout *layout, const char *kname,
	const SparkGpuArg *args, uint32_t count, const char *needle1, const char *needle2)
{
	int pfd[2];
	int saved = -1;
	char buf[1024];
	ssize_t n = 0;
	uint32_t ok;
	if ( pipe(pfd) != 0 ) return 0;
	fflush(stderr);
	saved = dup(STDERR_FILENO);
	if ( saved < 0 || dup2(pfd[1], STDERR_FILENO) < 0 ) return 0;
	close(pfd[1]);
	ok = SparkEmbeddedArgsValidate(layout, kname, args, count);
	fflush(stderr);
	dup2(saved, STDERR_FILENO);
	close(saved);
	n = read(pfd[0], buf, sizeof(buf) - 1u);
	close(pfd[0]);
	buf[n > 0 ? (size_t)n : 0u] = '\0';
	if ( ok != 0u ) { fprintf(stderr, "FAIL: expected validation failure for %s\n", kname); return 0; }
	if ( strstr(buf, needle1) == 0 || strstr(buf, needle2) == 0 )
	{
		fprintf(stderr, "FAIL: stderr missing '%s' or '%s': got: %s\n", needle1, needle2, buf);
		return 0;
	}
	return 1;
}

int main(void)
{
	static const char kManifest[] =
		"nvcc sklc-4.0\n"
		"flags --arch sm_121a\n"
		"source a.skl2,b.skl2,c.skl2,d.skl2,e.skl2,f.skl2,g.skl2,h.skl2,i.skl2,j.skl2,k.skl2,l.skl2,m.skl2,n.skl2,o.skl2,p.skl2,q.skl2,r.skl2,s.skl2,t.skl2,u.skl2,v.skl2,w.skl2,x.skl2,y.skl2,z.skl2,aa.skl2,bb.skl2,cc.skl2,dd.skl2,ee.skl2,ff.skl2,gg.skl2,hh.skl2,ii.skl2,jj.skl2,kk.skl2,ll.skl2,mm.skl2,nn.skl2,oo.skl2,pp.skl2,qq.skl2,rr.skl2,ss.skl2,tt.skl2,uu.skl2,vv.skl2,ww.skl2,xx.skl2,yy.skl2,zz.skl2,aaa.skl2,bbb.skl2,ccc.skl2,ddd.skl2,eee.skl2,fff.skl2,ggg.skl2,hhh.skl2,iii.skl2,jjj.skl2,kkk.skl2,lll.skl2,mmm.skl2,nnn.skl2,ooo.skl2,ppp.skl2,qqq.skl2,rrr.skl2,sss.skl2,ttt.skl2,uuu.skl2,vvv.skl2,www.skl2,xxx.skl2,yyy.skl2,zzz.skl2 0123456789abcdef\n"
		"cubin deadbeef 4096\n"
		"kernel test_mix short test_mix registers 32 barriers 0 stack 0 spill_stores 0 spill_loads 0 smem 0\n"
		"param test_mix 0 ptr align 8 bytes 8 offset 0\n"
		"param test_mix 1 u32 align 4 bytes 4 offset 8\n"
		"param test_mix 2 u64 align 8 bytes 8 offset 16\n"
		"param test_mix 3 f32 align 4 bytes 4 offset 24\n"
		"param test_mix 4 tmap align 64 bytes 128 offset 64\n"
		"bound test_mix maxntid 128 1 1\n"
		"kernel test_empty short test_empty registers 16 barriers 0 stack 0 spill_stores 0 spill_loads 0 smem 0\n"
		"bound test_empty maxntid 32 1 1\n";
	static const char *const kNames[2] = { "test_mix", "test_empty" };
	SparkEmbeddedKernelLayout layouts[2];
	uint8_t tmap_buf[128];
	uint8_t dummy_cubin[16] = { 0 };
	uint64_t dummy_ptr = 0x1000ull;
	memset(tmap_buf, 0, sizeof(tmap_buf));
	if ( SparkEmbeddedManifestParse(kManifest, sizeof(kManifest) - 1u, kNames, 2u, layouts) == 0u )
	{ fprintf(stderr, "FAIL: parse valid manifest\n"); return 1; }
	if ( layouts[0].param_count != 5u || layouts[0].param_bytes != 192u || layouts[1].param_count != 0u )
	{ fprintf(stderr, "FAIL: unexpected parsed counts\n"); return 1; }
	{
		const SparkGpuArg good[5] = {
			SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 64u)
		};
		if ( SparkEmbeddedArgsValidate(&layouts[0], kNames[0], good, 5u) == 0u )
		{ fprintf(stderr, "FAIL: valid args rejected\n"); return 1; }
		if ( SparkEmbeddedArgsValidate(&layouts[1], kNames[1], 0, 0u) == 0u )
		{ fprintf(stderr, "FAIL: valid 0-arg kernel rejected\n"); return 1; }
	}
	{
		const SparkGpuArg too_few[4] = { SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f) };
		if ( !ExpectFailWithStderr(&layouts[0], kNames[0], too_few, 4u, "test_mix", "argument count mismatch") ) return 1;
	}
	{
		const SparkGpuArg too_many[6] = {
			SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 64u), SG_U32(0u)
		};
		if ( !ExpectFailWithStderr(&layouts[0], kNames[0], too_many, 6u, "test_mix", "argument count mismatch") ) return 1;
	}
	{
		const SparkGpuArg wrong_u32_for_u64[5] = {
			SG_P(&dummy_ptr), SG_U32(42u), SG_U32(1234u), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 64u)
		};
		if ( !ExpectFailWithStderr(&layouts[0], kNames[0], wrong_u32_for_u64, 5u, "test_mix", "param 2 mismatch") ) return 1;
	}
	{
		const SparkGpuArg wrong_u64_for_u32[5] = {
			SG_P(&dummy_ptr), SG_U64(42ull), SG_U64(1234ull), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 64u)
		};
		if ( !ExpectFailWithStderr(&layouts[0], kNames[0], wrong_u64_for_u32, 5u, "test_mix", "param 1 mismatch") ) return 1;
	}
	{
		const SparkGpuArg wrong_align[5] = {
			SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 8u)
		};
		if ( !ExpectFailWithStderr(&layouts[0], kNames[0], wrong_align, 5u, "test_mix", "param 4 mismatch") ) return 1;
	}
	{
		const SparkGpuArg extra_for_empty[1] = { SG_U32(1u) };
		if ( !ExpectFailWithStderr(&layouts[1], kNames[1], extra_for_empty, 1u, "test_empty", "argument count mismatch") ) return 1;
	}
	{
		char m36[4096];
		size_t pos = (size_t)snprintf(m36, sizeof(m36),
			"kernel wide_36 short wide_36 registers 64 barriers 0 stack 0 spill_stores 0 spill_loads 0 smem 0\n");
		SparkGpuArg args36[36];
		SparkEmbeddedKernelLayout l36;
		const char *n36[1] = { "wide_36" };
		for ( uint32_t i = 0u; i < 36u; i++ )
		{
			pos += (size_t)snprintf(m36 + pos, sizeof(m36) - pos,
				"param wide_36 %u u32 align 4 bytes 4 offset %u\n", i, i * 4u);
			args36[i] = SG_U32(i);
		}
		if ( SparkEmbeddedManifestParse(m36, pos, n36, 1u, &l36) == 0u ||
			SparkEmbeddedArgsValidate(&l36, n36[0], args36, 36u) == 0u )
		{ fprintf(stderr, "FAIL: 36-param kernel validation\n"); return 1; }
		args36[35] = SG_U64(35ull);
		if ( !ExpectFailWithStderr(&l36, n36[0], args36, 36u, "wide_36", "param 35 mismatch") ) return 1;
	}
	{
		const SparkGpuArg bad_host[4] = { SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f) };
		const SparkGpuArg good_host[5] = { SG_P(&dummy_ptr), SG_U32(42u), SG_U64(1234ull), SG_F32(1.5f), SG_V_ALIGN(tmap_buf, 64u) };
		SparkGpuError e_bad = SparkGpuLaunchArgs(dummy_cubin, dummy_cubin, sizeof(dummy_cubin), kManifest, sizeof(kManifest) - 1u,
			kNames, 2u, 0u, 1u, 1u, 1u, 32u, 1u, 1u, 0u, 0u, 0, bad_host, 4u);
		SparkGpuError e_good = SparkGpuLaunchArgs(dummy_cubin, dummy_cubin, sizeof(dummy_cubin), kManifest, sizeof(kManifest) - 1u,
			kNames, 2u, 0u, 1u, 1u, 1u, 32u, 1u, 1u, 0u, 0u, 0, good_host, 5u);
		if ( e_bad != SPARK_GPU_ERROR_INVALID_VALUE )
		{ fprintf(stderr, "FAIL: SparkGpuLaunchArgs did not reject mismatched args (got %d)\n", (int)e_bad); return 1; }
		if ( e_good == SPARK_GPU_ERROR_INVALID_VALUE )
		{ fprintf(stderr, "FAIL: SparkGpuLaunchArgs falsely rejected valid args\n"); return 1; }
	}
	printf("PASS test_cuda_arg_validation\n");
	return 0;
}

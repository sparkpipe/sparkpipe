#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GDN_CHUNK 64u

typedef struct GdnSeq {
	const float *q, *k, *v, *g, *beta;
	uint32_t dk, dv;
} GdnSeq;

typedef struct GdnAttnReq {
	const float *qf, *kc, *vc, *qnw;
	float *out;
	uint32_t grp, hd, rd, tok;
	float eps;
} GdnAttnReq;

typedef struct GdnChunkWork {
	float qn[GDN_CHUNK * 256u], kn[GDN_CHUNK * 256u], cg[GDN_CHUNK];
	float dec[GDN_CHUNK * GDN_CHUNK], attn[GDN_CHUNK * GDN_CHUNK];
	float w[GDN_CHUNK * 256u], kg[GDN_CHUNK * 256u], vn[GDN_CHUNK * 256u];
} GdnChunkWork;

static uint64_t GdnNext(uint64_t *st)
{
	uint64_t v = *st;
	v ^= v >> 12;
	v ^= v << 25;
	v ^= v >> 27;
	*st = v;
	return v * 2685821657736338717ull;
}

static float GdnUniform(uint64_t *st)
{
	return ((float)(GdnNext(st) & 0xffffffu) / 8388608.0f) - 1.0f;
}

static void GdnFill(float *buf, uint64_t n, uint64_t *st)
{
	for ( uint64_t i = 0u; i < n; ++i )
		buf[i] = GdnUniform(st) * 0.5f;
}

static float GdnSilu(float x) { return x / (1.0f + expf(-x)); }
static float GdnSigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static float GdnDot(const float *a, const float *b, uint32_t n)
{
	float s = 0.0f;
	for ( uint32_t i = 0u; i < n; ++i )
		s += a[i] * b[i];
	return s;
}

static float GdnMaxDiff(const float *a, const float *b, uint32_t n)
{
	float mx = 0.0f;
	for ( uint32_t i = 0u; i < n; ++i )
	{
		float d = fabsf(a[i] - b[i]);
		if ( d > mx )
			mx = d;
	}
	return mx;
}

static void GdnL2Norm(const float *in, float *out, uint32_t dim)
{
	float inv = 1.0f / sqrtf(GdnDot(in, in, dim) + 1e-6f);
	for ( uint32_t i = 0u; i < dim; ++i )
		out[i] = in[i] * inv;
}

static GdnSeq GdnSlice(const GdnSeq *s, uint32_t off)
{
	GdnSeq r = {
		s->q + (uint64_t)off * s->dk, s->k + (uint64_t)off * s->dk,
		s->v + (uint64_t)off * s->dv, s->g + off, s->beta + off, s->dk, s->dv
	};
	return r;
}

static void GdnRecToken(const GdnSeq *s, uint32_t tok, float *st, float *out)
{
	float qn[256], kn[256];
	uint32_t dk = s->dk, dv = s->dv;
	float sc = 1.0f / sqrtf((float)dk), dec = expf(s->g[tok]);
	GdnL2Norm(s->q + (uint64_t)tok * dk, qn, dk);
	GdnL2Norm(s->k + (uint64_t)tok * dk, kn, dk);
	for ( uint32_t r = 0u; r < dk; ++r )
		qn[r] *= sc;
	for ( uint32_t i = 0u; i < dk * dv; ++i )
		st[i] *= dec;
	for ( uint32_t c = 0u; c < dv; ++c )
	{
		float mem = 0.0f, acc = 0.0f;
		for ( uint32_t r = 0u; r < dk; ++r )
			mem += st[r * dv + c] * kn[r];
		float d = (s->v[(uint64_t)tok * dv + c] - mem) * s->beta[tok];
		for ( uint32_t r = 0u; r < dk; ++r )
		{
			st[r * dv + c] += kn[r] * d;
			acc += st[r * dv + c] * qn[r];
		}
		out[(uint64_t)tok * dv + c] = acc;
	}
}

static void GdnRecurrence(const GdnSeq *s, uint32_t tok, float *st, float *out)
{
	for ( uint32_t t = 0u; t < tok; ++t )
		GdnRecToken(s, t, st, out);
}

static void GdnConvChan(const float *in, const float *w, float *tail, float *out, uint32_t tok)
{
	for ( uint32_t t = 0u; t < tok; ++t )
	{
		float win[4] = { tail[0], tail[1], tail[2], in[t] };
		out[t] = GdnSilu(GdnDot(win, w, 4u));
		tail[0] = tail[1];
		tail[1] = tail[2];
		tail[2] = in[t];
	}
}

static void GdnGatedNorm(const float *in, const float *z, const float *w, float *out, uint32_t dim)
{
	float inv = 1.0f / sqrtf((GdnDot(in, in, dim) / (float)dim) + 1e-6f);
	for ( uint32_t i = 0u; i < dim; ++i )
		out[i] = (in[i] * inv) * w[i] * GdnSilu(z[i]);
}

static void GdnRope(float *vec, uint32_t rdim, uint32_t pos, float theta)
{
	uint32_t half = rdim / 2u;
	for ( uint32_t p = 0u; p < half; ++p )
	{
		float ang = (float)pos * powf(theta, -((float)(2u * p) / (float)rdim));
		float cs = cosf(ang), sn = sinf(ang), lo = vec[p], hi = vec[p + half];
		vec[p] = (lo * cs) - (hi * sn);
		vec[p + half] = (hi * cs) + (lo * sn);
	}
}

static void GdnAttnHead(const GdnAttnReq *a, uint32_t h)
{
	float qh[512], sc[128], mx = -3.0e38f, tot = 0.0f;
	uint32_t hd = a->hd;
	const float *fu = a->qf + (uint64_t)h * 2u * hd;
	float inv = 1.0f / sqrtf((GdnDot(fu, fu, hd) / (float)hd) + a->eps);
	float qsc = 1.0f / sqrtf((float)hd);
	for ( uint32_t e = 0u; e < hd; ++e )
		qh[e] = fu[e] * inv * a->qnw[e];
	GdnRope(qh, a->rd, a->tok - 1u, 10000000.0f);
	for ( uint32_t t = 0u; t < a->tok; ++t )
	{
		sc[t] = GdnDot(qh, a->kc + (uint64_t)t * hd, hd) * qsc;
		if ( sc[t] > mx )
			mx = sc[t];
	}
	for ( uint32_t t = 0u; t < a->tok; ++t )
	{
		sc[t] = expf(sc[t] - mx);
		tot += sc[t];
	}
	for ( uint32_t e = 0u; e < hd; ++e )
	{
		float p = 0.0f;
		for ( uint32_t t = 0u; t < a->tok; ++t )
			p += (sc[t] / tot) * a->vc[(uint64_t)t * hd + e];
		a->out[(uint64_t)h * hd + e] = p * GdnSigmoid(fu[hd + e]);
	}
}

static void GdnAttention(const GdnAttnReq *a)
{
	for ( uint32_t h = 0u; h < a->grp; ++h )
		GdnAttnHead(a, h);
}

static void GdnChunkPrep(const GdnSeq *s, GdnChunkWork *wk)
{
	uint32_t dk = s->dk;
	float sc = 1.0f / sqrtf((float)dk), run = 0.0f;
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
	{
		GdnL2Norm(s->q + (uint64_t)r * dk, wk->qn + r * dk, dk);
		GdnL2Norm(s->k + (uint64_t)r * dk, wk->kn + r * dk, dk);
		for ( uint32_t e = 0u; e < dk; ++e )
			wk->qn[r * dk + e] *= sc;
		run += s->g[r];
		wk->cg[r] = run;
	}
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
	{
		for ( uint32_t c = 0u; c < GDN_CHUNK; ++c )
		{
			float d = c <= r ? expf(wk->cg[r] - wk->cg[c]) : 0.0f;
			float pr = c < r ? GdnDot(wk->kn + r * dk, wk->kn + c * dk, dk) * s->beta[r] : 0.0f;
			wk->dec[r * GDN_CHUNK + c] = d;
			wk->attn[r * GDN_CHUNK + c] = c < r ? -(pr * d) : 0.0f;
		}
	}
}

static void GdnChunkSolve(float *attn)
{
	for ( uint32_t r = 1u; r < GDN_CHUNK; ++r )
	{
		for ( uint32_t c = 0u; c < r; ++c )
		{
			float acc = attn[r * GDN_CHUNK + c];
			for ( uint32_t e = 0u; e < r; ++e )
				acc += attn[r * GDN_CHUNK + e] * attn[e * GDN_CHUNK + c];
			attn[r * GDN_CHUNK + c] = acc;
		}
	}
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
		attn[r * GDN_CHUNK + r] += 1.0f;
}

static void GdnChunkXform(const GdnSeq *s, GdnChunkWork *wk)
{
	uint32_t dk = s->dk, dv = s->dv;
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
	{
		for ( uint32_t c = 0u; c < dv; ++c )
		{
			float acc = 0.0f;
			for ( uint32_t e = 0u; e < GDN_CHUNK; ++e )
				acc += wk->attn[r * GDN_CHUNK + e] * s->v[e * dv + c] * s->beta[e];
			wk->w[r * dv + c] = acc;
		}
		for ( uint32_t c = 0u; c < dk; ++c )
		{
			float acc = 0.0f;
			for ( uint32_t e = 0u; e < GDN_CHUNK; ++e )
				acc += wk->attn[r * GDN_CHUNK + e] * wk->kn[e * dk + c] * s->beta[e] * expf(wk->cg[e]);
			wk->kg[r * dk + c] = acc;
		}
	}
}

static void GdnChunkVnew(const GdnSeq *s, GdnChunkWork *wk, const float *st)
{
	uint32_t dk = s->dk, dv = s->dv;
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
	{
		for ( uint32_t c = 0u; c < dv; ++c )
		{
			float sc = 0.0f;
			for ( uint32_t e = 0u; e < dk; ++e )
				sc += wk->kg[r * dk + e] * st[e * dv + c];
			wk->vn[r * dv + c] = wk->w[r * dv + c] - sc;
		}
	}
}

static void GdnChunkOut(const GdnSeq *s, const GdnChunkWork *wk, const float *st, float *out)
{
	uint32_t dk = s->dk, dv = s->dv;
	for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
	{
		float eg = expf(wk->cg[r]);
		for ( uint32_t c = 0u; c < dv; ++c )
		{
			float sc = 0.0f;
			for ( uint32_t e = 0u; e < dk; ++e )
				sc += wk->qn[r * dk + e] * eg * st[e * dv + c];
			for ( uint32_t e = 0u; e <= r; ++e )
			{
				float dot = GdnDot(wk->qn + r * dk, wk->kn + e * dk, dk);
				sc += dot * wk->dec[r * GDN_CHUNK + e] * wk->vn[e * dv + c];
			}
			out[r * dv + c] = sc;
		}
	}
}

static void GdnChunkCarry(const GdnSeq *s, const GdnChunkWork *wk, float *st)
{
	uint32_t dk = s->dk, dv = s->dv;
	float gl = wk->cg[GDN_CHUNK - 1u], egl = expf(gl);
	for ( uint32_t e = 0u; e < dk; ++e )
	{
		for ( uint32_t c = 0u; c < dv; ++c )
		{
			float cy = st[e * dv + c] * egl;
			for ( uint32_t r = 0u; r < GDN_CHUNK; ++r )
				cy += wk->kn[r * dk + e] * expf(gl - wk->cg[r]) * wk->vn[r * dv + c];
			st[e * dv + c] = cy;
		}
	}
}

static void GdnChunk(const GdnSeq *s, uint32_t tok, float *st, float *out)
{
	GdnChunkWork wk;
	for ( uint32_t ch = 0u; ch < tok / GDN_CHUNK; ++ch )
	{
		uint32_t b = ch * GDN_CHUNK;
		GdnSeq cs = GdnSlice(s, b);
		GdnChunkPrep(&cs, &wk);
		GdnChunkSolve(wk.attn);
		GdnChunkXform(&cs, &wk);
		GdnChunkVnew(&cs, &wk, st);
		GdnChunkOut(&cs, &wk, st, out + (uint64_t)b * s->dv);
		GdnChunkCarry(&cs, &wk, st);
	}
}

static void GdnInitRand(GdnSeq *s, float *buf, uint32_t tok, uint64_t seed)
{
	uint64_t ns = seed;
	float *q = buf, *k = q + tok * 32u, *v = k + tok * 32u;
	float *g = v + tok * 32u, *b = g + tok;
	GdnFill(q, tok * 32u, &ns);
	GdnFill(k, tok * 32u, &ns);
	GdnFill(v, tok * 32u, &ns);
	for ( uint32_t i = 0u; i < tok; ++i )
	{
		g[i] = -0.05f - (0.4f * fabsf(GdnUniform(&ns)));
		b[i] = 0.2f + (0.6f * fabsf(GdnUniform(&ns)));
	}
	*s = (GdnSeq){ q, k, v, g, b, 32u, 32u };
}

static int32_t GdnTestChunk(void)
{
	float buf[192u * 98u], sr[(32u * 32u)], sc[(32u * 32u)], or_[(192u * 32u)], oc[(192u * 32u)];
	GdnSeq s, tail;
	GdnInitRand(&s, buf, 192u, 0xc4a1c4a1u);
	memset(sr, 0, sizeof(sr));
	GdnRecurrence(&s, 64u, sr, or_);
	memcpy(sc, sr, sizeof(sr));
	tail = GdnSlice(&s, 64u);
	GdnRecurrence(&tail, 128u, sr, or_ + (64u * 32u));
	GdnChunk(&tail, 128u, sc, oc + (64u * 32u));
	float od = GdnMaxDiff(or_ + (64u * 32u), oc + (64u * 32u), (128u * 32u));
	float sd = GdnMaxDiff(sr, sc, (32u * 32u));
	printf("chunk_vs_recurrence out_max_abs_diff=%.3e state_max_abs_diff=%.3e\n", (double)od, (double)sd);
	return (od < 1e-4f && sd < 1e-4f) ? 0 : -1;
}

static int32_t GdnTestCarry(void)
{
	float buf[128u * 98u], s1[(32u * 32u)], s2[(32u * 32u)], o1[(128u * 32u)], o2[(128u * 32u)];
	GdnSeq s, tail;
	GdnInitRand(&s, buf, 128u, 0x51363636u);
	memset(s1, 0, sizeof(s1));
	memset(s2, 0, sizeof(s2));
	GdnRecurrence(&s, 128u, s1, o1);
	GdnRecurrence(&s, 64u, s2, o2);
	tail = GdnSlice(&s, 64u);
	GdnRecurrence(&tail, 64u, s2, o2 + (64u * 32u));
	float d = GdnMaxDiff(o1, o2, (128u * 32u));
	printf("carry max_abs_diff=%.3e\n", (double)d);
	return d < 1e-6f ? 0 : -1;
}

static int32_t GdnTestDecay(void)
{
	float q[32u], k[32u], v[32u], qn[32u], kn[32u], st[(32u * 32u)], out[32u], exp_o[32u];
	float g = -30.0f, b = 0.7f;
	uint64_t ns = 0xbeef51u;
	GdnFill(q, 32u, &ns);
	GdnFill(k, 32u, &ns);
	GdnFill(v, 32u, &ns);
	GdnFill(st, (32u * 32u), &ns);
	GdnSeq s = { q, k, v, &g, &b, 32u, 32u };
	GdnRecurrence(&s, 1u, st, out);
	GdnL2Norm(q, qn, 32u);
	GdnL2Norm(k, kn, 32u);
	float al = GdnDot(qn, kn, 32u) / sqrtf(32.0f);
	for ( uint32_t i = 0u; i < 32u; ++i )
		exp_o[i] = al * b * v[i];
	float d = GdnMaxDiff(out, exp_o, 32u);
	printf("saturated_decay max_abs_diff=%.3e\n", (double)d);
	return d < 1e-5f ? 0 : -1;
}

static int32_t GdnTestConv(void)
{
	float w[4] = { 0.3f, -0.5f, 0.8f, 0.4f }, in[24u], p1[24u], p2[24u];
	float t1[3] = { 0 }, t2[3] = { 0 }, tz[3] = { 0 }, imp[8] = { 1.0f }, io[8], eo[4];
	uint64_t ns = 0xc0471u ^ 0x1234u;
	GdnConvChan(imp, w, tz, io, 8u);
	for ( uint32_t i = 0u; i < 4u; ++i )
		eo[i] = GdnSilu(w[3u - i]);
	float d1 = GdnMaxDiff(io, eo, 4u);
	GdnFill(in, 24u, &ns);
	GdnConvChan(in, w, t1, p1, 24u);
	GdnConvChan(in, w, t2, p2, 10u);
	GdnConvChan(in + 10u, w, t2, p2 + 10u, 14u);
	float d2 = GdnMaxDiff(p1, p2, 24u);
	float d = d1 > d2 ? d1 : d2;
	printf("conv max_abs_diff=%.3e\n", (double)d);
	return d < 1e-6f ? 0 : -1;
}

static int32_t GdnTestNorm(void)
{
	float in[128u], z[128u], w[128u], out[128u], exp_o[128u], zero[128u] = { 0 };
	uint64_t ns = 0x9a9a9au;
	GdnFill(in, 128u, &ns);
	GdnFill(z, 128u, &ns);
	for ( uint32_t i = 0u; i < 128u; ++i )
		w[i] = 1.0f + (0.1f * GdnUniform(&ns));
	GdnGatedNorm(in, z, w, out, 128u);
	float inv = 1.0f / sqrtf((GdnDot(in, in, 128u) / 128.0f) + 1e-6f);
	for ( uint32_t i = 0u; i < 128u; ++i )
		exp_o[i] = in[i] * inv * w[i] * GdnSilu(z[i]);
	float d1 = GdnMaxDiff(out, exp_o, 128u);
	GdnGatedNorm(in, zero, w, out, 128u);
	float d2 = GdnMaxDiff(out, zero, 128u);
	float d = d1 > d2 ? d1 : d2;
	printf("gated_norm max_abs_diff=%.3e\n", (double)d);
	return d < 1e-6f ? 0 : -1;
}

static int32_t GdnTestAttn(void)
{
	float qf[(32u * 32u)], kc[(48u * 256u)], vc[(48u * 256u)], qn[256u], out[(2u * 256u)], eo[(2u * 256u)];
	float rq[256u], rk[256u];
	uint64_t ns = 0xa77e0u;
	GdnFill(qf, (32u * 32u), &ns);
	GdnFill(kc, (48u * 256u), &ns);
	for ( uint32_t i = 0u; i < 256u; ++i )
		qn[i] = 1.0f;
	for ( uint32_t i = 0u; i < (48u * 256u); ++i )
		vc[i] = 0.25f;
	GdnAttnReq req = { qf, kc, vc, qn, out, 2u, 256u, 64u, 48u, 1e-6f };
	GdnAttention(&req);
	for ( uint32_t i = 0u; i < (2u * 256u); ++i )
		eo[i] = 0.25f * GdnSigmoid(qf[((i / 256u) * (2u * 256u)) + 256u + (i % 256u)]);
	float d1 = GdnMaxDiff(out, eo, (2u * 256u));
	GdnFill(rq, 256u, &ns);
	GdnFill(rk, 256u, &ns);
	float db = GdnDot(rq, rk, 64u);
	GdnRope(rq, 64u, 17u, 10000000.0f);
	GdnRope(rk, 64u, 17u, 10000000.0f);
	float d2 = fabsf(db - GdnDot(rq, rk, 64u));
	float d = d1 > d2 ? d1 : d2;
	printf("attention max_abs_diff=%.3e\n", (double)d);
	return d < 1e-4f ? 0 : -1;
}

int main(void)
{
	if ( GdnTestCarry() != 0 ) return 1;
	if ( GdnTestChunk() != 0 ) return 6;
	if ( GdnTestDecay() != 0 ) return 2;
	if ( GdnTestConv() != 0 ) return 3;
	if ( GdnTestNorm() != 0 ) return 4;
	if ( GdnTestAttn() != 0 ) return 5;
	printf("PASS all cpu oracles agree\n");
	return 0;
}

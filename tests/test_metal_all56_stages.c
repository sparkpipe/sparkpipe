#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define main spark_metal_stage_run_main
#include "tools/metal_stage_run.c"
#undef main

static SparkDeviceStageRunnerResult g_res;
static uint32_t g_am[8];
static float g_lp[32];

SparkStatus SparkDeviceStageRunnerResetSequence(SparkDeviceStageRunner *r, uint32_t s)
{ (void)r; (void)s; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *r,
	const SparkDeviceStageRunnerBatch *b, SparkDeviceStageRunnerResult *out)
{
	(void)r;
	for (uint32_t i = 0u; i < b->rows; i++) {
		g_am[i] = 100u + i;
		g_lp[i * 4u + 2u] = -0.25f * (float)(i + 1u);
	}
	g_res.argmax = g_am;
	g_res.logprob = g_lp;
	*out = g_res;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **r,
	const SparkDeviceStageRunnerConfig *c)
{ (void)r; (void)c; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceStageRunnerInfoGet(const SparkDeviceStageRunner *r,
	SparkDeviceStageRunnerInfo *i)
{ (void)r; memset(i, 0, sizeof(*i)); return SPARK_STATUS_OK; }

void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *r) { (void)r; }

uint64_t SparkDeviceStageRunnerDecodeBytes(const SparkDeviceStageRunner *r, uint32_t c)
{ (void)r; (void)c; return 0u; }

SparkStatus SparkDeviceStageRunnerKeepRows(SparkDeviceStageRunner *r, const uint32_t *k, uint32_t n)
{ (void)r; (void)k; (void)n; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceStageRunnerKeepPath(SparkDeviceStageRunner *r, const uint32_t *p,
	const uint32_t *b, uint32_t n)
{ (void)r; (void)p; (void)b; (void)n; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceCollectiveTb5Create(SparkDeviceCollective *c, uint32_t d, uint32_t r,
	const char *const *h, uint16_t p)
{ (void)c; (void)d; (void)r; (void)h; (void)p; return SPARK_STATUS_OK; }

void SparkDeviceCollectiveTb5Destroy(SparkDeviceCollective *c) { (void)c; }

static int TestStridedRunTeacher(const char *dir)
{
	const uint32_t V = 248077u, S = 248080u, R = 3u;
	uint32_t toks[5] = { 10u, 20u, 30u, 40u, 50u };
	SparkTokenPrompt pr = { .name = "stride_probe", .tokens = toks, .count = 5u };
	Session ses;
	RunOptions opt;
	memset(&ses, 0, sizeof(ses));
	memset(&opt, 0, sizeof(opt));
	opt.out = dir;
	opt.prefill_rows = 8u;
	opt.decode_positions = 1u;
	ses.capacity = 8u;
	ses.rows = (uint32_t *)calloc(8u, sizeof(uint32_t));
	ses.positions = (uint32_t *)calloc(8u, sizeof(uint32_t));
	ses.sequence = (uint32_t *)calloc(8u, sizeof(uint32_t));
	ses.targets = (uint32_t *)calloc(8u, sizeof(uint32_t));
	float *buf = (float *)calloc((size_t)R * S, sizeof(float));
	uint32_t am[8] = { 0 };
	float lp[32] = { 0 };
	for (uint32_t r = 0u; r < R; r++) {
		for (uint32_t v = 0u; v < V; v++)
			buf[(size_t)r * S + v] = (float)(r * 1000000u + v);
		for (uint32_t p = V; p < S; p++)
			buf[(size_t)r * S + p] = -999999.0f;
	}
	g_res.logits = buf;
	g_res.logit_stride = S;
	g_res.argmax = am;
	g_res.logprob = lp;
	int rc = RunTeacher(&ses, &opt, &pr, V);
	free(ses.rows); free(ses.positions); free(ses.sequence); free(ses.targets); free(buf);
	if (rc != 0)
		return 1;
	char path[4096];
	snprintf(path, sizeof(path), "%s/stride_probe.metal.logits", dir);
	FILE *fp = fopen(path, "rb");
	if (!fp)
		return 1;
	size_t n = 4u * (size_t)V;
	float *rb = (float *)malloc(n * sizeof(float));
	size_t got = rb ? fread(rb, sizeof(float), n, fp) : 0u;
	fclose(fp);
	unlink(path);
	int ok = (got == n);
	for (uint32_t r = 0u; ok && r < 3u; r++)
		ok = (rb[(size_t)r * V] == (float)(r * 1000000u)
			&& rb[(size_t)r * V + V - 1u] == (float)(r * 1000000u + V - 1u));
	free(rb);
	return ok ? 0 : 1;
}

static uint32_t LoadBasketSlugs(char slugs[128][96])
{
	FILE *fp = fopen("site/models-catalog.json", "rb");
	if (!fp || fseek(fp, 0, SEEK_END) != 0) { if (fp) fclose(fp); return 0u; }
	long sz = ftell(fp);
	if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return 0u; }
	char *txt = (char *)malloc((size_t)sz + 1u);
	if (!txt) { fclose(fp); return 0u; }
	txt[fread(txt, 1u, (size_t)sz, fp)] = '\0';
	fclose(fp);
	uint32_t cnt = 0u;
	static const char *const grp[2] = { "\"fleet_models\"", "\"staging_models\"" };
	for (uint32_t g = 0u; g < 2u; g++) {
		const char *p = strstr(txt, grp[g]);
		if (!p || !(p = strchr(p, '[')))
			continue;
		int d = 1;
		for (p++; *p && d > 0;) {
			if (*p == '[') { d++; p++; }
			else if (*p == ']') { d--; p++; }
			else if (*p == '{' && d == 1) {
				const char *s = p++;
				for (int od = 1; *p && od > 0; p++)
					od += (*p == '{') - (*p == '}');
				size_t ol = (size_t)(p - s);
				char *o = (char *)malloc(ol + 1u);
				if (!o) break;
				memcpy(o, s, ol);
				o[ol] = '\0';
				const char *k = strstr(o, "\"id\": \"");
				if (k && !strstr(o, "\"in_basket\": false") && !strstr(o, "\"has_weights\": false") && cnt < 128u) {
					k += 7;
					const char *e = strchr(k, '"');
					if (e && (size_t)(e - k) < 95u) {
						memcpy(slugs[cnt], k, (size_t)(e - k));
						slugs[cnt][(size_t)(e - k)] = '\0';
						cnt++;
					}
				}
				free(o);
			} else { p++; }
		}
	}
	free(txt);
	return cnt;
}

int main(void)
{
	char tmpl[] = "/tmp/sp_all56_XXXXXX";
	char *dir = mkdtemp(tmpl);
	if (!dir) return 1;
	int rc = TestStridedRunTeacher(dir);
	rmdir(dir);
	if (rc != 0) return 1;
	char slugs[128][96];
	uint32_t cnt = LoadBasketSlugs(slugs);
	if (cnt != 56u) return 1;
	const uint32_t tps[4] = { 1u, 2u, 4u, 8u };
	for (uint32_t i = 0u; i < cnt; i++) {
		for (uint32_t t = 0u; t < 4u; t++) {
			const SparkStageRunnerModelInterface *m = RunModel(slugs[i], tps[t]);
			if (!m || m->abi_version != SPARK_STAGE_RUNNER_MODEL_ABI_VERSION
				|| !m->open || !m->close || !m->step || !m->bind_device
				|| !m->attach_kv || !m->keep_rows || RunModelOutputVocabulary(m) == 0u)
				return 1;
		}
		if (RunModel(slugs[i], 7u) != 0) return 1;
	}
	printf("PASS %u RAIS v1.2 models TP={1,2,4,8}, TP=7 rejected, RunTeacher stride ok\n", cnt);
	return 0;
}

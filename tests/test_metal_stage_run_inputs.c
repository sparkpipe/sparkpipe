#include <assert.h>
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define main MsrToolMain
#include "tools/metal_stage_run.c"
#undef main

struct SparkDeviceStageRunner { SparkDeviceStageRunnerConfig cfg; };
static const SparkStageRunnerModelInterface kMockM = { .weightd_model = "qwen3.8-27b" };
static float g_logits[512];
static float g_lp[64];
static uint32_t g_arg[16] = { 3u, 4u, 5u, 6u };

#define MSR_MOCK_M(fn) const SparkStageRunnerModelInterface *fn(void) { return &kMockM; }
#define MSR_MOCK_AT(fn) const SparkStageRunnerModelInterface *fn(uint32_t t) { (void)t; return &kMockM; }

MSR_MOCK_M(SparkDaisyrose27bDeviceStageModel)
MSR_MOCK_M(SparkGemma4_26bDeviceStageModel)
MSR_MOCK_M(SparkGemma4_31bDeviceStageModel)
MSR_MOCK_M(SparkMimo26DistillQwen9bDeviceStageModel)
MSR_MOCK_M(SparkMuseGlimmerDeviceStageModel)
MSR_MOCK_M(SparkQwen35_2bDeviceStageModel)
MSR_MOCK_M(SparkQwen35_4bDeviceStageModel)
MSR_MOCK_M(SparkQwen38_27bDeviceStageModel)
MSR_MOCK_M(SparkQwen38FlashDeviceStageModel)

MSR_MOCK_AT(SparkAion10Instruct23bDeviceStageModelAt)
MSR_MOCK_AT(SparkAxk2DeviceStageModelAt)
MSR_MOCK_AT(SparkBeamDeviceStageModelAt)
MSR_MOCK_AT(SparkDaisyrose27bDeviceStageModelAt)
MSR_MOCK_AT(SparkDeepSeekProverV2_671bDeviceStageModelAt)
MSR_MOCK_AT(SparkDeepSeekProverV2_7bDeviceStageModelAt)
MSR_MOCK_AT(SparkDeepSeekV4ProDeviceStageModelAt)
MSR_MOCK_AT(SparkDsv41FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkErgoDeviceStageModelAt)
MSR_MOCK_AT(SparkErnie55FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkGemma4_12bDeviceStageModelAt)
MSR_MOCK_AT(SparkGemma4_26bDeviceStageModelAt)
MSR_MOCK_AT(SparkGemma4_31bDeviceStageModelAt)
MSR_MOCK_AT(SparkGemma4_E4bDeviceStageModelAt)
MSR_MOCK_AT(SparkGigaChat4_37bDeviceStageModelAt)
MSR_MOCK_AT(SparkGigaChat4_708bDeviceStageModelAt)
MSR_MOCK_AT(SparkGlm53FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkGlm53FullDeviceStageModelAt)
MSR_MOCK_AT(SparkHy4DeviceStageModelAt)
MSR_MOCK_AT(SparkHy4FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkInkling2MiniDeviceStageModelAt)
MSR_MOCK_AT(SparkInkling2SmallDeviceStageModelAt)
MSR_MOCK_AT(SparkInternS2_397bDeviceStageModelAt)
MSR_MOCK_AT(SparkJoyAiVlInteractionDeviceStageModelAt)
MSR_MOCK_AT(SparkK31ProDeviceStageModelAt)
MSR_MOCK_AT(SparkK3DeviceStageModelAt)
MSR_MOCK_AT(SparkKexaone2DeviceStageModelAt)
MSR_MOCK_AT(SparkKeyeVl671bDeviceStageModelAt)
MSR_MOCK_AT(SparkLagunaDeviceStageModelAt)
MSR_MOCK_AT(SparkLing31FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkLing32AirDeviceStageModelAt)
MSR_MOCK_AT(SparkLing32FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkLing33FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkLing3FinDeviceStageModelAt)
MSR_MOCK_AT(SparkLing3FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkLingSante31AirVlDeviceStageModelAt)
MSR_MOCK_AT(SparkLingSante31FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkLongcatFlashOmniDeviceStageModelAt)
MSR_MOCK_AT(SparkMimo26DistillQwen9bDeviceStageModelAt)
MSR_MOCK_AT(SparkMimo26FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkMimo26ProDeviceStageModelAt)
MSR_MOCK_AT(SparkMinimaxM31FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkMistral4DeviceStageModelAt)
MSR_MOCK_AT(SparkMotif3DeviceStageModelAt)
MSR_MOCK_AT(SparkMuseGlimmerDeviceStageModelAt)
MSR_MOCK_AT(SparkMuseSparkDeviceStageModelAt)
MSR_MOCK_AT(SparkNemotron35SuperVlDeviceStageModelAt)
MSR_MOCK_AT(SparkNemotron3NanoOmniDeviceStageModelAt)
MSR_MOCK_AT(SparkQwen38_27bDeviceStageModelAt)
MSR_MOCK_AT(SparkQwen38FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkQwen38MaxDeviceStageModelAt)
MSR_MOCK_AT(SparkQwen4_35bDeviceStageModelAt)
MSR_MOCK_AT(SparkRaon1MiniDeviceStageModelAt)
MSR_MOCK_AT(SparkRaon1NanoDeviceStageModelAt)
MSR_MOCK_AT(SparkRiverDeviceStageModelAt)
MSR_MOCK_AT(SparkSage21FlashDeviceStageModelAt)
MSR_MOCK_AT(SparkSolarOpen2DeviceStageModelAt)
MSR_MOCK_AT(SparkStep5PreviewDeviceStageModelAt)

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **out, const SparkDeviceStageRunnerConfig *c) {
	assert(c && c->max_rows > 0u && c->head_rows > 0u && c->head_rows <= c->max_rows);
	SparkDeviceStageRunner *r = (SparkDeviceStageRunner *)calloc(1u, sizeof(*r));
	assert(r != NULL);
	r->cfg = *c;
	*out = r;
	return SPARK_STATUS_OK;
}

void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *r) { free(r); }

SparkStatus SparkDeviceRunnerInfoGet(const SparkDeviceStageRunner *r, SparkDeviceStageRunnerInfo *i) {
	(void)r;
	memset(i, 0, sizeof(*i));
	snprintf(i->device, sizeof(i->device), "mock");
	snprintf(i->target, sizeof(i->target), "cpu");
	i->vocab = 8u;
	i->layers = 2u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceRunnerResetSeq(SparkDeviceStageRunner *r, uint32_t s) {
	assert(r && s < r->cfg.sequences);
	return SPARK_STATUS_OK;
}

uint64_t SparkDeviceRunnerDecodeBytes(const SparkDeviceStageRunner *r, uint32_t c) {
	(void)r;
	return (uint64_t)c * 64ull;
}

SparkStatus SparkDeviceRunnerKeepRows(SparkDeviceStageRunner *r, const uint32_t *k, uint32_t s) {
	(void)r;
	(void)k;
	(void)s;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceRunnerKeepPath(SparkDeviceStageRunner *r, const uint32_t *p, const uint32_t *b, uint32_t s) {
	(void)r;
	(void)p;
	(void)b;
	(void)s;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceAllocate(SparkDeviceBuffer *o, SparkDeviceSpace sp, uint64_t b, const char *ow) {
	(void)sp;
	(void)ow;
	memset(o, 0, sizeof(*o));
	o->host = calloc(1u, b ? b : 1u);
	o->bytes = b;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceFree(SparkDeviceBuffer *o) {
	if (o) {
		free(o->host);
		memset(o, 0, sizeof(*o));
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceCollectiveTb5Create(SparkDeviceCollective *c, uint32_t d, uint32_t r, const char *const *h, uint16_t p) {
	(void)c;
	(void)d;
	(void)r;
	(void)h;
	(void)p;
	return SPARK_STATUS_OK;
}

void SparkDeviceCollectiveTb5Destroy(SparkDeviceCollective *c) { (void)c; }

SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *r, const SparkDeviceStageRunnerBatch *b, SparkDeviceStageRunnerResult *res) {
	assert(r && b && b->rows > 0u && b->rows <= r->cfg.max_rows && b->head_rows <= r->cfg.head_rows);
	for (uint32_t i = 0u; i < b->rows; i++)
		assert(b->sequence_of_row[i] < r->cfg.sequences);
	if (b->rows == 2u && b->sequence_of_row[0] == 0u && b->sequence_of_row[1] == 1u)
		assert(b->positions[0] >= 2u);
	memset(res, 0, sizeof(*res));
	res->logits = g_logits;
	res->logit_stride = 8u;
	res->logprob = g_lp;
	res->argmax = g_arg;
	return SPARK_STATUS_OK;
}

static void WriteText(const char *path, const char *text) {
	FILE *fp = fopen(path, "wb");
	assert(fp != NULL);
	assert(fwrite(text, 1u, strlen(text), fp) == strlen(text));
	assert(fclose(fp) == 0);
}

static void ReadText(const char *path, char *buf, size_t cap) {
	FILE *fp = fopen(path, "rb");
	assert(fp != NULL);
	size_t n = fread(buf, 1u, cap - 1u, fp);
	buf[n] = '\0';
	assert(fclose(fp) == 0);
}

static int RunSubproc(char *const argv[], char *err_buf, size_t err_cap) {
	int pfd[2] = { -1, -1 };
	assert(pipe(pfd) == 0);
	pid_t pid = fork();
	assert(pid >= 0);
	if (pid == 0) {
		close(pfd[0]);
		dup2(pfd[1], STDERR_FILENO);
		close(pfd[1]);
		execv(argv[0], argv);
		_exit(127);
	}
	close(pfd[1]);
	size_t pos = 0u;
	if (err_buf && err_cap > 0u) {
		ssize_t r;
		while (pos + 1u < err_cap && (r = read(pfd[0], err_buf + pos, err_cap - 1u - pos)) > 0)
			pos += (size_t)r;
		err_buf[pos] = '\0';
	}
	close(pfd[0]);
	int st = 0;
	assert(waitpid(pid, &st, 0) == pid);
	return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int RunMsrFork(int argc, char **argv, char *err_buf, size_t err_cap) {
	int pfd[2] = { -1, -1 };
	assert(pipe(pfd) == 0);
	pid_t pid = fork();
	assert(pid >= 0);
	if (pid == 0) {
		close(pfd[0]);
		dup2(pfd[1], STDERR_FILENO);
		close(pfd[1]);
		_exit(MsrToolMain(argc, argv));
	}
	close(pfd[1]);
	size_t pos = 0u;
	if (err_buf && err_cap > 0u) {
		ssize_t r;
		while (pos + 1u < err_cap && (r = read(pfd[0], err_buf + pos, err_cap - 1u - pos)) > 0)
			pos += (size_t)r;
		err_buf[pos] = '\0';
	}
	close(pfd[0]);
	int st = 0;
	assert(waitpid(pid, &st, 0) == pid);
	return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static void TestW12B1(const char *work) {
	MsrArena ar = { 0 };
	void *z0 = msr_arena_take(&ar, 0u, sizeof(float));
	void *z1 = msr_arena_take(&ar, 0u, sizeof(uint32_t));
	assert(z0 != NULL && z1 != NULL && z0 != z1);
	assert(msr_arena_take(&ar, 1u, 0u) == NULL && msr_arena_take(NULL, 1u, 4u) == NULL);
	msr_arena_destroy(&ar);

	char p1[512], p2[512], sp[512], out[512], fp[1024], buf[4096];
	snprintf(p1, sizeof(p1), "%s/p1.json", work);
	snprintf(p2, sizeof(p2), "%s/p2.json", work);
	snprintf(sp, sizeof(sp), "%s/sp.json", work);
	snprintf(out, sizeof(out), "%s/out_msr", work);
	WriteText(p1, "{\"prompts\":[{\"name\":\"one_tok\",\"prompt_token_ids\":[7]}]}");
	WriteText(p2, "{\"prompts\":[{\"name\":\"pa\",\"prompt_token_ids\":[1,2,3]},{\"name\":\"pb\",\"prompt_token_ids\":[4,5]}]}");
	WriteText(sp, "{\"prompts\":[{\"name\":\"short\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10]}]}");

	char *a1[] = { "msr", "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", p1, "--mode", "teacher", "--out", out, NULL };
	char *a2[] = { "msr", "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", p2, "--mode", "greedy", "--new-tokens", "0", "--out", out, NULL };
	char *a3[] = { "msr", "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", p2, "--mode", "pairs", "--prefill-rows", "1", "--new-tokens", "0", "--out", out, NULL };
	char *a4[] = { "msr", "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", p2, "--mode", "pairs", "--prefill-rows", "1", "--new-tokens", "3", "--out", out, NULL };
	assert(RunMsrFork(11, a1, buf, sizeof(buf)) == 0);
	assert(RunMsrFork(13, a2, buf, sizeof(buf)) == 0);
	assert(RunMsrFork(15, a3, buf, sizeof(buf)) == 0);
	assert(RunMsrFork(15, a4, buf, sizeof(buf)) == 0);

	snprintf(fp, sizeof(fp), "%s/one_tok.metal.json", out);
	ReadText(fp, buf, sizeof(buf));
	assert(strstr(buf, "\"positions\": 0") != NULL || strstr(buf, "\"positions\":0") != NULL);
	assert(strstr(buf, "\"target_logprob\": []") != NULL || strstr(buf, "\"target_logprob\":[]") != NULL);
	assert(strstr(buf, "\"argmax\": []") != NULL || strstr(buf, "\"argmax\":[]") != NULL);

	snprintf(fp, sizeof(fp), "%s/pairs.metal.json", out);
	ReadText(fp, buf, sizeof(buf));
	assert(strstr(buf, "\"new_tokens\": 3") != NULL || strstr(buf, "\"new_tokens\":3") != NULL);
	assert(strstr(buf, "\"pa\"") != NULL && strstr(buf, "\"pb\"") != NULL);

	char *ab[] = { "msr", "--model", "qwen3.8-27b", "--pack", "mock.sp", "--prompts", p2, "--spec-prompts", sp, "--mode", "spec", "--out", out, "--prefill-rows", "32", NULL };
	assert(RunMsrFork(15, ab, buf, sizeof(buf)) != 0);
	assert(strstr(buf, "--prefill-rows must be at least 64") != NULL);
	printf("PASS W12-B1: msr_arena_take(count=0), 1-token RunTeacher, --new-tokens 0, and --mode pairs --prefill-rows 1\n");
}

static void WriteErgoSafetensors(const char *path) {
	const char *hdr =
		"{"
		"\"layers.0.attention.wo.weight\":{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,512]},"
		"\"layers.0.attention.wqkv.weight\":{\"dtype\":\"BF16\",\"shape\":[64,4],\"data_offsets\":[512,1024]},"
		"\"layers.0.attention_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[1024,1040]},"
		"\"layers.0.feed_forward.gate_kernel\":{\"dtype\":\"BF16\",\"shape\":[4,256],\"data_offsets\":[1040,3088]},"
		"\"layers.0.feed_forward.up_proj\":{\"dtype\":\"U8\",\"shape\":[256,8,2],\"data_offsets\":[3088,7184]},"
		"\"layers.0.feed_forward.up_proj_scale\":{\"dtype\":\"U8\",\"shape\":[256,8,1],\"data_offsets\":[7184,9232]},"
		"\"norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[9232,9248]},"
		"\"output.weight\":{\"dtype\":\"BF16\",\"shape\":[64,4],\"data_offsets\":[9248,9760]},"
		"\"tok_embeddings.weight\":{\"dtype\":\"F32\",\"shape\":[64,4],\"data_offsets\":[9760,10784]}"
		"}";
	size_t hlen = strlen(hdr);
	size_t pad = (8u - (hlen % 8u)) % 8u;
	uint64_t total_h = (uint64_t)(hlen + pad);
	uint8_t *data = (uint8_t *)calloc(1u, 10784u);
	assert(data != NULL);
	for (size_t i = 0u; i < 1024u; i += 2u) { data[i] = 0x80u; data[i + 1u] = 0x3fu; }
	float ones[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	memcpy(data + 1024u, ones, 16u);
	for (size_t i = 1040u; i < 3088u; i += 2u) { data[i] = 0x80u; data[i + 1u] = 0x3fu; }
	memset(data + 3088u, 0x11u, 4096u);
	memset(data + 7184u, 127u, 2048u);
	memcpy(data + 9232u, ones, 16u);
	for (size_t i = 9248u; i < 9760u; i += 2u) { data[i] = 0x80u; data[i + 1u] = 0x3fu; }
	for (uint32_t i = 0u; i < 256u; i++) {
		float v = (float)i;
		memcpy(data + 9760u + i * 4u, &v, 4u);
	}
	FILE *fp = fopen(path, "wb");
	assert(fp != NULL);
	assert(fwrite(&total_h, sizeof(total_h), 1u, fp) == 1u);
	assert(fwrite(hdr, 1u, hlen, fp) == hlen);
	for (size_t i = 0u; i < pad; i++)
		assert(fputc(' ', fp) == ' ');
	assert(fwrite(data, 1u, 10784u, fp) == 10784u);
	assert(fclose(fp) == 0);
	free(data);
}

static void CheckErgoTp(const char *pack_bin, const char *src, const char *work, const char *tp, const char *rk) {
	char ot[512], spf[1024], err[1024];
	snprintf(ot, sizeof(ot), "%s/out_tp%s", work, tp);
	char *av[] = { (char *)pack_bin, "pack-ergo", "--source", (char *)src, "--out", ot, "--tp", (char *)tp, "--rank", (char *)rk, NULL };
	assert(RunSubproc(av, err, sizeof(err)) == 0);
	snprintf(spf, sizeof(spf), "%s/ergo.mxfp4.tp%s.rank%s.sp", ot, tp, rk);
	char *vv[] = { (char *)pack_bin, "verify", spf, NULL };
	assert(RunSubproc(vv, err, sizeof(err)) == 0);
}

static void TestW12B2(const char *work) {
	const char *pack_bin = "./build/sparkpipe_pack";
	char src[512], st[1024], o4[512], fp[1024], buf[256], err[1024];
	snprintf(src, sizeof(src), "%s/ergo_ckpt", work);
	snprintf(st, sizeof(st), "%s/model.safetensors", src);
	snprintf(o4, sizeof(o4), "%s/out_tp4", work);
	assert(mkdir(src, 0755) == 0 && mkdir(o4, 0755) == 0);
	WriteErgoSafetensors(st);
	const int rks[3] = { 0, 1, 3 };
	for (int i = 0; i < 3; i++) {
		snprintf(fp, sizeof(fp), "%s/ergo.mxfp4.tp4.rank%d.sp", o4, rks[i]);
		snprintf(buf, sizeof(buf), "SENTINEL_%d", rks[i]);
		WriteText(fp, buf);
	}
	char *p4[] = { (char *)pack_bin, "pack-ergo", "--source", src, "--out", o4, "--tp", "4", "--rank", "2", NULL };
	assert(RunSubproc(p4, err, sizeof(err)) == 0);
	for (int i = 0; i < 3; i++) {
		char exp[32];
		snprintf(fp, sizeof(fp), "%s/ergo.mxfp4.tp4.rank%d.sp", o4, rks[i]);
		snprintf(exp, sizeof(exp), "SENTINEL_%d", rks[i]);
		ReadText(fp, buf, sizeof(buf));
		assert(strcmp(buf, exp) == 0);
	}
	snprintf(fp, sizeof(fp), "%s/ergo.mxfp4.tp4.rank2.sp", o4);
	char *v4[] = { (char *)pack_bin, "verify", fp, NULL };
	assert(RunSubproc(v4, err, sizeof(err)) == 0);
	CheckErgoTp(pack_bin, src, work, "32", "17");
	CheckErgoTp(pack_bin, src, work, "64", "63");
	char bad_out[512];
	snprintf(bad_out, sizeof(bad_out), "%s/bad", work);
	char *b1[] = { (char *)pack_bin, "pack-ergo", "--source", src, "--out", bad_out, "--tp", "128", NULL };
	char *b2[] = { (char *)pack_bin, "pack-ergo", "--source", src, "--out", bad_out, "--tp", "3", NULL };
	char *b3[] = { (char *)pack_bin, "pack-ergo", "--source", src, "--out", bad_out, "--tp", "64", "--rank", "64", NULL };
	assert(RunSubproc(b1, err, sizeof(err)) == 2);
	assert(RunSubproc(b2, err, sizeof(err)) == 2);
	assert(RunSubproc(b3, err, sizeof(err)) == 2);
	printf("PASS W12-B2: SpCmdPackErgo --rank R isolation and sp_pack_tp_ok --tp 32|64\n");
}

int main(void) {
	char tmpl[] = "/tmp/sp_msr_inputs_XXXXXX";
	char *work = mkdtemp(tmpl);
	assert(work != NULL);
	TestW12B1(work);
	TestW12B2(work);
	return 0;
}

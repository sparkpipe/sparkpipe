#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_drafter_module.h"

#define PROBE_HIDDEN 8192u
#define PROBE_TAPS 5u
#define PROBE_LAYERS 5u
#define PROBE_KV_WIDTH 1024u
#define PROBE_WINDOW 2048u
#define PROBE_BLOCK 8u
#define PROBE_DRAFTS 7u
#define PROBE_COLUMNS (PROBE_WINDOW + PROBE_BLOCK)
#define PROBE_KV (PROBE_KV_WIDTH * PROBE_COLUMNS)
#define PROBE_TREE_CAP 32u
#define PROBE_SEQUENCE 42u

typedef SparkStatus (*CacheRows)(void *, uint64_t, uint32_t, uint16_t *, uint16_t *, int64_t *);
typedef SparkStatus (*ForwardRows)(void *, uint64_t, uint32_t, uint64_t, uint16_t *, uint64_t *);
typedef SparkStatus (*LayerTrace)(void *, uint64_t, uint32_t, uint64_t, uint32_t, float *);

typedef struct Probe
{
	const SparkDrafterModuleInterface *module;
	CacheRows cache;
	ForwardRows forward;
	LayerTrace trace;
	void *state;
} Probe;

static int OpenProbe(Probe *p, const char *lib_path, const char *pack, const char *sock)
{
	SparkDrafterModuleLane lane;
	SparkDrafterModuleBind bind;
	char digest[80], path[600];
	struct stat info;
	FILE *file;
	void *lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
	SparkDrafterModuleGetInterface get = lib ? (SparkDrafterModuleGetInterface)dlsym(lib, SPARK_DRAFTER_MODULE_INTERFACE_SYMBOL) : 0;
	memset(p, 0, sizeof(*p));
	p->module = get ? get() : 0;
	p->cache = lib ? (CacheRows)dlsym(lib, "spark_muse_spark_dflash2_cache") : 0;
	p->forward = lib ? (ForwardRows)dlsym(lib, "spark_muse_spark_dflash2_forward") : 0;
	p->trace = lib ? (LayerTrace)dlsym(lib, "spark_muse_spark_dflash2_trace") : 0;
	if ( !p->module || !p->cache || !p->forward || !p->trace ) { fprintf(stderr, "module load failed: %s\n", dlerror()); return 1; }
	snprintf(path, sizeof(path), "%s.sha256", pack);
	file = fopen(path, "r");
	if ( !file || fscanf(file, "%64s", digest) != 1 || stat(pack, &info) != 0 ) { if ( file ) fclose(file); fprintf(stderr, "cannot read %s\n", path); return 1; }
	fclose(file);
	memset(&lane, 0, sizeof(lane)); memset(&bind, 0, sizeof(bind));
	lane.abi_version = SPARK_DRAFTER_MODULE_ABI_VERSION; lane.descriptor_bytes = sizeof(lane);
	lane.lane_name = "probe"; lane.pack_path = pack; lane.model = "musesparkdflash2"; lane.revision = "probe";
	lane.pack_sha256 = digest; lane.weightd_socket = sock; lane.pack_bytes = (uint64_t)info.st_size;
	lane.context_bytes = UINT64_C(512) << 20; lane.timeout_ns = UINT64_C(600000000000);
	if ( p->module->open(&lane, &p->state, &bind) != SPARK_STATUS_OK ) { fprintf(stderr, "open refused: %s\n", bind.text); return 1; }
	printf("bound: %s device_bytes=%llu\n", bind.text, (unsigned long long)bind.device_bytes);
	return 0;
}

int main(int argc, char **argv)
{
	Probe p;
	uint16_t *taps, *y;
	uint32_t toks[4] = { 200000u, 100u, 200u, 300u };
	SparkTapStreamReaderFrame fr;
	SparkTapStreamHello hello;
	uint32_t req_idx[PROBE_TAPS] = { 0u, 1u, 2u, 3u, 4u }, count = 0u;
	SparkDraftServerRequest req;
	SparkDraftBridgeNode nodes[PROBE_TREE_CAP];
	uint64_t ns = 0u;
	if ( argc < 4 ) { fprintf(stderr, "usage: %s <module.so> <pack.sp> <weightd.sock>\n", argv[0]); return 2; }
	if ( OpenProbe(&p, argv[1], argv[2], argv[3]) != 0 ) return 1;
	taps = (uint16_t *)calloc((size_t)4u * PROBE_TAPS * PROBE_HIDDEN, sizeof(uint16_t));
	y = (uint16_t *)calloc((size_t)PROBE_BLOCK * PROBE_HIDDEN, sizeof(uint16_t));
	if ( !taps || !y ) { free(taps); free(y); p.module->close(p.state); return 1; }
	memset(&hello, 0, sizeof(hello)); hello.hidden = PROBE_HIDDEN;
	memset(&fr, 0, sizeof(fr));
	fr.header.sequence_id = PROBE_SEQUENCE; fr.header.control_generation = 1u; fr.header.request_id = 1u;
	fr.header.first_position = 0u; fr.header.row_count = 4u; fr.hello = &hello;
	fr.tokens = toks; fr.rows = taps; fr.row_elements = (uint64_t)PROBE_TAPS * PROBE_HIDDEN; fr.required_index = req_idx;
	if ( p.module->ingest(p.state, &fr) != SPARK_STATUS_OK || p.forward(p.state, PROBE_SEQUENCE, 300u, 4u, y, &ns) != SPARK_STATUS_OK )
		{ fprintf(stderr, "ingest/forward failed\n"); free(taps); free(y); p.module->close(p.state); return 1; }
	memset(&req, 0, sizeof(req));
	req.speculator_mask = 2u; req.sequence_id = PROBE_SEQUENCE; req.position = 4u;
	req.anchor_token_id = 300u; req.committed_token_ids = toks; req.committed_token_count = 4u;
	req.depth = PROBE_DRAFTS; req.max_depth = PROBE_DRAFTS; req.node_capacity = PROBE_TREE_CAP;
	if ( p.module->propose(p.state, &req, nodes, PROBE_TREE_CAP, &count) != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS )
		{ fprintf(stderr, "propose failed\n"); free(taps); free(y); p.module->close(p.state); return 1; }
	printf("PASS muse_spark_dflash2_block_probe: forward_ms=%.3f proposed=%u\n", (double)ns / 1e6, count);
	free(taps); free(y); p.module->close(p.state);
	return 0;
}

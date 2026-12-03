#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_drafter_module.h"

#define PROBE_TREE_CAP 64u
#define PROBE_SEQUENCE 42u

typedef SparkStatus (*NsigInfoFn)(void *, uint32_t *, uint32_t *, uint32_t *, uint32_t *, uint32_t *);
typedef SparkStatus (*NsigSpecFn)(void *, uint64_t, const uint32_t *, uint32_t, uint64_t, uint32_t *, uint32_t *, uint32_t *, uint32_t *, uint64_t *);

typedef struct Probe
{
	const SparkDrafterModuleInterface *module;
	NsigInfoFn info;
	NsigSpecFn spec_step;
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
	p->info = lib ? (NsigInfoFn)dlsym(lib, "spark_nemotron_sigma_info") : 0;
	p->spec_step = lib ? (NsigSpecFn)dlsym(lib, "spark_nemotron_sigma_speculative_step") : 0;
	if ( !p->module || !p->info || !p->spec_step ) { fprintf(stderr, "module load failed: %s\n", dlerror()); return 1; }
	snprintf(path, sizeof(path), "%s.sha256", pack);
	file = fopen(path, "r");
	if ( !file || fscanf(file, "%64s", digest) != 1 || stat(pack, &info) != 0 ) { if ( file ) fclose(file); fprintf(stderr, "cannot read %s\n", path); return 1; }
	fclose(file);
	memset(&lane, 0, sizeof(lane));
	memset(&bind, 0, sizeof(bind));
	lane.abi_version = SPARK_DRAFTER_MODULE_ABI_VERSION;
	lane.descriptor_bytes = sizeof(lane);
	lane.lane_name = "probe";
	lane.pack_path = pack;
	lane.model = "nemotron_sigma";
	lane.revision = "probe";
	lane.pack_sha256 = digest;
	lane.weightd_socket = sock;
	lane.pack_bytes = (uint64_t)info.st_size;
	lane.context_bytes = UINT64_C(64) << 20;
	lane.timeout_ns = UINT64_C(600000000000);
	if ( p->module->open(&lane, &p->state, &bind) != SPARK_STATUS_OK ) { fprintf(stderr, "open refused: %s\n", bind.text); return 1; }
	printf("bound: %s device_bytes=%llu\n", bind.text, (unsigned long long)bind.device_bytes);
	return 0;
}

int main(int argc, char **argv)
{
	Probe p;
	uint32_t hidden = 0u, layers = 0u, vocab = 0u, block = 0u, has_ar = 0u;
	uint32_t toks[4] = { 1u, 5u, 9u, 13u };
	uint32_t toks_div[4] = { 1u, 5u, 11u, 15u };
	uint32_t draft_toks[64], ar_preds[64], accepted = 0u, bonus = 0u, count = 0u;
	SparkTapStreamReaderFrame fr;
	SparkDraftServerRequest req;
	SparkDraftBridgeNode nodes[PROBE_TREE_CAP];
	uint64_t ns = 0u;
	if ( argc < 4 ) { fprintf(stderr, "usage: %s <module.so> <pack.sp> <weightd.sock>\n", argv[0]); return 2; }
	if ( OpenProbe(&p, argv[1], argv[2], argv[3]) != 0 ) return 1;
	if ( p.info(p.state, &hidden, &layers, &vocab, &block, &has_ar) != SPARK_STATUS_OK || block == 0u || block > 64u )
	{
		fprintf(stderr, "info failed\n");
		p.module->close(p.state);
		return 1;
	}
	for ( uint32_t i = 0u; i < 4u; i++ )
	{
		toks[i] %= vocab;
		toks_div[i] %= vocab;
	}
	memset(&fr, 0, sizeof(fr));
	fr.header.sequence_id = PROBE_SEQUENCE;
	fr.header.control_generation = 1u;
	fr.header.request_id = 1u;
	fr.header.first_position = 0u;
	fr.header.row_count = 4u;
	fr.tokens = toks;
	if ( p.module->ingest(p.state, &fr) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "ingest failed\n");
		p.module->close(p.state);
		return 1;
	}
	memset(&req, 0, sizeof(req));
	req.speculator_mask = 2u;
	req.sequence_id = PROBE_SEQUENCE;
	req.position = 4u;
	req.anchor_token_id = toks[3];
	req.committed_token_ids = toks;
	req.committed_token_count = 4u;
	req.depth = block;
	req.max_depth = block;
	req.node_capacity = PROBE_TREE_CAP;
	req.sampling.seed = 20261203ull;
	if ( p.module->propose(p.state, &req, nodes, PROBE_TREE_CAP, &count) != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS || count < 2u )
	{
		fprintf(stderr, "propose failed count=%u\n", count);
		p.module->close(p.state);
		return 1;
	}
	req.committed_token_ids = toks_div;
	req.anchor_token_id = toks_div[3];
	if ( p.module->propose(p.state, &req, nodes, PROBE_TREE_CAP, &count) != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS || count < 2u )
	{
		fprintf(stderr, "rollback propose failed count=%u\n", count);
		p.module->close(p.state);
		return 1;
	}
	if ( p.spec_step(p.state, PROBE_SEQUENCE + 1u, toks, 4u, 777ull, draft_toks, ar_preds, &accepted, &bonus, &ns) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "speculative_step failed\n");
		p.module->close(p.state);
		return 1;
	}
	printf("PASS nemotron_sigma_block_probe: H=%u L=%u V=%u block=%u ar=%u proposed=%u accepted=%u bonus=%u step_ms=%.3f\n",
		hidden, layers, vocab, block, has_ar, count, accepted, bonus, (double)ns / 1e6);
	p.module->close(p.state);
	return 0;
}

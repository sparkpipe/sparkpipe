#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_weightd_receipt.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>


static int32_t parse_positive(const char *text,uint64_t maximum,uint64_t *value)
{
    char *end;
    if ( text == 0 || text[0] < '0' || text[0] > '9' )
        return 0;
    errno = 0;
    *value = strtoull(text,&end,10);
    return errno == 0 && *end == '\0' && *value != 0u && *value <= maximum;
}

typedef struct WsetEntry
{
    SparkWeightdExpertKey key;
    uint32_t index;
} WsetEntry;

static int32_t compare_entries(const void *left,const void *right)
{
    const WsetEntry *a = (const WsetEntry *)left;
    const WsetEntry *b = (const WsetEntry *)right;
    if ( a->key.layer != b->key.layer )
        return a->key.layer < b->key.layer ? -1 : 1;
    if ( a->key.expert != b->key.expert )
        return a->key.expert < b->key.expert ? -1 : 1;
    return a->index < b->index ? -1 : a->index > b->index;
}

static uint32_t unique_in_order(SparkWeightdExpertKey *keys,uint32_t pairs)
{
    WsetEntry *entries = (WsetEntry *)calloc(pairs,sizeof(*entries));
    uint8_t *drop = (uint8_t *)calloc(pairs,1u);
    uint32_t index,count;
    count = 0u;
    if ( entries != 0 && drop != 0 )
    {
        for (index=0u; index<pairs; index++)
        {
            entries[index].key = keys[index];
            entries[index].index = index;
        }
        qsort(entries,pairs,sizeof(*entries),compare_entries);
        for (index=1u; index<pairs; index++)
            if ( entries[index].key.layer == entries[index - 1u].key.layer && entries[index].key.expert ==
            	entries[index - 1u].key.expert )
                drop[entries[index].index] = 1u;
        for (index=0u; index<pairs; index++)
            if ( drop[index] == 0u )
                keys[count++] = keys[index];
    }
    free(entries);
    free(drop);
    return count;
}

static SparkWeightdExpertKey *read_wset(const char *path,
    const SparkWeightdManifest *manifest,uint32_t *count)
{
    struct stat info;
    FILE *file = fopen(path,"rb");
    SparkWeightdExpertKey *keys;
    uint32_t pair[2],index,pairs;
    *count = 0u;
    if ( file == 0 )
        return 0;
    uint32_t bad_stat = fstat(fileno(file),&info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0;
    uint32_t bad_size = !bad_stat && ((uint64_t)info.st_size % sizeof(pair) != 0u ||
         (uint64_t)info.st_size > UINT64_C(1048576) * sizeof(pair));
    if ( bad_stat || bad_size ) {
        fclose(file);
        return 0;
    }
    pairs = (uint32_t)((uint64_t)info.st_size / sizeof(pair));
    keys = (SparkWeightdExpertKey *)calloc(pairs,sizeof(*keys));
    if ( keys == 0 )
    {
        fclose(file);
        return 0;
    }
    for (index=0u; index<pairs; index++)
    {
        if ( fread(pair,1u,sizeof(pair),file) != sizeof(pair) ||
             SparkWeightdManifestFind(manifest,pair[0],pair[1]) == 0 )
        {
            free(keys);
            fclose(file);
            return 0;
        }
        keys[index].layer = pair[0];
        keys[index].expert = pair[1];
    }
    *count = unique_in_order(keys,pairs);
    if ( fgetc(file) != EOF || ferror(file) || *count == 0u )
    {
        free(keys);
        keys = 0;
    }
    fclose(file);
    return keys;
}

typedef struct {
    int32_t shared;
    int32_t wait_shared;
    uint64_t timeout_seconds;
} AttachMode;

static SparkStatus attach_arena(SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request, SparkWeightdLazyAttachResult *attached, AttachMode mode) {
    uint64_t timeout_ns = mode.timeout_seconds * UINT64_C(1000000000);
    if ( mode.shared == 0 ) return SparkWeightdClientAttachLazy(client,request,attached,timeout_ns);
    if ( mode.wait_shared == 0 ) return SparkWeightdClientAttachLazyShared(client,request,attached,timeout_ns);
    struct timespec began,now,pause = {0, 250000000L};
    uint64_t wait_limit = mode.timeout_seconds < 120u ? mode.timeout_seconds : 120u;
    (void)clock_gettime(CLOCK_MONOTONIC,&began);
    for (;;) {
        memset(attached,0,sizeof(*attached));
        SparkStatus status = SparkWeightdClientAttachLazyShared(client,request,attached,timeout_ns);
        if ( status != SPARK_STATUS_NOT_FOUND &&
             !(status == SPARK_STATUS_OK && attached->status == SPARK_STATUS_NOT_FOUND) )
            return status;
        (void)clock_gettime(CLOCK_MONOTONIC,&now);
        if ( (uint64_t)(now.tv_sec - began.tv_sec) >= wait_limit ) return status;
        (void)nanosleep(&pause,0);
    }
}

static int32_t warm_keys(SparkWeightdClient *client,uint64_t generation,
    const SparkWeightdExpertKey *keys,uint32_t count,uint64_t timeout)
{
    SparkWeightdWorkingSetResult result = {0};
    SparkStatus status = SparkWeightdClientAcquire(client,generation,keys,count,&result,timeout);
    if ( status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK )
        status = SparkWeightdClientRelease(client,generation,result.lease_identifier,&result,timeout);
    if ( status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK )
        return 1;
    fprintf(stderr,"weightd_warm: FAILED layer=%u keys=%u status=%d daemon=%u\n",
        keys[0].layer,count,(int32_t)status,result.status);
    return 0;
}

static int32_t reclaim_pack_digest(const char *spec,char hex[SPARK_WEIGHTD_SHA256_HEX_BYTES])
{
    size_t index;
    SparkStatus status;
    if ( strlen(spec) == 64u && strspn(spec,"0123456789abcdefABCDEF") == 64u )
    {
        for (index=0u; index<64u; index++)
            hex[index] = (spec[index] >= 'A' && spec[index] <= 'F') ? (char)(spec[index] - 'A' + 'a') : spec[index];
        hex[64] = '\0';
        return 1;
    }
    status = SparkWeightdPackDigestRead(spec,hex);
    if ( status != SPARK_STATUS_OK )
    {
        fprintf(stderr,
        	"weightd_warm: RECLAIM-PACK %s is neither a 64-hex pack SHA-256 nor a pack with a readable %s.sha256 sidecar "
        	"(status=%d); nothing reclaimed for it\n",
            spec,spec,(int32_t)status);
        return 0;
    }
    return 1;
}

static int32_t drop_kv_pools(const char *socket_path,char **labels,int32_t label_count)
{
    SparkWeightdKvPoolDropResult drop;
    SparkWeightdClient *client = 0;
    SparkStatus status;
    int32_t index,busy = 0;
    status = SparkWeightdClientConnect(socket_path,&client,0);
    if ( status != SPARK_STATUS_OK )
    {
        fprintf(stderr,"weightd_warm: DROP-KV connect %s failed status=%d\n",socket_path,(int32_t)status);
        return 1;
    }
    for (index=0; index<label_count; index++)
    {
        memset(&drop,0,sizeof(drop));
        status = SparkWeightdClientKvPoolDrop(client,labels[index],&drop,30u * UINT64_C(1000000000));
        if ( status != SPARK_STATUS_OK )
        {
            fprintf(stderr,"weightd_warm: DROP-KV label=%s failed status=%d%s\n",labels[index],(int32_t)status,
                status ==
                	SPARK_STATUS_IO_ERROR ? " (the daemon closed the connection: a weightd without KV_POOL_DROP support)" :
                	"");
            SparkWeightdClientClose(client);
            return 1;
        }
        fprintf(stderr,"weightd_warm: DROP-KV label=%s released=%u bytes=%llu busy=%u\n",labels[index],
        	drop.released_count,
            (uint64_t)drop.released_bytes,drop.busy_count);
        if ( drop.busy_count != 0u )
            busy = 1;
    }
    SparkWeightdClientClose(client);
    return busy ? 3 : 0;
}

static int32_t reclaim_packs(const char *socket_path,char **specs,int32_t spec_count)
{
    char digests[23][SPARK_WEIGHTD_SHA256_HEX_BYTES];
    SparkWeightdReclaimResult reclaim;
    SparkWeightdClient *client = 0;
    SparkStatus status;
    int32_t index,busy = 0;
    if ( spec_count <= 0 || spec_count > (int32_t)(sizeof(digests) / sizeof(digests[0])) )
        return 2;
    for (index=0; index<spec_count; index++)
        if ( !reclaim_pack_digest(specs[index],digests[index]) )
            return 2;
    status = SparkWeightdClientConnect(socket_path,&client,0);
    if ( status != SPARK_STATUS_OK )
    {
        fprintf(stderr,"weightd_warm: RECLAIM-PACK connect %s failed status=%d\n",socket_path,(int32_t)status);
        return 1;
    }
    for (index=0; index<spec_count; index++)
    {
        memset(&reclaim,0,sizeof(reclaim));
        status = SparkWeightdClientReclaimPack(client,digests[index],&reclaim,30u * UINT64_C(1000000000));
        if ( status != SPARK_STATUS_OK || reclaim.status != SPARK_STATUS_OK )
        {
            fprintf(stderr,"weightd_warm: RECLAIM-PACK sha=%s failed status=%d daemon=%u%s\n",
                digests[index],(int32_t)status,reclaim.status,
                status ==
                	SPARK_STATUS_IO_ERROR ?
                	" (the daemon closed the connection: a weightd without RECLAIM_PACK support; use a weightd built "
                	"with it, never fall back to the node-global --reclaim)" : "");
            SparkWeightdClientClose(client);
            return 1;
        }
        fprintf(stderr,
        	"weightd_warm: RECLAIM-PACK sha=%s spec=%s freed=%llu arenas=%u busy=%u resident=%llu remaining_arenas=%u\n",
            digests[index],specs[index],(uint64_t)reclaim.reclaimed_bytes,
            reclaim.reclaimed_arena_count,reclaim.busy_arena_count,
            (uint64_t)reclaim.resident_bytes,reclaim.arena_count);
        if ( reclaim.busy_arena_count != 0u )
        {
            fprintf(stderr,
            	"weightd_warm: RECLAIM-PACK sha=%s has %u arena(s) still attached or leased; they were not freed\n",
                digests[index],reclaim.busy_arena_count);
            busy = 1;
        }
    }
    SparkWeightdClientClose(client);
    return busy ? 3 : 0;
}

typedef struct
{
    char *filtered[24];
    int32_t filtered_count;
    const char *wset_path;
    const char *family;
    const char *model_tag;
    int32_t identity_print;
    int32_t shared;
    int32_t wait_shared;
    uint64_t layers;
    uint64_t experts;
    uint64_t seconds;
    uint64_t topology;
    uint64_t cap;
} WarmCliOpts;

static int32_t print_usage(void)
{
    fprintf(stderr,
        "usage: weightd_warm SOCKET PACK SHA256 REVISION TOPOLOGY [LAYERS=45 [EXPERTS=288 [TIMEOUT_S=1800]]]\n"
        "       weightd_warm SOCKET PACK SHA256 REVISION TOPOLOGY --wset FILE [TIMEOUT_S=300]\n"
        "       weightd_warm SOCKET --reclaim   (node-global: every cold arena of every lane)\n"
        "       weightd_warm SOCKET --drop-kv LABEL [...]   "
        "(release detached KV pools of these labels; exit 3 if one is attached)\n"
        "       weightd_warm SOCKET --reclaim-pack PACK|SHA256 [...]   (only cold arenas of these packs;\n"
        "              PACK reads PACK.sha256; exit 3 if a matching arena is still attached)\n"
        "       options (any position): --family dsv41_flash "
        "(pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --family ling (pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --family glm52 (pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --model TAG "
        "(pin this module tag, the stage's weightd model name; excludes --family)\n"
        "                           --family k3 (pin the k3 runner identity: kimi-k3/mxfp4,\n"
        "                              topology = TOPOLOGY, the runner tp_degree: 4 or 16;\n"
        "                              arena bytes stay the pack size per the daemon's\n"
        "                              size-mismatch contract)\n"
        "                           --shared (warm only an arena a lane already attached with this identity;\n"
        "                              the daemon refuses instead of loading another copy of the pack)\n"
        "                           --wait-shared (implies --shared; wait while the lane attaches its arena)\n"
        "                           --identity-print (print the derived identity and exit)\n"
        "                           --expert-pool-cap BYTES (the lane's explicit expert pool cap, its stage config's\n"
        "                              expert_pool_cap_bytes; without it the pool is sized from PACK.experts "
        "as every engine sizes it)\n");
    return 2;
}

static int32_t parse_option_token(WarmCliOpts *opts, int32_t argc, char **argv, int32_t *index)
{
    const char *arg = argv[*index];
    if ( strcmp(arg,"--family") == 0 && *index + 1 < argc )
    {
        *index += 1;
        opts->family = argv[*index];
        return 1;
    }
    if ( strcmp(arg,"--model") == 0 && *index + 1 < argc )
    {
        *index += 1;
        opts->model_tag = argv[*index];
        return 1;
    }
    if ( strcmp(arg,"--identity-print") == 0 )
    {
        opts->identity_print = 1;
        return 1;
    }
    if ( strcmp(arg,"--shared") == 0 )
    {
        opts->shared = 1;
        return 1;
    }
    if ( strcmp(arg,"--wait-shared") == 0 )
    {
        opts->shared = 1;
        opts->wait_shared = 1;
        return 1;
    }
    if ( strcmp(arg,"--expert-pool-cap") == 0 && *index + 1 < argc )
    {
        *index += 1;
        if ( !parse_positive(argv[*index],SPARK_WEIGHTD_DEVICE_BYTES_MAX_DEFAULT,&opts->cap) )
            return -1;
        return 1;
    }
    return 0;
}

static int32_t parse_cli_options(WarmCliOpts *opts, int32_t argc, char **argv)
{
    int32_t index;
    int32_t handled;
    int32_t capacity = (int32_t)(sizeof(opts->filtered) / sizeof(opts->filtered[0]));
    opts->layers = 45u;
    opts->experts = 288u;
    opts->seconds = 1800u;
    for ( index = 0; index < argc; index++ )
    {
        handled = parse_option_token(opts,argc,argv,&index);
        if ( handled < 0 )
            return print_usage();
        if ( handled > 0 )
            continue;
        if ( opts->filtered_count == capacity )
            return print_usage();
        opts->filtered[opts->filtered_count++] = argv[index];
    }
    return 0;
}

static int32_t is_known_family(const char *family)
{
    if ( strcmp(family,"dsv41_flash") == 0 || strcmp(family,"k3") == 0 )
        return 1;
    if ( strcmp(family,"ling") == 0 || strcmp(family,"glm52") == 0 )
        return 1;
    return 0;
}

static int32_t validate_cli_family(const WarmCliOpts *opts, uint64_t model_cap)
{
    if ( opts->family != 0 && !is_known_family(opts->family) )
    {
        fprintf(stderr,"weightd_warm: unknown family %s (dsv41_flash, glm52, k3, ling)\n",opts->family);
        return print_usage();
    }
    if ( opts->model_tag == 0 )
        return 0;
    if ( opts->family != 0 || opts->model_tag[0] == '\0' || strlen(opts->model_tag) >= model_cap )
    {
        fprintf(stderr,
            "weightd_warm: --model takes one module tag shorter than %zu bytes and excludes --family\n",
            (size_t)model_cap);
        return print_usage();
    }
    return 0;
}

static int32_t run_reclaim(const char *socket_path)
{
    SparkWeightdReclaimResult reclaim = {0};
    SparkWeightdClient *reclaim_client = 0;
    SparkStatus status = SparkWeightdClientConnect(socket_path,&reclaim_client,0);
    if ( status == SPARK_STATUS_OK )
        status = SparkWeightdClientReclaim(reclaim_client,&reclaim,30u * UINT64_C(1000000000));
    if ( status != SPARK_STATUS_OK || reclaim.status != SPARK_STATUS_OK )
    {
        fprintf(stderr,"weightd_warm: reclaim failed status=%d daemon=%u\n",(int32_t)status,reclaim.status);
        SparkWeightdClientClose(reclaim_client);
        return 1;
    }
    fprintf(stderr,"weightd_warm: RECLAIM freed=%llu arenas=%u resident=%llu busy=%u\n",
        (uint64_t)reclaim.reclaimed_bytes,
        reclaim.reclaimed_arena_count,
        (uint64_t)reclaim.resident_bytes,
        reclaim.busy_arena_count);
    SparkWeightdClientClose(reclaim_client);
    return 0;
}

static int32_t handle_admin_mode(WarmCliOpts *opts)
{
    if ( opts->filtered_count >= 4 && strcmp(opts->filtered[2],"--reclaim-pack") == 0 )
        return reclaim_packs(opts->filtered[1],&opts->filtered[3],opts->filtered_count - 3);
    if ( opts->filtered_count >= 4 && strcmp(opts->filtered[2],"--drop-kv") == 0 )
        return drop_kv_pools(opts->filtered[1],&opts->filtered[3],opts->filtered_count - 3);
    if ( opts->filtered_count == 3 && strcmp(opts->filtered[2],"--drop-kv") == 0 )
        return print_usage();
    if ( opts->filtered_count == 3 && strcmp(opts->filtered[2],"--reclaim-pack") == 0 )
        return print_usage();
    if ( opts->filtered_count == 3 && strcmp(opts->filtered[2],"--reclaim") == 0 )
        return run_reclaim(opts->filtered[1]);
    return -1;
}

static int32_t parse_positional_args(WarmCliOpts *opts)
{
    int32_t count = opts->filtered_count;
    if ( count > 6 && strcmp(opts->filtered[6],"--wset") == 0 )
    {
        if ( count < 8 )
            return print_usage();
        opts->wset_path = opts->filtered[7];
        opts->seconds = 300u;
    }
    if ( count < 6 || count > 9 )
        return print_usage();
    if ( !parse_positive(opts->filtered[5],UINT32_MAX,&opts->topology) )
        return print_usage();
    if ( opts->wset_path == 0 && count > 6 && !parse_positive(opts->filtered[6],UINT32_MAX,&opts->layers) )
        return print_usage();
    if ( opts->wset_path == 0 && count > 7 &&
         !parse_positive(opts->filtered[7],SPARK_WEIGHTD_EXPERT_COUNT_MAX,&opts->experts) )
        return print_usage();
    if ( count > 8 && !parse_positive(opts->filtered[8],UINT64_MAX / UINT64_C(1000000000),&opts->seconds) )
        return print_usage();
    return 0;
}

static int32_t validate_pack_identity(const WarmCliOpts *opts,
    const SparkWeightdLazyAttachRequest *request, uint64_t *pack_size)
{
    struct stat pack;
    const char *pack_path = opts->filtered[2];
    const char *sha = opts->filtered[3];
    const char *rev = opts->filtered[4];
    if ( strlen(pack_path) >= sizeof(request->pack_path) ||
         strlen(sha) != 64u ||
         strspn(sha,"0123456789abcdefABCDEF") != 64u )
    {
        fprintf(stderr,"weightd_warm: invalid pack or identity\n");
        return 2;
    }
    if ( strlen(rev) >= sizeof(request->identity.revision) ||
         stat(pack_path,&pack) != 0 ||
         !S_ISREG(pack.st_mode) ||
         pack.st_size <= 0 )
    {
        fprintf(stderr,"weightd_warm: invalid pack or identity\n");
        return 2;
    }
    *pack_size = (uint64_t)pack.st_size;
    return 0;
}

static int32_t apply_identity(const WarmCliOpts *opts, SparkWeightdLazyAttachRequest *request, uint64_t pack_size)
{
    memcpy(request->identity.pack_sha256,opts->filtered[3],65u);
    strcpy(request->identity.model,"glm5_next_stage");
    strcpy(request->identity.revision,opts->filtered[4]);
    request->identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    request->identity.arena_bytes = pack_size;
    request->identity.topology = (uint32_t)opts->topology;
    if ( opts->family != 0 && strcmp(opts->family,"dsv41_flash") == 0 )
    {
        strcpy(request->identity.model,"dsv41_flash_stage");
        return 0;
    }
    if ( opts->family != 0 && strcmp(opts->family,"ling") == 0 )
    {
        strcpy(request->identity.model,"ling_stage");
        return 0;
    }
    if ( opts->family != 0 && strcmp(opts->family,"glm52") == 0 )
    {
        strcpy(request->identity.model,"glm52_stage");
        return 0;
    }
    if ( opts->model_tag != 0 )
    {
        (void)snprintf(request->identity.model,sizeof(request->identity.model),"%s",opts->model_tag);
        return 0;
    }
    if ( opts->family != 0 && strcmp(opts->family,"k3") == 0 )
    {
        if ( opts->topology != 4u && opts->topology != 16u )
        {
            fprintf(stderr,
                "weightd_warm: --family k3 TOPOLOGY is the runner tp_degree: 4 (TP4xPP4) or 16 (TP16), not %llu\n",
                (uint64_t)opts->topology);
            return 2;
        }
        strcpy(request->identity.model,"kimi-k3");
        strcpy(request->identity.revision,"mxfp4");
        request->identity.topology = (uint32_t)opts->topology;
        request->identity.geometry_fingerprint = 0u;
    }
    return 0;
}

static void print_identity(const SparkWeightdLazyAttachRequest *request)
{
    printf("identity model=%s revision=%s topology=%u geometry=%llu "
           "arena_bytes=%llu pack_sha256=%.64s\n",
        request->identity.model,request->identity.revision,
        request->identity.topology,
        (uint64_t)request->identity.geometry_fingerprint,
        (uint64_t)request->identity.arena_bytes,
        request->identity.pack_sha256);
}

static int32_t check_manifest_geometry(const WarmCliOpts *opts, const SparkWeightdManifest *manifest)
{
    uint32_t index;
    if ( opts->wset_path != 0 )
        return 0;
    for ( index = 0u; index < manifest->group_count; index++ )
    {
        if ( manifest->groups[index].layer >= opts->layers || manifest->groups[index].expert >= opts->experts )
        {
            fprintf(stderr,"weightd_warm: declared geometry excludes manifest expert %u/%u\n",
                manifest->groups[index].layer,manifest->groups[index].expert);
            return 1;
        }
    }
    return 0;
}

static int32_t warm_wset_keys(SparkWeightdClient *client, uint64_t generation,
    const SparkWeightdExpertKey *keys, uint32_t count, const WarmCliOpts *opts)
{
    struct timespec began;
    struct timespec ended;
    uint64_t elapsed;
    uint32_t first;
    uint32_t chunk;
    uint32_t warmed = 0u;
    (void)clock_gettime(CLOCK_MONOTONIC,&began);
    fprintf(stderr,"weightd_warm: WSET-ONE-SHOT file=%s keys=%u\n",opts->wset_path,count);
    for ( first = 0u; first < count; first += SPARK_WEIGHTD_LEASE_GROUPS_MAX )
    {
        chunk = count - first;
        if ( chunk > SPARK_WEIGHTD_LEASE_GROUPS_MAX )
            chunk = SPARK_WEIGHTD_LEASE_GROUPS_MAX;
        if ( !warm_keys(client,generation,&keys[first],chunk,opts->seconds * UINT64_C(1000000000)) )
            return 1;
        warmed += chunk;
        fprintf(stderr,"weightd_warm: WSET-CHUNK warmed=%u/%u\n",warmed,count);
    }
    (void)clock_gettime(CLOCK_MONOTONIC,&ended);
    elapsed = (uint64_t)(ended.tv_sec - began.tv_sec) * UINT64_C(1000000000) +
        (uint64_t)ended.tv_nsec - (uint64_t)began.tv_nsec;
    fprintf(stderr,"weightd_warm: WSET-WARM keys=%u elapsed_ms=%llu\n",count,
        (uint64_t)(elapsed / UINT64_C(1000000)));
    return 0;
}

static uint32_t collect_layer_batch(const SparkWeightdManifest *manifest, uint32_t first,
    SparkWeightdExpertKey *keys, uint32_t *next_index)
{
    uint32_t index = first;
    uint32_t count = 0u;
    uint32_t layer = manifest->groups[first].layer;
    while ( index < manifest->group_count &&
            count < SPARK_WEIGHTD_LEASE_GROUPS_MAX &&
            manifest->groups[index].layer == layer )
    {
        keys[count].layer = manifest->groups[index].layer;
        keys[count].expert = manifest->groups[index].expert;
        count++;
        index++;
    }
    *next_index = index;
    return count;
}

static int32_t warm_manifest_layers(SparkWeightdClient *client, const SparkWeightdManifest *manifest,
    uint64_t generation, SparkWeightdExpertKey *keys, uint64_t seconds)
{
    uint32_t first = 0u;
    uint32_t next_index = 0u;
    uint32_t count;
    while ( first < manifest->group_count )
    {
        count = collect_layer_batch(manifest,first,keys,&next_index);
        if ( !warm_keys(client,generation,keys,count,seconds * UINT64_C(1000000000)) )
            return 1;
        fprintf(stderr,"weightd_warm: layer %u WARM experts=%u\n",keys[0].layer,count);
        first = next_index;
    }
    return 0;
}

static int32_t prepare_keys(const WarmCliOpts *opts, const SparkWeightdManifest *manifest,
    SparkWeightdExpertKey *layer_keys, SparkWeightdExpertKey **wset_keys_out, uint32_t *count_out)
{
    SparkWeightdExpertKey *keys;
    if ( opts->wset_path != 0 )
    {
        keys = read_wset(opts->wset_path,manifest,count_out);
        if ( keys == 0 )
        {
            fprintf(stderr,"weightd_warm: invalid wset %s; require complete manifest key pairs\n",opts->wset_path);
            return 1;
        }
        *wset_keys_out = keys;
        return 0;
    }
    memset(layer_keys,0,SPARK_WEIGHTD_LEASE_GROUPS_MAX * sizeof(*layer_keys));
    *wset_keys_out = 0;
    return 0;
}

static int32_t attach_and_warm(const WarmCliOpts *opts, const SparkWeightdLazyAttachRequest *request,
    const SparkWeightdManifest *manifest, SparkWeightdExpertKey *keys, uint32_t count)
{
    SparkWeightdLazyAttachResult attached = {0};
    SparkWeightdClient *client = 0;
    SparkStatus status = SparkWeightdClientConnect(opts->filtered[1],&client,0);
    int32_t exit_status = 1;
    AttachMode mode = {opts->shared, opts->wait_shared, opts->seconds};
    if ( status == SPARK_STATUS_OK ) status = attach_arena(client,request,&attached,mode);
    if ( status != SPARK_STATUS_OK || attached.status != SPARK_STATUS_OK )
    {
        fprintf(stderr,"weightd_warm: attach failed status=%d daemon=%u\n",(int32_t)status,attached.status);
        SparkWeightdClientClose(client);
        return 1;
    }
    if ( opts->wset_path != 0 )
        exit_status = warm_wset_keys(client,attached.arena_generation,keys,count,opts);
    else
        exit_status = warm_manifest_layers(client,manifest,attached.arena_generation,keys,opts->seconds);
    SparkWeightdClientClose(client);
    return exit_status;
}

static int32_t execute_warm(const WarmCliOpts *opts, SparkWeightdLazyAttachRequest *request,
    uint64_t pack_size, SparkWeightdExpertKey **wset_keys_out)
{
    SparkWeightdManifest manifest = {0};
    SparkWeightdPoolPlan pool;
    SparkWeightdExpertKey layer_keys[SPARK_WEIGHTD_LEASE_GROUPS_MAX];
    SparkWeightdExpertKey *active_keys;
    char manifest_path[SPARK_WEIGHTD_PATH_BYTES + 16u];
    uint32_t count = 0u;
    SparkStatus status;
    int32_t exit_status = 1;
    strcpy(request->pack_path,opts->filtered[2]);
    snprintf(manifest_path,sizeof(manifest_path),"%s.experts",opts->filtered[2]);
    status = SparkWeightdManifestLoad(manifest_path,pack_size,&manifest);
    if ( status != SPARK_STATUS_OK || manifest.group_count == 0u )
    {
        fprintf(stderr,"weightd_warm: expert manifest failed status=%d\n",(int32_t)status);
        SparkWeightdManifestDestroy(&manifest);
        return 1;
    }
    if ( SparkWeightdManifestPoolPlan(&manifest,request->identity.arena_bytes,opts->cap,&pool) != SPARK_STATUS_OK )
    {
        SparkWeightdManifestDestroy(&manifest);
        return 1;
    }
    request->expert_pool_bytes = pool.request_bytes;
    if ( check_manifest_geometry(opts,&manifest) == 0 &&
         prepare_keys(opts,&manifest,layer_keys,wset_keys_out,&count) == 0 )
    {
        active_keys = *wset_keys_out != 0 ? *wset_keys_out : layer_keys;
        exit_status = attach_and_warm(opts,request,&manifest,active_keys,count);
    }
    SparkWeightdManifestDestroy(&manifest);
    return exit_status;
}

int main(int argument_count, char **arguments)
{
    WarmCliOpts opts = {0};
    SparkWeightdLazyAttachRequest request = {0};
    SparkWeightdExpertKey *wset_keys = 0;
    uint64_t pack_size = 0u;
    int32_t rc;
    rc = parse_cli_options(&opts,(int32_t)argument_count,arguments);
    if ( rc != 0 )
        return rc;
    rc = validate_cli_family(&opts,(uint64_t)sizeof(request.identity.model));
    if ( rc != 0 )
        return rc;
    rc = handle_admin_mode(&opts);
    if ( rc >= 0 )
        return rc;
    rc = parse_positional_args(&opts);
    if ( rc != 0 )
        return rc;
    rc = validate_pack_identity(&opts,&request,&pack_size);
    if ( rc != 0 )
        return rc;
    rc = apply_identity(&opts,&request,pack_size);
    if ( rc != 0 )
        return rc;
    if ( opts.identity_print )
    {
        print_identity(&request);
        return 0;
    }
    rc = execute_warm(&opts,&request,pack_size,&wset_keys);
    free(wset_keys);
    return rc;
}

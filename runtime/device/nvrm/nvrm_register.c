#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#if defined(__linux__)
#include <link.h>
#endif
#include "runtime/device/nvrm/nvrm_register_util.h"

#define REG_KFAIL(c, tx) RegisterRefuse((c),"kernel_register",REGISTER_OWNER,(tx))
#define REG_LFAIL(c, tx) RegisterRefuse((c),"kernel_launch",REGISTER_OWNER,(tx))
static RegArena reg_mod_arena, reg_ov_arena;
static RegisterEntry *reg_entry_free;
static RegisterBinary *reg_bin_free;
static pthread_mutex_t register_mutex = PTHREAD_MUTEX_INITIALIZER;
static SparkNvrmModule *register_modules;
static RegisterEntry **register_table;
static uint32_t register_capacity, register_count, register_overlay_atexit, register_overlay_recorders;
static RegisterOverlay register_overlay;
static uint64_t register_generation = 1u;

uint64_t SparkNvrmRegisteredGeneration(void)
{
	return __atomic_load_n(&register_generation,__ATOMIC_ACQUIRE) + SparkNvrmBundleGeneration();
}

static SparkStatus RegisterRefuse(SparkStatus code, const char *operation, const char *owner, const char *text)
{
	SparkStatus status = SparkDeviceRecordError(code,operation,owner,0,text);
	SPARK_FAIL(status);
}

static SparkStatus ModuleFail(SparkNvrmModule *module, SparkStatus code, const char *text)
{
	module->status = code;
	snprintf(module->failure,sizeof(module->failure),"%s",text);
	fprintf(stderr,"nvrm: kernel module %s: %s\n",module->path,text);
	return REG_KFAIL(code,text);
}

static SparkStatus RegisterOverlayFail(SparkStatus code, const char *text)
{
	register_overlay.status = code;
	snprintf(register_overlay.failure,sizeof(register_overlay.failure),"%s",text);
	fprintf(stderr,"nvrm: skl-overlay: %s\n",text);
	return REG_KFAIL(code,text);
}

static SparkStatus RegisterScanFail(SparkNvrmModule *module, SparkStatus code, const char *text)
{
	return module ? ModuleFail(module,code,text) : RegisterOverlayFail(code,text);
}

static const RegisterName *RegisterOverlayFind(const char *short_name)
{
	if ( !register_overlay.active || !register_overlay.catalog.name_count ) return 0;
	return RegNameFind(register_overlay.catalog.names,register_overlay.catalog.name_count,short_name);
}

static SparkStatus RegisterCubinKernel(SparkNvrmModule *mod, RegArena *ar, RegisterCatalog *cat, const
	SparkNvrmManifestKernel *src)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	const RegisterName *ov = mod ? RegisterOverlayFind(src->name) : 0;
	RegisterAbi abi;
	if ( !RegAbiCopy(ar,src,&abi) )
		return RegisterScanFail(mod,SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
	if ( ov && !RegOverlayAbiOk(src->name,&abi,&ov->abi,text,sizeof(text)) )
		return ModuleFail(mod,SPARK_STATUS_TARGET_MISMATCH,text);
	if ( !RegArenaGrow(ar,&cat->names,&cat->name_capacity,cat->name_count,sizeof(*cat->names)) )
		return RegisterScanFail(mod,SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
	RegisterName *slot = &cat->names[cat->name_count++];
	memset(slot,0,sizeof(*slot));
	memcpy(slot->name,src->name,sizeof(slot->name));
	slot->cubin = cat->cubin_count;
	slot->overlay_cubin = ov ? ov->cubin : 0u;
	slot->overlay_index = ov ? (uint32_t)(ov - register_overlay.catalog.names) : 0u;
	slot->overlaid = ov ? 1u : 0u;
	slot->file = cat->cubins[cat->cubin_count].path;
	slot->abi = abi;
	if ( ov && register_overlay.stats_enabled )
		fprintf(stderr,"nvrm: skl-overlay: bound %.64s -> %s\n",slot->name,ov->file);
	return SPARK_STATUS_OK;
}

static SparkStatus RegisterCubinAdd(SparkNvrmModule *mod, RegisterCatalog *cat, const char *dir, const char *file)
{
	char path[REGISTER_PATH_BYTES], mpath[REGISTER_PATH_BYTES], text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegArena *ar = mod ? &reg_mod_arena : &reg_ov_arena;
	size_t stem = strlen(file) - (sizeof(REGISTER_CUBIN_SUFFIX) - 1u), msz = 0u;
	SparkNvrmManifest mf;
	uint64_t bytes = 0u;
	if ( (size_t)snprintf(path,sizeof(path),"%s/%s",dir,file) >= sizeof(path) ||
		(size_t)snprintf(mpath,sizeof(mpath),"%s/%.*s%s",dir,(int32_t)stem,file,REGISTER_MANIFEST_SUFFIX) >= sizeof(mpath)
			)
		return RegisterScanFail(mod,SPARK_STATUS_INVALID_ARGUMENT,"a kernel path is longer than 4096 bytes");
	char *contents = (char *)RegMapRead(mpath,&bytes,&msz);
	if ( !contents ) {
		snprintf(text,sizeof(text),"the cubin %.80s has no manifest beside it",file);
		return RegisterScanFail(mod,SPARK_STATUS_NOT_FOUND,text);
	}
	SparkStatus st = SparkNvrmManifestParse(contents,bytes,REGISTER_OWNER,&mf);
	RegVmUnmap(contents,msz);
	if ( st != SPARK_STATUS_OK ) {
		snprintf(text,sizeof(text),"%.60s: %.90s",file,SparkDeviceLastError()->text);
		return RegisterScanFail(mod,SPARK_STATUS_PARSE_ERROR,text);
	}
	char *dup = RegArenaStr(ar,path);
	if ( !dup || !RegArenaGrow(ar,&cat->cubins,&cat->cubin_capacity,cat->cubin_count,sizeof(*cat->cubins)) ) {
		SparkNvrmManifestRelease(&mf);
		return RegisterScanFail(mod,SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
	}
	cat->cubins[cat->cubin_count] = (RegisterCubin){ dup, 0 };
	for ( uint32_t i = 0u; st == SPARK_STATUS_OK && i < mf.kernel_count; i++ )
		st = RegisterCubinKernel(mod,ar,cat,&mf.kernels[i]);
	if ( st == SPARK_STATUS_OK ) cat->cubin_count++;
	SparkNvrmManifestRelease(&mf);
	return st;
}

static SparkStatus RegisterDedupCatalog(SparkNvrmModule *module, RegisterCatalog *cat);

static SparkStatus RegisterCheckManifest(SparkNvrmModule *mod, const char *dir, const char *name)
{
	char path[REGISTER_PATH_BYTES], text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	size_t stem = strlen(name) - (sizeof(REGISTER_MANIFEST_SUFFIX) - 1u);
	if ( snprintf(path,sizeof(path),"%s/%.*s%s",dir,(int32_t)stem,name,REGISTER_CUBIN_SUFFIX) >= (int32_t)sizeof(path) )
		return RegisterScanFail(mod,SPARK_STATUS_INVALID_ARGUMENT,"a kernel path is longer than 4096 bytes");
	if ( access(path,R_OK) == 0 ) return SPARK_STATUS_OK;
	snprintf(text,sizeof(text),"the manifest %.80s has no cubin beside it",name);
	return RegisterScanFail(mod,SPARK_STATUS_NOT_FOUND,text);
}

static SparkStatus RegisterScanDirectory(SparkNvrmModule *module, const char *directory)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegisterCatalog *cat = module ? &module->catalog : &register_overlay.catalog;
	SparkStatus status = SPARK_STATUS_OK;
	DIR *listing = opendir(directory);
	if ( !listing ) {
		snprintf(text,sizeof(text),module ? "has no kernel directory %.100s" :
			"overlay directory %.100s cannot be opened",directory);
		return RegisterScanFail(module,SPARK_STATUS_NOT_FOUND,text);
	}
	while ( status == SPARK_STATUS_OK ) {
		struct dirent *entry = readdir(listing);
		if ( !entry ) break;
		if ( RegisterEnds(entry->d_name,REGISTER_CUBIN_SUFFIX) != 0u )
			status = RegisterCubinAdd(module,cat,directory,entry->d_name);
		else if ( RegisterEnds(entry->d_name,REGISTER_MANIFEST_SUFFIX) != 0u )
			status = RegisterCheckManifest(module,directory,entry->d_name);
	}
	closedir(listing);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	if ( !cat->cubin_count ) {
		snprintf(text,sizeof(text),module ? "the kernel directory %.100s holds no cubin" :
			"overlay directory %.100s holds no cubin",directory);
		return RegisterScanFail(module,SPARK_STATUS_NOT_FOUND,text);
	}
	return RegisterDedupCatalog(module,cat);
}

static SparkStatus RegisterCheckDupPair(SparkNvrmModule *mod, RegisterCatalog *cat,
	RegisterParsedCubin **cache, uint32_t prev_idx, uint32_t cur_idx)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	if ( !*cache ) *cache = (RegisterParsedCubin *)RegVmMap((size_t)cat->cubin_count * sizeof(**cache));
	if ( !*cache )
		return RegisterScanFail(mod,SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
	const RegisterName *a = &cat->names[prev_idx], *b = &cat->names[cur_idx];
	const char *differ = RegSameCubinPair(cat,*cache,a->cubin,b->cubin,a->name);
	if ( !differ ) return SPARK_STATUS_OK;
	const char *fmt = mod ? "kernel %.64s is in two cubins of the module, %.32s and %.32s, and %s"
		: "overlay kernel %.64s is in two cubins, %.32s and %.32s, and %s";
	snprintf(text,sizeof(text),fmt,a->name,RegisterBase(cat->cubins[a->cubin].path),
		RegisterBase(cat->cubins[b->cubin].path),differ);
	return RegisterScanFail(mod,SPARK_STATUS_DUPLICATE,text);
}

static SparkStatus RegisterDedupCatalog(SparkNvrmModule *module, RegisterCatalog *cat)
{
	RegisterParsedCubin *cache = 0;
	uint32_t index, kept;
	RegNameSort(cat->names,cat->name_count);
	for (index = 0u, kept = 0u; index < cat->name_count; index++) {
		if ( kept && strcmp(cat->names[kept - 1u].name,cat->names[index].name) == 0 ) {
			SparkStatus st = RegisterCheckDupPair(module,cat,&cache,kept - 1u,index);
			if ( st != SPARK_STATUS_OK ) {
				RegCacheRelease(cache,cat->cubin_count);
				return st;
			}
			continue;
		}
		cat->names[kept++] = cat->names[index];
	}
	RegCacheRelease(cache,cat->cubin_count);
	cat->name_count = kept;
	if ( !module ) register_overlay.active = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus RegisterOverlayClear(void)
{
	RegisterCatalog *cat = &register_overlay.catalog;
	SparkStatus status = SPARK_STATUS_OK;
	__atomic_store_n(&register_overlay.stats_enabled,0u,__ATOMIC_SEQ_CST);
	while ( __atomic_load_n(&register_overlay_recorders,__ATOMIC_ACQUIRE) != 0u ) sched_yield();
	for (uint32_t i = 0u; i < cat->cubin_count; i++)
		if ( cat->cubins[i].library ) {
			SparkStatus st = SparkDeviceLibraryUnload(cat->cubins[i].library);
			if ( st == SPARK_STATUS_OK ) cat->cubins[i].library = 0;
			else if ( status == SPARK_STATUS_OK ) status = st;
		}
	if ( status != SPARK_STATUS_OK ) return status;
	RegArenaClear(&reg_ov_arena);
	memset(&register_overlay,0,sizeof(register_overlay));
	return SPARK_STATUS_OK;
}

static int32_t RegNonEmpty(const char *s) { return s != 0 && s[0] != '\0'; }

static SparkStatus RegisterOverlayEnsure(void)
{
	const char *provider,*directory,*stats;
	SparkStatus status = SPARK_STATUS_OK;
	if ( register_overlay.loaded ) return register_overlay.status;
	register_overlay.loaded = 1u;
	register_overlay.status = SPARK_STATUS_OK;
	provider = getenv(REGISTER_PROVIDER_ENV);
	directory = getenv(REGISTER_OVERLAY_DIR_ENV);
	stats = getenv(REGISTER_OVERLAY_STATS_ENV);
	if ( RegNonEmpty(provider) ) {
		if ( strcmp(provider,"default") == 0 ) return SPARK_STATUS_OK;
		if ( strcmp(provider,"skl-overlay") != 0 )
			return(RegisterOverlayFail(SPARK_STATUS_INVALID_ARGUMENT,
				"unknown SPARKPIPE_KERNEL_PROVIDER; expected default or skl-overlay"));
		if ( !RegNonEmpty(directory) )
			return RegisterOverlayFail(SPARK_STATUS_INVALID_ARGUMENT,
				"SPARKPIPE_KERNEL_PROVIDER=skl-overlay requires SPARKPIPE_SKL_CUBIN_DIR");
		status = RegisterScanDirectory(0,directory);
	} else if ( RegNonEmpty(directory) )
		status = RegisterScanDirectory(0,directory);
	int32_t want_stats = RegNonEmpty(stats) && strcmp(stats,"0") != 0;
	if ( status == SPARK_STATUS_OK && register_overlay.active && want_stats ) {
		__atomic_store_n(&register_overlay.stats_enabled,1u,__ATOMIC_RELEASE);
		if ( !register_overlay_atexit ) {
			register_overlay_atexit = 1u;
			atexit(SparkNvrmOverlayStatsDump);
		}
	}
	return status;
}

static SparkStatus RegisterScan(SparkNvrmModule *module)
{
	char directory[REGISTER_PATH_BYTES];
	if ( RegisterOverlayEnsure() != SPARK_STATUS_OK )
		return ModuleFail(module,register_overlay.status,register_overlay.failure);
	if ( snprintf(directory,sizeof(directory),"%s%s",module->path,SPARK_NVRM_KERNEL_DIRECTORY_SUFFIX) >= (
		int32_t)sizeof(directory) )
		return ModuleFail(module,SPARK_STATUS_INVALID_ARGUMENT,"the module path is longer than 4096 bytes");
	return RegisterScanDirectory(module,directory);
}

static SparkNvrmModule *RegisterModuleNamed(const char *path)
{
	for (SparkNvrmModule *m = register_modules; m; m = m->next)
		if ( strcmp(m->path,path) == 0 ) return m;
	return 0;
}

SparkStatus SparkNvrmRegisterModule(const char *path, SparkNvrmModule **module)
{
	SparkNvrmModule *found;
	SparkStatus status;
	if ( !path || path[0] == '\0' || !module )
		return REG_KFAIL(SPARK_STATUS_INVALID_ARGUMENT,"a kernel module needs its path");
	pthread_mutex_lock(&register_mutex);
	found = RegisterModuleNamed(path);
	if ( !found ) {
		found = (SparkNvrmModule *)RegArenaAlloc(&reg_mod_arena,sizeof(*found));
		if ( found ) found->path = RegArenaStr(&reg_mod_arena,path);
		if ( !found || !found->path ) {
			pthread_mutex_unlock(&register_mutex);
			return REG_KFAIL(SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
		}
		RegisterScan(found);
		found->next = register_modules;
		register_modules = found;
	}
	*module = found;
	status = found->status;
	pthread_mutex_unlock(&register_mutex);
	return status != SPARK_STATUS_OK ? REG_KFAIL(status,found->failure) :
		SPARK_STATUS_OK;
}

SparkStatus SparkNvrmModuleStatus(const SparkNvrmModule *module, const char **failure) {
	*failure = module->failure;
	return module->status;
}
uint32_t SparkNvrmModuleKernelCount(const SparkNvrmModule *module) { return module->catalog.name_count; }

static uint32_t RegisterSlot(const void *host, uint32_t capacity)
{
	return (uint32_t)((((uintptr_t)host >> 4) * 0x9e3779b97f4a7c15ull) >> 32) & (capacity - 1u);
}

static RegisterEntry *RegisterFind(const void *host)
{
	if ( !register_capacity ) return 0;
	for (uint32_t slot = RegisterSlot(host,register_capacity); register_table[slot] != 0; slot = (slot + 1u) & (
		register_capacity - 1u))
		if ( register_table[slot]->host == host ) return register_table[slot];
	return 0;
}

static void RegisterPlace(RegisterEntry **table, uint32_t capacity, RegisterEntry *entry)
{
	uint32_t slot;
	for (slot = RegisterSlot(entry->host,capacity); table[slot] != 0; slot = (slot + 1u) & (capacity - 1u)) ;
	table[slot] = entry;
}

static SparkStatus RegisterInsert(RegisterEntry *entry)
{
	if ( (register_count + 1u) * 2u > register_capacity ) {
		uint32_t capacity = register_capacity ? register_capacity * 2u : REGISTER_TABLE_START;
		RegisterEntry **table = (RegisterEntry **)RegArenaAlloc(&reg_mod_arena,(size_t)capacity * sizeof(*table));
		if ( !table )
			return REG_KFAIL(SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
		for (uint32_t slot = 0u; slot < register_capacity; slot++)
			if ( register_table[slot] != 0 ) RegisterPlace(table,capacity,register_table[slot]);
		register_table = table;
		register_capacity = capacity;
	}
	RegisterPlace(register_table,register_capacity,entry);
	register_count++;
	return SPARK_STATUS_OK;
}

static void RegisterEntryFail(RegisterEntry *entry, SparkStatus code, const char *text)
{
	entry->status = code;
	snprintf(entry->failure,sizeof(entry->failure),"%s",text);
	fprintf(stderr,"nvrm: %s\n",text);
}

static SparkStatus RegisterEntryAdd(SparkNvrmModule *module, const void *host, const char *name, uint32_t variable,
	RegisterEntry **added)
{
	RegisterEntry *entry;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	if ( !module || !host || !name || name[0] == '\0' )
		return REG_KFAIL(SPARK_STATUS_INVALID_ARGUMENT,"a registration needs its module, host address and name");
	if ( RegisterFind(host) != 0 ) {
		snprintf(text,sizeof(text),"the host address of %.64s is registered twice",name);
		return REG_KFAIL(SPARK_STATUS_DUPLICATE,text);
	}
	if ( reg_entry_free ) {
		entry = reg_entry_free;
		reg_entry_free = entry->next_free;
		memset(entry,0,sizeof(*entry));
	}
	else entry = (RegisterEntry *)RegArenaAlloc(&reg_mod_arena,sizeof(*entry));
	if ( !entry )
		return REG_KFAIL(SPARK_STATUS_CAPACITY_EXCEEDED,"out of host memory for the kernel registry");
	SparkNvrmShortName(name,entry->name);
	entry->host = host;
	 entry->module = module;
	 entry->variable = variable;
	if ( RegisterInsert(entry) != SPARK_STATUS_OK ) {
		entry->next_free = reg_entry_free;
		reg_entry_free = entry;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*added = entry;
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisterFunction(SparkNvrmModule *module, const void *host, const char *name)
{
	RegisterEntry *entry = 0;
	RegisterName key;
	const RegisterName *found;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	SparkStatus status;
	pthread_mutex_lock(&register_mutex);
	status = RegisterEntryAdd(module,host,name,0u,&entry);
	if ( status == SPARK_STATUS_OK && module->status == SPARK_STATUS_OK ) {
		SparkNvrmShortName(name,key.name);
		found = RegNameFind(module->catalog.names,module->catalog.name_count,key.name);
		if ( found ) {
			entry->overlaid = found->overlaid;
			entry->overlay_index = found->overlay_index;
			entry->cubin = found->overlaid ? found->overlay_cubin : found->cubin;
			entry->base_status = SPARK_STATUS_OK;
		} else {
			snprintf(text,sizeof(text),"kernel %.64s is registered but no cubin of %.60s lists it",name,module->path);
			entry->base_status = SPARK_STATUS_NOT_FOUND;
			RegisterEntryFail(entry,SPARK_STATUS_NOT_FOUND,text);
			status = REG_KFAIL(SPARK_STATUS_NOT_FOUND,text);
		}
	}
	pthread_mutex_unlock(&register_mutex);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisterVariable(SparkNvrmModule *module, const void *host, const char *name, uint64_t bytes,
	uint32_t managed)
{
	RegisterEntry *entry = 0;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	SparkStatus status;
	(void)bytes;
	pthread_mutex_lock(&register_mutex);
	status = RegisterEntryAdd(module,host,name,1u,&entry);
	if ( status == SPARK_STATUS_OK && managed ) {
		snprintf(text,sizeof(text),
			"managed variable %.64s needs managed memory, which the hosted runtime does not provide",name);
		entry->base_status = SPARK_STATUS_UNSUPPORTED;
		RegisterEntryFail(entry,SPARK_STATUS_UNSUPPORTED,text);
		status = ModuleFail(module,SPARK_STATUS_UNSUPPORTED,text);
	}
	pthread_mutex_unlock(&register_mutex);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisteredName(const void *host, const char **name)
{
	const RegisterEntry *entry;
	pthread_mutex_lock(&register_mutex);
	entry = RegisterFind(host);
	*name = entry ? entry->name : 0;
	pthread_mutex_unlock(&register_mutex);
	return !entry ? REG_LFAIL(SPARK_STATUS_NOT_FOUND,
		"no module registered a kernel or variable at that host address") : SPARK_STATUS_OK;
}

static SparkStatus RegisterResolve(RegisterEntry *entry)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	RegisterCubin *cubin;
	SparkNvrmBundle *bundle;
	if ( entry->variable ) {
		snprintf(text,sizeof(text),"%.64s is a device variable, not a kernel",entry->name);
		return REG_LFAIL(SPARK_STATUS_INVALID_ARGUMENT,text);
	}
	if ( entry->module->status != SPARK_STATUS_OK ) {
		snprintf(text,sizeof(text),"%.40s: %.110s",entry->name,entry->module->failure);
		return REG_LFAIL(entry->module->status,text);
	}
	if ( entry->status != SPARK_STATUS_OK ) return REG_LFAIL(entry->status,entry->failure);
	bundle = SparkNvrmBundleAcquireForKernel(entry->name);
	if ( bundle != 0 ) {
		if ( SparkDeviceKernelCreate(&entry->kernel,bundle->library,entry->name) != SPARK_STATUS_OK ) {
			SparkNvrmBundleRelease(bundle);
			SPARK_FAIL(SparkDeviceLastError()->status);
		}
		entry->bundle = bundle;
		return SPARK_STATUS_OK;
	}
	cubin = entry->overlaid ? &register_overlay.catalog.cubins[entry->cubin] :
		&entry->module->catalog.cubins[entry->cubin];
	if ( !cubin->library && SparkDeviceLibraryLoad(&cubin->library,cubin->path,REGISTER_OWNER) != SPARK_STATUS_OK )
		SPARK_FAIL(SparkDeviceLastError()->status);
	if ( SparkDeviceKernelCreate(&entry->kernel,cubin->library,entry->name) != SPARK_STATUS_OK )
		SPARK_FAIL(SparkDeviceLastError()->status);
	if ( entry->overlaid ) SparkNvrmKernelSetOverlayIndex(entry->kernel,(int32_t)entry->overlay_index);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisteredKernel(const void *host, SparkDeviceKernel **kernel)
{
	RegisterEntry *entry;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&register_mutex);
	entry = RegisterFind(host);
	if ( !entry )
		status = REG_LFAIL(SPARK_STATUS_NOT_FOUND,"a launch names a function that no module registered as a kernel");
	else if ( !entry->kernel ) status = RegisterResolve(entry);
	*kernel = status == SPARK_STATUS_OK ? entry->kernel : 0;
	pthread_mutex_unlock(&register_mutex);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisteredResolve(const void *host, const char **name, SparkDeviceKernel **kernel)
{
	RegisterEntry *entry;
	SparkStatus status = SPARK_STATUS_OK;
	pthread_mutex_lock(&register_mutex);
	entry = RegisterFind(host);
	if ( !entry ) {
		*name = 0;
		 *kernel = 0;
		status = REG_LFAIL(SPARK_STATUS_NOT_FOUND,"no module registered a kernel or variable at that host address");
	} else {
		*name = entry->name;
		if ( !entry->kernel ) status = RegisterResolve(entry);
		*kernel = status == SPARK_STATUS_OK ? entry->kernel : 0;
	}
	pthread_mutex_unlock(&register_mutex);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisteredOverlay(const void *host, uint32_t *overlaid)
{
	const RegisterEntry *entry;
	if ( !overlaid ) return REG_KFAIL(SPARK_STATUS_INVALID_ARGUMENT,"an overlay query needs an output");
	pthread_mutex_lock(&register_mutex);
	entry = RegisterFind(host);
	*overlaid = entry ? entry->overlaid : 0u;
	pthread_mutex_unlock(&register_mutex);
	return !entry ? REG_LFAIL(SPARK_STATUS_NOT_FOUND,
		"no module registered a kernel or variable at that host address") : SPARK_STATUS_OK;
}

static void RegisterRebindModulesLocked(void)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	for (SparkNvrmModule *m = register_modules; m; m = m->next) {
		if ( m->status != SPARK_STATUS_OK ) continue;
		for (uint32_t i = 0u; i < m->catalog.name_count; i++) {
			RegisterName *slot = &m->catalog.names[i];
			const RegisterName *ov = RegisterOverlayFind(slot->name);
			if ( ov && RegOverlayAbiOk(slot->name,&slot->abi,&ov->abi,text,sizeof(text)) != 0 ) {
				slot->overlaid = 1u;
				 slot->overlay_cubin = ov->cubin;
				 slot->overlay_index = (uint32_t)(ov - register_overlay.catalog.names);
			} else {
				slot->overlaid = 0u;
				 slot->overlay_cubin = 0u;
				 slot->overlay_index = 0u;
			}
		}
	}
}

static void RegisterRebindEntriesLocked(void)
{
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	for (uint32_t s = 0u; s < register_capacity; s++) {
		RegisterEntry *e = register_table[s];
		RegisterName key;
		const RegisterName *found,*ov;
		if ( !e || e->variable || e->module->status != SPARK_STATUS_OK || e->base_status != SPARK_STATUS_OK )
			continue;
		memcpy(key.name,e->name,sizeof(key.name));
		found = RegNameFind(e->module->catalog.names,e->module->catalog.name_count,key.name);
		if ( !found ) continue;
		ov = RegisterOverlayFind(found->name);
		if ( ov && RegOverlayAbiOk(found->name,&found->abi,&ov->abi,text,sizeof(text)) == 0 ) {
			e->overlaid = 0u;
			 e->overlay_index = 0u;
			 e->cubin = found->cubin;
			RegisterEntryFail(e,SPARK_STATUS_TARGET_MISMATCH,text);
		} else {
			e->overlaid = found->overlaid;
			 e->overlay_index = found->overlay_index;
			e->cubin = found->overlaid ? found->overlay_cubin : found->cubin;
			e->status = SPARK_STATUS_OK;
			 e->failure[0] = '\0';
		}
	}
}

static void RegisterRebindLocked(void)
{
	RegisterRebindModulesLocked();
	RegisterRebindEntriesLocked();
}

SparkStatus SparkNvrmOverlayReload(void)
{
	SparkStatus status = SPARK_STATUS_OK,destroy_status = SPARK_STATUS_OK,bundle_status = SPARK_STATUS_OK;
	if ( SparkDeviceGetProperties() != 0 ) {
		status = SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
		if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	}
	pthread_mutex_lock(&register_mutex);
	__atomic_add_fetch(&register_generation,1u,__ATOMIC_SEQ_CST);
	for (uint32_t s = 0u; s < register_capacity; s++)
		if ( register_table[s] != 0 && register_table[s]->kernel ) {
			SparkStatus st = SparkDeviceKernelDestroy(register_table[s]->kernel);
			if ( st == SPARK_STATUS_OK ) {
				register_table[s]->kernel = 0;
				SparkNvrmBundleRelease(register_table[s]->bundle);
				register_table[s]->bundle = 0;
			} else if ( destroy_status == SPARK_STATUS_OK ) destroy_status = st;
		}
	if ( destroy_status == SPARK_STATUS_OK ) destroy_status = RegisterOverlayClear();
	if ( destroy_status == SPARK_STATUS_OK ) {
		status = RegisterOverlayEnsure();
		RegisterRebindLocked();
		__atomic_add_fetch(&register_generation,1u,__ATOMIC_SEQ_CST);
	}
	pthread_mutex_unlock(&register_mutex);
	if ( destroy_status != SPARK_STATUS_OK ) SPARK_FAIL(destroy_status);
	if ( SparkNvrmBundleOverrideDirGet() != 0 ) bundle_status = SparkNvrmBundleReloadAll(0);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	if ( bundle_status != SPARK_STATUS_OK ) SPARK_FAIL(bundle_status);
	return SPARK_STATUS_OK;
}

uint32_t SparkNvrmOverlayStatsEnabled(void) { return __atomic_load_n(&register_overlay.stats_enabled,
	__ATOMIC_ACQUIRE); }

void SparkNvrmOverlayRecord(uint32_t overlay_index, uint64_t count, uint32_t in_program)
{
	if ( __atomic_load_n(&register_overlay.stats_enabled,__ATOMIC_ACQUIRE) == 0u || !count ) return;
	__atomic_add_fetch(&register_overlay_recorders,1u,__ATOMIC_ACQ_REL);
	if ( __atomic_load_n(&register_overlay.stats_enabled,__ATOMIC_ACQUIRE) != 0u && overlay_index <
		register_overlay.catalog.name_count ) {
		uint64_t *ctr = in_program ? &register_overlay.catalog.names[overlay_index].program_launches :
			&register_overlay.catalog.names[overlay_index].direct_launches;
		__atomic_add_fetch(ctr,count,__ATOMIC_RELAXED);
	}
	__atomic_sub_fetch(&register_overlay_recorders,1u,__ATOMIC_RELEASE);
}

SparkStatus SparkNvrmOverlayStats(const char *name, uint64_t *direct_launches, uint64_t *program_launches)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
	const RegisterName *found;
	if ( !name || name[0] == '\0' )
		return REG_KFAIL(SPARK_STATUS_INVALID_ARGUMENT,"an overlay stats query needs a kernel name");
	SparkNvrmShortName(name,short_name);
	pthread_mutex_lock(&register_mutex);
	found = RegisterOverlayFind(short_name);
	if ( found ) {
		if ( direct_launches ) *direct_launches = __atomic_load_n(&found->direct_launches,__ATOMIC_ACQUIRE);
		if ( program_launches ) *program_launches = __atomic_load_n(&found->program_launches,__ATOMIC_ACQUIRE);
	}
	pthread_mutex_unlock(&register_mutex);
	return !found ? REG_KFAIL(SPARK_STATUS_NOT_FOUND,"no overlaid kernel with that name") : SPARK_STATUS_OK;
}

void SparkNvrmOverlayStatsDump(void)
{
	if ( __atomic_load_n(&register_overlay.stats_enabled,__ATOMIC_ACQUIRE) == 0u ) return;
	pthread_mutex_lock(&register_mutex);
	for (uint32_t i = 0u; i < register_overlay.catalog.name_count; i++) {
		const RegisterName *item = &register_overlay.catalog.names[i];
		uint64_t direct = __atomic_load_n(&item->direct_launches,__ATOMIC_ACQUIRE),program = __atomic_load_n(
			&item->program_launches,__ATOMIC_ACQUIRE);
		fprintf(stderr,"nvrm: skl-overlay stats: kernel=%s direct=%" PRIu64 " program=%" PRIu64 " total=%" PRIu64 "\n",
			item->name,direct,program,direct + program);
	}
	fflush(stderr);
	pthread_mutex_unlock(&register_mutex);
}

SparkStatus SparkNvrmRegisteredVariable(const void *host)
{
	const RegisterEntry *entry;
	char text[SPARK_NVRM_REGISTER_FAILURE_BYTES];
	pthread_mutex_lock(&register_mutex);
	entry = RegisterFind(host);
	if ( entry && entry->variable )
		snprintf(text,sizeof(text),"host access to device variable %.64s is not supported by the hosted runtime",
			entry->name);
	pthread_mutex_unlock(&register_mutex);
	if ( !entry || !entry->variable )
		return RegisterRefuse(SPARK_STATUS_NOT_FOUND,"symbol_access",REGISTER_OWNER,
			"no module registered a device variable at that host address");
	return RegisterRefuse(SPARK_STATUS_UNSUPPORTED,"symbol_access",REGISTER_OWNER,text);
}

static SparkStatus RegisterReleaseCubins(RegisterCatalog *cat)
{
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < cat->cubin_count; i++)
		if ( cat->cubins[i].library ) {
			if ( SparkDeviceLibraryUnload(cat->cubins[i].library) != SPARK_STATUS_OK && status == SPARK_STATUS_OK )
				status = SparkDeviceLastError()->status;
			else
				cat->cubins[i].library = 0;
		}
	return status;
}

static SparkStatus RegisterReleaseModule(SparkNvrmModule *module)
{
	SparkStatus status = SPARK_STATUS_OK,lib_status;
	for (uint32_t s = 0u; s < register_capacity; s++)
		if ( register_table[s] != 0 && register_table[s]->module == module && register_table[s]->kernel ) {
			if ( SparkDeviceKernelDestroy(register_table[s]->kernel) != SPARK_STATUS_OK && status == SPARK_STATUS_OK )
				status = SparkDeviceLastError()->status;
			else {
				register_table[s]->kernel = 0;
				SparkNvrmBundleRelease(register_table[s]->bundle);
				register_table[s]->bundle = 0;
			}
		}
	lib_status = RegisterReleaseCubins(&module->catalog);
	if ( status == SPARK_STATUS_OK ) status = lib_status;
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmRegisteredRelease(void)
{
	SparkStatus status = SPARK_STATUS_OK,ov_status;
	pthread_mutex_lock(&register_mutex);
	__atomic_add_fetch(&register_generation,1u,__ATOMIC_SEQ_CST);
	for (SparkNvrmModule *m = register_modules; m; m = m->next) {
		SparkStatus released = RegisterReleaseModule(m);
		if ( status == SPARK_STATUS_OK ) status = released;
	}
	ov_status = RegisterReleaseCubins(&register_overlay.catalog);
	if ( status == SPARK_STATUS_OK ) status = ov_status;
	pthread_mutex_unlock(&register_mutex);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static void RegisterForget(SparkNvrmModule *module)
{
	RegisterEntry **kept = register_table;
	uint32_t capacity = register_capacity;
	register_table = 0;
	 register_capacity = 0u;
	 register_count = 0u;
	for (uint32_t s = 0u; s < capacity; s++)
		if ( kept[s] != 0 ) {
			if ( kept[s]->module == module ) {
				SparkNvrmBundleRelease(kept[s]->bundle);
				kept[s]->next_free = reg_entry_free;
				reg_entry_free = kept[s];
			}
			else if ( RegisterInsert(kept[s]) != SPARK_STATUS_OK )
				fprintf(stderr,"nvrm: out of host memory keeping the kernel registry while a module unloads\n");
		}
	__atomic_add_fetch(&register_generation,1u,__ATOMIC_RELEASE);
}

#if defined(__linux__)
typedef struct RegisterSearch { const void *address;
 char *path;
 size_t bytes;
 uint32_t found;
 } RegisterSearch;

static int32_t RegisterObject(struct dl_phdr_info *info, size_t size, void *context)
{
	RegisterSearch *search = (RegisterSearch *)context;
	(void)size;
	for (uint32_t i = 0u; i < info->dlpi_phnum; i++) {
		const ElfW(Phdr) *h = &info->dlpi_phdr[i];
		uintptr_t start = (uintptr_t)info->dlpi_addr + h->p_vaddr;
		if ( h->p_type != PT_LOAD || (uintptr_t)search->address < start || (uintptr_t)search->address >= start +
			h->p_memsz ) continue;
		if ( info->dlpi_name && info->dlpi_name[0] != '\0' )
			search->found = snprintf(search->path,search->bytes,"%s",info->dlpi_name) < (int32_t)search->bytes ? 1u : 0u;
		else {
			ssize_t len = readlink("/proc/self/exe",search->path,search->bytes - 1u);
			search->found = len > 0 ? 1u : 0u;
			search->path[len > 0 ? len : 0] = '\0';
		}
		return 1;
	}
	return 0;
}

static uint32_t RegisterModulePath(const void *address, char *path, size_t bytes)
{
	RegisterSearch search = {address, path, bytes, 0u};
	dl_iterate_phdr(RegisterObject,&search);
	return search.found;
}
#else
static uint32_t RegisterModulePath(const void *address, char *path, size_t bytes)
{
	Dl_info info;
	if ( dladdr(address,&info) == 0 || !info.dli_fname || info.dli_fname[0] == '\0' ) return 0u;
	return snprintf(path,bytes,"%s",info.dli_fname) < (int32_t)bytes ? 1u : 0u;
}
#endif

static void RegisterAbort(const char *what, const void *function)
{
	const RegisterEntry *entry;
	pthread_mutex_lock(&register_mutex);
	entry = function ? RegisterFind(function) : 0;
	fprintf(stderr,"FATAL nvrm: %s%s%.200s; the hosted runtime launches kernels only through LM_LAUNCH\n",what,
		entry ? " for " : "",
		entry ? entry->name : "");
	pthread_mutex_unlock(&register_mutex);
	abort();
}

static __attribute__((noinline)) void **RegisterBinaryFrom(const void *caller)
{
	char path[REGISTER_PATH_BYTES];
	SparkNvrmModule *module = 0;
	RegisterBinary *binary = 0;
	pthread_mutex_lock(&register_mutex);
	if ( reg_bin_free ) {
		binary = reg_bin_free;
		reg_bin_free = binary->next_free;
		memset(binary,0,sizeof(*binary));
	}
	else binary = (RegisterBinary *)RegArenaAlloc(&reg_mod_arena,sizeof(*binary));
	pthread_mutex_unlock(&register_mutex);
	if ( !binary ) RegisterAbort("out of host memory registering a kernel module",0);
	if ( RegisterModulePath(caller,path,sizeof(path)) == 0u )
		snprintf(path,sizeof(path),"%s","(no loaded object contains the registering code)");
	SparkNvrmRegisterModule(path,&module);
	if ( module ) {
		pthread_mutex_lock(&register_mutex);
		module->binaries++;
		pthread_mutex_unlock(&register_mutex);
	}
	binary->module = module;
	return (void **)binary;
}

void **__cudaRegisterFatBinary(void *fat_binary) {
	(void)fat_binary;
	return RegisterBinaryFrom(__builtin_return_address(0));
}
void __cudaRegisterFatBinaryEnd(void **handle) { (void)handle; }

void __cudaUnregisterFatBinary(void **handle)
{
	RegisterBinary *binary = (RegisterBinary *)(void *)handle;
	SparkNvrmModule *module;
	if ( !binary ) return;
	module = binary->module;
	pthread_mutex_lock(&register_mutex);
	binary->next_free = reg_bin_free;
	reg_bin_free = binary;
	if ( !module ) {
		pthread_mutex_unlock(&register_mutex);
		return;
	}
	if ( --module->binaries == 0u ) {
		RegisterReleaseModule(module);
		RegisterForget(module);
	}
	pthread_mutex_unlock(&register_mutex);
}

#define CUDA_REG_FN_ABI(sym) \
	void sym(void **h, const char *host, char *dev, const char *nm, int32_t tl, \
		void *th, void *gr, void *bl, void *gd, int32_t *wp) \
	{ (void)dev, (void)tl, (void)th, (void)gr, (void)bl, (void)gd, (void)wp; \
	  SparkNvrmRegisterFunction(RegBinMod(h),host,nm); }

#define CUDA_REG_VAR_ABI(ht, sym, mng) \
	void sym(void **h, ht host, char *dev, const char *nm, int32_t ext, \
		size_t bytes, int32_t cst, int32_t glb) \
	{ (void)dev, (void)ext, (void)cst, (void)glb; \
	  SparkNvrmRegisterVariable(RegBinMod(h),host,nm,bytes,mng); }

static SparkNvrmModule *RegBinMod(void **handle)
{
	const RegisterBinary *b = (const RegisterBinary *)(const void *)handle;
	return b ? b->module : 0;
}

CUDA_REG_FN_ABI(__cudaRegisterFunction)
CUDA_REG_VAR_ABI(char *, __cudaRegisterVar, 0u)
CUDA_REG_VAR_ABI(void **, __cudaRegisterManagedVar, 1u)

char __cudaInitModule(void **handle)
{
	(void)handle;
	RegisterAbort("a managed-variable module initialisation reached the hosted runtime",0);
	return 0;
}

static _Thread_local SparkNvrmArgumentCapture *register_capture;

SparkNvrmArgumentCapture *SparkNvrmCaptureSet(SparkNvrmArgumentCapture *capture)
{
	SparkNvrmArgumentCapture *previous = register_capture;
	register_capture = capture;
	return previous;
}

static int32_t RegisterCaptureArgs(const void *function, void **arguments)
{
	SparkNvrmArgumentCapture *capture = register_capture;
	if ( !capture ) return 0;
	if ( !capture->layout ) {
		capture->error = SparkNvrmLaunchPointers(function,capture->grid,capture->block,capture->dependent,capture->shared,
			capture->stream,arguments);
		capture->captured = 1u;
		return 1;
	}
	if ( capture->count && !arguments ) return 0;
	for (uint32_t i = 0u; i < capture->count; i++)
		memcpy(capture->packed + capture->layout[i].offset,arguments[i],capture->layout[i].bytes);
	capture->captured = 1u;
	return 1;
}

uint32_t __cudaPushCallConfiguration(SparkNvrmDim grid, SparkNvrmDim block, size_t shared, void *stream)
{
	(void)grid;
	 (void)block;
	 (void)shared;
	 (void)stream;
	if ( register_capture ) return 0u;
	RegisterAbort("a <<<>>> launch configuration reached the hosted runtime",0);
	return 1u;
}

int32_t __cudaPopCallConfiguration(SparkNvrmDim *grid, SparkNvrmDim *block, size_t *shared, void *stream)
{
	if ( register_capture ) {
		const SparkNvrmDim one = {1u, 1u, 1u};
		if ( grid ) *grid = one;
		if ( block ) *block = one;
		if ( shared ) *shared = 0u;
		if ( stream ) *(void **)stream = 0;
		return 0;
	}
	(void)grid;
	 (void)block;
	 (void)shared;
	 (void)stream;
	RegisterAbort("a <<<>>> launch reached the hosted runtime",0);
	return 1;
}

int32_t __cudaGetKernel(void **kernel, const void *function)
{
	if ( register_capture ) {
		if ( kernel ) *kernel = (void *)(uintptr_t)function;
		return 0;
	}
	(void)kernel;
	RegisterAbort("a <<<>>> kernel lookup reached the hosted runtime",function);
	return 1;
}

static int32_t RegisterTrapLaunch(const void *fn, void **args, const char *msg)
{
	if ( RegisterCaptureArgs(fn,args) ) return 0;
	RegisterAbort(msg,fn);
	return 1;
}

#define CUDA_LAUNCH_ABI(kt, sym, msg) \
	int32_t sym(kt k, SparkNvrmDim g, SparkNvrmDim b, void **a, size_t s, void *st) \
	{ return (void)g, (void)b, (void)s, (void)st, RegisterTrapLaunch(k,a,msg); }

CUDA_LAUNCH_ABI(void *, __cudaLaunchKernel, "a <<<>>> kernel launch reached the hosted runtime")
CUDA_LAUNCH_ABI(void *, __cudaLaunchKernel_ptsz, "a <<<>>> kernel launch reached the hosted runtime")
CUDA_LAUNCH_ABI(const void *, cudaLaunchKernel, "a runtime-API kernel launch reached the hosted runtime")

#include "draftd_lane.h"

static uint32_t draftd_valid_module_abi(
	const SparkDrafterModuleInterface *module)
{
	if (module == 0 || module->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION ||
		module->descriptor_bytes < sizeof(*module))
		return 0u;
	if (module->open == 0 || module->ingest == 0 ||
		module->propose == 0 || module->close == 0)
		return 0u;
	return 1u;
}

static SparkStatus draftd_engine_load(DraftdLane *lane, char *reply,
	size_t reply_bytes)
{
	SparkDrafterModuleGetInterface get_iface = 0;
	const SparkDrafterModuleInterface *module;
	const char *error;
	void *library;
	if (lane->module_library != 0)
		return SPARK_STATUS_OK;
	dlerror();
	library = dlopen(lane->module_path, RTLD_NOW | RTLD_LOCAL);
	if (library == 0) {
		error = dlerror();
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s cannot load drafter module %s: %s\n",
			lane->name, lane->module_path,
			error != 0 ? error : "unknown loader error");
		SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
	}
	*(void **)(&get_iface) = dlsym(library,
		SPARK_DRAFTER_MODULE_INTERFACE_SYMBOL);
	module = get_iface != 0 ? get_iface() : 0;
	if (draftd_valid_module_abi(module) == 0u) {
		uint32_t ver = module != 0 ? module->abi_version : 0u;
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s drafter module %s speaks drafter ABI %u; "
			"sparkpipe_draftd speaks %u\n", lane->name, lane->module_path,
			ver, SPARK_DRAFTER_MODULE_ABI_VERSION);
		(void)dlclose(library);
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	lane->module_library = library;
	lane->module = module;
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_pack_digest(const char *pack_path, char digest[72])
{
	char path[DRAFTD_PATH_BYTES + 8u];
	FILE *file;
	int32_t scanned;
	snprintf(path, sizeof(path), "%s.sha256", pack_path);
	file = fopen(path, "r");
	if (file == 0)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	scanned = fscanf(file, "%64s", digest);
	(void)fclose(file);
	if (scanned != 1 || strlen(digest) != 64u)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static void draftd_bind_engine_module(DraftdLane *lane, const char *digest,
	uint64_t pack_bytes, char *reply, size_t reply_bytes)
{
	SparkDrafterModuleLane desc;
	void *state = 0;
	SparkStatus status;
	memset(&desc, 0, sizeof(desc));
	desc.abi_version = SPARK_DRAFTER_MODULE_ABI_VERSION;
	desc.descriptor_bytes = (uint32_t)sizeof(desc);
	desc.lane_name = lane->name;
	desc.pack_path = lane->pack_path;
	desc.model = lane->model;
	desc.revision = lane->revision;
	desc.pack_sha256 = digest;
	desc.weightd_socket = draftd_weightd_socket;
	desc.pack_bytes = pack_bytes;
	desc.context_bytes = lane->context_bytes;
	desc.timeout_ns = DRAFTD_BIND_TIMEOUT_NS;
	memset(&lane->bind, 0, sizeof(lane->bind));
	status = lane->module->open(&desc, &state, &lane->bind);
	lane->bind.text[sizeof(lane->bind.text) - 1u] = '\0';
	if (status != SPARK_STATUS_OK || state == 0) {
		const char *msg = lane->bind.text[0] != '\0' ?
			lane->bind.text : "the drafter module did not bind";
		draftd_ports_close(lane);
		snprintf(reply, reply_bytes, "REFUSED lane=%s %s (%s)\n", lane->name,
			msg, SparkStatusToString(status));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	lane->module_state = state;
	lane->active = 1u;
	snprintf(reply, reply_bytes,
		"OK lane=%s device_bytes=%" PRIu64 " bind_s=%.3f first_hold=%u "
		"device_free=%" PRIu64 " device_total=%" PRIu64
		" draft_port=%u tap_port=%u\n",
		lane->name, (uint64_t)lane->bind.device_bytes,
		(double)lane->bind.bind_ns / 1e9, lane->bind.first_hold,
		(uint64_t)lane->bind.device_free_bytes,
		(uint64_t)lane->bind.device_total_bytes,
		SparkDraftServerPort(lane->server),
		SparkTapStreamReaderPort(lane->taps));
}

static void draftd_engine_activate(DraftdLane *lane, char *reply,
	size_t reply_bytes)
{
	struct stat info;
	char digest[72];
	if (lane->active != 0u) {
		snprintf(reply, reply_bytes,
			"OK lane=%s already active device_bytes=%" PRIu64 "\n",
			lane->name, (uint64_t)lane->bind.device_bytes);
		return;
	}
	if (draftd_engine_load(lane, reply, reply_bytes) != SPARK_STATUS_OK)
		return;
	if (stat(lane->pack_path, &info) != 0 || S_ISREG(info.st_mode) == 0 ||
		info.st_size <= 0 ||
		draftd_pack_digest(lane->pack_path, digest) != SPARK_STATUS_OK) {
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s pack %s or its .sha256 sidecar is missing or unreadable\n",
			lane->name, lane->pack_path);
		return;
	}
	if (draftd_ports_open(lane) != SPARK_STATUS_OK) {
		uint32_t tport = lane->has_taps != 0u ? lane->tap_config.port : 0u;
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s cannot listen on draft port %u and tap port %u; "
			"another server holds one of them\n",
			lane->name, lane->server_config.port, tport);
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	draftd_bind_engine_module(lane, digest, (uint64_t)info.st_size, reply,
		reply_bytes);
}

static void draftd_engine_deactivate(DraftdLane *lane, char *reply,
	size_t reply_bytes)
{
	SparkStatus status;
	if (lane->active == 0u) {
		snprintf(reply, reply_bytes, "OK lane=%s already inactive\n",
			lane->name);
		return;
	}
	status = lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	draftd_report_stats(lane);
	draftd_ports_close(lane);
	if (status != SPARK_STATUS_OK) {
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s the drafter module did not release cleanly (%s); "
			"the lane is inactive and its ports are closed\n",
			lane->name, SparkStatusToString(status));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	snprintf(reply, reply_bytes,
		"OK lane=%s released device_bytes=%" PRIu64 " and closed its ports\n",
		lane->name, (uint64_t)lane->bind.device_bytes);
	memset(&lane->bind, 0, sizeof(lane->bind));
}

static void draftd_format_status(const DraftdLane *lanes, uint32_t lane_count,
	char *reply, size_t reply_bytes)
{
	size_t used = (size_t)snprintf(reply, reply_bytes, "OK lanes=%u\n",
		lane_count);
	for (uint32_t idx = 0u; idx < lane_count && used < reply_bytes; ++idx) {
		const char *kind = lanes[idx].engine != 0u ? "engine" : "replay";
		uint32_t act = lanes[idx].engine != 0u ? lanes[idx].active : 1u;
		used += (size_t)snprintf(reply + used, reply_bytes - used,
			"lane=%s drafter=%s active=%u device_bytes=%" PRIu64
			" bind_s=%.3f unavailable=%" PRIu64 "\n",
			lanes[idx].name, kind, act,
			(uint64_t)lanes[idx].bind.device_bytes,
			(double)lanes[idx].bind.bind_ns / 1e9,
			(uint64_t)lanes[idx].replay.unavailable);
	}
}

static DraftdLane *draftd_find_lane(DraftdLane *lanes, uint32_t lane_count,
	const char *name)
{
	if (name == 0)
		return 0;
	for (uint32_t idx = 0u; idx < lane_count && idx < DRAFTD_MAX_LANES; ++idx) {
		if (strcmp(lanes[idx].name, name) == 0)
			return &lanes[idx];
	}
	return 0;
}

static void draftd_control_cmd(DraftdLane *lanes, uint32_t lane_count,
	char *line, char *reply, size_t reply_bytes)
{
	char *command = strtok(line, " \t\r\n");
	char *name = strtok(0, " \t\r\n");
	DraftdLane *lane;
	if (command != 0 && strcmp(command, "status") == 0) {
		draftd_format_status(lanes, lane_count, reply, reply_bytes);
		return;
	}
	if (command == 0 || (strcmp(command, "activate") != 0 &&
		strcmp(command, "deactivate") != 0)) {
		snprintf(reply, reply_bytes,
			"REFUSED commands are status, activate LANE and deactivate LANE\n");
		return;
	}
	lane = draftd_find_lane(lanes, lane_count, name);
	if (lane == 0 || lane->engine == 0u) {
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s is not an engine lane of this sparkpipe_draftd\n",
			name != 0 ? name : "");
		return;
	}
	if (strcmp(command, "activate") == 0)
		draftd_engine_activate(lane, reply, reply_bytes);
	else
		draftd_engine_deactivate(lane, reply, reply_bytes);
	printf("DRAFTD-CONTROL %s", reply);
	fflush(stdout);
}

static int32_t draftd_bind_unix_socket(int32_t fd,
	const struct sockaddr_un *address, const char *path)
{
	int32_t flags;
	if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
		return -1;
	if (bind(fd, (const struct sockaddr *)address, sizeof(*address)) != 0 ||
		chmod(path, 0600) != 0 || listen(fd, 64) != 0)
		return -1;
	flags = fcntl(fd, F_GETFL);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0)
		return -1;
	return 0;
}

static int32_t draftd_control_listen(const char *path)
{
	struct sockaddr_un address;
	struct stat info;
	int32_t fd;
	memset(&address, 0, sizeof(address));
	address.sun_family = AF_UNIX;
	if (strlen(path) >= sizeof(address.sun_path)) {
		fprintf(stderr,
			"sparkpipe_draftd: control_socket %s is longer than a socket path\n",
			path);
		return -1;
	}
	memcpy(address.sun_path, path, strlen(path) + 1u);
	if (lstat(path, &info) == 0) {
		if (!S_ISSOCK(info.st_mode) || info.st_uid != geteuid()) {
			fprintf(stderr,
				"sparkpipe_draftd: refusing to replace control socket %s not "
				"owned by uid %u\n", path, (uint32_t)geteuid());
			return -1;
		}
		(void)unlink(path);
	}
	fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (draftd_bind_unix_socket(fd, &address, path) != 0) {
		fprintf(stderr,
			"sparkpipe_draftd: the control socket %s does not listen: %s\n",
			path, strerror(errno));
		if (fd >= 0)
			(void)close(fd);
		return -1;
	}
	return fd;
}

static void draftd_set_timeouts(int32_t fd, int32_t seconds)
{
	struct timeval timeout;
	timeout.tv_sec = seconds;
	timeout.tv_usec = 0;
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}

static size_t draftd_control_read(int32_t fd, char *buffer, size_t capacity,
	int32_t stop_on_newline)
{
	size_t used = 0u;
	ssize_t got;
	while (used + 1u < capacity) {
		got = read(fd, buffer + used, capacity - 1u - used);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			break;
		used += (size_t)got;
		if (stop_on_newline != 0 && memchr(buffer, '\n', used) != 0)
			break;
	}
	buffer[used] = '\0';
	return used;
}

static int32_t draftd_control_send_all(int32_t fd, const char *data,
	size_t length)
{
	for (size_t sent = 0u; sent < length;) {
		const ssize_t got = send(fd, data + sent, length - sent, MSG_NOSIGNAL);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return 0;
		sent += (size_t)got;
	}
	return 1;
}

static void draftd_control_serve(int32_t listen_fd, DraftdLane *lanes,
	uint32_t lane_count)
{
	char line[DRAFTD_CONTROL_LINE_BYTES];
	char reply[DRAFTD_CONTROL_REPLY_BYTES];
	const int32_t fd = accept(listen_fd, 0, 0);
	if (fd < 0)
		return;
	(void)fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
	draftd_set_timeouts(fd, DRAFTD_CONTROL_IO_SECONDS);
	(void)draftd_control_read(fd, line, sizeof(line), 1);
	draftd_control_cmd(lanes, lane_count, line, reply, sizeof(reply));
	(void)draftd_control_send_all(fd, reply, strlen(reply));
	(void)close(fd);
}

static int32_t draftd_control_client(const char *path, const char *command,
	const char *lane)
{
	struct sockaddr_un address;
	char request[DRAFTD_CONTROL_LINE_BYTES];
	char reply[DRAFTD_CONTROL_REPLY_BYTES];
	size_t used;
	size_t req_len;
	int32_t fd;
	memset(&address, 0, sizeof(address));
	address.sun_family = AF_UNIX;
	req_len = (size_t)snprintf(request, sizeof(request), "%s%s%s\n", command,
		lane != 0 ? " " : "", lane != 0 ? lane : "");
	if (strlen(path) >= sizeof(address.sun_path) || req_len >= sizeof(request)) {
		fprintf(stderr,
			"sparkpipe_draftd: the control socket path or the command is too long\n");
		return 2;
	}
	memcpy(address.sun_path, path, strlen(path) + 1u);
	fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 ||
		connect(fd, (const struct sockaddr *)&address, sizeof(address)) != 0) {
		fprintf(stderr,
			"sparkpipe_draftd: no sparkpipe_draftd answers on %s: %s\n",
			path, strerror(errno));
		if (fd >= 0)
			(void)close(fd);
		return 1;
	}
	draftd_set_timeouts(fd, DRAFTD_CONTROL_WAIT_SECONDS);
	if (draftd_control_send_all(fd, request, strlen(request)) == 0) {
		fprintf(stderr,
			"sparkpipe_draftd: the control request did not send: %s\n",
			strerror(errno));
		(void)close(fd);
		return 1;
	}
	used = draftd_control_read(fd, reply, sizeof(reply), 0);
	(void)close(fd);
	fputs(reply, stdout);
	if (used == 0u) {
		fprintf(stderr,
			"sparkpipe_draftd: no control reply from %s within %d s\n",
			path, DRAFTD_CONTROL_WAIT_SECONDS);
		return 1;
	}
	return strncmp(reply, "OK", sizeof("OK") - 1u) == 0 ? 0 : 1;
}

static void draftd_collect_lane_fds(const DraftdLane *lane,
	struct pollfd *fds, uint32_t *count, uint64_t *wake)
{
	int32_t lane_fds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t events[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t deadline = 0u;
	uint32_t found = SparkDraftServerPollFds(lane->server, lane_fds, events,
		&deadline);
	for (uint32_t idx = 0u; idx < found; ++idx) {
		uint32_t rd = (events[idx] & SPARK_DRAFT_BRIDGE_POLL_READ) != 0u;
		fds[*count].fd = lane_fds[idx];
		fds[*count].events = (int16_t)(rd != 0u ? POLLIN : POLLOUT);
		fds[(*count)++].revents = 0;
	}
	if (deadline != 0u && deadline < *wake)
		*wake = deadline;
	if (lane->answer_pending != 0u && lane->answer_due_ns < *wake)
		*wake = lane->answer_due_ns;
	if (lane->waiting != 0u && lane->waiting_deadline_ns < *wake)
		*wake = lane->waiting_deadline_ns;
	deadline = 0u;
	found = SparkTapStreamReaderPollFds(lane->taps, lane_fds, events,
		&deadline);
	for (uint32_t idx = 0u; idx < found; ++idx) {
		fds[*count].fd = lane_fds[idx];
		fds[*count].events = POLLIN;
		fds[(*count)++].revents = 0;
	}
	if (deadline != 0u && deadline < *wake)
		*wake = deadline;
}

static int32_t draftd_wait_events(DraftdLane *lanes, uint32_t lane_count,
	int32_t control_fd, uint32_t *control_ready)
{
	struct pollfd fds[DRAFTD_MAX_LANES *
		(SPARK_DRAFT_SERVER_POLL_FDS + SPARK_TAP_STREAM_READER_POLL_FDS) + 1u];
	uint32_t count = 0u;
	uint64_t wake = SparkMonotonicNs() +
		(uint64_t)DRAFTD_POLL_MS * DRAFTD_NS_PER_MS;
	uint64_t now;
	int32_t wait_ms;
	int32_t polled;
	*control_ready = 0u;
	if (control_fd >= 0) {
		fds[count].fd = control_fd;
		fds[count].events = POLLIN;
		fds[count++].revents = 0;
	}
	for (uint32_t idx = 0u; idx < lane_count; ++idx)
		draftd_collect_lane_fds(&lanes[idx], fds, &count, &wake);
	now = SparkMonotonicNs();
	wait_ms = wake > now ?
		(int32_t)((wake - now + DRAFTD_NS_PER_MS - 1u) / DRAFTD_NS_PER_MS) : 0;
	polled = poll(fds, count, wait_ms);
	if (polled > 0 && control_fd >= 0 && (fds[0].revents & POLLIN) != 0)
		*control_ready = 1u;
	return polled;
}

static int32_t draftd_init_config(const char *path, DraftdLane **lanes_out,
	uint32_t *count_out, char control_path[DRAFTD_PATH_BYTES])
{
	SparkJsonDocument doc;
	DraftdLane *lanes;
	uint32_t cap = 0u;
	uint32_t count = 0u;
	int32_t root = -1;
	int32_t array = -1;
	int32_t elem;
	int32_t result = 0;
	memset(&doc, 0, sizeof(doc));
	if (SparkJsonLoadFile(path, &doc) == SPARK_STATUS_OK)
		root = SparkJsonGetRootToken(&doc);
	if (root >= 0)
		array = SparkJsonFindObjectMember(&doc, root, "lanes");
	if (array >= 0)
		cap = SparkJsonGetArrayElementCount(&doc, array);
	if (cap == 0u || cap > DRAFTD_MAX_LANES) {
		fprintf(stderr,
			"sparkpipe_draftd: %s must be a JSON object whose \"lanes\" array "
			"has 1 to %u lanes\n", path, DRAFTD_MAX_LANES);
		SparkJsonDocumentDestroy(&doc);
		return 2;
	}
	if (draftd_copy_opt_str(&doc, root, "weightd_socket",
		draftd_weightd_socket, sizeof(draftd_weightd_socket)) !=
			SPARK_STATUS_OK ||
		draftd_copy_opt_str(&doc, root, "control_socket", control_path,
			DRAFTD_PATH_BYTES) != SPARK_STATUS_OK) {
		SparkJsonDocumentDestroy(&doc);
		return 2;
	}
	lanes = (DraftdLane *)calloc(cap, sizeof(DraftdLane));
	if (lanes == 0) {
		fprintf(stderr,
			"sparkpipe_draftd: out of memory allocating %u lanes\n", cap);
		SparkJsonDocumentDestroy(&doc);
		return 1;
	}
	for (elem = SparkJsonGetArrayElementFirst(&doc, array);
		elem >= 0 && result == 0;
		elem = SparkJsonGetArrayElementNext(&doc, array, elem)) {
		if (draftd_lane_open(&doc, elem, &lanes[count++]) != SPARK_STATUS_OK)
			result = 2;
	}
	SparkJsonDocumentDestroy(&doc);
	*lanes_out = lanes;
	*count_out = count;
	return result;
}

static int32_t draftd_event_loop(DraftdLane *lanes, uint32_t lane_count,
	int32_t control_fd)
{
	uint32_t control_ready = 0u;
	while (draftd_stop == 0) {
		if (draftd_wait_events(lanes, lane_count, control_fd,
			&control_ready) < 0 && errno != EINTR) {
			fprintf(stderr, "sparkpipe_draftd: poll failed: %s\n",
				strerror(errno));
			return 1;
		}
		if (control_ready != 0u)
			draftd_control_serve(control_fd, lanes, lane_count);
		for (uint32_t idx = 0u; idx < lane_count; ++idx)
			draftd_lane_step(&lanes[idx]);
	}
	return 0;
}

static void draftd_close_config(DraftdLane *lanes, uint32_t lane_count,
	int32_t control_fd, const char *control_path)
{
	for (uint32_t idx = 0u; idx < lane_count; ++idx) {
		if (lanes[idx].server != 0)
			draftd_report_stats(&lanes[idx]);
		draftd_lane_close(&lanes[idx]);
	}
	free(lanes);
	if (control_fd >= 0) {
		(void)close(control_fd);
		(void)unlink(control_path);
	}
}

static int32_t draftd_serve_config(const char *path)
{
	DraftdLane *lanes = 0;
	char control_path[DRAFTD_PATH_BYTES] = "";
	uint32_t lane_count = 0u;
	uint32_t engines = 0u;
	int32_t control_fd = -1;
	int32_t result = draftd_init_config(path, &lanes, &lane_count,
		control_path);
	if (lanes == 0)
		return result;
	for (uint32_t idx = 0u; idx < lane_count; ++idx)
		engines += lanes[idx].engine;
	if (result == 0 && engines != 0u && control_path[0] == '\0') {
		fprintf(stderr,
			"sparkpipe_draftd: engine lanes are activated through the config's "
			"\"control_socket\", which is missing\n");
		result = 2;
	}
	if (result == 0 && control_path[0] != '\0') {
		control_fd = draftd_control_listen(control_path);
		if (control_fd < 0)
			result = 2;
	}
	if (result == 0) {
		const char *ctrl = control_path[0] != '\0' ? control_path : "-";
		printf("DRAFTD-READY lanes=%u engines=%u control=%s\n", lane_count,
			engines, ctrl);
		fflush(stdout);
		result = draftd_event_loop(lanes, lane_count, control_fd);
	}
	draftd_close_config(lanes, lane_count, control_fd, control_path);
	return result;
}

static int32_t draftd_summary_order(const void *left, const void *right)
{
	const DraftdSummaryKey *a = (const DraftdSummaryKey *)left;
	const DraftdSummaryKey *b = (const DraftdSummaryKey *)right;
	const uint64_t ka[4] = {
		a->control_generation, a->request_id,
		a->request_generation, a->sequence_id
	};
	const uint64_t kb[4] = {
		b->control_generation, b->request_id,
		b->request_generation, b->sequence_id
	};
	for (uint32_t idx = 0u; idx < 4u; ++idx) {
		if (ka[idx] != kb[idx])
			return ka[idx] < kb[idx] ? -1 : 1;
	}
	return 0;
}

static uint32_t draftd_match_key(const DraftdSummaryKey *key,
	const SparkTapStreamFrame *hdr)
{
	if (key->control_generation != hdr->control_generation ||
		key->request_id != hdr->request_id)
		return 0u;
	return (key->request_generation == hdr->request_generation &&
		key->sequence_id == hdr->sequence_id) ? 1u : 0u;
}

static DraftdSummaryKey *draftd_find_summary_key(DraftdSummaryKey *keys,
	uint32_t *key_count, const SparkTapStreamFrame *hdr,
	const char *path)
{
	DraftdSummaryKey *key;
	for (uint32_t idx = 0u; idx < *key_count; ++idx) {
		if (draftd_match_key(&keys[idx], hdr) != 0u)
			return &keys[idx];
	}
	if (*key_count == DRAFTD_SUMMARY_KEYS) {
		fprintf(stderr, "sparkpipe_draftd: %s holds more than %u requests\n",
			path, DRAFTD_SUMMARY_KEYS);
		return 0;
	}
	key = &keys[(*key_count)++];
	memset(key, 0, sizeof(*key));
	key->control_generation = hdr->control_generation;
	key->request_id = hdr->request_id;
	key->request_generation = hdr->request_generation;
	key->sequence_id = hdr->sequence_id;
	return key;
}

static void draftd_apply_summary_frame(DraftdSummaryKey *key,
	const SparkTapStreamFrame *hdr)
{
	key->frames++;
	key->rows += hdr->row_count;
	for (uint32_t bit = 0u; bit < 4u; ++bit)
		key->kinds[bit] += (hdr->flags >> bit) & 1u;
	if (key->ended != 0u && hdr->first_position != key->end) {
		if (hdr->first_position > key->end)
			key->gaps++;
		else
			key->overlaps++;
	}
	key->end = hdr->first_position + hdr->row_count;
	key->ended = 1u;
}

static void draftd_print_summary_keys(const DraftdSummaryKey *keys,
	uint32_t key_count)
{
	static const char *const kinds[4] = {
		"prefill", "decode", "verify", "chain"
	};
	for (uint32_t idx = 0u; idx < key_count; ++idx) {
		printf("request %" PRIu64 " sequence %" PRIu64 " frames %" PRIu64
			" rows %" PRIu64 " end %" PRIu64 " gaps %" PRIu64
			" overlaps %" PRIu64,
			(uint64_t)keys[idx].request_id, (uint64_t)keys[idx].sequence_id,
			(uint64_t)keys[idx].frames, (uint64_t)keys[idx].rows,
			(uint64_t)keys[idx].end, (uint64_t)keys[idx].gaps,
			(uint64_t)keys[idx].overlaps);
		for (uint32_t bit = 0u; bit < 4u; ++bit) {
			if (keys[idx].kinds[bit] != 0u) {
				printf(" %s=%" PRIu64, kinds[bit],
					(uint64_t)keys[idx].kinds[bit]);
			}
		}
		printf("\n");
	}
}

static int32_t draftd_tap_summary(const char *path)
{
	static DraftdSummaryKey keys[DRAFTD_SUMMARY_KEYS];
	SparkTapStreamReaderConfig config;
	SparkTapStreamReader *reader = 0;
	SparkTapStreamReaderFrame frame;
	SparkStatus status;
	uint32_t key_count = 0u;
	memset(&config, 0, sizeof(config));
	config.abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION;
	config.descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES;
	config.path = path;
	config.max_rows = 1u << 16u;
	config.io_timeout_ms = DRAFTD_DEFAULT_IO_TIMEOUT_MS;
	if (SparkTapStreamReaderCreate(&config, &reader) != SPARK_STATUS_OK)
		return 2;
	for (;;) {
		DraftdSummaryKey *key;
		status = SparkTapStreamReaderAdvance(reader, &frame);
		if (status != SPARK_STATUS_OK)
			break;
		key = draftd_find_summary_key(keys, &key_count, &frame.header, path);
		if (key == 0) {
			SparkTapStreamReaderDestroy(reader);
			return 2;
		}
		draftd_apply_summary_frame(key, &frame.header);
	}
	SparkTapStreamReaderDestroy(reader);
	if (status != SPARK_STATUS_NOT_FOUND)
		return 1;
	qsort(keys, key_count, sizeof(keys[0]), draftd_summary_order);
	draftd_print_summary_keys(keys, key_count);
	return 0;
}

int main(int argc, char **argv)
{
	struct sigaction action;
	if (argc == 3 && strcmp(argv[1], "--tap-summary") == 0)
		return draftd_tap_summary(argv[2]);
	if ((argc == 4 || argc == 5) && strcmp(argv[1], "--control") == 0)
		return draftd_control_client(argv[2], argv[3], argc == 5 ? argv[4] : 0);
	if (argc != 3 || strcmp(argv[1], "--config") != 0) {
		fprintf(stderr,
			"usage: sparkpipe_draftd --config LANES.json | --control SOCKET "
			"status | --control SOCKET activate|deactivate LANE | "
			"--tap-summary RECORDING.spt2\n");
		return 2;
	}
	memset(&action, 0, sizeof(action));
	action.sa_handler = draftd_on_signal;
	(void)sigaction(SIGTERM, &action, 0);
	(void)sigaction(SIGINT, &action, 0);
	(void)signal(SIGPIPE, SIG_IGN);
	return draftd_serve_config(argv[2]);
}

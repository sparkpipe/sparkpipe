#include "sparkpipe/spark_tap_stream_reader.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

_Static_assert(
	__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
	"the tap stream is little-endian and is read in place");

#define TAP_READER_CLOSED (-1)
#define TAP_READER_NS_PER_MS UINT64_C(1000000)
#define TAP_READER_RX_BUFFER_BYTES 65536u
#define TAP_READER_SOCKBUF_BYTES (512 * 1024)
#define TAP_READER_FORM_OUTPUT 1u
#define TAP_READER_FORM_FINAL 3u
#define TAP_READER_FINAL_NAME "final"
#define TAP_READER_MAX_PAYLOAD_BYTES (UINT64_C(2) * 1024u * 1024u * 1024u)

#define TAP_READER_PHASE_IDLE 0u
#define TAP_READER_PHASE_HELLO 1u
#define TAP_READER_PHASE_HEADER 2u
#define TAP_READER_PHASE_PAYLOAD 3u

struct SparkTapStreamReader {
	char model_tag[SPARK_TAP_STREAM_NAME_BYTES];
	uint32_t hidden;
	uint32_t required_count;
	SparkTapStreamEntry required[SPARK_TAP_STREAM_MAX_ENTRIES];
	uint32_t required_index[SPARK_TAP_STREAM_MAX_ENTRIES];
	uint32_t max_rows;
	uint32_t io_timeout_ms;
	uint32_t port;
	uint32_t file;
	char label[256];
	int32_t listen_fd;
	int32_t fd;
	uint32_t phase;
	uint32_t hello_ok;
	uint64_t deadline_ns;
	SparkTapStreamHello hello;
	SparkTapStreamHello pending_hello;
	SparkTapStreamFrame frame;
	uint64_t got;
	uint8_t *rx_buffer;
	uint64_t rx_head;
	uint64_t rx_tail;
	uint8_t *payload;
	uint64_t payload_capacity;
	uint64_t row_bytes;
	SparkTapStreamReaderStats stats;
};

static uint32_t tap_entries_equal(SparkTapStreamEntry a, SparkTapStreamEntry b)
{
	if ( a.form != b.form ) {
		return 0u;
	}
	if ( a.form == TAP_READER_FORM_OUTPUT && a.layer != b.layer ) {
		return 0u;
	}
	return 1u;
}

static void tap_format_entry_name(SparkTapStreamEntry entry, char *text, size_t bytes)
{
	if ( entry.form == TAP_READER_FORM_FINAL ) {
		(void)snprintf(text, bytes, "final");
		return;
	}
	const char *prefix = entry.form == TAP_READER_FORM_OUTPUT ? "o" : "form?";
	(void)snprintf(text, bytes, "%s%u", prefix, entry.layer);
}

static SparkStatus tap_parse_output_layer(const char *cursor, size_t length, SparkTapStreamEntry *entry)
{
	uint32_t layer = 0u;
	for ( size_t index = 1u; index < length; ++index ) {
		if ( cursor[index] < '0' || cursor[index] > '9' ) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		layer = layer * 10u + (uint32_t)(cursor[index] - '0');
	}
	if ( layer > UINT16_MAX ) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	entry->form = TAP_READER_FORM_OUTPUT;
	entry->layer = (uint16_t)layer;
	return SPARK_STATUS_OK;
}

static SparkStatus tap_parse_single_entry(const char *cursor, size_t length, SparkTapStreamEntry *entry)
{
	const size_t final_len = sizeof(TAP_READER_FINAL_NAME) - 1u;
	if ( length == final_len && memcmp(cursor, TAP_READER_FINAL_NAME, final_len) == 0 ) {
		entry->form = TAP_READER_FORM_FINAL;
		entry->layer = 0u;
		return SPARK_STATUS_OK;
	}
	if ( length >= 2u && length <= 6u && cursor[0] == 'o' ) {
		return tap_parse_output_layer(cursor, length, entry);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static uint32_t tap_has_duplicate_entry(
	const SparkTapStreamEntry *entries, uint32_t count, SparkTapStreamEntry candidate)
{
	for ( uint32_t other = 0u; other < count; ++other ) {
		if ( tap_entries_equal(entries[other], candidate) != 0u ) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus tap_append_parsed_entry(
	const char *cursor,
	size_t length,
	SparkTapStreamEntry *entries,
	uint32_t capacity,
	uint32_t *count)
{
	if ( *count == capacity ) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const SparkStatus status = tap_parse_single_entry(cursor, length, &entries[*count]);
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	if ( tap_has_duplicate_entry(entries, *count, entries[*count]) != 0u ) {
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	(*count)++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTapReaderParse(
	const char *text, SparkTapStreamEntry *entries, uint32_t capacity, uint32_t *count_out)
{
	uint32_t count = 0u;
	const char *cursor = text;
	if ( text == 0 || entries == 0 || count_out == 0 || capacity == 0u ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*count_out = 0u;
	while ( *cursor != '\0' ) {
		const char *end = strchr(cursor, ',');
		const size_t length = end != 0 ? (size_t)(end - cursor) : strlen(cursor);
		const SparkStatus status = tap_append_parsed_entry(cursor, length, entries, capacity, &count);
		if ( status != SPARK_STATUS_OK ) {
			return status;
		}
		if ( end == 0 ) {
			break;
		}
		cursor = end + 1u;
		if ( *cursor == '\0' ) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	if ( count == 0u ) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*count_out = count;
	return SPARK_STATUS_OK;
}

static void tap_enable_quickack(int32_t fd)
{
#ifdef TCP_QUICKACK
	int32_t enabled = 1;
	(void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &enabled, (socklen_t)sizeof(enabled));
#else
	(void)fd;
#endif
}

static void tap_close_connection(SparkTapStreamReader *reader)
{
	if ( reader->fd != TAP_READER_CLOSED ) {
		(void)close(reader->fd);
	}
	reader->fd = TAP_READER_CLOSED;
	reader->phase = TAP_READER_PHASE_IDLE;
	reader->got = 0u;
	reader->rx_head = 0u;
	reader->rx_tail = 0u;
	reader->deadline_ns = 0u;
	reader->hello_ok = 0u;
}

static void tap_refuse_stream(SparkTapStreamReader *reader, const char *reason)
{
	fprintf(stderr, "sparkpipe_tap_reader: %s refused the tap stream: %s\n", reader->label, reason);
	reader->stats.refused++;
	if ( reader->file == 0u ) {
		tap_close_connection(reader);
	} else {
		reader->phase = TAP_READER_PHASE_IDLE;
	}
}

static SparkTapStreamReader *tap_alloc_state(void)
{
	return (SparkTapStreamReader *)calloc(1u, sizeof(SparkTapStreamReader));
}

static uint8_t *tap_alloc_rx_buffer(void)
{
	return (uint8_t *)malloc(TAP_READER_RX_BUFFER_BYTES);
}

static uint32_t tap_alloc_payload(SparkTapStreamReader *reader, uint64_t capacity)
{
	if ( reader->payload_capacity >= capacity ) {
		return 1u;
	}
	uint8_t *grown = (uint8_t *)realloc(reader->payload, (size_t)capacity);
	if ( grown == 0 ) {
		tap_refuse_stream(reader, "its largest frame does not fit in host memory");
		return 0u;
	}
	reader->payload = grown;
	reader->payload_capacity = capacity;
	return 1u;
}

static void tap_free_state(SparkTapStreamReader *reader)
{
	free(reader->rx_buffer);
	free(reader->payload);
	free(reader);
}

static uint32_t tap_validate_hello_header(SparkTapStreamReader *reader, const SparkTapStreamHello *hello)
{
	if ( hello->magic != SPARK_TAP_STREAM_MAGIC || hello->kind != SPARK_TAP_STREAM_KIND_HELLO ) {
		tap_refuse_stream(reader, "the stream does not start with an SPT2 hello of this version");
		return 0u;
	}
	if ( hello->header_bytes != sizeof(SparkTapStreamHello) || hello->version != SPARK_TAP_STREAM_VERSION ) {
		tap_refuse_stream(reader, "the stream does not start with an SPT2 hello of this version");
		return 0u;
	}
	if ( hello->dtype != SPARK_TAP_STREAM_DTYPE_BF16 || hello->entry_count == 0u ||
		hello->entry_count > SPARK_TAP_STREAM_MAX_ENTRIES ) {
		tap_refuse_stream(reader, "the hello's dtype, entry count, hidden width or fingerprint is not valid");
		return 0u;
	}
	if ( hello->hidden == 0u || SparkTapStreamFingerprint(hello) != hello->fingerprint ) {
		tap_refuse_stream(reader, "the hello's dtype, entry count, hidden width or fingerprint is not valid");
		return 0u;
	}
	return 1u;
}

static uint32_t tap_validate_hello_model(SparkTapStreamReader *reader, const SparkTapStreamHello *hello)
{
	if ( reader->model_tag[0] != '\0' &&
		strncmp(hello->model_tag, reader->model_tag, sizeof(reader->model_tag)) != 0 ) {
		tap_refuse_stream(reader, "the hello names another model or hidden width");
		return 0u;
	}
	if ( reader->hidden != 0u && hello->hidden != reader->hidden ) {
		tap_refuse_stream(reader, "the hello names another model or hidden width");
		return 0u;
	}
	return 1u;
}

static uint32_t tap_find_entry_index(const SparkTapStreamHello *hello, SparkTapStreamEntry target)
{
	for ( uint32_t index = 0u; index < hello->entry_count; ++index ) {
		if ( tap_entries_equal(hello->entries[index], target) != 0u ) {
			return index;
		}
	}
	return UINT32_MAX;
}

static uint32_t tap_map_required_entries(
	SparkTapStreamReader *reader, const SparkTapStreamHello *hello, uint32_t *req_idx)
{
	char missing[512];
	size_t used = 0u;
	missing[0] = '\0';
	for ( uint32_t need = 0u; need < reader->required_count; ++need ) {
		uint32_t found = tap_find_entry_index(hello, reader->required[need]);
		req_idx[need] = found;
		if ( found == UINT32_MAX && used + 16u < sizeof(missing) ) {
			char name[16];
			const char *sep = used != 0u ? "," : "";
			tap_format_entry_name(reader->required[need], name, sizeof(name));
			used += (size_t)snprintf(missing + used, sizeof(missing) - used, "%s%s", sep, name);
		}
	}
	if ( missing[0] != '\0' ) {
		char reason[640];
		(void)snprintf(reason, sizeof(reason), "it lacks the drafters' entries %s", missing);
		tap_refuse_stream(reader, reason);
		return 0u;
	}
	return 1u;
}

static uint32_t tap_compute_payload_bounds(
	SparkTapStreamReader *reader,
	const SparkTapStreamHello *hello,
	uint64_t *row_bytes_out,
	uint64_t *capacity_out)
{
	if ( (uint64_t)hello->hidden > UINT64_MAX / sizeof(uint16_t) / (uint64_t)hello->entry_count ) {
		tap_refuse_stream(reader, "its largest frame exceeds the reader payload limit");
		return 0u;
	}
	const uint64_t row_bytes = (uint64_t)hello->entry_count * (uint64_t)hello->hidden * sizeof(uint16_t);
	if ( row_bytes > UINT64_MAX - sizeof(uint32_t) || reader->max_rows == 0u ) {
		tap_refuse_stream(reader, "its largest frame exceeds the reader payload limit");
		return 0u;
	}
	const uint64_t stride = sizeof(uint32_t) + row_bytes;
	if ( stride > TAP_READER_MAX_PAYLOAD_BYTES / (uint64_t)reader->max_rows ) {
		tap_refuse_stream(reader, "its largest frame exceeds the reader payload limit");
		return 0u;
	}
	const uint64_t capacity = (uint64_t)reader->max_rows * stride;
	if ( capacity > (uint64_t)SIZE_MAX ) {
		tap_refuse_stream(reader, "its largest frame exceeds the reader payload limit");
		return 0u;
	}
	*row_bytes_out = row_bytes;
	*capacity_out = capacity;
	return 1u;
}

static uint32_t tap_finish_hello(SparkTapStreamReader *reader)
{
	const SparkTapStreamHello *hello = &reader->pending_hello;
	uint32_t req_idx[SPARK_TAP_STREAM_MAX_ENTRIES] = {0};
	uint64_t row_bytes = 0u;
	uint64_t capacity = 0u;
	if ( tap_validate_hello_header(reader, hello) == 0u ) {
		return 0u;
	}
	if ( tap_validate_hello_model(reader, hello) == 0u ) {
		return 0u;
	}
	if ( tap_map_required_entries(reader, hello, req_idx) == 0u ) {
		return 0u;
	}
	if ( tap_compute_payload_bounds(reader, hello, &row_bytes, &capacity) == 0u ) {
		return 0u;
	}
	if ( tap_alloc_payload(reader, capacity) == 0u ) {
		return 0u;
	}
	reader->row_bytes = row_bytes;
	reader->hello = *hello;
	memcpy(reader->required_index, req_idx, sizeof(req_idx));
	reader->hello_ok = 1u;
	reader->stats.streams++;
	reader->phase = TAP_READER_PHASE_HEADER;
	reader->got = 0u;
	reader->deadline_ns = 0u;
	return 1u;
}

static uint32_t tap_finish_header(SparkTapStreamReader *reader)
{
	const SparkTapStreamFrame *frame = &reader->frame;
	if ( frame->magic != SPARK_TAP_STREAM_MAGIC || frame->kind != SPARK_TAP_STREAM_KIND_FRAME ||
		frame->header_bytes != sizeof(SparkTapStreamFrame) ) {
		tap_refuse_stream(reader, "a frame's header does not match the stream's hello");
		return 0u;
	}
	if ( frame->version != SPARK_TAP_STREAM_VERSION || frame->fingerprint != reader->hello.fingerprint ||
		frame->entry_count != reader->hello.entry_count ) {
		tap_refuse_stream(reader, "a frame's header does not match the stream's hello");
		return 0u;
	}
	const uint64_t expected_bytes = (uint64_t)frame->row_count * (sizeof(uint32_t) + reader->row_bytes);
	if ( frame->row_count == 0u || frame->row_count > reader->max_rows ||
		frame->payload_bytes != expected_bytes ) {
		tap_refuse_stream(reader, "a frame's row count or payload size is not valid");
		return 0u;
	}
	reader->phase = TAP_READER_PHASE_PAYLOAD;
	reader->got = 0u;
	return 1u;
}

static void tap_emit_frame(SparkTapStreamReader *reader, SparkTapStreamReaderFrame *frame_out)
{
	const uint64_t token_bytes = (uint64_t)reader->frame.row_count * sizeof(uint32_t);
	memset(frame_out, 0, sizeof(*frame_out));
	frame_out->header = reader->frame;
	frame_out->hello = &reader->hello;
	frame_out->tokens = (const uint32_t *)(const void *)reader->payload;
	frame_out->rows = (const uint16_t *)(const void *)(reader->payload + token_bytes);
	frame_out->row_elements = reader->row_bytes / sizeof(uint16_t);
	frame_out->required_index = reader->required_index;
	frame_out->required_count = reader->required_count;
	reader->stats.frames++;
	reader->stats.rows += reader->frame.row_count;
	reader->stats.bytes += sizeof(SparkTapStreamFrame) + reader->frame.payload_bytes;
	reader->phase = TAP_READER_PHASE_HEADER;
	reader->got = 0u;
	reader->deadline_ns = 0u;
}

static void tap_arm_deadline(SparkTapStreamReader *reader)
{
	if ( reader->deadline_ns == 0u && reader->file == 0u ) {
		reader->deadline_ns = SparkMonotonicNs() + (uint64_t)reader->io_timeout_ms * TAP_READER_NS_PER_MS;
	}
}

static void tap_drain_rx_buffer(SparkTapStreamReader *reader, uint8_t *destination, uint64_t need)
{
	const uint64_t avail = reader->rx_tail - reader->rx_head;
	const uint64_t take = avail < need ? avail : need;
	tap_arm_deadline(reader);
	memcpy(destination + reader->got, reader->rx_buffer + reader->rx_head, (size_t)take);
	reader->got += take;
	reader->rx_head += take;
	if ( reader->rx_head == reader->rx_tail ) {
		reader->rx_head = 0u;
		reader->rx_tail = 0u;
	}
}

static ssize_t tap_read_direct_chunk(
	SparkTapStreamReader *reader, uint8_t *destination, uint64_t need, uint32_t direct)
{
	if ( direct == 0u ) {
		return recv(reader->fd, reader->rx_buffer, TAP_READER_RX_BUFFER_BYTES, 0);
	}
	if ( reader->file != 0u ) {
		return read(reader->fd, destination + reader->got, (size_t)need);
	}
	return recv(reader->fd, destination + reader->got, (size_t)need, 0);
}

static void tap_handle_read_part(SparkTapStreamReader *reader, ssize_t part, uint32_t direct)
{
	if ( reader->file == 0u ) {
		tap_enable_quickack(reader->fd);
	}
	tap_arm_deadline(reader);
	if ( direct != 0u ) {
		reader->got += (uint64_t)part;
	} else {
		reader->rx_tail = (uint64_t)part;
	}
}

static int32_t tap_classify_read_error(const SparkTapStreamReader *reader, ssize_t part)
{
	if ( part < 0 && errno == EINTR ) {
		return 1;
	}
	if ( part < 0 && reader->file == 0u && (errno == EAGAIN || errno == EWOULDBLOCK) ) {
		return 0;
	}
	return -1;
}

static int32_t tap_read_bytes(SparkTapStreamReader *reader, uint8_t *destination, uint64_t want)
{
	while ( reader->got < want ) {
		const uint64_t need = want - reader->got;
		if ( reader->rx_tail != reader->rx_head ) {
			tap_drain_rx_buffer(reader, destination, need);
			continue;
		}
		reader->rx_head = 0u;
		reader->rx_tail = 0u;
		const uint32_t direct =
			(reader->file != 0u || need >= TAP_READER_RX_BUFFER_BYTES || reader->rx_buffer == 0) ? 1u : 0u;
		const ssize_t part = tap_read_direct_chunk(reader, destination, need, direct);
		if ( part > 0 ) {
			tap_handle_read_part(reader, part, direct);
			continue;
		}
		const int32_t action = tap_classify_read_error(reader, part);
		if ( action > 0 ) {
			continue;
		}
		return action;
	}
	return 1;
}

static SparkStatus tap_set_nonblocking(int32_t fd)
{
	const int32_t flags = fcntl(fd, F_GETFL, 0);
	if ( flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 ) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static int32_t tap_can_accept(const SparkTapStreamReader *reader)
{
	if ( reader->file != 0u || reader->listen_fd == TAP_READER_CLOSED ) {
		return 0;
	}
	if ( reader->fd == TAP_READER_CLOSED ) {
		return 1;
	}
	uint8_t b = 0u;
	const ssize_t n = recv(reader->fd, &b, 1u, MSG_PEEK | MSG_DONTWAIT);
	if ( n == 0 ) {
		return 1;
	}
	return n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

static void tap_drop_stray(const SparkTapStreamReader *reader)
{
	if ( reader->file != 0u || reader->listen_fd == TAP_READER_CLOSED || reader->hello_ok == 0u ) {
		return;
	}
	const int32_t fd = accept(reader->listen_fd, 0, 0);
	if ( fd >= 0 ) {
		(void)close(fd);
	}
}

static void tap_accept_client(SparkTapStreamReader *reader)
{
	int32_t enabled = 1;
	int32_t buf_bytes = TAP_READER_SOCKBUF_BYTES;
	if ( tap_can_accept(reader) == 0 ) {
		tap_drop_stray(reader);
		return;
	}
	const int32_t fd = accept(reader->listen_fd, 0, 0);
	if ( fd < 0 ) {
		return;
	}
	if ( tap_set_nonblocking(fd) != SPARK_STATUS_OK ) {
		(void)close(fd);
		return;
	}
	(void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, (socklen_t)sizeof(enabled));
	tap_enable_quickack(fd);
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes, (socklen_t)sizeof(buf_bytes));
	tap_close_connection(reader);
	reader->fd = fd;
	reader->phase = TAP_READER_PHASE_HELLO;
	reader->got = 0u;
	tap_arm_deadline(reader);
}

static SparkStatus tap_bind_listener(
	SparkTapStreamReader *reader, const struct addrinfo *addr, struct sockaddr_storage *bound)
{
	int32_t enabled = 1;
	socklen_t bound_bytes = (socklen_t)sizeof(*bound);
	reader->listen_fd = socket(addr->ai_family, addr->ai_socktype, addr->ai_protocol);
	if ( reader->listen_fd < 0 ) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( setsockopt(reader->listen_fd, SOL_SOCKET, SO_REUSEADDR, &enabled, (socklen_t)sizeof(enabled)) != 0 ||
		bind(reader->listen_fd, addr->ai_addr, addr->ai_addrlen) != 0 || listen(reader->listen_fd, 2) != 0 ) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( tap_set_nonblocking(reader->listen_fd) != SPARK_STATUS_OK ||
		getsockname(reader->listen_fd, (struct sockaddr *)bound, &bound_bytes) != 0 ) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tap_start_listener(SparkTapStreamReader *reader, const char *host, uint32_t port)
{
	struct addrinfo hints;
	struct addrinfo *addresses = 0;
	struct sockaddr_storage bound;
	char port_text[8];
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
	(void)snprintf(port_text, sizeof(port_text), "%u", port);
	if ( getaddrinfo(host, port_text, &hints, &addresses) != 0 || addresses == 0 ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( tap_bind_listener(reader, addresses, &bound) != SPARK_STATUS_OK ) {
		fprintf(stderr, "sparkpipe_tap_reader: cannot listen on %s:%u: %s\n", host, port, strerror(errno));
		freeaddrinfo(addresses);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	freeaddrinfo(addresses);
	if ( bound.ss_family == AF_INET6 ) {
		reader->port = ntohs(((const struct sockaddr_in6 *)(const void *)&bound)->sin6_port);
	} else {
		reader->port = ntohs(((const struct sockaddr_in *)(const void *)&bound)->sin_port);
	}
	return SPARK_STATUS_OK;
}

static uint32_t tap_validate_config(const SparkTapStreamReaderConfig *config)
{
	if ( config == 0 || config->abi_version != SPARK_TAP_STREAM_READER_ABI_VERSION ||
		config->descriptor_bytes != SPARK_TAP_STREAM_READER_CONFIG_BYTES ) {
		return 0u;
	}
	if ( (config->path == 0) == (config->host == 0) || config->port > 65535u ||
		config->required_count > SPARK_TAP_STREAM_MAX_ENTRIES ) {
		return 0u;
	}
	if ( config->max_rows == 0u || config->io_timeout_ms == 0u ||
		memchr(config->model_tag, '\0', sizeof(config->model_tag)) == 0 ) {
		return 0u;
	}
	return 1u;
}

static SparkStatus tap_open_file_source(SparkTapStreamReader *reader, const char *path)
{
	reader->file = 1u;
	reader->fd = open(path, O_RDONLY);
	if ( reader->fd < 0 ) {
		fprintf(stderr, "sparkpipe_tap_reader: cannot open %s: %s\n", path, strerror(errno));
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	reader->phase = TAP_READER_PHASE_HELLO;
	(void)snprintf(reader->label, sizeof(reader->label), "%s", path);
	return SPARK_STATUS_OK;
}

static SparkStatus tap_open_socket_source(SparkTapStreamReader *reader, const char *host, uint32_t port)
{
	reader->rx_buffer = tap_alloc_rx_buffer();
	if ( reader->rx_buffer == 0 || tap_start_listener(reader, host, port) != SPARK_STATUS_OK ) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)snprintf(reader->label, sizeof(reader->label), "port %u", reader->port);
	return SPARK_STATUS_OK;
}

SparkStatus SparkTapStreamReaderCreate(
	const SparkTapStreamReaderConfig *config, SparkTapStreamReader **reader_out)
{
	if ( reader_out != 0 ) {
		*reader_out = 0;
	}
	if ( reader_out == 0 || tap_validate_config(config) == 0u ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkTapStreamReader *reader = tap_alloc_state();
	if ( reader == 0 ) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memcpy(reader->model_tag, config->model_tag, sizeof(reader->model_tag));
	reader->hidden = config->hidden;
	reader->required_count = config->required_count;
	memcpy(reader->required, config->required, sizeof(reader->required));
	reader->max_rows = config->max_rows;
	reader->io_timeout_ms = config->io_timeout_ms;
	reader->listen_fd = TAP_READER_CLOSED;
	reader->fd = TAP_READER_CLOSED;
	SparkStatus status = config->path != 0 ? tap_open_file_source(reader, config->path) :
		tap_open_socket_source(reader, config->host, config->port);
	if ( status != SPARK_STATUS_OK ) {
		SparkTapStreamReaderDestroy(reader);
		return status;
	}
	*reader_out = reader;
	return SPARK_STATUS_OK;
}

void SparkTapStreamReaderDestroy(SparkTapStreamReader *reader)
{
	if ( reader == 0 ) {
		return;
	}
	if ( reader->fd != TAP_READER_CLOSED ) {
		(void)close(reader->fd);
	}
	if ( reader->listen_fd != TAP_READER_CLOSED ) {
		(void)close(reader->listen_fd);
	}
	tap_free_state(reader);
}

uint32_t SparkTapStreamReaderPort(const SparkTapStreamReader *reader)
{
	return reader != 0 ? reader->port : 0u;
}

uint32_t SparkTapReaderPoll(
	const SparkTapStreamReader *reader, int32_t *fds, uint32_t *events, uint64_t *deadline_ns)
{
	if ( reader == 0 || fds == 0 || events == 0 || reader->file != 0u ) {
		return 0u;
	}
	fds[0] = reader->fd == TAP_READER_CLOSED ? reader->listen_fd : reader->fd;
	events[0] = 1u;
	if ( deadline_ns != 0 ) {
		*deadline_ns = reader->deadline_ns;
	}
	return 1u;
}

static int32_t tap_step_phase(
	SparkTapStreamReader *reader, SparkTapStreamReaderFrame *frame_out, SparkStatus *status_out)
{
	if ( reader->phase == TAP_READER_PHASE_HELLO ) {
		const int32_t ready = tap_read_bytes(reader, (uint8_t *)&reader->pending_hello, sizeof(reader->pending_hello));
		if ( ready > 0 && tap_finish_hello(reader) == 0u && reader->file != 0u ) {
			*status_out = SPARK_STATUS_VALIDATION_FAILED;
		}
		return ready;
	}
	if ( reader->phase == TAP_READER_PHASE_HEADER ) {
		const int32_t ready = tap_read_bytes(reader, (uint8_t *)&reader->frame, sizeof(reader->frame));
		if ( ready < 0 && reader->file != 0u && reader->got != 0u ) {
			fprintf(stderr, "sparkpipe_tap_reader: the recording ends in a truncated frame header; the rest is ignored\n");
		}
		if ( ready > 0 && tap_finish_header(reader) == 0u && reader->file != 0u ) {
			*status_out = SPARK_STATUS_VALIDATION_FAILED;
		}
		return ready;
	}
	const int32_t ready = tap_read_bytes(reader, reader->payload, reader->frame.payload_bytes);
	if ( ready < 0 && reader->file != 0u ) {
		fprintf(
			stderr,
			"sparkpipe_tap_reader: frame %" PRIu64 " is cut short; the rest of the recording is ignored\n",
			reader->frame.serial);
	}
	if ( ready > 0 ) {
		tap_emit_frame(reader, frame_out);
		*status_out = SPARK_STATUS_OK;
	}
	return ready;
}

static SparkStatus tap_advance_once(
	SparkTapStreamReader *reader, SparkTapStreamReaderFrame *frame_out, uint32_t *keep_going)
{
	*keep_going = 0u;
	if ( reader->fd == TAP_READER_CLOSED || reader->phase == TAP_READER_PHASE_IDLE ) {
		return reader->file != 0u ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_PENDING;
	}
	if ( reader->deadline_ns != 0u && SparkMonotonicNs() > reader->deadline_ns ) {
		tap_refuse_stream(reader, "the stream stalled inside a hello or frame");
		return SPARK_STATUS_PENDING;
	}
	SparkStatus done_status = SPARK_STATUS_PENDING;
	const int32_t ready = tap_step_phase(reader, frame_out, &done_status);
	if ( done_status != SPARK_STATUS_PENDING ) {
		return done_status;
	}
	if ( ready == 0 ) {
		return SPARK_STATUS_PENDING;
	}
	if ( ready > 0 ) {
		*keep_going = 1u;
		return SPARK_STATUS_PENDING;
	}
	if ( reader->file != 0u ) {
		reader->phase = TAP_READER_PHASE_IDLE;
		return SPARK_STATUS_NOT_FOUND;
	}
	tap_close_connection(reader);
	tap_accept_client(reader);
	if ( reader->fd != TAP_READER_CLOSED ) {
		*keep_going = 1u;
	}
	return SPARK_STATUS_PENDING;
}

SparkStatus SparkTapStreamReaderAdvance(SparkTapStreamReader *reader, SparkTapStreamReaderFrame *frame_out)
{
	if ( reader == 0 || frame_out == 0 ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( reader->file == 0u ) {
		if ( tap_can_accept(reader) != 0 ) {
			tap_accept_client(reader);
		} else {
			tap_drop_stray(reader);
		}
	}
	for ( ;; ) {
		uint32_t keep_going = 0u;
		const SparkStatus status = tap_advance_once(reader, frame_out, &keep_going);
		if ( keep_going == 0u ) {
			return status;
		}
	}
}

void SparkTapReaderStats(const SparkTapStreamReader *reader, SparkTapStreamReaderStats *stats_out)
{
	if ( stats_out == 0 ) {
		return;
	}
	memset(stats_out, 0, sizeof(*stats_out));
	if ( reader != 0 ) {
		*stats_out = reader->stats;
	}
}

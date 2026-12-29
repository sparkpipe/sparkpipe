#include "weight_stream_link.h"

uint32_t SparkWeightStreamRotationSource(uint32_t rank, uint32_t ranks, uint32_t step)
{
	return ranks == 0u ? 0u : (2u * (rank / 2u) + step % ranks) % ranks;
}

static uint32_t ws_config_valid(const SparkWeightStreamConfig *cfg)
{
	if (cfg == 0 || cfg->ranks < 2u || cfg->ranks > SPARK_WEIGHT_STREAM_MAX_RANKS) {
		return 0u;
	}
	if (cfg->rank >= cfg->ranks || cfg->chunk_bytes == 0u || cfg->depth == 0u) {
		return 0u;
	}
	if (cfg->fabric_device == 0 || cfg->region == 0 || cfg->region_bytes == 0u) {
		return 0u;
	}
	if (cfg->gather == 0 || cfg->traffic_class > 255u) {
		return 0u;
	}
	return (cfg->pair_device != 0 && (cfg->ranks % 2u) != 0u) ? 0u : 1u;
}

static SparkStatus ws_open_both_links(SparkWeightStream *stream)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	WsLinkOpenSpec fspec = {cfg->fabric_device, cfg->region, cfg->region_bytes, cfg->fabric_gid_index};
	uint32_t fabric_up = 0u, pair_up = 0u;
	SparkStatus st = ws_open_link(&stream->links[WEIGHT_STREAM_FABRIC], &fspec, &fabric_up);
	if (st == SPARK_STATUS_OK && cfg->pair_device != 0) {
		WsLinkOpenSpec pspec = {cfg->pair_device, cfg->region, cfg->region_bytes, cfg->pair_gid_index};
		st = ws_open_link(&stream->links[WEIGHT_STREAM_PAIR], &pspec, &pair_up);
	}
	stream->links_up = (fabric_up << WEIGHT_STREAM_FABRIC) | (pair_up << WEIGHT_STREAM_PAIR);
	if (st == SPARK_STATUS_OK && stream->links_up == 0u) {
		return ws_no_link(cfg);
	}
	return st;
}

static SparkStatus ws_build_peer_qps(
	SparkWeightStream *stream,
	uint32_t peer,
	SparkWeightStreamEndpoint mine[WEIGHT_STREAM_ROW])
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t link;
	for (link = 0u; link < 2u; link++) {
		uint32_t base = link == WEIGHT_STREAM_PAIR ? SPARK_WEIGHT_STREAM_MAX_RANKS : 0u;
		if (((stream->links_up >> link) & 1u) != 0u) {
			SparkStatus st = ws_create_qp(
				&stream->links[link], peer, cfg->depth, cfg->region, &mine[base + peer]);
			if (st != SPARK_STATUS_OK) {
				return st;
			}
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ws_build_all_qps(
	SparkWeightStream *stream, SparkWeightStreamEndpoint mine[WEIGHT_STREAM_ROW])
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t peer;
	memset(mine, 0, sizeof(SparkWeightStreamEndpoint) * WEIGHT_STREAM_ROW);
	for (peer = 0u; peer < cfg->ranks; peer++) {
		if (peer != cfg->rank) {
			SparkStatus st = ws_build_peer_qps(stream, peer, mine);
			if (st != SPARK_STATUS_OK) {
				return st;
			}
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ws_connect_all_peers(SparkWeightStream *stream)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t peer;
	for (peer = 0u; peer < cfg->ranks; peer++) {
		uint32_t link, gid_idx;
		SparkStatus st;
		if (peer == cfg->rank) {
			continue;
		}
		link = ws_link_of(stream, peer);
		gid_idx = link == WEIGHT_STREAM_PAIR ? cfg->pair_gid_index : cfg->fabric_gid_index;
		st = ws_connect_qp(
			stream->links[link].qps[peer], ws_endpoint_of(stream, peer), gid_idx, cfg->traffic_class);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightStreamOpen(
	const SparkWeightStreamConfig *config, SparkWeightStream **stream_out)
{
	SparkWeightStream *stream;
	SparkWeightStreamEndpoint mine[WEIGHT_STREAM_ROW];
	SparkStatus status;
	if (stream_out != 0) {
		*stream_out = 0;
	}
	if (stream_out == 0 || ws_config_valid(config) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	stream = ws_arena_init();
	if (stream == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	stream->config = *config;
	status = ws_open_both_links(stream);
	if (status == SPARK_STATUS_OK) {
		status = ws_build_all_qps(stream, mine);
	}
	if (status == SPARK_STATUS_OK) {
		status = config->gather(config->gather_context, mine, stream->table, sizeof(mine));
	}
	if (status == SPARK_STATUS_OK) {
		status = ws_choose_links(stream);
	}
	if (status == SPARK_STATUS_OK) {
		status = ws_connect_all_peers(stream);
	}
	if (status != SPARK_STATUS_OK) {
		ws_close_all(stream);
		return status;
	}
	*stream_out = stream;
	return SPARK_STATUS_OK;
}

void SparkWeightStreamClose(SparkWeightStream *stream)
{
	if (stream != 0) {
		ws_close_all(stream);
	}
}

static uint32_t ws_signal_stride(uint32_t depth)
{
	uint32_t half = depth / 2u;
	if (half == 0u) {
		return 1u;
	}
	return half > WEIGHT_STREAM_SIGNAL_STRIDE ? WEIGHT_STREAM_SIGNAL_STRIDE : half;
}

static uint32_t ws_write_bounds_ok(const SparkWeightStream *stream, const WsWriteReq *w)
{
	uint64_t cap = stream->config.region_bytes;
	if (w->peer >= stream->config.ranks || w->length == 0u || w->length > UINT32_MAX) {
		return 0u;
	}
	if (w->length > cap || w->local_offset > cap - w->length) {
		return 0u;
	}
	return w->remote_offset <= cap - w->length ? 1u : 0u;
}

static SparkStatus ws_post_write(SparkWeightStream *stream, const WsWriteReq *w)
{
	WeightStreamLink *link;
	const SparkWeightStreamEndpoint *remote;
	struct ibv_sge scatter;
	struct ibv_send_wr request, *bad;
	if (ws_write_bounds_ok(stream, w) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	link = &stream->links[ws_link_of(stream, w->peer)];
	remote = ws_endpoint_of(stream, w->peer);
	memset(&scatter, 0, sizeof(scatter));
	scatter.addr = (uint64_t)(uintptr_t)(stream->config.region + w->local_offset);
	scatter.length = (uint32_t)w->length;
	scatter.lkey = link->mr->lkey;
	memset(&request, 0, sizeof(request));
	request.wr_id = ((uint64_t)w->retire << WEIGHT_STREAM_RETIRE_SHIFT) | (uint64_t)w->peer;
	request.sg_list = &scatter;
	request.num_sge = 1;
	request.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
	request.send_flags = (w->signaled != 0u ? IBV_SEND_SIGNALED : 0) |
		(w->length <= WEIGHT_STREAM_INLINE_BYTES ? IBV_SEND_INLINE : 0);
	request.imm_data = htonl(w->immediate);
	request.wr.rdma.remote_addr = remote->address + w->remote_offset;
	request.wr.rdma.rkey = remote->rkey;
	if (ibv_post_send(link->qps[w->peer], &request, &bad) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	link->outstanding[w->peer]++;
	return SPARK_STATUS_OK;
}

#define WeightStreamWrite(st, peer, lo, ro, len, imm, sig, ret) \
	ws_post_write((st), &(const WsWriteReq){0, (lo), (ro), (len), (peer), (imm), (sig), (ret)})

static SparkStatus ws_poll_link(
	SparkWeightStream *stream, WeightStreamCall *call, uint32_t link_index);

static SparkStatus ws_wait_send_slot(
	SparkWeightStream *stream, WeightStreamCall *call, uint32_t link_idx, uint32_t peer)
{
	WeightStreamLink *link = &stream->links[link_idx];
	uint64_t wait_start;
	uint32_t polls = 0u;
	if (link->outstanding[peer] < stream->config.depth) {
		return SPARK_STATUS_OK;
	}
	wait_start = SparkMonotonicNs();
	while (link->outstanding[peer] >= stream->config.depth) {
		SparkStatus st = ws_poll_link(stream, call, link_idx);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		if ((++polls & 63u) == 0u &&
			SparkMonotonicNs() - wait_start > SPARK_WEIGHT_STREAM_TIMEOUT_NS) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ws_send_ready(
	SparkWeightStream *stream, WeightStreamCall *call, uint32_t peer, uint32_t tag)
{
	uint32_t link_idx = ws_link_of(stream, peer);
	WeightStreamLink *link = &stream->links[link_idx];
	const SparkWeightStreamEndpoint *remote = ws_endpoint_of(stream, peer);
	struct ibv_send_wr request, *bad;
	SparkStatus st = ws_wait_send_slot(stream, call, link_idx, peer);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	memset(&request, 0, sizeof(request));
	request.wr_id = WEIGHT_STREAM_READY_WR | peer;
	request.num_sge = 0;
	request.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
	request.send_flags = IBV_SEND_SIGNALED;
	request.imm_data = htonl(ws_immediate(tag, stream->config.rank, 1u, WEIGHT_STREAM_READY_CHUNK));
	request.wr.rdma.remote_addr = remote->address;
	request.wr.rdma.rkey = remote->rkey;
	if (ibv_post_send(link->qps[peer], &request, &bad) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	link->outstanding[peer]++;
	return SPARK_STATUS_OK;
}

static SparkStatus ws_stash_early(
	SparkWeightStream *stream, const WeightStreamArrival *item)
{
	if (stream->early_count >= WEIGHT_STREAM_EARLY_CAP) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	stream->early[stream->early_count++] = *item;
	return SPARK_STATUS_OK;
}

static uint32_t ws_arrival_matches(
	const WeightStreamCall *call, const WeightStreamArrival *item)
{
	if (item->imm_tag != (call->tag & WEIGHT_STREAM_IMM_TAG_MASK)) {
		return 0u;
	}
	if (item->is_ready != 0u) {
		return ((call->ready[item->link] >> item->peer) & 1u) == 0u ? 1u : 0u;
	}
	return call->peer_got[item->link][item->peer] < call->peer_exp[item->link][item->peer] ? 1u : 0u;
}

static void ws_record_arrival(WeightStreamCall *call, const WeightStreamArrival *item)
{
	if (item->is_ready != 0u) {
		call->ready[item->link] |= 1u << item->peer;
		return;
	}
	call->peer_got[item->link][item->peer]++;
	call->got[item->link]++;
}

static SparkStatus ws_drain_early(SparkWeightStream *stream, WeightStreamCall *call)
{
	uint32_t idx, kept = 0u;
	for (idx = 0u; idx < stream->early_count; idx++) {
		WeightStreamArrival item = stream->early[idx];
		if (stream->call_epoch > WEIGHT_STREAM_EARLY_CAP &&
				item.epoch < stream->call_epoch - WEIGHT_STREAM_EARLY_CAP) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		if (ws_arrival_matches(call, &item) != 0u) {
			ws_record_arrival(call, &item);
		} else {
			stream->early[kept++] = item;
		}
	}
	stream->early_count = kept;
	return SPARK_STATUS_OK;
}

static SparkStatus ws_handle_wc(
	SparkWeightStream *stream,
	WeightStreamCall *call,
	uint32_t link_idx,
	const struct ibv_wc *wc,
	uint32_t repost[SPARK_WEIGHT_STREAM_MAX_RANKS])
{
	WeightStreamLink *link = &stream->links[link_idx];
	WeightStreamArrival item;
	uint32_t peer, imm;
	if (wc->status != IBV_WC_SUCCESS) {
		const char *lname = link_idx == WEIGHT_STREAM_PAIR ? "pair" : "fabric";
		fprintf(stderr, "weight_stream: rank %u %s completion failed: %s (vendor 0x%x)\n",
			stream->config.rank, lname, ibv_wc_status_str(wc->status), wc->vendor_err);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (wc->opcode != IBV_WC_RECV_RDMA_WITH_IMM) {
		uint32_t retire = (uint32_t)(wc->wr_id >> WEIGHT_STREAM_RETIRE_SHIFT);
		uint32_t drop = retire != 0u ? retire : 1u;
		link->outstanding[(uint32_t)wc->wr_id] -= drop;
		if ((wc->wr_id & WEIGHT_STREAM_READY_WR) == 0u) {
			call->done[link_idx] += drop;
		}
		return SPARK_STATUS_OK;
	}
	peer = ws_find_peer(link, wc->qp_num, stream->config.ranks);
	if (peer >= stream->config.ranks) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	repost[peer]++;
	imm = ntohl(wc->imm_data);
	item.epoch = stream->call_epoch;
	item.imm_tag = ws_imm_tag(imm);
	item.link = (uint8_t)link_idx;
	item.peer = (uint8_t)peer;
	item.is_ready = (uint8_t)ws_imm_is_ready(imm);
	item.reserved = 0u;
	if (ws_arrival_matches(call, &item) != 0u) {
		ws_record_arrival(call, &item);
		return SPARK_STATUS_OK;
	}
	return ws_stash_early(stream, &item);
}

static SparkStatus ws_repost_link_qps(
	WeightStreamLink *link, uint32_t ranks, const uint32_t repost[SPARK_WEIGHT_STREAM_MAX_RANKS])
{
	SparkStatus first_err = SPARK_STATUS_OK;
	for (uint32_t peer = 0u; peer < ranks; peer++) {
		if (repost[peer] != 0u) {
			SparkStatus st = ws_post_receives(link->qps[peer], repost[peer]);
			if (st != SPARK_STATUS_OK && first_err == SPARK_STATUS_OK) {
				first_err = st;
			}
		}
	}
	return first_err;
}

static SparkStatus ws_poll_link(
	SparkWeightStream *stream, WeightStreamCall *call, uint32_t link_idx)
{
	WeightStreamLink *link = &stream->links[link_idx];
	struct ibv_wc done[WEIGHT_STREAM_POLL];
	uint32_t repost[SPARK_WEIGHT_STREAM_MAX_RANKS];
	SparkStatus first_err = SPARK_STATUS_OK, post_err;
	int32_t count = ibv_poll_cq(link->cq, WEIGHT_STREAM_POLL, done);
	if (count < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (count == 0) {
		return SPARK_STATUS_OK;
	}
	memset(repost, 0, sizeof(repost));
	for (int32_t item = 0; item < count; item++) {
		SparkStatus st = ws_handle_wc(stream, call, link_idx, &done[item], repost);
		if (st != SPARK_STATUS_OK && first_err == SPARK_STATUS_OK) {
			first_err = st;
		}
	}
	post_err = ws_repost_link_qps(link, stream->config.ranks, repost);
	return first_err != SPARK_STATUS_OK ? first_err : post_err;
}

static SparkStatus ws_call_begin(
	SparkWeightStream *stream, WeightStreamCall *call, uint32_t tag)
{
	if (stream->broken != 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	stream->call_epoch++;
	call->tag = tag;
	return ws_drain_early(stream, call);
}

static SparkStatus ws_mark_broken(SparkWeightStream *stream, SparkStatus status)
{
	stream->broken = 1u;
	return status;
}

static uint64_t ws_chunk_length(uint64_t total, uint32_t chunk_bytes, uint32_t chunk)
{
	uint64_t start = (uint64_t)chunk * chunk_bytes;
	return total - start < chunk_bytes ? total - start : chunk_bytes;
}

static SparkStatus ws_poll_all(SparkWeightStream *stream, WeightStreamCall *call)
{
	SparkStatus st = SPARK_STATUS_OK;
	if ((stream->links_up & (1u << WEIGHT_STREAM_FABRIC)) != 0u) {
		st = ws_poll_link(stream, call, WEIGHT_STREAM_FABRIC);
	}
	if (st == SPARK_STATUS_OK && (stream->links_up & (1u << WEIGHT_STREAM_PAIR)) != 0u) {
		st = ws_poll_link(stream, call, WEIGHT_STREAM_PAIR);
	}
	return st;
}

static uint32_t ws_schedule_peer(uint32_t rank, uint32_t ranks, uint32_t step)
{
	return (ranks & (ranks - 1u)) == 0u ? (rank ^ step) : ((rank + step) % ranks);
}

static uint32_t ws_counts_pending(
	const WeightStreamCall *call, const uint32_t exp_done[2], const uint32_t exp_got[2])
{
	if (call->done[0] < exp_done[0] || call->done[1] < exp_done[1]) {
		return 1u;
	}
	return (call->got[0] < exp_got[0] || call->got[1] < exp_got[1]) ? 1u : 0u;
}

static SparkStatus ws_pump_peers_once(
	SparkWeightStream *stream, WsPeerState *ps, uint32_t *moved_out)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t step, moved = 0u;
	for (step = 1u; step < cfg->ranks; step++) {
		uint32_t peer = ws_schedule_peer(cfg->rank, cfg->ranks, step);
		uint32_t link = ws_link_of(stream, peer);
		uint32_t chunk = ps->next_chunk[peer];
		uint32_t sig, ret;
		uint64_t loff, roff, clen;
		SparkStatus st;
		if (chunk >= ps->chunks || (ps->call.ready[link] & (1u << peer)) == 0u) {
			continue;
		}
		if (stream->links[link].outstanding[peer] >= cfg->depth) {
			continue;
		}
		sig = (ps->unsignaled[peer] + 1u >= ps->stride) || (chunk + 1u == ps->chunks);
		ret = sig * ps->unsignaled[peer] + 1u;
		loff = ps->req->send_offset + (uint64_t)peer * ps->req->send_pitch +
			(uint64_t)chunk * cfg->chunk_bytes;
		roff = ps->req->landing_offset + (uint64_t)cfg->rank * ps->req->bytes +
			(uint64_t)chunk * cfg->chunk_bytes;
		clen = ws_chunk_length(ps->req->bytes, cfg->chunk_bytes, chunk);
		st = WeightStreamWrite(
			stream, peer, loff, roff, clen,
			ws_immediate(ps->req->tag, cfg->rank, 0u, chunk), sig, ret);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		ps->unsignaled[peer] = (1u - sig) * (ps->unsignaled[peer] + 1u);
		ps->next_chunk[peer]++;
		moved++;
	}
	*moved_out = moved;
	return SPARK_STATUS_OK;
}

static SparkStatus ws_init_peer_transfer(
	SparkWeightStream *stream, const SparkWeightStreamXchg *req, WsPeerState *ps)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint64_t mine, self_land;
	uint32_t peer, step;
	SparkStatus st;
	memset(ps, 0, sizeof(*ps));
	ps->req = req;
	ps->chunks = (uint32_t)((req->bytes + cfg->chunk_bytes - 1u) / cfg->chunk_bytes);
	ps->stride = ws_signal_stride(cfg->depth);
	for (peer = 0u; peer < cfg->ranks; peer++) {
		if (peer != cfg->rank) {
			uint32_t link = ws_link_of(stream, peer);
			ps->expected[link] += ps->chunks;
			ps->call.peer_exp[link][peer] = ps->chunks;
		}
	}
	st = ws_call_begin(stream, &ps->call, req->tag);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	mine = req->send_offset + (uint64_t)cfg->rank * req->send_pitch;
	self_land = req->landing_offset + (uint64_t)cfg->rank * req->bytes;
	if (mine != self_land) {
		memmove(cfg->region + self_land, cfg->region + mine, req->bytes);
	}
	for (step = 1u; step < cfg->ranks; step++) {
		st = ws_send_ready(
			stream, &ps->call, ws_schedule_peer(cfg->rank, cfg->ranks, step), req->tag);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ws_drain_peer_pumps(SparkWeightStream *stream, WsPeerState *ps)
{
	uint32_t moved = 1u;
	while (moved != 0u) {
		SparkStatus st = ws_pump_peers_once(stream, ps, &moved);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return ws_poll_all(stream, &ps->call);
}

static SparkStatus ws_every_peer(
	SparkWeightStream *stream, const SparkWeightStreamXchg *req)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	WsPeerState ps;
	uint64_t start;
	uint32_t polls = 0u;
	SparkStatus st = ws_init_peer_transfer(stream, req, &ps);
	if (st != SPARK_STATUS_OK) {
		return ws_mark_broken(stream, st);
	}
	start = SparkMonotonicNs();
	while (ws_counts_pending(&ps.call, ps.expected, ps.expected) != 0u) {
		st = ws_drain_peer_pumps(stream, &ps);
		if (st != SPARK_STATUS_OK) {
			return ws_mark_broken(stream, st);
		}
		if ((++polls & 63u) == 0u &&
			SparkMonotonicNs() - start > SPARK_WEIGHT_STREAM_TIMEOUT_NS) {
			fprintf(stderr,
				"weight_stream: rank %u transfer tag %u stalled: done %u/%u + %u/%u "
				"got %u/%u + %u/%u ready 0x%x + 0x%x\n",
				cfg->rank, req->tag, ps.call.done[0], ps.expected[0], ps.call.done[1],
				ps.expected[1], ps.call.got[0], ps.expected[0], ps.call.got[1],
				ps.expected[1], ps.call.ready[0], ps.call.ready[1]);
			return ws_mark_broken(stream, SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t ws_common_xchg_valid(
	const SparkWeightStreamConfig *cfg, uint64_t send_off, uint64_t bytes, uint64_t land_off)
{
	if (cfg == 0 || cfg->ranks == 0u) {
		return 0u;
	}
	if (cfg->chunk_bytes == 0u || bytes == 0u) {
		return 0u;
	}
	if (bytes > cfg->region_bytes || send_off > cfg->region_bytes - bytes) {
		return 0u;
	}
	if (land_off > cfg->region_bytes || bytes > (cfg->region_bytes - land_off) / cfg->ranks) {
		return 0u;
	}
	return (bytes - 1u) / cfg->chunk_bytes < WEIGHT_STREAM_MAX_CHUNKS - 1u ? 1u : 0u;
}

SparkStatus SparkWeightStreamBroadcast(
	SparkWeightStream *stream,
	uint64_t source_offset,
	uint64_t bytes,
	uint64_t landing_offset,
	uint32_t tag)
{
	const SparkWeightStreamConfig *cfg = stream != 0 ? &stream->config : 0;
	SparkWeightStreamXchg req = {0, source_offset, 0u, bytes, landing_offset, tag};
	if (ws_common_xchg_valid(cfg, source_offset, bytes, landing_offset) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return ws_every_peer(stream, &req);
}

SparkStatus SparkWeightStreamExchangeReq(
	SparkWeightStream *stream, const SparkWeightStreamXchg *req)
{
	const SparkWeightStreamConfig *cfg = stream != 0 ? &stream->config : 0;
	if (req == 0 || ws_common_xchg_valid(cfg, req->send_offset, req->bytes, req->landing_offset) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (req->send_pitch < req->bytes) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cfg->ranks > 1u &&
		req->send_pitch > (cfg->region_bytes - req->send_offset - req->bytes) / (cfg->ranks - 1u)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return ws_every_peer(stream, req);
}

static uint32_t ws_rotate_pair(uint32_t rank, uint32_t ranks, uint32_t k, uint32_t *holds_own)
{
	uint32_t base;
	*holds_own = (rank & 1u) == (k & 1u) ? 1u : 0u;
	base = *holds_own != 0u ? rank : (rank ^ 1u);
	return ((base + ranks - k) % ranks) / 2u;
}

static uint32_t ws_all_ready(
	const WeightStreamCall *call,
	const SparkWeightStream *stream,
	const uint32_t *targets,
	uint32_t count)
{
	for (uint32_t idx = 0u; idx < count; idx++) {
		uint32_t link = ws_link_of(stream, targets[idx]);
		if ((call->ready[link] & (1u << targets[idx])) == 0u) {
			return 0u;
		}
	}
	return 1u;
}

static uint32_t ws_all_sent(const uint32_t *sent, uint32_t count, uint32_t per_half)
{
	for (uint32_t idx = 0u; idx < count; idx++) {
		if (sent[idx] < per_half) {
			return 0u;
		}
	}
	return 1u;
}

static uint32_t ws_rotate_args_valid(
	const SparkWeightStreamConfig *cfg,
	const SparkWeightStreamRot *req,
	const SparkWeightStreamBlock *block)
{
	uint64_t cap;
	if (cfg == 0 || req == 0 || block == 0) {
		return 0u;
	}
	if (cfg->ranks < 2u || (cfg->ranks % 2u) != 0u) {
		return 0u;
	}
	if (cfg->chunk_bytes == 0u || req->bytes == 0u || (req->bytes % 2u) != 0u) {
		return 0u;
	}
	cap = cfg->region_bytes;
	if (req->bytes > cap || req->own_offset > cap - req->bytes ||
		req->partner_offset > cap - req->bytes) {
		return 0u;
	}
	if (req->landing_offset > cap - req->bytes ||
		req->pair_landing_offset > cap - req->bytes) {
		return 0u;
	}
	return ((req->bytes / 2u) - 1u) / cfg->chunk_bytes < WEIGHT_STREAM_MAX_CHUNKS - 1u ? 1u : 0u;
}

static void ws_fill_rotate_peers(
	const SparkWeightStream *stream, WsRotPlan *p, uint32_t target_pair, uint32_t holds_own)
{
	uint32_t rank = stream->config.rank;
	uint32_t partner = ws_partner(stream);
	uint32_t idx;
	if (target_pair != rank / 2u) {
		p->targets[p->target_count++] = 2u * target_pair;
		p->targets[p->target_count++] = 2u * target_pair + 1u;
	} else if (holds_own != 0u) {
		p->targets[p->target_count++] = partner;
	}
	if (p->source == partner) {
		p->writers[p->writer_count++] = partner;
	} else if (p->source != rank) {
		p->writers[p->writer_count++] = p->source;
		p->writers[p->writer_count++] = p->source ^ 1u;
	}
	for (idx = 0u; idx < p->target_count; idx++) {
		p->expect_done[ws_link_of(stream, p->targets[idx])] += p->per_half;
	}
	for (idx = 0u; idx < p->writer_count; idx++) {
		uint32_t wpeer = p->writers[idx];
		uint32_t wlink = ws_link_of(stream, wpeer);
		p->expect_got[wlink] += p->per_half;
		p->call.peer_exp[wlink][wpeer] += p->per_half;
	}
}

static SparkStatus ws_init_rotate_plan(
	SparkWeightStream *stream, const SparkWeightStreamRot *req, WsRotPlan *p)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t k = req->step % cfg->ranks;
	uint32_t holds_own = 0u, target_pair, idx;
	SparkStatus st;
	memset(p, 0, sizeof(*p));
	p->req = req;
	p->stride = ws_signal_stride(cfg->depth);
	p->source = SparkWeightStreamRotationSource(cfg->rank, cfg->ranks, req->step);
	p->half = req->bytes / 2u;
	p->per_half = (uint32_t)((p->half - 1u) / cfg->chunk_bytes + 1u);
	target_pair = ws_rotate_pair(cfg->rank, cfg->ranks, k, &holds_own);
	p->send_half = holds_own != 0u ? 0u : 1u;
	p->send_base = p->send_half == 0u ? req->own_offset : req->partner_offset + p->half;
	ws_fill_rotate_peers(stream, p, target_pair, holds_own);
	st = ws_call_begin(stream, &p->call, req->tag);
	for (idx = 0u; idx < p->writer_count && st == SPARK_STATUS_OK; idx++) {
		st = ws_send_ready(stream, &p->call, p->writers[idx], req->tag);
	}
	return st;
}

static SparkStatus ws_pump_rotate_once(
	SparkWeightStream *stream, WsRotPlan *p, uint32_t *moved_out)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t partner = ws_partner(stream);
	uint32_t idx, moved = 0u;
	for (idx = 0u; idx < p->target_count; idx++) {
		uint32_t tgt = p->targets[idx];
		uint32_t link = ws_link_of(stream, tgt);
		uint32_t chunk = p->sent[idx], sig, ret;
		uint64_t lbase, loff, roff, clen;
		SparkStatus st;
		if (chunk >= p->per_half || (p->call.ready[link] & (1u << tgt)) == 0u) {
			continue;
		}
		if (stream->links[link].outstanding[tgt] >= cfg->depth) {
			continue;
		}
		sig = (p->unsignaled[idx] + 1u >= p->stride) || (chunk + 1u == p->per_half);
		ret = sig * p->unsignaled[idx] + 1u;
		lbase = tgt == partner ? p->req->pair_landing_offset : p->req->landing_offset;
		loff = p->send_base + (uint64_t)chunk * cfg->chunk_bytes;
		roff = lbase + (uint64_t)p->send_half * p->half + (uint64_t)chunk * cfg->chunk_bytes;
		clen = ws_chunk_length(p->half, cfg->chunk_bytes, chunk);
		st = WeightStreamWrite(
			stream, tgt, loff, roff, clen,
			ws_immediate(p->req->tag, cfg->rank, p->send_half, chunk), sig, ret);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		p->unsignaled[idx] = (1u - sig) * (p->unsignaled[idx] + 1u);
		p->sent[idx]++;
		moved++;
	}
	*moved_out = moved;
	return SPARK_STATUS_OK;
}

static SparkStatus ws_step_rotate_loop(
	SparkWeightStream *stream, WsRotPlan *p, uint64_t start, SparkWeightStreamBlock *block)
{
	uint32_t moved = 1u;
	while (moved != 0u) {
		SparkStatus st = ws_pump_rotate_once(stream, p, &moved);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	if (block->ready_ns == 0u &&
		ws_all_ready(&p->call, stream, p->targets, p->target_count) != 0u) {
		block->ready_ns = SparkMonotonicNs() - start;
	}
	if (block->posted_ns == 0u && ws_all_sent(p->sent, p->target_count, p->per_half) != 0u) {
		block->posted_ns = SparkMonotonicNs() - start;
	}
	return ws_poll_all(stream, &p->call);
}

static void ws_finish_rotate_block(
	const SparkWeightStream *stream,
	const WsRotPlan *p,
	uint64_t start,
	SparkWeightStreamBlock *block)
{
	uint32_t rank = stream->config.rank;
	uint32_t partner = ws_partner(stream);
	block->source = p->source;
	block->reserved0 = 0u;
	block->total_ns = SparkMonotonicNs() - start;
	if (p->source == rank) {
		block->half_offset[0] = p->req->own_offset;
		block->half_offset[1] = p->req->own_offset + p->half;
	} else if (p->source == partner) {
		block->half_offset[0] = p->req->pair_landing_offset;
		block->half_offset[1] = p->req->partner_offset + p->half;
	} else {
		block->half_offset[0] = p->req->landing_offset;
		block->half_offset[1] = p->req->landing_offset + p->half;
	}
}

SparkStatus SparkWeightStreamRotateReq(
	SparkWeightStream *stream,
	const SparkWeightStreamRot *req,
	SparkWeightStreamBlock *block)
{
	const SparkWeightStreamConfig *cfg = stream != 0 ? &stream->config : 0;
	WsRotPlan p;
	uint64_t start;
	uint32_t polls = 0u;
	SparkStatus st;
	if (ws_rotate_args_valid(cfg, req, block) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = ws_init_rotate_plan(stream, req, &p);
	if (st != SPARK_STATUS_OK) {
		return ws_mark_broken(stream, st);
	}
	start = SparkMonotonicNs();
	block->ready_ns = 0u;
	block->posted_ns = 0u;
	while (ws_counts_pending(&p.call, p.expect_done, p.expect_got) != 0u) {
		st = ws_step_rotate_loop(stream, &p, start, block);
		if (st != SPARK_STATUS_OK) {
			return ws_mark_broken(stream, st);
		}
		if ((++polls & 63u) == 0u &&
			SparkMonotonicNs() - start > SPARK_WEIGHT_STREAM_TIMEOUT_NS) {
			fprintf(stderr,
				"weight_stream: rank %u rotation step %u (block of rank %u) stalled: "
				"sent %u + %u done %u/%u + %u/%u got %u/%u + %u/%u ready 0x%x + 0x%x\n",
				cfg->rank, req->step, p.source, p.sent[0], p.sent[1],
				p.call.done[0], p.expect_done[0], p.call.done[1], p.expect_done[1],
				p.call.got[0], p.expect_got[0], p.call.got[1], p.expect_got[1],
				p.call.ready[0], p.call.ready[1]);
			return ws_mark_broken(stream, SPARK_STATUS_IO_ERROR);
		}
	}
	ws_finish_rotate_block(stream, &p, start, block);
	return SPARK_STATUS_OK;
}

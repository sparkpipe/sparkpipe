#ifndef MODEL_RESIDENT_CLIENT_HELPERS_H
#define MODEL_RESIDENT_CLIENT_HELPERS_H

static uint32_t smr_cli_bad_len(const SparkModelResidentClient *c, uint32_t n)
{
	if (c->input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) return 0u;
	if (n < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) return 1u;
	return n > c->input_capacity ? 1u : 0u;
}

static SparkStatus smr_cli_recv(SparkModelResidentClient *c, uint32_t *drained, uint32_t *done)
{
	uint32_t req;
	ssize_t got;
	if (*drained != 0u) {
		*done = 1u;
		return SPARK_STATUS_OK;
	}
	req = c->input_capacity - c->input_bytes;
	do {
		got = recv(c->fd, c->input + c->input_bytes, req, 0);
	} while (got < 0 && errno == EINTR);
	if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
		*done = 1u;
		return SPARK_STATUS_OK;
	}
	if (got <= 0) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkModelResidentArmQuickAck(c->fd);
	c->input_bytes += (uint32_t)got;
	*drained = (uint32_t)got < req ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus smr_cli_handle(SparkModelResidentClient *c, uint32_t n, uint32_t *drained)
{
	uint64_t epoch = c->input_epoch;
	SparkStatus st = SparkModelResidentClientProcessMessage(c, c->input, n);
	if (st != SPARK_STATUS_OK) {
		uint32_t k = (uint32_t)((const SparkModelResidentIpcHeader *)c->input)->kind;
		fprintf(stderr, "client message rejected rank=%u kind=%u status=%u\n",
			(uint32_t)c->rank_index, k, (uint32_t)st);
		SPARK_RETURN(st);
	}
	if (c->input_epoch != epoch) {
		if (c->connected == 0u) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		*drained = 0u;
		return SPARK_STATUS_OK;
	}
	c->input_bytes -= n;
	memmove(c->input, c->input + n, c->input_bytes);
	return SPARK_STATUS_OK;
}

#endif

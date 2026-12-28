#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_pack_window.h"

uint64_t SparkPackWindowRegionBytes(
    uint32_t ranks,
    uint32_t dense_buffers,
    uint64_t dense_capacity,
    uint32_t expert_slots,
    uint64_t expert_capacity)
{
    const uint64_t dc = (uint64_t)dense_buffers * ranks;
    const uint64_t ec = (uint64_t)expert_slots + 2u * SPARK_PACK_WINDOW_STAGES;
    if (dense_capacity != 0u && dc > UINT64_MAX / dense_capacity)
        return UINT64_MAX;
    if (expert_capacity != 0u && ec > (UINT64_MAX - dc * dense_capacity) / expert_capacity)
        return UINT64_MAX;
    return dc * dense_capacity + ec * expert_capacity;
}

static uint32_t SparkPackExpertConfigValid(const SparkPackWindowConfig *cfg)
{
    if (cfg->expert_slots == 0u)
        return cfg->expert_capacity == 0u ? 1u : 0u;
    if (cfg->expert_slots < 2u || cfg->expert_slots > SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS)
        return 0u;
    if (cfg->expert_capacity == 0u || (cfg->expert_capacity % 2u) != 0u)
        return 0u;
    return cfg->read_partner != 0 ? 1u : 0u;
}

static uint32_t SparkPackConfigValid(const SparkPackWindowConfig *cfg)
{
    uint64_t req;
    if (cfg == 0 || cfg->stream == 0 || cfg->region == 0)
        return 0u;
    if (cfg->ranks < 2u || cfg->rank >= cfg->ranks)
        return 0u;
    if (cfg->dense_buffers == 0u || cfg->dense_buffers > SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS)
        return 0u;
    if (cfg->dense_capacity == 0u || cfg->read_own == 0)
        return 0u;
    if (SparkPackExpertConfigValid(cfg) == 0u)
        return 0u;
    req = SparkPackWindowRegionBytes(
        cfg->ranks, cfg->dense_buffers, cfg->dense_capacity, cfg->expert_slots, cfg->expert_capacity);
    return (req != UINT64_MAX && cfg->region_bytes >= req) ? 1u : 0u;
}

SparkStatus SparkPackWindowInitialize(SparkPackWindow *window, const SparkPackWindowConfig *config)
{
    uint64_t cursor = 0u;
    if (window == 0 || SparkPackConfigValid(config) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(window, 0, sizeof(*window));
    window->config = *config;
    for (uint32_t buffer = 0u; buffer < config->dense_buffers; buffer++) {
        window->dense_base[buffer] = cursor;
        cursor += (uint64_t)config->ranks * config->dense_capacity;
    }
    for (uint32_t slot = 0u; slot < config->expert_slots; slot++) {
        window->expert_slot[slot] = cursor;
        cursor += config->expert_capacity;
    }
    for (uint32_t stage = 0u; stage < SPARK_PACK_WINDOW_STAGES; stage++) {
        window->stage_own[stage] = cursor;
        cursor += config->expert_capacity;
        window->stage_partner[stage] = cursor;
        cursor += config->expert_capacity;
    }
    window->own_staging = window->stage_own[0];
    window->partner_staging = window->stage_partner[0];
    return SPARK_STATUS_OK;
}

void SparkPackWindowMarkStage(SparkPackWindow *window, uint32_t stage, uint64_t layer_offset)
{
    if (window == 0 || stage >= SPARK_PACK_WINDOW_STAGES)
        return;
    window->stage_layer_offset[stage] = layer_offset;
    window->stage_valid[stage] = 1u;
    if (window->active_stage == stage) {
        window->staged_layer_offset = layer_offset;
        window->staged = 1u;
    }
}

void SparkPackWindowUseStage(SparkPackWindow *window, const SparkPackWindowLayer *layer, uint32_t stage)
{
    if (window == 0 || layer == 0 || stage >= SPARK_PACK_WINDOW_STAGES)
        return;
    window->active_stage = (uint8_t)stage;
    window->own_staging = window->stage_own[stage];
    window->partner_staging = window->stage_partner[stage];
    if (window->stage_valid[stage] != 0u &&
        window->stage_layer_offset[stage] == layer->experts.offset) {
        window->staged_layer_offset = layer->experts.offset;
        window->staged = 1u;
    } else {
        window->stage_valid[stage] = 0u;
        window->staged = 0u;
    }
}

uint64_t SparkPackWindowDenseBytes(const SparkPackWindowLayer *layer)
{
    uint64_t bytes = 0u;
    if (layer == 0)
        return 0u;
    for (uint32_t range = 0u;
         range < layer->dense_count && range < SPARK_PACK_WINDOW_MAX_DENSE_RANGES;
         range++) {
        if (layer->dense[range].bytes > UINT64_MAX - bytes)
            return UINT64_MAX;
        bytes += layer->dense[range].bytes;
    }
    return bytes;
}

static uint32_t SparkPackDenseArgsValid(
    const SparkPackWindow *window,
    const SparkPackWindowLayer *layer,
    uint32_t buffer,
    uint64_t bytes)
{
    if (window == 0 || layer == 0 || buffer >= window->config.dense_buffers)
        return 0u;
    if (layer->dense_count == 0u || layer->dense_count > SPARK_PACK_WINDOW_MAX_DENSE_RANGES)
        return 0u;
    return (bytes != 0u && bytes != UINT64_MAX && bytes <= window->config.dense_capacity) ? 1u : 0u;
}

SparkStatus SparkPackWindowDense(
    SparkPackWindow *window,
    const SparkPackWindowLayer *layer,
    uint32_t buffer,
    uint32_t tag,
    uint8_t **rank_base)
{
    const uint64_t bytes = SparkPackWindowDenseBytes(layer);
    uint64_t placed = 0u;
    uint64_t own;
    SparkStatus status;
    if (rank_base == 0 || SparkPackDenseArgsValid(window, layer, buffer, bytes) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    own = window->dense_base[buffer] + (uint64_t)window->config.rank * bytes;
    for (uint32_t range = 0u; range < layer->dense_count; range++) {
        status = window->config.read_own(
            window->config.own_context,
            layer->dense[range].offset,
            layer->dense[range].bytes,
            window->config.region + own + placed);
        if (status != SPARK_STATUS_OK)
            SPARK_RETURN(status);
        placed += layer->dense[range].bytes;
    }
    status = SparkWeightStreamBroadcast(window->config.stream, own, bytes, window->dense_base[buffer], tag);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    for (uint32_t rank = 0u; rank < window->config.ranks; rank++)
        rank_base[rank] = window->config.region + window->dense_base[buffer] + (uint64_t)rank * bytes;
    return SPARK_STATUS_OK;
}

static uint32_t SparkPackExpertArgsValid(
    const SparkPackWindow *window,
    const SparkPackWindowLayer *layer,
    uint32_t slot_index)
{
    if (window == 0 || layer == 0 || slot_index >= window->config.expert_slots)
        return 0u;
    if (layer->experts.bytes == 0u || (layer->experts.bytes % 2u) != 0u)
        return 0u;
    if (layer->experts.bytes > window->config.expert_capacity)
        return 0u;
    return layer->experts.offset <= UINT64_MAX - layer->experts.bytes ? 1u : 0u;
}

static SparkStatus SparkPackStageExperts(SparkPackWindow *window, const SparkPackWindowLayer *layer)
{
    const uint64_t half = layer->experts.bytes / 2u;
    SparkStatus status;
    if (window->staged != 0u && window->staged_layer_offset == layer->experts.offset)
        return SPARK_STATUS_OK;
    status = window->config.read_own(
        window->config.own_context, layer->experts.offset, half, window->config.region + window->own_staging);
    if (status == SPARK_STATUS_OK) {
        status = window->config.read_partner(
            window->config.partner_context,
            layer->experts.offset + half,
            half,
            window->config.region + window->partner_staging + half);
    }
    if (status != SPARK_STATUS_OK) {
        window->stage_valid[window->active_stage] = 0u;
        window->staged = 0u;
        SPARK_RETURN(status);
    }
    window->stage_layer_offset[window->active_stage] = layer->experts.offset;
    window->stage_valid[window->active_stage] = 1u;
    window->staged = 1u;
    window->staged_layer_offset = layer->experts.offset;
    return SPARK_STATUS_OK;
}

SparkStatus SparkPackWindowStep(
    SparkPackWindow *window,
    const SparkPackExpertStep *args,
    uint32_t *source,
    const uint8_t **block)
{
    SparkWeightStreamBlock arrived;
    SparkStatus status;
    if (args == 0 || source == 0 || block == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (SparkPackExpertArgsValid(window, args->layer, args->slot) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = SparkPackStageExperts(window, args->layer);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    status = SparkWeightStreamRotate(
        window->config.stream,
        args->step,
        window->own_staging,
        window->partner_staging,
        args->layer->experts.bytes,
        window->expert_slot[args->slot],
        window->partner_staging,
        args->tag,
        &arrived);
    if (status != SPARK_STATUS_OK)
        SPARK_RETURN(status);
    window->last_rotation = arrived;
    *source = arrived.source;
    *block = arrived.source == window->config.rank
        ? 0 : (window->config.region + arrived.half_offset[0]);
    return SPARK_STATUS_OK;
}

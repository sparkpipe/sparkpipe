typedef struct {
    SpRankWriter *w;
    const char *name;
    const float *vals;
    uint32_t rows;
    uint32_t cols;
} SpSliceSpec;

typedef struct {
    const char *dtype;
    uint32_t rows;
    uint32_t cols;
    const void *data;
    size_t bytes;
} SpBufDesc;

static uint32_t SpGroupEnd(uint32_t c0, uint32_t gsz, uint32_t cols) {
    uint32_t c1 = c0 + gsz;
    return c1 > cols ? cols : c1;
}

static float SpGroupAmax(const float *vals, size_t c0, size_t c1) {
    float amax = 0.0f;
    size_t c;
    for (c = c0; c < c1; ++c) {
        float a = fabsf(vals[c]);
        if (a > amax) {
            amax = a;
        }
    }
    return amax;
}

static void SpPackFp8Group(
    const float *row, uint8_t *dst, uint32_t c0, uint32_t c1, float inv) {
    uint32_t c;
    for (c = c0; c < c1; ++c) {
        dst[c] = SpF32ToFp8E4M3(row[c] * inv);
    }
}

static void SpPackFp4Group(
    const float *row, uint8_t *dst, uint32_t c0, uint32_t c1, float inv) {
    uint32_t c;
    for (c = c0; c < c1; ++c) {
        uint8_t nib = SpF32ToFp4E2M1(row[c] * inv);
        size_t dst_idx = (size_t)(c / 2u);
        if ((c & 1u) == 0u) {
            dst[dst_idx] |= nib;
        } else {
            dst[dst_idx] |= (uint8_t)(nib << 4u);
        }
    }
}

static void SpPackNvfpRow(
    const float *row, uint8_t *qrow, uint8_t *srow, uint32_t cols, float gscale) {
    uint32_t groups = (cols + SP_NVFP4_GROUP - 1u) / SP_NVFP4_GROUP;
    uint32_t g;
    for (g = 0u; g < groups; ++g) {
        uint32_t c0 = g * SP_NVFP4_GROUP;
        uint32_t c1 = SpGroupEnd(c0, SP_NVFP4_GROUP, cols);
        float amax = SpGroupAmax(row, c0, c1);
        float raw_s = amax > 0.0f ? (amax / (SP_FP4_E2M1_MAX * gscale)) : 1.0f;
        uint8_t fp8_s = SpF32ToFp8E4M3(raw_s);
        float eff_s = SpFp8E4M3ToF32(fp8_s) * gscale;
        srow[g] = fp8_s;
        SpPackFp4Group(row, qrow, c0, c1, eff_s > 0.0f ? (1.0f / eff_s) : 1.0f);
    }
}

static bool SpAppendQuantPair(
    const SpSliceSpec *spec,
    const SpBufDesc *qd,
    const SpBufDesc *sd,
    bool has_gscale,
    float gscale) {
    char scale_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t qshape[2] = { qd->rows, qd->cols };
    uint32_t sshape[2] = { sd->rows, sd->cols };
    snprintf(scale_name, sizeof(scale_name), "%s.scale", spec->name);
    return SpWriterAppendEntry(
               spec->w, spec->name, qd->dtype, qshape, 2u, qd->data, qd->bytes, has_gscale, gscale) &&
           SpWriterAppendEntry(
               spec->w, scale_name, sd->dtype, sshape, 2u, sd->data, sd->bytes, false, 0.0f);
}

static bool sp_alloc_pack_bf16(const SpSliceSpec *spec, bool is_2d) {
    uint32_t shape[2];
    uint32_t shape_count = is_2d ? 2u : 1u;
    size_t count = (size_t)spec->rows * spec->cols;
    uint16_t *out = (uint16_t *)malloc(count * sizeof(*out));
    size_t i;
    bool ok;

    if (out == 0) {
        return false;
    }
    shape[0] = is_2d ? spec->rows : spec->cols;
    shape[1] = spec->cols;
    for (i = 0u; i < count; ++i) {
        out[i] = SpF32ToBf16(spec->vals[i]);
    }
    ok = SpWriterAppendEntry(
        spec->w, spec->name, "bf16", shape, shape_count,
        out, count * sizeof(*out), false, 0.0f);
    free(out);
    return ok;
}

static bool sp_alloc_pack_fp8(const SpSliceSpec *spec) {
    uint32_t rows = spec->rows;
    uint32_t cols = spec->cols;
    uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
    size_t count = (size_t)rows * cols;
    size_t scount = (size_t)rows * groups;
    uint8_t *q = (uint8_t *)malloc(count);
    float *scales = (float *)malloc(scount * sizeof(*scales));
    SpBufDesc qd = { "fp8_e4m3", rows, cols, q, count };
    SpBufDesc sd = { "f32", rows, groups, scales, scount * sizeof(*scales) };
    uint32_t r;
    uint32_t g;
    bool ok;

    if (q == 0 || scales == 0) {
        free(q);
        free(scales);
        return false;
    }
    for (r = 0u; r < rows; ++r) {
        const float *row = spec->vals + (size_t)r * cols;
        uint8_t *qrow = q + (size_t)r * cols;
        for (g = 0u; g < groups; ++g) {
            uint32_t c0 = g * SP_FP8_E4M3_GROUP;
            uint32_t c1 = SpGroupEnd(c0, SP_FP8_E4M3_GROUP, cols);
            float amax = SpGroupAmax(row, c0, c1);
            float scale = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
            scales[(size_t)r * groups + g] = scale;
            SpPackFp8Group(row, qrow, c0, c1, 1.0f / scale);
        }
    }
    ok = SpAppendQuantPair(spec, &qd, &sd, false, 0.0f);
    free(q);
    free(scales);
    return ok;
}

static void SpPackMxRow(
    const float *row, uint8_t *qrow, uint8_t *srow, uint32_t cols, bool is_fp4) {
    uint32_t groups = (cols + SP_MX_GROUP - 1u) / SP_MX_GROUP;
    float qmax = is_fp4 ? SP_FP4_E2M1_MAX : SP_FP8_E4M3_MAX;
    uint32_t g;
    for (g = 0u; g < groups; ++g) {
        uint32_t c0 = g * SP_MX_GROUP;
        uint32_t c1 = SpGroupEnd(c0, SP_MX_GROUP, cols);
        float amax = SpGroupAmax(row, c0, c1);
        uint8_t ue = SpF32ToUe8m0(amax > 0.0f ? (amax / qmax) : 1.0f);
        float inv = 1.0f / SpUe8m0ToF32(ue);
        srow[g] = ue;
        if (is_fp4) {
            SpPackFp4Group(row, qrow, c0, c1, inv);
        } else {
            SpPackFp8Group(row, qrow, c0, c1, inv);
        }
    }
}

static bool sp_alloc_pack_mx(const SpSliceSpec *spec, bool is_fp4) {
    uint32_t rows = spec->rows;
    uint32_t cols = spec->cols;
    uint32_t qcols = is_fp4 ? ((cols + 1u) / 2u) : cols;
    uint32_t groups = (cols + SP_MX_GROUP - 1u) / SP_MX_GROUP;
    size_t qcount = (size_t)rows * qcols;
    size_t scount = (size_t)rows * groups;
    uint8_t *q = is_fp4 ? (uint8_t *)calloc(qcount, 1u) : (uint8_t *)malloc(qcount);
    uint8_t *scales = (uint8_t *)malloc(scount);
    SpBufDesc qd = { is_fp4 ? "mxfp4" : "mxfp8", rows, qcols, q, qcount };
    SpBufDesc sd = { "ue8m0", rows, groups, scales, scount };
    uint32_t r;
    bool ok;

    if (q == 0 || scales == 0) {
        free(q);
        free(scales);
        return false;
    }
    for (r = 0u; r < rows; ++r) {
        SpPackMxRow(
            spec->vals + (size_t)r * cols,
            q + (size_t)r * qcols,
            scales + (size_t)r * groups,
            cols,
            is_fp4);
    }
    ok = SpAppendQuantPair(spec, &qd, &sd, false, 0.0f);
    free(q);
    free(scales);
    return ok;
}

static bool sp_alloc_pack_nvfp4(const SpSliceSpec *spec) {
    uint32_t rows = spec->rows;
    uint32_t cols = spec->cols;
    uint32_t pcols = (cols + 1u) / 2u;
    uint32_t groups = (cols + SP_NVFP4_GROUP - 1u) / SP_NVFP4_GROUP;
    size_t pcount = (size_t)rows * pcols;
    size_t scount = (size_t)rows * groups;
    uint8_t *q = (uint8_t *)calloc(pcount, 1u);
    uint8_t *scales = (uint8_t *)malloc(scount);
    SpBufDesc qd = { "nvfp4", rows, pcols, q, pcount };
    SpBufDesc sd = { "fp8_e4m3", rows, groups, scales, scount };
    float gmax;
    float gscale;
    uint32_t r;
    bool ok;

    if (q == 0 || scales == 0) {
        free(q);
        free(scales);
        return false;
    }
    gmax = SpGroupAmax(spec->vals, 0u, (size_t)rows * cols);
    gscale = gmax > 0.0f ? (gmax / (SP_FP4_E2M1_MAX * SP_FP8_E4M3_MAX)) : 1.0f;
    for (r = 0u; r < rows; ++r) {
        SpPackNvfpRow(
            spec->vals + (size_t)r * cols,
            q + (size_t)r * pcols,
            scales + (size_t)r * groups,
            cols,
            gscale);
    }
    ok = SpAppendQuantPair(spec, &qd, &sd, true, gscale);
    free(q);
    free(scales);
    return ok;
}

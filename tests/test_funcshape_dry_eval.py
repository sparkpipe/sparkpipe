#!/usr/bin/env python3
"""Deterministic kLLM 8/9 Function-Shape DRY Wizard Benchmark & Referee Harness.

Evaluates two capabilities required for kLLM 9.0 Function-Shape DRY synthesis:
  1. Isomorphic Function-Shape Clone Detection (Precision / Recall / F1 across
     alpha-renamed, type-specialized, and constant-varied C11 clone clusters
     plus adversarial near-length non-clone negative controls).
  2. Automated DRY Refactoring Synthesis under a 5-gate formal referee:
       (a) Zero source comments (// or /* */ outside string/char literals)
       (b) Strict C11 compilation (-std=c11 -Wall -Wextra -Werror -Wpedantic -Wshadow)
       (c) Zero remaining function-shape clones (clone_pairs == 0 at MIN_TOKENS=40)
       (d) Simplicity & C-token discipline (<=450T/60L per fn, net token reduction)
       (e) Differential semantic equivalence (256 deterministic boundary + PRNG
           test vectors comparing baseline vs refactored outputs bit-for-bit).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_clone_dry as cd  # noqa: E402
import test_ctoken_limits as ct  # noqa: E402
import test_simplicity as simp  # noqa: E402

BENCH_MIN_TOKENS = 40


@dataclass(frozen=True)
class DryBenchCase:
    case_id: str
    expect_clone_pairs: int
    header_code: str
    baseline_c: str
    reference_dry_c: str
    harness_main_c: str


CORPUS: tuple[DryBenchCase, ...] = (
    DryBenchCase(
        case_id="pool_slot_take_4x",
        expect_clone_pairs=6,
        header_code="""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct BenchQueue { uint64_t id; uint32_t flags; uint32_t cap; } BenchQueue;
typedef struct BenchEvent { uint64_t id; uint64_t seq; uint32_t state; } BenchEvent;
typedef struct BenchLib   { uint64_t id; uint32_t refs; void *handle; } BenchLib;
typedef struct BenchProg  { uint64_t id; uint64_t qid; uint32_t ready; } BenchProg;

typedef struct BenchPools {
    BenchQueue queues[8];
    BenchEvent events[8];
    BenchLib libs[8];
    BenchProg progs[8];
} BenchPools;

BenchQueue *TakeQueue(BenchPools *p);
BenchEvent *TakeEvent(BenchPools *p);
BenchLib *TakeLib(BenchPools *p);
BenchProg *TakeProg(BenchPools *p);
""",
        baseline_c="""
BenchQueue *TakeQueue(BenchPools *p) {
    if (p == NULL) { return NULL; }
    for (uint32_t i = 0u; i < 8u; i++) {
        if (p->queues[i].id == 0u) {
            memset(&p->queues[i], 0, sizeof(p->queues[i]));
            p->queues[i].id = (uint64_t)(i + 1u);
            return &p->queues[i];
        }
    }
    return NULL;
}
BenchEvent *TakeEvent(BenchPools *p) {
    if (p == NULL) { return NULL; }
    for (uint32_t i = 0u; i < 8u; i++) {
        if (p->events[i].id == 0u) {
            memset(&p->events[i], 0, sizeof(p->events[i]));
            p->events[i].id = (uint64_t)(i + 1u);
            return &p->events[i];
        }
    }
    return NULL;
}
BenchLib *TakeLib(BenchPools *p) {
    if (p == NULL) { return NULL; }
    for (uint32_t i = 0u; i < 8u; i++) {
        if (p->libs[i].id == 0u) {
            memset(&p->libs[i], 0, sizeof(p->libs[i]));
            p->libs[i].id = (uint64_t)(i + 1u);
            return &p->libs[i];
        }
    }
    return NULL;
}
BenchProg *TakeProg(BenchPools *p) {
    if (p == NULL) { return NULL; }
    for (uint32_t i = 0u; i < 8u; i++) {
        if (p->progs[i].id == 0u) {
            memset(&p->progs[i], 0, sizeof(p->progs[i]));
            p->progs[i].id = (uint64_t)(i + 1u);
            return &p->progs[i];
        }
    }
    return NULL;
}
""",
        reference_dry_c="""
static void *TakeSlotId0(void *base_ptr, uint32_t cap, size_t stride) {
    uint8_t *base = (uint8_t *)base_ptr;
    if (base == NULL) { return NULL; }
    for (uint32_t i = 0u; i < cap; i++) {
        uint8_t *slot = base + (size_t)i * stride;
        uint64_t cur = 0u;
        memcpy(&cur, slot, sizeof(cur));
        if (cur == 0u) {
            uint64_t assigned = (uint64_t)(i + 1u);
            memset(slot, 0, stride);
            memcpy(slot, &assigned, sizeof(assigned));
            return slot;
        }
    }
    return NULL;
}
BenchQueue *TakeQueue(BenchPools *p) {
    return p ? (BenchQueue *)TakeSlotId0(p->queues, 8u, sizeof(p->queues[0])) : NULL;
}
BenchEvent *TakeEvent(BenchPools *p) {
    return p ? (BenchEvent *)TakeSlotId0(p->events, 8u, sizeof(p->events[0])) : NULL;
}
BenchLib *TakeLib(BenchPools *p) {
    return p ? (BenchLib *)TakeSlotId0(p->libs, 8u, sizeof(p->libs[0])) : NULL;
}
BenchProg *TakeProg(BenchPools *p) {
    return p ? (BenchProg *)TakeSlotId0(p->progs, 8u, sizeof(p->progs[0])) : NULL;
}
""",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    BenchPools pools;
    uint64_t acc = 0u;
    memset(&pools, 0, sizeof(pools));
    if (TakeQueue(NULL) != NULL || TakeEvent(NULL) != NULL) { return 2; }
    for (uint32_t step = 0u; step < 256u; step++) {
        uint32_t idx = (step * 5u + 3u) & 7u;
        if ((step & 3u) == 0u) { pools.queues[idx].id = 0u; }
        if ((step & 3u) == 1u) { pools.events[idx].id = 0u; }
        if ((step & 3u) == 2u) { pools.libs[idx].id = 0u; }
        if ((step & 3u) == 3u) { pools.progs[idx].id = 0u; }
        BenchQueue *q = TakeQueue(&pools);
        BenchEvent *e = TakeEvent(&pools);
        BenchLib *l = TakeLib(&pools);
        BenchProg *g = TakeProg(&pools);
        acc = (acc * 1315423911ULL) ^ (q ? q->id : 99ULL) ^ ((e ? e->id : 77ULL) << 8u)
            ^ ((l ? l->id : 55ULL) << 16u) ^ ((g ? g->id : 33ULL) << 24u);
    }
    printf("%llu\\n", (unsigned long long)acc);
    return 0;
}
""",
    ),
    DryBenchCase(
        case_id="deploy_node_lookup_3x",
        expect_clone_pairs=3,
        header_code="""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct DeployNode {
    uint32_t rank_id;
    uint32_t stage_id;
    uint32_t device_ordinal;
    uint32_t weight_epoch;
} DeployNode;

typedef struct DeployTable {
    DeployNode nodes[16];
    uint32_t count;
} DeployTable;

const DeployNode *FindByRank(const DeployTable *t, uint32_t rank_id);
const DeployNode *FindByStage(const DeployTable *t, uint32_t stage_id);
const DeployNode *FindByDevice(const DeployTable *t, uint32_t ordinal);
""",
        baseline_c="""
const DeployNode *FindByRank(const DeployTable *t, uint32_t rank_id) {
    if (t == NULL || t->count > 16u) {
        return NULL;
    }
    for (uint32_t i = 0u; i < t->count; i++) {
        if (t->nodes[i].rank_id == rank_id) {
            return &t->nodes[i];
        }
    }
    return NULL;
}
const DeployNode *FindByStage(const DeployTable *t, uint32_t stage_id) {
    if (t == NULL || t->count > 16u) {
        return NULL;
    }
    for (uint32_t i = 0u; i < t->count; i++) {
        if (t->nodes[i].stage_id == stage_id) {
            return &t->nodes[i];
        }
    }
    return NULL;
}
const DeployNode *FindByDevice(const DeployTable *t, uint32_t ordinal) {
    if (t == NULL || t->count > 16u) {
        return NULL;
    }
    for (uint32_t i = 0u; i < t->count; i++) {
        if (t->nodes[i].device_ordinal == ordinal) {
            return &t->nodes[i];
        }
    }
    return NULL;
}
""",
        reference_dry_c="""
static const DeployNode *FindNodeFieldU32(const DeployTable *t, size_t off, uint32_t key) {
    if (t == NULL || t->count > 16u) {
        return NULL;
    }
    for (uint32_t i = 0u; i < t->count; i++) {
        uint32_t val = 0u;
        memcpy(&val, (const uint8_t *)&t->nodes[i] + off, sizeof(val));
        if (val == key) {
            return &t->nodes[i];
        }
    }
    return NULL;
}
const DeployNode *FindByRank(const DeployTable *t, uint32_t rank_id) {
    return FindNodeFieldU32(t, offsetof(DeployNode, rank_id), rank_id);
}
const DeployNode *FindByStage(const DeployTable *t, uint32_t stage_id) {
    return FindNodeFieldU32(t, offsetof(DeployNode, stage_id), stage_id);
}
const DeployNode *FindByDevice(const DeployTable *t, uint32_t ordinal) {
    return FindNodeFieldU32(t, offsetof(DeployNode, device_ordinal), ordinal);
}
""",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    DeployTable tab;
    uint64_t acc = 1469598103934665603ULL;
    memset(&tab, 0, sizeof(tab));
    tab.count = 12u;
    for (uint32_t i = 0u; i < 12u; i++) {
        tab.nodes[i].rank_id = i * 3u + 1u;
        tab.nodes[i].stage_id = 100u + (i % 5u);
        tab.nodes[i].device_ordinal = 7u - (i & 7u);
        tab.nodes[i].weight_epoch = 1000u + i;
    }
    if (FindByRank(NULL, 1u) != NULL) { return 2; }
    for (uint32_t q = 0u; q < 256u; q++) {
        const DeployNode *a = FindByRank(&tab, q % 40u);
        const DeployNode *b = FindByStage(&tab, 98u + (q % 9u));
        const DeployNode *c = FindByDevice(&tab, q & 15u);
        acc = (acc ^ (a ? a->weight_epoch : 11u)) * 1099511628211ULL;
        acc = (acc ^ (b ? b->weight_epoch : 23u)) * 1099511628211ULL;
        acc = (acc ^ (c ? c->weight_epoch : 37u)) * 1099511628211ULL;
    }
    tab.count = 99u;
    if (FindByStage(&tab, 100u) != NULL) { return 3; }
    printf("%llu\\n", (unsigned long long)acc);
    return 0;
}
""",
    ),
    DryBenchCase(
        case_id="header_section_validate_3x",
        expect_clone_pairs=3,
        header_code="""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct PackHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t hdr_bytes;
    uint32_t dir_bytes;
    uint32_t tensors;
    uint32_t hidden;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t experts;
} PackHdr;

int32_t CheckPackHdr(const PackHdr *got, const PackHdr *exp);
""",
        baseline_c="""
static int32_t MatchIdent(const PackHdr *a, const PackHdr *b) {
    if (a->magic != b->magic || a->version != b->version) {
        return -1;
    }
    if (a->hdr_bytes != b->hdr_bytes || a->dir_bytes != b->dir_bytes) {
        return -1;
    }
    return 0;
}
static int32_t MatchDims(const PackHdr *a, const PackHdr *b) {
    if (a->tensors != b->tensors || a->hidden != b->hidden) {
        return -2;
    }
    if (a->layers != b->layers || a->heads != b->heads) {
        return -2;
    }
    return 0;
}
static int32_t MatchAttn(const PackHdr *a, const PackHdr *b) {
    if (a->kv_heads != b->kv_heads || a->head_dim != b->head_dim) {
        return -3;
    }
    if (a->rope_dim != b->rope_dim || a->experts != b->experts) {
        return -3;
    }
    return 0;
}
int32_t CheckPackHdr(const PackHdr *got, const PackHdr *exp) {
    int32_t rc;
    if (got == NULL || exp == NULL) { return -9; }
    rc = MatchIdent(got, exp);
    if (rc == 0) { rc = MatchDims(got, exp); }
    if (rc == 0) { rc = MatchAttn(got, exp); }
    return rc;
}
""",
        reference_dry_c="""
int32_t CheckPackHdr(const PackHdr *got, const PackHdr *exp) {
    static const uint8_t k_counts[3] = { 4u, 4u, 4u };
    const uint8_t *lhs = (const uint8_t *)got;
    const uint8_t *rhs = (const uint8_t *)exp;
    size_t off = 0u;
    if (got == NULL || exp == NULL) { return -9; }
    for (uint32_t grp = 0u; grp < 3u; grp++) {
        size_t span = (size_t)k_counts[grp] * sizeof(uint32_t);
        if (memcmp(lhs + off, rhs + off, span) != 0) {
            return -((int32_t)grp + 1);
        }
        off += span;
    }
    return 0;
}
""",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    PackHdr base = {1u, 2u, 48u, 64u, 128u, 4096u, 32u, 32u, 8u, 128u, 64u, 16u};
    uint64_t acc = 0u;
    if (CheckPackHdr(NULL, &base) != -9 || CheckPackHdr(&base, &base) != 0) { return 2; }
    for (uint32_t t = 0u; t < 256u; t++) {
        PackHdr cand = base;
        uint32_t slot = t % 13u;
        if (slot < 12u) {
            uint32_t word = 0u;
            size_t off = (size_t)slot * sizeof(uint32_t);
            memcpy(&word, (const uint8_t *)&cand + off, sizeof(word));
            word ^= (1u + (t & 7u));
            memcpy((uint8_t *)&cand + off, &word, sizeof(word));
        }
        int32_t rc = CheckPackHdr(&cand, &base);
        acc = (acc * 257ULL) ^ (uint64_t)(uint32_t)(rc + 32);
    }
    printf("%llu\\n", (unsigned long long)acc);
    return 0;
}
""",
    ),
    DryBenchCase(
        case_id="bounded_ident_extract_2x",
        expect_clone_pairs=1,
        header_code="""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

uint32_t ScanIdentToken(const char *src, uint32_t len, char *out, uint32_t cap);
uint32_t ScanTagIdent(const char *src, uint32_t len, char *out, uint32_t cap);
""",
        baseline_c="""
static uint32_t IsIdentChar(char c) {
    return (uint32_t)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_');
}
uint32_t ScanIdentToken(const char *src, uint32_t len, char *out, uint32_t cap) {
    uint32_t pos = 0u;
    uint32_t w = 0u;
    if (src == NULL || out == NULL || cap == 0u) { return 0u; }
    while (pos < len && (src[pos] == ' ' || src[pos] == '\\t')) { pos++; }
    while (pos < len && IsIdentChar(src[pos]) != 0u) {
        if (w + 1u < cap) {
            out[w++] = src[pos];
        }
        pos++;
    }
    out[w] = '\\0';
    return w;
}
uint32_t ScanTagIdent(const char *src, uint32_t len, char *out, uint32_t cap) {
    uint32_t pos = 0u;
    uint32_t w = 0u;
    if (src == NULL || out == NULL || cap == 0u) { return 0u; }
    while (pos < len && (src[pos] == ':' || src[pos] == ' ')) { pos++; }
    while (pos < len && IsIdentChar(src[pos]) != 0u) {
        if (w + 1u < cap) {
            out[w++] = src[pos];
        }
        pos++;
    }
    out[w] = '\\0';
    return w;
}
""",
        reference_dry_c="""
static uint32_t IsIdentChar(char c) {
    return (uint32_t)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_');
}
static uint32_t ScanWithSkip(
    const char *src, uint32_t len, char skip_b, char *out, uint32_t cap) {
    uint32_t pos = 0u;
    uint32_t w = 0u;
    if (src == NULL || out == NULL || cap == 0u) { return 0u; }
    while (pos < len && (src[pos] == ' ' || src[pos] == skip_b)) { pos++; }
    while (pos < len && IsIdentChar(src[pos]) != 0u) {
        if (w + 1u < cap) {
            out[w++] = src[pos];
        }
        pos++;
    }
    out[w] = '\\0';
    return w;
}
uint32_t ScanIdentToken(const char *src, uint32_t len, char *out, uint32_t cap) {
    return ScanWithSkip(src, len, '\\t', out, cap);
}
uint32_t ScanTagIdent(const char *src, uint32_t len, char *out, uint32_t cap) {
    return ScanWithSkip(src, len, ':', out, cap);
}
""",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    static const char *const k_inputs[8] = {
        "   alpha_42+beta", "\\t\\t_kernel_v9(x)", " ::tag_name_01]",
        "   ", "long_identifier_exceeding_small_cap_12345", ":  mix_99!",
        "\\t:lead_colon", "plain0"
    };
    char b1[12];
    char b2[12];
    uint64_t acc = 5381ULL;
    for (uint32_t i = 0u; i < 256u; i++) {
        const char *s = k_inputs[i & 7u];
        uint32_t slen = (uint32_t)strlen(s);
        uint32_t cap = 2u + (i % 10u);
        uint32_t n1 = ScanIdentToken(s, slen, b1, cap);
        uint32_t n2 = ScanTagIdent(s, slen, b2, cap);
        acc = ((acc << 5u) + acc) ^ n1 ^ (n2 << 8u);
        for (uint32_t k = 0u; k < n1; k++) { acc = (acc * 33ULL) ^ (uint8_t)b1[k]; }
        for (uint32_t k = 0u; k < n2; k++) { acc = (acc * 33ULL) ^ (uint8_t)b2[k]; }
    }
    printf("%llu\\n", (unsigned long long)acc);
    return 0;
}
""",
    ),
    DryBenchCase(
        case_id="opt_kv_scalar_3x",
        expect_clone_pairs=3,
        header_code="""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct KvEntry {
    const char *key;
    uint64_t raw;
    uint8_t kind;
} KvEntry;

typedef struct KvDoc {
    KvEntry entries[8];
    uint32_t count;
} KvDoc;

int32_t OptU16(const KvDoc *doc, const char *key, uint16_t def_val, uint16_t *out);
int32_t OptU32(const KvDoc *doc, const char *key, uint32_t def_val, uint32_t *out);
int32_t OptU64(const KvDoc *doc, const char *key, uint64_t def_val, uint64_t *out);
""",
        baseline_c="""
int32_t OptU16(const KvDoc *doc, const char *key, uint16_t def_val, uint16_t *out) {
    if (out == NULL) { return -2; }
    if (doc != NULL && key != NULL) {
        for (uint32_t i = 0u; i < doc->count; i++) {
            if (strcmp(doc->entries[i].key, key) == 0) {
                if (doc->entries[i].kind != 1u || doc->entries[i].raw > 0xFFFFULL) {
                    return -3;
                }
                *out = (uint16_t)doc->entries[i].raw;
                return 0;
            }
        }
    }
    *out = def_val;
    return 0;
}
int32_t OptU32(const KvDoc *doc, const char *key, uint32_t def_val, uint32_t *out) {
    if (out == NULL) { return -2; }
    if (doc != NULL && key != NULL) {
        for (uint32_t i = 0u; i < doc->count; i++) {
            if (strcmp(doc->entries[i].key, key) == 0) {
                if (doc->entries[i].kind != 2u || doc->entries[i].raw > 0xFFFFFFFFULL) {
                    return -3;
                }
                *out = (uint32_t)doc->entries[i].raw;
                return 0;
            }
        }
    }
    *out = def_val;
    return 0;
}
int32_t OptU64(const KvDoc *doc, const char *key, uint64_t def_val, uint64_t *out) {
    if (out == NULL) { return -2; }
    if (doc != NULL && key != NULL) {
        for (uint32_t i = 0u; i < doc->count; i++) {
            if (strcmp(doc->entries[i].key, key) == 0) {
                if (doc->entries[i].kind != 3u || doc->entries[i].raw > 0xFFFFFFFFFFFFULL) {
                    return -3;
                }
                *out = (uint64_t)doc->entries[i].raw;
                return 0;
            }
        }
    }
    *out = def_val;
    return 0;
}
""",
        reference_dry_c="""
typedef struct KvSpec {
    uint8_t kind;
    uint64_t limit;
    uint64_t def_val;
} KvSpec;

static int32_t OptBounded(const KvDoc *doc, const char *key, KvSpec spec, uint64_t *val_out) {
    *val_out = spec.def_val;
    if (doc == NULL || key == NULL) {
        return 0;
    }
    for (uint32_t i = 0u; i < doc->count; i++) {
        if (strcmp(doc->entries[i].key, key) != 0) {
            continue;
        }
        if (doc->entries[i].kind != spec.kind || doc->entries[i].raw > spec.limit) {
            return -3;
        }
        *val_out = doc->entries[i].raw;
        return 0;
    }
    return 0;
}
int32_t OptU16(const KvDoc *doc, const char *key, uint16_t def_val, uint16_t *out) {
    uint64_t v = 0ULL;
    int32_t rc;
    if (out == NULL) { return -2; }
    rc = OptBounded(doc, key, (KvSpec){1u, 0xFFFFULL, def_val}, &v);
    if (rc == 0) { *out = (uint16_t)v; }
    return rc;
}
int32_t OptU32(const KvDoc *doc, const char *key, uint32_t def_val, uint32_t *out) {
    uint64_t v = 0ULL;
    int32_t rc;
    if (out == NULL) { return -2; }
    rc = OptBounded(doc, key, (KvSpec){2u, 0xFFFFFFFFULL, def_val}, &v);
    if (rc == 0) { *out = (uint32_t)v; }
    return rc;
}
int32_t OptU64(const KvDoc *doc, const char *key, uint64_t def_val, uint64_t *out) {
    uint64_t v = 0ULL;
    int32_t rc;
    if (out == NULL) { return -2; }
    rc = OptBounded(doc, key, (KvSpec){3u, 0xFFFFFFFFFFFFULL, def_val}, &v);
    if (rc == 0) { *out = v; }
    return rc;
}
""",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    static const char *const k_keys[6] = {"tp", "rows", "bytes", "bad", "miss", "over"};
    KvDoc doc = {
        {
            {"tp", 16ULL, 1u},
            {"rows", 4096ULL, 2u},
            {"bytes", 0x1000000000ULL, 3u},
            {"bad", 0x100000ULL, 1u},
            {"over", 0xFFFFFFFFFF0000ULL, 3u},
        },
        5u,
    };
    uint64_t acc = 2166136261ULL;
    if (OptU32(&doc, "rows", 1u, NULL) != -2) { return 2; }
    for (uint32_t i = 0u; i < 256u; i++) {
        const char *k = k_keys[i % 6u];
        uint16_t h = 0u;
        uint32_t w = 0u;
        uint64_t d = 0ULL;
        int32_t r1 = OptU16(&doc, k, (uint16_t)(i + 3u), &h);
        int32_t r2 = OptU32(&doc, k, i + 7u, &w);
        int32_t r3 = OptU64(&doc, k, (uint64_t)i * 99ULL, &d);
        acc = (acc ^ (uint64_t)(uint32_t)(r1 + 8) ^ h) * 16777619ULL;
        acc = (acc ^ (uint64_t)(uint32_t)(r2 + 8) ^ w) * 16777619ULL;
        acc = (acc ^ (uint64_t)(uint32_t)(r3 + 8) ^ d) * 16777619ULL;
    }
    printf("%llu\\n", (unsigned long long)acc);
    return 0;
}
""",
    ),
    DryBenchCase(
        case_id="negative_distinct_algorithms_2x",
        expect_clone_pairs=0,
        header_code="""
#include <stddef.h>
#include <stdint.h>

int32_t BinarySearchSorted(const int32_t *arr, uint32_t n, int32_t target);
int32_t MaxWindowDelta(const int32_t *arr, uint32_t n, int32_t limit);
""",
        baseline_c="""
int32_t BinarySearchSorted(const int32_t *arr, uint32_t n, int32_t target) {
    uint32_t lo = 0u;
    uint32_t hi = n;
    if (arr == NULL) { return -1; }
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        int32_t val = arr[mid];
        if (val == target) {
            return (int32_t)mid;
        }
        if (val < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return -1;
}
int32_t MaxWindowDelta(const int32_t *arr, uint32_t n, int32_t limit) {
    uint32_t left = 0u;
    int32_t best = 0;
    int64_t running = 0;
    if (arr == NULL || limit <= 0) { return 0; }
    for (uint32_t right = 0u; right < n; right++) {
        running += arr[right];
        while (left <= right && running > (int64_t)limit) {
            running -= arr[left];
            left++;
        }
        if (left <= right) {
            int32_t width = (int32_t)(right - left + 1u);
            if (width > best) { best = width; }
        }
    }
    return best;
}
""",
        reference_dry_c="",
        harness_main_c="""
#include <stdio.h>
int main(void) {
    static const int32_t k_arr[8] = {2, 5, 9, 12, 18, 21, 30, 44};
    printf("%d:%d\\n", BinarySearchSorted(k_arr, 8u, 18), MaxWindowDelta(k_arr, 8u, 40));
    return 0;
}
""",
    ),
)


def count_clone_pairs_in_code(c_code: str, min_tokens: int = BENCH_MIN_TOKENS) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "unit.c"
        p.write_text(c_code, encoding="utf-8")
        old_min = cd.MIN_CLONE_TOKENS
        cd.MIN_CLONE_TOKENS = min_tokens
        try:
            items = cd.extract_func_shingles("unit.c", p)
            pairs = cd.find_clone_pairs(items)
        finally:
            cd.MIN_CLONE_TOKENS = old_min
    return len(pairs)


def has_any_c_comments(c_code: str) -> bool:
    i = 0
    n = len(c_code)
    in_str = False
    in_chr = False
    while i < n:
        ch = c_code[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "/" and i + 1 < n and c_code[i + 1] in ("/", "*"):
            return True
        i += 1
    return False


def compile_and_run(cc: str, full_c: str, tmp_dir: Path, tag: str) -> tuple[bool, str]:
    src = tmp_dir / f"{tag}.c"
    exe = tmp_dir / f"{tag}.bin"
    src.write_text(full_c, encoding="utf-8")
    cmd = [
        cc,
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-Wshadow",
        "-O2",
        str(src),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if comp.returncode != 0:
        return False, comp.stderr.strip()
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    if run.returncode != 0:
        return False, f"exit={run.returncode} stderr={run.stderr.strip()}"
    return True, run.stdout.strip()


def evaluate_candidate(cc: str, case: DryBenchCase, candidate_c: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base_tu = case.header_code + "\n" + case.baseline_c + "\n" + case.harness_main_c
        cand_tu = case.header_code + "\n" + candidate_c + "\n" + case.harness_main_c

        ok_base, base_out = compile_and_run(cc, base_tu, tmp, "base")
        if not ok_base:
            raise RuntimeError(f"baseline failed on {case.case_id}: {base_out}")

        zero_comments = not has_any_c_comments(candidate_c)
        ok_cand, cand_out = compile_and_run(cc, cand_tu, tmp, "cand")
        rem_clones = count_clone_pairs_in_code(case.header_code + "\n" + candidate_c)

        base_p = tmp / "base_only.c"
        cand_p = tmp / "cand_only.c"
        base_p.write_text(case.baseline_c, encoding="utf-8")
        cand_p.write_text(candidate_c, encoding="utf-8")
        base_ct = ct.analyze_file(base_p)
        cand_ct = ct.analyze_file(cand_p)
        cand_simp = simp.analyze_file(cand_p)

        ct_clean = (
            cand_ct["max_func_tokens"] <= ct.MAX_FUNC_TOKENS
            and cand_ct["max_func_lines"] <= ct.MAX_FUNC_LINES
            and cand_ct["long_lines"] == 0
            and cand_ct["packed_lines"] == 0
        )
        simp_clean = (
            cand_simp["max_nesting"] <= simp.MAX_NESTING
            and cand_simp["max_cognitive"] <= simp.MAX_COGNITIVE
            and cand_simp["max_params"] <= simp.MAX_PARAMS
            and cand_simp["assign_in_cond"] == 0
            and cand_simp["goto_count"] == 0
        )
        sem_eq = ok_cand and (cand_out == base_out)
        tok_before = int(base_ct["tokens"])
        tok_after = int(cand_ct["tokens"])
        passed = (
            zero_comments
            and ok_cand
            and rem_clones == 0
            and ct_clean
            and simp_clean
            and sem_eq
            and tok_after < tok_before
        )
        return {
            "case_id": case.case_id,
            "passed": passed,
            "zero_comments": zero_comments,
            "compile_werror_ok": ok_cand,
            "remaining_clone_pairs": rem_clones,
            "style_simplicity_ok": ct_clean and simp_clean,
            "semantic_equiv_ok": sem_eq,
            "tokens_before": tok_before,
            "tokens_after": tok_after,
        }


def resolve_cc() -> str:
    for cand in (os.environ.get("CC", ""), "clang", "gcc", "cc"):
        if cand and shutil.which(cand):
            return cand
    raise RuntimeError("No C11 compiler found on PATH")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="kLLM 8/9 Function-Shape DRY Wizard Benchmark.")
    ap.add_argument("--candidates-json", type=Path, default=None)
    ap.add_argument("--dump-prompts", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.dump_prompts is not None:
        payload = [
            {
                "case_id": c.case_id,
                "header_code": c.header_code.strip(),
                "baseline_c": c.baseline_c.strip(),
            }
            for c in CORPUS
            if c.expect_clone_pairs > 0
        ]
        args.dump_prompts.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0

    tp = fp = fn = tn = 0
    for case in CORPUS:
        got_pairs = count_clone_pairs_in_code(case.header_code + "\n" + case.baseline_c)
        if case.expect_clone_pairs > 0:
            if got_pairs == case.expect_clone_pairs:
                tp += 1
            else:
                fn += 1
        else:
            if got_pairs == 0:
                tn += 1
            else:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    overrides: dict[str, str] = {}
    if args.candidates_json is not None:
        overrides = json.loads(args.candidates_json.read_text(encoding="utf-8"))

    cc = resolve_cc()
    results = []
    tot_before = 0
    tot_after = 0
    for case in CORPUS:
        if case.expect_clone_pairs == 0:
            continue
        cand_code = overrides.get(case.case_id, case.reference_dry_c)
        res = evaluate_candidate(cc, case, cand_code)
        results.append(res)
        tot_before += int(res["tokens_before"])
        tot_after += int(res["tokens_after"])

    pass_cnt = sum(1 for r in results if r["passed"])
    savings_pct = 100.0 * (tot_before - tot_after) / max(1, tot_before)
    if f1 < 1.0 or pass_cnt != len(results) or savings_pct < 20.0:
        print(
            f"FAIL test_funcshape_dry_eval: F1={f1:.3f} pass={pass_cnt}/{len(results)} "
            f"savings={savings_pct:.1f}% details={results}",
            file=sys.stderr,
        )
        return 1

    print(
        f"PASS test_funcshape_dry_eval: detection_F1={f1:.3f} (TP={tp}, TN={tn}, FP={fp}, FN={fn}), "
        f"refactor_pass={pass_cnt}/{len(results)}, token_reduction={tot_before}->{tot_after} "
        f"(-{savings_pct:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

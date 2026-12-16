# SparkPipe Performance Status

This file is the only current performance ledger. It states what the served
builds measure today, how each figure is measured, and where its receipt is.
Projections are kept in a separate section and never count as achieved
results. A number without a committed receipt names its source. The dated
holds behind these numbers are in
[`docs/archive/PERFORMANCE_HISTORY_2026-10.md`](docs/archive/PERFORMANCE_HISTORY_2026-10.md)
and [`docs/archive/PERFORMANCE_HISTORY_2026-08.md`](docs/archive/PERFORMANCE_HISTORY_2026-08.md).

All figures: sixteen DGX Spark nodes at TP16, GPU clocks capped at
2200 MHz, current as of 2026-10-18.

## The fleet

| | |
| --- | --- |
| Nodes | 16 NVIDIA DGX Spark (GB10), 128 GB unified memory each: 2 TB in all |
| Memory bandwidth | 273 GB/s per node by specification; 243-247 GB/s measured streaming read |
| Compute | about 210 TFLOPS FP8 and 90 TFLOPS BF16 per node (measured cuBLASLt peaks) |
| Network | per node, one 100 Gb/s switch port and one direct link to a pair partner (7 pairs); 98-109 Gb/s useful per link |
| Collective latency | 16-rank all-gather 16 µs; 7 KB all-reduce 33-38 µs |
| Hub | one x86 host: API, tokenizer and the draft model |

The collective figures are from `mesh_round_bench` on PR #1490 (`af0cc3f8d`,
2026-10-08); no receipt is committed.

## Core models

Kimi K3, GLM 5.3 Full and GLM 5.3 Flash get the performance work.

### Decode without speculation

| | Kimi K3 | GLM 5.3 Full | GLM 5.3 Flash |
| --- | ---: | ---: | ---: |
| B1 | 16.2 tok/s | 28.9 tok/s | 55.0 tok/s |
| B1 at long context | 15.1 tok/s at 73K | 24.1 tok/s at 197K | 46 tok/s at 71K |
| B8, all streams | 63.7-63.9 tok/s | 73.2-74.2 tok/s | 173.7-176.1 tok/s |
| B16, all streams | not served | not served | 225.8-227.1 tok/s |
| Serving cap | 8 sequences | 8 sequences | 16 sequences |

- B1 is one request, greedy, 256 tokens (`b1_o256`). K3 is the median of 9
  runs on 2026-10-14
  ([`kimi-k3.quiet-20261014.perf.jsonl`](qualification/releases/1d89e0377/kimi-k3.quiet-20261014.perf.jsonl));
  the GLM models are medians of 3 in hold BW.
- B8 and B16 are the aggregate rate over the window in which every stream is
  between its first and last token (8 or 16 streams of 512 tokens, two runs
  each; receipts in
  [`qualification/batch-sweep-20261018/`](qualification/batch-sweep-20261018/)).
  K3 ran with lookup on and its model drafts off: accepted drafts were at
  most 3.1% of its tokens. The GLM models proposed no drafts.
- Long context: K3 at 72.9K, plain decode (65-67 ms per chained step); GLM
  5.3 Full at 197K; GLM 5.3 Flash at 71K.
- Earlier builds ran larger batches: GLM 5.3 Flash B32 230, B64 290 and
  B128 347 tok/s (with B64 token-identical across runs), and GLM 5.3 Full
  B16 109-116 tok/s by step time, on the modules the common runner replaced.

### Batches at the full window

One document fills each model's window. It is prefilled once, then B
requests each append a distinct question to it and resume from its cache,
generating 256 tokens each. Aggregate decode in tok/s, measured over the
window in which every stream decodes, both repeats:

| | Kimi K3 | GLM 5.3 Full | GLM 5.3 Flash | DeepSeek V4.1 Flash |
| --- | ---: | ---: | ---: | ---: |
| Prompt | 1,048,273 | 1,048,325 | 130,361 | 1,047,883 |
| Cold prefill of the document | 4,542 s | 3,534 s | 252 s | 814 s |
| First token from the cache, B1 to B8 | 0.3-6.2 s | 0.7-3.1 s | 0.2-2.6 s | 9.3-10.5 s |
| B1, no speculation | 12.0-12.4 | 20.9-21.0 | 48.3 | 42.5-42.7 |
| B1, as served | 11.9-12.7 | 20.3-21.0 | 48.3 | 47.5-55.8 |
| B2 | 17.7-18.2 | 28.2 | 68.4 | 67.7-67.8 |
| B4 | 24.6-24.8 | 43.6-43.9 | 97.9 | 104.5-106.4 |
| B8 | 34.4-34.6 | 60.0-60.3 | 129.8 | 151.3-152.7 |
| B16 | – | – | 152.5 | – |

- Builds:
  - These are candidate hub APIs, not production: each production API's
    source plus PR #1542 (shared cached blocks reserved once) and PR #1544
    (`"speculation": false`); K3's also carries PR #1543.
  - The production APIs cannot run B>1 at 1M on K3 or GLM 5.3 Full. K3's
    run with the earlier span-keyed reservation decoded one request at a
    time (`kimi-k3.span-reservation.jsonl`).
- Arms:
  - "No speculation" sends `"speculation": false`. Batches of two or more
    never speculate.
  - GLM 5.3 Flash did not speculate when this ran, so its two B1 rows are one arm.
  - GLM 5.3 Full streams 221 token events for each 256-token answer.
- Overlap: one owner request (a 32K-token turn) reached DeepSeek V4.1 Flash
  near the end of its second B8 arm. The first DeepSeek V4.1 Flash run
  stopped early on a short question (`deepseek-v4.1-flash.short-answers.jsonl`).
- Receipts:
  [`qualification/batch-sweep-20261024/`](qualification/batch-sweep-20261024/)
  (`tools/context_batch_sweep.py`; the document is the K3 documentation
  corpus, repeated).

### Prefill

| | Kimi K3 | GLM 5.3 Full | GLM 5.3 Flash |
| --- | ---: | ---: | ---: |
| 8K prompt | 590 tok/s | 1,162 tok/s | 876 tok/s |
| Long prompt | 137.7K in 299 s (460 tok/s) | 197K at about 680 tok/s | 71K at 736 tok/s |
| Of the compute floor | 3.7% | 2.8% | 0.9% |

GLM 5.3 Full's 8K prefill takes 6.9 s against a network floor of about 2.9 s:
42% of the floor that binds first at TP16.

GLM 5.3 Flash and DSV4.1 prefill in 2,048-row waves (2026-11-01, main firmware 51f316949, 16 Sparks):

| 131K-token needle | 1,024-row waves | 2,048-row waves |
| --- | ---: | ---: |
| GLM 5.3 Flash (126,448 tokens) | 134.7 s | 110.8 s (1,141 tok/s) |
| DSV4.1 1017 (130,819 tokens) | 85.0 s | 81.8 s (1,599 tok/s) |

The outputs do not change. On both models, the two wave sizes give the same greedy tokens and the same top-5 logprobs on six chat prompts, alone and behind a 40,000-character document that spans several waves.

GLM 5.3 Flash's second prefill lane now starts each DSA layer as soon as the first lane has written its cache rows (2026-11-01, 16 Sparks, interleaved A B A B on one hold): a 108,324-token prompt prefills in 82.7 and 82.8 s instead of 93.0 and 93.3 s (1,309 instead of 1,163 tok/s). The greedy tokens and top-5 logprobs are identical on the same six prompts and on the long prompt's answer. GLM 5.3 Full, whose lanes now also run the leader at the higher stream priority, prefills a 108,328-token prompt in 121.0 and 121.4 s against 124.1 s, also with identical outputs.

GLM 5.3 Flash then prefills in 4,096-row waves, two 2,048-row lanes (2026-11-01, same method): the 108,324-token prompt takes 79.8 and 80.4 s instead of 82.7 and 82.9 s (1,353 tok/s), with identical tokens and logprobs. Each lane reads every expert weight once per wave, so twice the rows per wave halves those reads per token.

### Floors

Two floors bound decode:

- **The ideal memory floor:** each rank reads 1/16 of the model's active
  weights once per token at 273 GB/s. It leaves out replication, cache and
  state.
- **The floor for the bytes a build reads:** the bytes per rank per token of
  the deployed pack, counted from its kernel shapes, at the measured 243-247
  GB/s.

| | Kimi K3 | GLM 5.3 Full | GLM 5.3 Flash |
| --- | ---: | ---: | ---: |
| Ideal floor | 32 tok/s (8.56 GB per rank) | 109 tok/s (2.51 GB) | 243 tok/s (1.12 GB) |
| B1 of the ideal floor | 51% | 27% | 23% |
| Floor for the bytes read | 27.7 tok/s (8.9 GB at 247 GB/s) | about 59 tok/s (about 4.1 GB) | 94 tok/s (2.58 GB at 243 GB/s) |
| B1 of that floor | 58% | about 50% | 59% |

K3 reads within 4% of its ideal bytes. GLM 5.3 Full and Flash read 1.6-2.3
times theirs; the difference is tensors every rank still replicates, plus
cache and state reads. The compute floor for prefill is 16
nodes at the format's peak over 2 FLOPs per active parameter per token:
16,123 tok/s for K3, 41,791 for GLM 5.3 Full and 93,333 for GLM 5.3 Flash.

### Speculation

Two draft sources serve, and the target model verifies every draft. Lookup
copies drafts from the request's own context by suffix match and verifies up
to 255 of them in one frame (K3 and GLM 5.3 Full). Model drafts come from the
lightseek DFlash2 drafter on the hub, where the fleet's drafts run (in production since
2026-10-19; the RadixArk DSpark drafter before it), fed by hidden states from
five K3 layers, when lookup has no match of at least 8 tokens (K3). The rows
below were measured with the DSpark drafter; in a same-hold A/B, DFlash2 was
4-5% faster per token on edits, 128K code and 137.7K prose.

| Workload, B1 | Kimi K3 | GLM 5.3 Full |
| --- | --- | --- |
| Whole-file code rewrite | 15.3 → 126.4 tok/s (8.3×); best 140.6 | 27.6 → 124.2 tok/s (4.5×); 232.9 with uncapped frames, best 238.7 |
| SEARCH/REPLACE edit | 15.0 → 28.0 tok/s (1.9×) | 27.5 → 36.0 tok/s (1.3×) |
| Short edits, model drafts added to lookup | 1.39× per token sampled, 1.6× greedy | not ported |
| Reasoning prose at 137.7K, model drafts added | 1.07× | not ported |
| Prose, lookup only | 1.16× greedy, 1.0× sampled | about 1.0× |
| Whole-file rewrite, long prompt | 76.8 tok/s at 73K, 41.8 at 337K | 105 tok/s at 46K, 86.2 at 198K |

Ratios are against no speculation in the same hold, except GLM 5.3 Full's
232.9 (baseline from an earlier hold). Speculation gains depend on the
content: a greedy story that happens to repeat itself gains, one that does
not runs at the plain rate. Receipts:
[`qualification/k3/spec-long-frames-20261015/`](qualification/k3/spec-long-frames-20261015/),
the GLM 5.3 Full speculation section of the
[history](docs/archive/PERFORMANCE_HISTORY_2026-10.md), and
[`qualification/batch-sweep-20261018/`](qualification/batch-sweep-20261018/).
At B8, K3's model drafts change nothing measurable (62.5-64.8 against
63.7-63.9 tok/s).

## All served models

| Served name | Swap in | Decode, B1 | Of ideal floor | Prefill, 7-8K prompt | RAIS v1.1 (VALID) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kimi-k3.1-pro` | 28.8 s | 13.1 tok/s | 41% | 556 tok/s | 60.75 |
| `kimi-k3` | 25.4 s | 16.5 tok/s | 52% | 770 tok/s | 61.88 |
| `glm-5.3` | 25.7 s | 24.2 tok/s | 22% | 1,139 tok/s | 43.86 |
| `glm-5.3-flash` | 12.5 s | 53.7 tok/s | 22% | 2,840 tok/s | 50.91 |
| `deepseek-v4.1-flash` | 12.9 s | 56.1 tok/s | 60% | 12,014 tok/s | 56.22 |
| `k-exaone-2.0` | 20.7 s | 27.6 tok/s | 49% | 966 tok/s | 64.50 |
| `a.x-k2` | 14.5 s | 33.3 tok/s | 31% | 1,352 tok/s | 45.74 |
| `solar-open-2` | 9.5 s | 62.0 tok/s | 36% | 3,026 tok/s | 53.88 |
| `mimo-v2.6-pro` | 10.3 s | 30.0 tok/s | 20% | 1,048 tok/s | 42.73 |
| `mimo-v2.6-flash` | 6.0 s | 60.0 tok/s | 15% | 2,614 tok/s | 42.52 |
| `hy4-preview` | 13.8 s | 16.3 tok/s | 19% | 1,068 tok/s | 48.96 |
| `hy4-fp8` | 32.0 s | 15.4 tok/s | 21% | 1,185 tok/s | 44.16 |
| `gemma-4-31b` | 4.8 s | 35.8 tok/s | 50% | 1,816 tok/s | 39.51 |
| `gemma-4-26b-a4b` | 4.8 s | 97.3 tok/s | 17% | 5,203 tok/s | 41.50 |
| `ling-3.0-flash` | 7.1 s | 78.8 tok/s | 18% | 6,507 tok/s | 43.84 |
| `ling-3.0-flash-fin` | 27.6 s | 85.8 tok/s | 20% | 7,255 tok/s | 51.07 |
| `ling-3.1-flash` | 31.1 s | 38.2 tok/s | 22% | 2,486 tok/s | 48.20 |
| `ling-3.2-air` | 25.9 s | 112.4 tok/s | 16% | 7,766 tok/s | 44.40 |
| `sage-s2.1-flash` | 28.3 s | 68.3 tok/s | 29% | 3,059 tok/s | 53.30 |
| `laguna-s-2.1` | 6.8 s | 49.6 tok/s | 17% | 3,244 tok/s | 48.11 |
| `muse-glimmer-30b` | 4.8 s | 41.1 tok/s | 55% | 2,317 tok/s | 53.12 |
| `qwen3.8-max` | 19.8 s | 14.2 tok/s | 40% | 789 tok/s | 61.14 |
| `qwen3.8-27b` | 4.8 s | 43.7 tok/s | 54% | 2,427 tok/s | 53.07 |
| `qwen3.8-flash` | 9.1 s | 48.9 tok/s | 9% | 3,466 tok/s | 30.87 |

- Rows are certified VALID RAIS v1.1 fleet sweeps on a quiet 16-Spark fleet:
  Wave-9 ([`qualification/releases/wave9-f86338362/`](qualification/releases/wave9-f86338362/))
  for 15 models, Wave-7H ([`qualification/releases/wave7h-b33686ea2/`](qualification/releases/wave7h-b33686ea2/))
  for `k-exaone-2.0`, `gemma-4-31b`, `gemma-4-26b-a4b` and `laguna-s-2.1`, and
  Wave-6 ([`qualification/releases/wave6-ededce093/`](qualification/releases/wave6-ededce093/))
  for `hy4-fp8`, `ling-3.0-flash-fin`, `ling-3.1-flash`, `ling-3.2-air` and `sage-s2.1-flash`.
- Cold boot / swap in across the Wave-9 / Wave-7H canonical basket spans 4.8-28.8 s
  (`cold_boot_s`, 4.8-32.0 s including the five Wave-6 models), down from 16-46 s (79 s max) on the October swaps.
  Warm cached follow-up turns at 137.7K take 4.7-5.1 s to first token (0.3-0.9 s
  for a short cached turn; 0.05-0.31 s on the Wave-9 `warm_8k` sweep), and a
  990,881-token Kimi K3 prompt prefills from cold in 16.2 minutes (971.6 s).
- Qwen 3.8 Flash is internal only, by its license.

### Pure C11 + Zero-NVIDIA NVRM + `skl2` 16× GB10 Fleet RAIS v1.2 All-Weights Basket (release `73c53668c`, 31/56 VALID)

Expanding the canonical basket to all **56 weight-backed models** (`v1.2-all-weights`, where unrun models score `0.0` in Strict Fleet RAIS) and sweeping the 12 newly wired `16x-gb10-1x100g` lanes at single commit `73c53668c` lifts **Strict Fleet RAIS from `19.60` (`19/56`, `37.57%` weight) to `28.78` (`31/56`, `58.01%` weight, `+9.18` / `+46.8%`)** with **Covered Mean `49.62`** (`Base R 40.64`, `P1 36.23`, `P2 69.43`, `P3 40.35`, `P4 45.35`, `P5 65.64`, `30/31` batch-invariant, `0` serving errors). Receipt: [`qualification/releases/wave7b-v12-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave7b-v12-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl).

| Newly Certified Model (`73c53668c`) | Swap in | B1 Decode | B1 Spec | B8 Agg | 8K Prefill | Usable KV / rank | Batch-Inv | **RAIS v1.2** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `sage-s2.1-flash` | 8.0 s | 58.9 tok/s | 84.3 tok/s | 179.4 tok/s | 2,922 tok/s | 83.0 GiB | True | **55.06** |
| `amazon-ergo` | 100.8 s | 19.6 tok/s | 28.5 tok/s | 68.6 tok/s | 784 tok/s | 72.2 GiB | True | **53.03** |
| `ling-3.1-flash` | 9.3 s | 32.5 tok/s | 52.1 tok/s | 105.8 tok/s | 1,618 tok/s | 66.1 GiB | True | **48.60** |
| `ling-3.0-flash-fin` | 6.0 s | 73.6 tok/s | 98.7 tok/s | 262.1 tok/s | 5,252 tok/s | 86.1 GiB | True | **48.52** |
| `muse-spark` | 8.4 s | 24.2 tok/s | 39.8 tok/s | 87.7 tok/s | 773 tok/s | 77.8 GiB | False | **47.11** |
| `ling-3.2-air` | 4.0 s | 94.1 tok/s | 142.3 tok/s | 353.4 tok/s | 5,327 tok/s | 96.2 GiB | True | **43.96** |
| `step-5-preview` | 9.9 s | 27.3 tok/s | 35.4 tok/s | 97.4 tok/s | 613 tok/s | 71.4 GiB | True | **42.73** |
| `minimax-m3.1-flash` | 64.5 s | 37.1 tok/s | 53.6 tok/s | 101.9 tok/s | 1,300 tok/s | 95.2 GiB | True | **39.24** |
| `nemotron-3.5-super-vl` | 3.4 s | 65.5 tok/s | 95.9 tok/s | 289.8 tok/s | 402 tok/s | 32.0 GiB | True | **37.55** |
| `qwen4-35b-a3b` | 3.1 s | 91.6 tok/s | 132.1 tok/s | 425.5 tok/s | 5,133 tok/s | 105.9 GiB | True | **34.75** |
| `nemotron-3-nano-omni` | 2.9 s | 109.0 tok/s | 146.6 tok/s | 432.1 tok/s | 902 tok/s | 24.0 GiB | True | **34.75** |
| `raon-1-mini` | 2.7 s | 127.1 tok/s | 184.7 tok/s | 492.3 tok/s | 3,385 tok/s | 107.8 GiB | True | **34.03** |

### Pure C11 + Zero-NVIDIA NVRM + `skl2` 16× GB10 Fleet RAIS v1.1 (release `73c53668c`, 19/19 VALID)

Full 19/19 single-commit `VALID` fleet certification running 100% pure C11 + `skl2` directly over the Linux open GPU kernel module (`NVRM`) with **zero NVIDIA user-space libraries** (`0` `libcuda`, `libcudart`, `cuBLAS`, `NCCL`, or `nvcc`), `0` serving errors, and `0` GPU VA faults:

- **Wave-7B (`73c53668c`, 2026-12-15T04:43Z–05:40Z, `cmetric = 97.02`):** **51.66 RAIS** (new all-time Pure C11 + NVRM + `skl2` record, **`+0.74`** vs Wave-6Y `50.92`, `+0.99` vs Wave-6P `50.67`, **`+1.32`** vs historic Wave-7H CUDA `50.34`, and **`+5.51`** vs Wave-9 CUDA Strict `46.15`; `19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **51.66**, `Base R 43.82` (`+1.06`), `P1 38.91` (`1c 90.86` all-time tail-jitter record), `P2 70.06`, `P3 42.45`, `P4 50.11` (`+3.12`), `P5 63.14` (`+3.81`, `5a 53.27`, `5b 55.02`), **`19/19` (`100.0%`) batch-invariant**; `DeepSeek-V4.1-Flash-1214` contract/special-span/drafter upgrade (`40.2 GiB/rank` KV, `PF8k 11,130 tok/s`, `PF32k 17,900 tok/s`), `FP8_B16` prefill collective wire compression + API BPE prefix token cache, `mimo_mx4` quad-broadcast MMA B-permutation fix, `glm52` (`a.x-k2`) exact BF16 wire prefix determinism, clean-idle fast `model_swap` activation (`5a +7.14`), and `skl2c` Wave 36–42 `cmetric = 97.02` Q-streamed prefill, 16–32w occupancy & cyclic conv; **10 models now surpass historic CUDA**: **`gemma-4-31b` `51.46`** (`+3.18`, `+11.95` vs CUDA), **`ling-3.0-flash` `51.20`** (`+3.38`, `+7.36` vs CUDA), **`mimo-v2.6-pro` `48.57`** (`+1.72`, `+5.84` vs CUDA), **`solar-open-2` `58.67`** (`+1.31`, `+4.79` vs CUDA), **`qwen3.8-flash` `35.22`** (`+4.35` vs CUDA), **`muse-glimmer-30b` `56.12`** (`+4.24`, `+3.00` vs CUDA), **`gemma-4-26b-a4b` `42.68`** (`+1.63`, `+1.18` vs CUDA), **`a.x-k2` `46.50`** (`+1.33`, `+0.76` vs CUDA), **`qwen3.8-27b` `53.37`** (`+0.92`, `+0.30` vs CUDA), **`deepseek-v4.1-flash` `56.36`** (`+0.56`, `+0.14` vs CUDA); plus **`k-exaone-2.0` `63.99`** (`+0.28`), **`qwen3.8-max` `60.25`** (`+0.62`), **`kimi-k3.1-pro` `59.28`** (`+0.85`), **`kimi-k3` `57.96`** (`+0.33`), `laguna-s-2.1` `47.29` (`+2.37`), `hy4-preview` `45.54` (`+2.36`), `glm-5.3-flash` `49.69`, `mimo-v2.6-flash` `42.04`, `glm-5.3` `40.74`). Receipt: [`qualification/releases/wave7b-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave7b-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6Y (`2afccf832`, 2026-12-13T22:35Z–23:35Z, `cmetric = 96.25`):** **50.92 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.92**, `Base R 42.76`, `P1 38.81` (`1c 90.77`), `P2 71.67` (`2b-i 40.75`), `P3 42.47`, `P4 46.99`, `P5 59.33`, `19/19` (`100.0%`) batch-invariant; atomic multi-token SSE batching, `64 MiB` `SO_SNDBUF` tap streaming, submission-latched `high_prior_alpha` verify sizing, and `skl2c` Wave 26–35 `cmetric = 96.25`). Receipt: [`qualification/releases/wave6y-2afccf832/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6y-2afccf832/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6P (`05e6a284e`, 2026-12-13T07:56Z–08:52Z, `cmetric = 94.61`):** **50.67 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.67**, `Base R 42.61`, `P1 38.30`, `P2 71.16` (`2b-i 40.40`), `P3 42.59`, `P4 46.95`, `P5 58.99`, `19/19` (`100.0%`) batch-invariant; fused balance active-expert compaction & warp-parallel MoE finalize staging, pipelined FP8 `32x64`/`64x64` MMA dispatch, single-wave 3-stream KDA causal conv fusion, plus `skl2c` Wave 23–25 `ureg`/`UISETP`/`BRA.U` & `R2UR`). Receipt: [`qualification/releases/wave6p-05e6a284e/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6p-05e6a284e/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6M (`0928f7f92`, 2026-12-09T08:32Z–09:51Z):** **50.47 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.47**, `Base R 42.52`, `P1 38.82`, `P2 70.51` (`2b-i 39.58`), `P3 42.16`, `P4 46.58`, `P5 59.07`, `19/19` (`100.0%`) batch-invariant; TP16 `D41MxReady` speculative tree verify unlock + active-expert-compacted `d41_cell_mx_*`, `MiMo-v2.6` 64K/32K split-KV guard, and `GLM-5.3` FP8 fused shared-expert batch finalize). Receipt: [`qualification/releases/wave6m-0928f7f92/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6m-0928f7f92/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6L (`33aa0cd9d`, 2026-12-09T05:40Z–07:31Z):** **50.43 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.43**, `Base R 42.45`, `P1 38.58`, `P2 70.60`, `P3 42.18`, `P4 46.58`, `P5 58.95`, `19/19` (`100.0%`) batch-invariant; 16-row skinny `r16` KDA/MLA/shared-expert multi-GEMV lookup across `Kimi-K3`/`K3.1` & `GLM-5.3-Flash` and `MiMo-v2.6` `rows >= 16` Tensor-Core MXFP4 HMMA expert dispatch). Receipt: [`qualification/releases/wave6l-33aa0cd9d/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6l-33aa0cd9d/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6K (`a622c7c93`, 2026-12-09T03:20Z–04:43Z):** **50.37 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.37**, `Base R 42.35`, `P1 38.64`, `P2 70.57`, `P3 42.00`, `P4 46.40`, `P5 59.04`, `19/19` (`100.0%`) batch-invariant; 160-CTA wave-aligned `glm52_shared_down_finalize_fp8_r8`, `GlmAttentionOutputC` MMA (`rows >= 9`), `g5n_multipart_mma_32x64`, `g4_exact_gate_out_r8` + `g4_gqa_decode` at `B=16`, and `8 ms` `B=1` tree `rows <= 16` skinny budget). Receipt: [`qualification/releases/wave6k-a622c7c93/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6k-a622c7c93/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6J (`b26034bdd`, 2026-12-08T23:24Z–2026-12-09T00:21Z):** **50.34 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.34**, `Base R 42.38`, `P1 38.37`, `P2 70.29`, `P3 41.96`, `P4 46.81`, `P5 59.15`, `19/19` (`100.0%`) batch-invariant; `rows<=16` skinny lookup jitter guard, `SparkSpeculationFrameScore` neural trunk depth scoring, and `GLM-5.3-Flash` `rows<=16` KDA skinny multi-GEMV & `rows<=8` 3-launch FP8 active-expert MoE finalize). Receipt: [`qualification/releases/wave6j-b26034bdd/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6j-b26034bdd/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6I (`924502b42`, 2026-12-08T20:58Z–21:54Z):** **50.21 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.21**, `Base R 42.55`, `P1 38.62`, `P2 69.35`, `P3 42.08`, `P4 46.95`, `P5 58.83`, `19/19` (`100.0%`) batch-invariant; `B=8` batch-frame slope calibration & 0-ms 4-gram lookup preservation, and `B=16` KDA/MLA/shared-expert fusion across GLM-5.3, GLM-5.3-Flash, and Kimi K3/K3.1). Receipt: [`qualification/releases/wave6i-924502b42/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6i-924502b42/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6G (`4a87ed5a4`, 2026-12-08T14:26Z–15:39Z):** **50.12 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **50.12**, `Base R 42.44`, `P1 38.27`, `P2 69.19`, `P3 42.00`, `P4 47.05`, `P5 59.00`, `19/19` (`100.0%`) batch-invariant; `B=16` active-expert compaction & SMEM-hoisted MLA `kv_b` chain fusion, chat-native endpoint invariance on `qwen3.8-flash`). Receipt: [`qualification/releases/wave6g-4a87ed5a4/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6g-4a87ed5a4/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-6F (`8a415e92c`, 2026-12-08T12:00Z–12:56Z):** **49.89 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **49.89**, `Base R 42.43`, `P1 38.96`, `P2 68.50`, `P3 41.57`, `P4 46.76`, `P5 58.35`, `18/19` batch-invariant; SM121 `cmetric` 93.95 codegen, 16-byte dynamic/static SMEM alignment & zero-GPR `.reuse` latch hardening, flexible TP parameterization). Receipt: [`qualification/releases/wave6f-8a415e92c/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave6f-8a415e92c/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5Z (`b332554ce`, 2026-12-07T05:31Z–06:41Z):** **49.81 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **49.81**, `Base R 42.31`, `P1 38.89`, `P2 68.37`, `P3 41.17`, `P4 46.88`, `P5 58.65`, `18/19` batch-invariant; KV livelock fix, `cmetric` 90.48 FA-2 K/V overlap & `<=128`-reg recurrent chunked MMA, `skl2c` `opt_dedup_phys`/trans-alias fixes, full BF16 adapter sync). Receipt: [`qualification/releases/wave5z-b332554ce/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5z-b332554ce/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5U (`9c7c0aded`, 2026-12-06T21:50Z–22:45Z):** **49.16 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **49.16**, `Base R 41.52`, `P1 38.15`, `P2 68.55`, `P3 39.71`, `P4 46.71`, `P5 57.08`, `16/19` batch-invariant; 256t parallel Qwen3.8-Flash indexer, GigaChat4 prefill RoPE fix, batched skinny decode). Receipt: [`qualification/releases/wave5u-9c7c0aded/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5u-9c7c0aded/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5T (`5600adb97`, 2026-12-06T20:37Z–21:36Z):** **49.11 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **49.11**, `Base R 41.35`, `P1 37.64`, `P2 68.69`, `P3 39.71`, `P4 46.70`, `P5 57.45`, `16/19` batch-invariant; B1 skinny `r1` specialization, GLM-5.3 MoE occupancy, indexer/d41 pipelining). Receipt: [`qualification/releases/wave5t-5600adb97/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5t-5600adb97/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5S (`41a499125`, 2026-12-06T19:34Z–20:28Z):** **49.06 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **49.06**, `Base R 41.32`, `P1 37.84`, `P2 68.87`, `P3 39.72`, `P4 46.40`, `P5 56.75`, `17/19` batch-invariant; `skl2c` FSETP/dom-CSE + Blackwell QMMA FP8/MXFP8/MXFP4 prefill). Receipt: [`qualification/releases/wave5s-41a499125/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5s-41a499125/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5J.1 (`ddb3e2cf7`, 2026-12-05T04:55Z–05:55Z):** **48.79 RAIS** (`19/19 VALID`, `100.0%` coverage, Strict Fleet RAIS **48.79**, `Base R 40.91`, `P1 37.36`, `P2 68.42`, `P3 39.29`, `P4 46.08`, `P5 57.85`, `17/19` batch-invariant; native Blackwell QMMA FP8/MXFP8/MXFP4 prefill + RDMA prefetch overlap). Receipt: [`qualification/releases/wave5j1-ddb3e2cf7/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5j1-ddb3e2cf7/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5I (`3e3ea4771`, 2026-12-05T01:55Z–02:56Z):** **48.05 RAIS** (`19/19 VALID`, `100.0%` coverage, `Base R 40.71`, `P1 36.83`, `P2 64.24`, `P3 39.08`, `P4 46.22`, `P5 61.17`, `17/19` batch-invariant). Receipt: [`qualification/releases/wave5i-3e3ea4771/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/wave5i-3e3ea4771/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5H (`e84f26744`, 2026-12-04T19:42Z–20:47Z):** **48.49 RAIS** (`19/19 VALID`, `100.0%` coverage, `Base R 40.56`, `P1 37.11`, `P2 66.93`, `P3 38.90`, `P4 45.68`, `P5 60.49`, `18/19` batch-invariant). Receipt: [`qualification/releases/e84f26744/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/e84f26744/rais-fleet-16x-gb10-1x100g.jsonl).
- **Wave-5G (`e03a52ae0`, 2026-12-04T14:48Z–15:53Z):** **48.50 RAIS** (`19/19 VALID`, `100.0%` coverage, `Base R 40.55`, `P1 37.19`, `P2 67.08`, `P3 38.94`, `P4 45.53`, `P5 60.37`, `18/19` batch-invariant). Receipt: [`qualification/releases/e03a52ae0/rais-fleet-16x-gb10-1x100g.jsonl`](qualification/releases/e03a52ae0/rais-fleet-16x-gb10-1x100g.jsonl).
- **Comparison vs historic Wave-9 CUDA 13.0 reference (`52.15` covered on 15/19 = 88.5% weight, `46.15` strict, `P5 59.08`):** Pure C11 + Zero-NVIDIA NVRM + `skl2` beats Wave-9 CUDA on **Strict Fleet RAIS** (`51.66` vs `46.15`, **`+5.51`**), surpasses historic Wave-7H CUDA (`51.66` vs `50.34`, **`+1.32`**), reaches **`Base R 43.82`**, **`P1 38.91`** (`1c 90.86`), **`P4 50.11`**, and **`P5 63.14`** (beating Wave-9 CUDA `P5 59.08` by **`+4.06`**), achieves **`19/19` (`100.0%`) batch-size bit-invariance**, and beats CUDA on **ten** basket models individually in this single-commit snapshot (`gemma-4-31b` `51.46` vs Wave-7H `39.51`, `+11.95`; `ling-3.0-flash` `51.20` vs `43.84`, `+7.36`; `mimo-v2.6-pro` `48.57` vs `42.73`, `+5.84`; `solar-open-2` `58.67` vs `53.88`, `+4.79`; `qwen3.8-flash` `35.22` vs `30.87`, `+4.35`; `muse-glimmer-30b` `56.12` vs `53.12`, `+3.00`; `gemma-4-26b-a4b` `42.68` vs `41.50`, `+1.18`; `a.x-k2` `46.50` vs `45.74`, `+0.76`; `qwen3.8-27b` `53.37` vs `53.07`, `+0.30`; `deepseek-v4.1-flash` `56.36` vs `56.22`, `+0.14`). All waves are tracked per-model chronologically in [`qualification/rais_history.jsonl`](qualification/rais_history.jsonl).

| Model | Swap in | B1 Decode | B1 Spec | B32 Agg | 8K Prefill | Usable KV / rank | Batch-Inv | W5G | W5H | W5I | W5J.1 | W5S | W5T | W5U | W5Z | W6F | W6G | W6I | W6J | W6K | W6L | W6M | W6P | W6Y | **W7B** | Δ vs W9/7H CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kimi-k3.1-pro` | 27.7 s | 14.2 tok/s | 29.2 tok/s | 0.0 tok/s | 629 tok/s | 6.9 GiB | True | 55.98 | 57.17 | 56.14 | 55.64 | 56.84 | 56.97 | 56.16 | 57.83 | 58.19 | 58.18 | 58.40 | 58.36 | 58.12 | 58.12 | 58.21 | 58.32 | 58.43 | **59.28** | −1.47 |
| `glm-5.3` | 24.5 s | 21.9 tok/s | 30.3 tok/s | 0.0 tok/s | 1,022 tok/s | 10.0 GiB | True | 41.52 | 40.17 | 39.91 | 42.12 | 39.91 | 40.64 | 41.06 | 41.70 | 41.57 | 41.55 | 41.54 | 41.42 | 41.71 | 41.81 | 41.54 | 40.92 | 41.51 | **40.74** | −3.12 |
| `glm-5.3-flash` | 12.2 s | 51.9 tok/s | 68.8 tok/s | 0.0 tok/s | 2,609 tok/s | 65.6 GiB | True | 46.28 | 46.73 | 45.11 | 47.34 | 48.91 | 47.45 | 47.89 | 47.80 | 47.78 | 48.65 | 48.98 | 48.91 | 48.75 | 49.05 | 48.57 | 49.94 | 49.92 | **49.69** | −1.22 |
| `deepseek-v4.1-flash` | 12.4 s | 48.5 tok/s | 88.3 tok/s | 0.0 tok/s | 11,130 tok/s | 40.2 GiB | True | 53.72 | 53.25 | 51.59 | 53.00 | 52.78 | 53.65 | 53.24 | 54.93 | 54.37 | 54.07 | 55.50 | 55.49 | 53.88 | 53.95 | 54.79 | 55.78 | 55.80 | **56.36** | **+0.14** |
| `kimi-k3` | 27.5 s | 14.3 tok/s | 32.2 tok/s | 0.0 tok/s | 654 tok/s | 9.8 GiB | True | 55.23 | 55.27 | 57.33 | 55.62 | 54.04 | 54.74 | 56.51 | 56.69 | 57.06 | 56.73 | 56.93 | 57.33 | 57.27 | 57.79 | 57.25 | 57.39 | 57.63 | **57.96** | −3.92 |
| `qwen3.8-27b` | 6.3 s | 44.6 tok/s | 113.2 tok/s | 0.0 tok/s | 2,681 tok/s | 94.1 GiB | True | 50.33 | 49.79 | 49.45 | 48.62 | 49.98 | 49.60 | 50.96 | 50.11 | 50.12 | 51.05 | 50.74 | 51.10 | 50.78 | 51.48 | 51.63 | 51.80 | 52.45 | **53.37** | **+0.30** |
| `qwen3.8-max` | 18.9 s | 14.3 tok/s | 23.4 tok/s | 0.0 tok/s | 786 tok/s | 22.0 GiB | True | 58.18 | 56.15 | 56.68 | 56.37 | 59.35 | 56.00 | 56.13 | 58.53 | 58.39 | 58.17 | 58.60 | 60.24 | 59.58 | 58.20 | 59.23 | 58.07 | 59.63 | **60.25** | −0.89 |
| `hy4-preview` | 12.0 s | 15.6 tok/s | 20.8 tok/s | 0.0 tok/s | 944 tok/s | 46.1 GiB | True | 43.40 | 44.30 | 45.01 | 43.99 | 43.98 | 44.72 | 44.10 | 45.64 | 43.85 | 43.68 | 43.44 | 43.39 | 43.79 | 42.38 | 43.59 | 43.66 | 43.18 | **45.54** | −3.42 |
| `mimo-v2.6-flash` | 4.4 s | 57.5 tok/s | 78.5 tok/s | 0.0 tok/s | 2,835 tok/s | 90.4 GiB | True | 40.10 | 40.58 | 41.88 | 37.90 | 41.07 | 41.00 | 41.23 | 41.05 | 41.18 | 41.71 | 39.15 | 41.38 | 41.39 | 41.33 | 42.06 | 41.00 | 42.97 | **42.04** | −0.48 |
| `mimo-v2.6-pro` | 8.9 s | 28.0 tok/s | 38.7 tok/s | 0.0 tok/s | 889 tok/s | 66.9 GiB | True | 46.57 | 44.16 | 40.98 | 44.39 | 43.96 | 46.93 | 46.33 | 45.04 | 44.58 | 44.81 | 44.88 | 44.45 | 44.87 | 44.18 | 44.79 | 46.41 | 46.85 | **48.57** | **+5.84** |
| `gemma-4-31b` | 3.4 s | 35.0 tok/s | 61.5 tok/s | 0.0 tok/s | 2,304 tok/s | 94.2 GiB | True | 46.24 | 46.33 | 47.01 | 46.62 | 46.16 | 46.31 | 46.14 | 46.74 | 47.14 | 48.21 | 49.13 | 48.47 | 48.42 | 48.28 | 48.42 | 48.85 | 48.28 | **51.46** | **+11.95** |
| `gemma-4-26b-a4b` | 3.4 s | 94.6 tok/s | 154.5 tok/s | 0.0 tok/s | 6,095 tok/s | 98.2 GiB | True | 37.58 | 40.23 | 31.76 | 39.08 | 39.79 | 40.39 | 40.67 | 39.60 | 39.83 | 39.49 | 40.90 | 40.42 | 40.82 | 40.89 | 40.38 | 40.84 | 41.05 | **42.68** | **+1.18** |
| `ling-3.0-flash` | 5.6 s | 73.6 tok/s | 111.3 tok/s | 0.0 tok/s | 5,261 tok/s | 86.1 GiB | True | 49.31 | 40.87 | 47.88 | 48.60 | 49.75 | 47.03 | 46.32 | 47.01 | 49.77 | 50.46 | 45.46 | 46.50 | 47.44 | 49.16 | 48.38 | 48.75 | 47.82 | **51.20** | **+7.36** |
| `a.x-k2` | 13.8 s | 30.9 tok/s | 36.8 tok/s | 0.0 tok/s | 1,149 tok/s | 53.1 GiB | True | 40.10 | 40.27 | 41.64 | 41.09 | 41.87 | 44.85 | 41.72 | 44.52 | 44.33 | 44.79 | 45.42 | 44.67 | 45.39 | 47.02 | 45.18 | 45.29 | 45.17 | **46.50** | **+0.76** |
| `k-exaone-2.0` | 20.0 s | 26.0 tok/s | 33.1 tok/s | 0.0 tok/s | 1,018 tok/s | 10.0 GiB | True | 62.57 | 59.04 | 62.92 | 62.95 | 61.14 | 60.24 | 59.45 | 63.30 | 61.97 | 61.84 | 59.55 | 61.25 | 63.36 | 63.15 | 64.00 | 63.90 | 63.71 | **63.99** | −0.51 |
| `solar-open-2` | 8.2 s | 60.1 tok/s | 80.3 tok/s | 0.0 tok/s | 2,504 tok/s | 68.1 GiB | True | 52.19 | 55.37 | 55.62 | 55.52 | 56.22 | 55.00 | 55.67 | 53.39 | 54.75 | 54.36 | 55.72 | 57.01 | 58.08 | 58.35 | 56.35 | 56.00 | 57.36 | **58.67** | **+4.79** |
| `qwen3.8-flash` | 7.0 s | 48.2 tok/s | 71.1 tok/s | 0.0 tok/s | 3,074 tok/s | 82.2 GiB | True | 16.65 | 27.53 | 20.39 | 28.83 | 28.55 | 30.08 | 30.81 | 29.59 | 32.64 | 35.94 | 35.44 | 35.54 | 35.06 | 35.32 | 35.54 | 35.88 | 35.97 | **35.22** | **+4.35** |
| `laguna-s-2.1` | 5.4 s | 47.9 tok/s | 66.5 tok/s | 0.0 tok/s | 3,592 tok/s | 87.0 GiB | True | 43.76 | 44.74 | 41.86 | 44.24 | 45.41 | 45.37 | 44.86 | 45.27 | 44.32 | 45.09 | 46.73 | 43.87 | 44.99 | 44.78 | 46.63 | 45.03 | 44.92 | **47.29** | −0.82 |
| `muse-glimmer-30b` | 3.4 s | 38.1 tok/s | 63.5 tok/s | 0.0 tok/s | 2,943 tok/s | 94.1 GiB | True | 50.57 | 50.94 | 52.32 | 49.75 | 51.12 | 50.11 | 50.43 | 50.70 | 50.92 | 50.60 | 51.44 | 50.71 | 52.90 | 51.33 | 51.61 | 52.50 | 51.88 | **56.12** | **+3.00** |

### Pure C11 + `skl2` Frontier Model Catalog (Driver & Packer Status on `main`)

In addition to the 19 canonical models certified `VALID` on the 16× GB10 fleet above (and the 5 Wave-6 certified variants `hy4-fp8`, `ling-3.0-flash-fin`, `ling-3.1-flash`, `ling-3.2-air`, `sage-s2.1-flash`), the following frontier model families have Pure C11 + `skl2` TP16 serving drivers and pure-C packers landed on `main` and are staged for fleet RAIS qualification (no speeds are claimed until a committed 16× GB10 receipt exists):

| Model family | Precision / Architecture | Speculation / Drafter | Current status |
| --- | --- | --- | --- |
| **Amazon Ergo** | MXFP4 (`ergo.mxfp4.tp16`) | Ergo-DSpark | Driver + Packer Ready · Packed on Cold-RAID5 |
| **Meta Muse Spark Open** | 816B/42B NVFP4 (`muse_spark.nvfp4.tp16`) | DFlash2 / DSpark | Driver + Packer Ready · Packed on Cold-RAID5 |
| **MiniMax M3.1-Flash** | NVFP4 (`minimax_m31_flash.nvfp4.tp16`) | DFlash2 | Driver + Packer Ready · Packed on Cold-RAID5 |
| **Step 5 Preview** | FP8 + CSA (`step5_preview.fp8.tp16`) | 3× MTP | Driver + Packer Ready · Packed on Cold-RAID5 |
| **NVIDIA Nemotron-3.5 Super VL** & **Nemotron-3 Nano Omni** | 120B/12B NVFP4 & 30B/3B BF16 | Nemotron-Labs-Sigma (3B & 8B block-diffusion) | Driver + Packer Ready · Packed on Cold-RAID5 |
| **Qwen4-35B-A3B** | NVFP4 + FP8-PLE (`qwen4_35b.nvfp4.tp16`) | DFlash2 (`qwen4_35b_dflash2.bf16.tp1`) | Driver + Packer Ready · Packed on Cold-RAID5 |
| **Krafton Raon-1-Mini** & **Raon-1-Nano** | MXFP8 MoE & BF16 + PLE | 4-stream DFlash2 | Live on 16× GB10 (Verified) · Packed on Cold-RAID5 (Mini + DFlash2 + Nano) |
| **Inkling-2-Small** & **Inkling-2-Mini** | 594B/17B NVFP4 + MXFP8 | Inkling-2-Mini DFlash2 | Driver + Packer Ready · Drafter Packed |
| **Mistral Large 4 1T-A52B** | 1T/52B NVFP4 + MXFP4 | 3-layer DSpark MTP | Driver + Packer Ready |
| **ERNIE 5.5 Flash Preview** | 280B/14B MXFP4 + FP8, 4-stream mHC | 3-layer DSpark MTP | Live on 16× GB10 (Verified) · Packed on Cold-RAID5 + DSpark |
| **GigaChat4-37B-A4B** & **GigaChat4-708B-A41B** | FP8/BF16 (37B-A4B) & FP8 (708B-A41B) | 1-layer MTP | Driver + Packer Ready · 37B-A4B + MTP Packed on Cold-RAID5 |
| **HY4-Flash** | FP8/BF16, Compressed Indexer + SWA MLA + IHC + Engram | Context lookup | Driver + Packer Ready · Packed on Cold-RAID5 |
| **Beam-1.0-501B-A23B** | BF16/FP8, 5:1 SWA-512 + NoPE scalable-softmax + 256E MoE | Context lookup | Driver + Packer Ready |
| **Keye-VL-671B-A37B** | FP8, 61L Dense MLA + 256E MoE | Context lookup | Driver + Packer Ready |

Ideal floors, from the active parameters each rank reads per token (K3:
104.2B active, of which 48.6B are routed experts, per its model contract):

| Model | Formats | Non-expert params | Active expert params | GB per rank per token | Ideal floor |
| --- | --- | ---: | ---: | ---: | ---: |
| `glm-5.3` | FP8 | 17.5B × 1 B | 22.7B × 1 B | 2.51 | 109 tok/s |
| `glm-5.3-flash` | FP8 | 7B × 1 B | 11B × 1 B | 1.12 | 243 tok/s |
| `kimi-k3` | BF16 spine, MXFP4 experts | 55.6B × 2 B | 48.6B × 0.53 B | 8.56 | 32 tok/s |
| `hy4-preview` | MXFP8 | 24B × 1.03 B | 25B × 1.03 B | 3.15 | 87 tok/s |
| `gemma-4-31b` | BF16, dense | 30.7B × 2 B | – | 3.84 | 71 tok/s |
| `gemma-4-26b-a4b` | BF16 | 1.9B × 2 B | 1.9B × 2 B | 0.47 | 575 tok/s |
| `ling-3.0-flash` | BF16 | 2.6B × 2 B | 2.5B × 2 B | 0.64 | 428 tok/s |
| `muse-glimmer-30b` | BF16, dense | 29.2B × 2 B | – | 3.65 | 75 tok/s |
| `qwen3.8-27b` | FP8, dense | 27B × 1 B | – | 1.69 | 162 tok/s |

## Mac Studio

One Mac Studio, Apple M5 Ultra with 256 GB, runs Qwen3.8-27B whole (TP1, the
publisher's BF16 weights, 53.8 GB pack) through the Metal backend and the
single-device stage runner ([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md)).
It is not served yet (TECHDEBT, Mac Studio deployment). Qwen3.8-27B runs
every projection of up to 64 rows on the row-independent tensor-unit tile
(owner decision 2026-10-27), so B1, every batch row and every verify frame
share one set of bits. Receipt:
[`qualification/metal/qwen38_27b/3b09cd778/`](qualification/metal/qwen38_27b/3b09cd778/)
(decode, prefill, batches, speculation and numerics).

| | |
| --- | --- |
| Streaming read | 1,144 GB/s from a 16 GiB GPU buffer (median of seven) |
| Decode, B1 | 18.12 tok/s: 256 tokens after a 1,024-token prompt, median of three after a warm-up (20.12 with the one-row GEMV, which verify frames could not match) |
| Decode roofline | 51.25 GB of weights plus 0.39 GB of KV and recurrent state per token at the bench's mean context = 51.64 GB / 1,144 GB/s = 22.16 tok/s; measured 81.8% of it |
| Prefill, 1,024 tokens | 1,424 tok/s, one 1,024-row chunk |
| Prefill, 8,192 tokens | 1,498 tok/s, four 2,048-row chunks, attention on the tensor operations |
| Prefill roofline | compute-bound: the projections run on the M5 tensor operations at 95 TFLOPS in isolation (2048 x 5120 x 16384); the weights are read once per chunk |

Decode by batch size: each sequence decodes 128 tokens after its own
1,024-token prompt, median of three runs after a warm-up. The roofline is the
weight stream alone, 22.27 tok/s per sequence at any batch, since the weights
are read once per step for up to 64 rows:

| Sequences | Step | Per sequence | Aggregate | Of the roofline | Identical to solo decode |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 55.1 ms | 18.15 tok/s | 18.2 tok/s | 81.3% | 1 of 1 |
| 2 | 56.1 | 17.81 | 35.6 | 79.8% | 2 of 2 |
| 4 | 58.2 | 17.17 | 68.7 | 76.9% | 4 of 4 |
| 8 | 61.7 | 16.21 | 129.6 | 72.6% | 8 of 8 |
| 16 | 69.2 | 14.45 | 231.1 | 64.7% | 16 of 16 |
| 32 | 87.6 | 11.42 | 365.3 | 51.1% | 32 of 32 |
| 64 | 144.8 | 6.91 | 441.9 | 30.9% | 64 of 64 |

- Every row of every step runs the same row-tile arithmetic, so every
  batched sequence decodes exactly its solo tokens at every batch size, and
  repeated runs give identical tokens. B4 to B64 cost what they did with
  the one-row GEMV at B1 and B2 (the same kernels ran them); B1 and B2 are
  5 ms slower.
- Above 16 sequences the per-sequence work takes over: at B64 the gated delta
  rule's FP32 state (3.1 MB per layer and sequence, read and written each
  step) costs about 27 ms of the step and decode attention about 14 ms.

Speculation from the request's own context: lookup drafts over the prompt
and the generated text, sized by the serving path's frame chooser, verified
in one frame and kept with the recurrent replay. Greedy, 256 tokens, median
of three runs after a warm-up; the tokens with speculation are identical to
those without it in every run of every prompt:

| Prompt | Without speculation | With speculation | Frames | Drafts accepted |
| --- | ---: | ---: | ---: | --- |
| Whole-file rewrite (`tools/token_prompts.c`, 933 tokens) | 18.11 tok/s | 222.69 tok/s | 13 | 258 of 297 |
| Prose (42-token request) | 18.15 | 18.14 | 3 | 0 of 12 |
| `design` (summary) | 18.11 | 19.37 | 16 | 18 of 88 |
| `code` (review) | 18.04 | 19.48 | 11 | 20 of 75 |
| `korean` (summary) | 18.12 | 19.14 | 18 | 15 of 119 |
| `rules` (analysis) | 18.02 | 20.28 | 22 | 31 of 167 |

| Verify frame rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frame | 54.9 ms | 55.5 ms | 56.6 ms | 58.3 ms | 61.8 ms | 72.2 ms | 114.2 ms |
| Keeping every row | 1.4 ms | 1.5 ms | 1.6 ms | 2.0 ms | 2.7 ms | 4.2 ms | 7.3 ms |

A frame computes each row with the same row tiles as a one-row step and
reads the weights once, so a 32-row frame costs 1.32 one-row steps (with
the one-row GEMV it ran eight-row GEMV passes: 238.8 ms, and the rewrite
reached 103.7 tok/s). The comparison of both designs is in
[`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md#decode-and-prefill-by-row-count).

Numerics, teacher-forced over 5,636 positions of four prompts (700 to 2,040
tokens; the first half of each prompt by prefill, the rest by decode),
against a CPU reference of the same BF16 precision policy that ran twice
with different FP32 reduction orders. The rule is relative to the floor,
in two legs: mean KL at most 2 times the floor's, top-1 disagreement at most
1.5 times, and the share of positions where the candidate is further from the
reference than the other variant at most 0.5 plus 3 block standard errors
([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md#qualification-on-one-m5-ultra)):

| Comparison (against reference A) | Mean KL | Top-1 | Target log-prob change, mean / max | Leg A: KL and top-1 ratio to floor, paired sigma | Leg B: same | Verdict |
| --- | ---: | ---: | --- | --- | --- | --- |
| Reference B (the floor) | 0.0395 | 97.75% | 0.145 / 16.4 | | | |
| Metal | 0.0332 | 97.96% | 0.135 / 20.6 | 0.84 / 0.91, -3.4 | 0.98 / 1.13, +0.7 | pass |
| Probe: rows 0 and 1 of `layers.31.ffn_down` swapped | 0.0327 | 97.78% | 0.135 / 22.0 | 0.83 / 0.98, -4.1 | 0.98 / 1.09, -0.5 | passes: inside the BF16 noise |
| Control: rows 0 and 1 of every layer's `ffn_down` swapped | 0.177 | 91.41% | 0.597 / 18.3 | 4.49 / 3.81, +96 | 5.01 / 3.87, +108 | fails, as required |
| Control: every row of `layers.31.ffn_down` moved by one | 0.599 | 85.65% | 1.08 / 27.1 | 15.2 / 6.37, +188 | 17.5 / 6.34, +197 | fails, as required |
| FP32 activations (diagnostic) | 0.0568 | 97.37% | | | | |

- Metal agrees with reference A on 98.87% of the positions where A and B
  agree with each other. Its paired share against A is 0.454: it is closer to
  A than B is.
- Greedy continuations of 128 tokens match both reference variants token
  for token on `code` and `rules`. On `design` the variants part after 45
  tokens and Metal follows B to the end; on `korean` they part after 55 and
  Metal follows A for 100 tokens.
- Every Metal kernel matches a float64 reference within its derived
  tolerance at the model's shapes, each one's corrupted-input control fails,
  and the projections' rows are bit-independent of the batch, with and
  without row tiles (119 cases). The shared BF16 conversion matches its
  contract on all 2^32 FP32 inputs (`bf16_convert.txt`).

### Gemma 4 26B A4B on one Mac Studio

Gemma 4 26B A4B (text, TP1, the publisher's BF16 weights, 50.5 GB pack) on
the same Studio through the same runner. Receipt:
[`qualification/metal/gemma4_26b/662c49da2/`](qualification/metal/gemma4_26b/662c49da2/).

| | |
| --- | --- |
| Decode, B1 | 92.73 tok/s: 256 tokens after a 1,024-token prompt, median of three after a warm-up; with main's NaN-preserving BF16 conversion (abce321a5) 91.5 to 91.6 against 92.2 to 92.5, interleaved (TECHDEBT) |
| Decode roofline | 7.65 GB of active weights (8 of 128 experts per layer, and the tied head) plus 0.23 GB of KV per token at the bench's mean context = 7.88 GB / 1,143 GB/s = 145.0 tok/s; measured 63.9% of it |
| Prefill, 1,024 tokens | 1,128 tok/s, one chunk |
| Prefill, 8,192 tokens | 1,113 tok/s, 2,048-row chunks; the experts run one GEMV per route, so a chunk reads an expert once for every row routed to it (TECHDEBT) |

Decode by batch size, 128 tokens per sequence after its own 1,024-token
prompt, median of three runs after a warm-up; the single-sequence roofline is
the weight stream alone, 149.5 tok/s:

| Sequences | Step | Per sequence | Aggregate | Identical to solo | Exact rows: step, aggregate, identical |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 10.83 ms | 92.36 tok/s | 92.4 tok/s | 1 of 1 | 10.82 ms, 92.4 tok/s, 1 of 1 |
| 2 | 13.31 | 75.13 | 150.3 | 2 of 2 | 13.28, 150.6, 2 of 2 |
| 4 | 19.40 | 51.56 | 206.2 | 0 of 4 | 16.99, 235.5, 4 of 4 |
| 8 | 27.42 | 36.47 | 291.8 | 1 of 8 | 25.69, 311.4, 8 of 8 |
| 16 | 42.68 | 23.43 | 374.9 | 3 of 16 | 45.74, 349.8, 16 of 16 |
| 32 | 76.44 | 13.08 | 418.6 | 7 of 32 | 88.00, 363.7, 32 of 32 |
| 64 | 136.40 | 7.33 | 469.2 | 13 of 64 | 162.94, 392.8, 64 of 64 |

- From three rows the fast path runs the tensor-unit projection, whose
  rounding differs from the solo GEMV's, and here that changes the tokens of
  most sequences, with first differing tokens up to 5.6 nats apart: a
  rounding difference flips one of the BF16 router's near-tied experts, and
  the output follows the other expert. The exact-rows ladder decodes every
  step as a verify frame (every row in the GEMV passes that compute it as a
  one-row step does) and gives every sequence its solo tokens at every batch
  size, which shows the batch itself is exact. It is also faster at four and
  eight rows (TECHDEBT). Repeated runs give identical tokens.

Speculation from the request's own context, greedy, 256 tokens, median of
three runs after a warm-up; with speculation every run's tokens are
identical to those without it:

| Prompt | Without speculation | With speculation | Frames | Drafts accepted |
| --- | ---: | ---: | ---: | --- |
| Whole-file rewrite (`tools/token_prompts.c`, 1,072 tokens) | 92.25 tok/s | 322.97 tok/s | 25 | 254 of 263 |
| Prose (42-token request) | 93.94 | 93.87 | 2 | 1 of 8 |
| `design` (summary) | 92.26 | 93.59 | 11 | 9 of 31 |
| `code` (review) | 90.92 | 90.75 | 3 | 0 of 3 |
| `korean` (summary) | 93.07 | 103.07 | 21 | 34 of 63 |
| `rules` (analysis) | 90.68 | 90.43 | 4 | 1 of 10 |

A frame costs more than a step from two rows on (10.8 ms for one row, 13.0
for two, 16.2 for four, 23.4 for eight, 39.3 for 16, 68.1 for 32), since every
extra row reads eight more experts per layer, so the chooser's first probe in
a match class is one draft; on text the lookup cannot predict the probes
cost 0.1 to 0.3%.

Numerics, teacher-forced over the 5,636 positions of four prompts against a
numpy reference of the publisher's eager BF16 rounding, run in two reduction
orders (a, b) and with b's experts pinned to a's (bp)
([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md#gemma-4-26b-a4b)). The
reduction order alone changes the router's choice at 18.3% of the layer and
position decisions, so with free routes the floor is 0.31 nats and a
corrupted run hides in it; pinned, the floor is 0.063:

| Comparison (against reference a) | Mean KL | Top-1 | Leg a: KL and top-1 ratio to floor, paired sigma | Leg b: same | Verdict |
| --- | ---: | ---: | --- | --- | --- |
| Free routes: reference b (the floor) | 0.3065 | 86.00% | | | |
| Free routes: Metal | 0.3530 | 85.27% | 1.15 / 1.05, +0.3 | 1.18 / 1.03, +1.6 | pass |
| Pinned: reference bp (the floor) | 0.0627 | 94.27% | | | |
| Pinned: Metal | 0.0585 | 94.46% | 0.93 / 0.97, +1.1 | 0.96 / 0.92, +0.3 | pass |
| Pinned: Metal, 64-row prefill chunks | 0.0557 | 94.38% | 0.89 / 0.98, -0.8 | 0.99 / 1.00, +0.4 | pass |
| Pinned probe: rows 0 and 1 of `layers.11.ffn_down` swapped | 0.0572 | 94.36% | 0.91 / 0.98, +1.0 | 0.95 / 0.91, +0.5 | passes: inside the BF16 noise |
| Pinned control: rows 0 and 1 of every layer's `ffn_down` swapped | 0.1049 | 91.08% | 1.67 / 1.56, +36 | 1.88 / 1.54, +41 | fails, as required |
| Pinned control: every row of `layers.11.ffn_down` moved by one | 3.439 | 52.79% | 55 / 8.2, +425 | 59 / 8.2, +443 | fails, as required |
| Pinned control: experts 0 and 1 of every layer's `moe_w2` swapped | 0.6665 | 78.55% | 10.6 / 3.7, +99 | 11.4 / 3.7, +84 | fails, as required |

- Every Metal kernel matches a float64 reference within its derived
  tolerance at the model's shapes (including every Gemma projection shape at
  1, 4, 9, 64 and 512 rows), and each one's corrupted-input control fails.
- Qwen3.8-27B on that revision gave byte-identical teacher logits and
  greedy output to its GEMV receipt and the same speculative frames
  ([`qualification/metal/qwen38_27b/662c49da2_unchanged/`](qualification/metal/qwen38_27b/662c49da2_unchanged/)).
  Gemma's teacher logits (free and pinned) and greedy output at 3b09cd778,
  after the projection family was introduced, are byte-identical to this
  receipt ([`qualification/metal/gemma4_26b/3b09cd778_unchanged/`](qualification/metal/gemma4_26b/3b09cd778_unchanged/)).

## Accuracy

- **Release gate:** each release is compared with the build it replaces on
  six fixed prompts for all 16 models. Release `9b253f5b4` reproduced the
  short prompts bit for bit on every model and all six on K3, GLM 5.3 Full
  and DeepSeek V4.1 Flash; on the two long prompts the other models' log-probs
  moved (at most 0.49 nats on a chosen token) and near ties flipped, with
  COMPSEC-17 at the recorded scores except Muse Glimmer 30B (16 against 17).
  The new build repeats itself exactly, cached or cold
  ([`qualification/releases/9b253f5b4/`](qualification/releases/9b253f5b4/)).
- **ds4_eval, 92 questions** (GPQA Diamond, SuperGPQA, AIME 2025, COMPSEC),
  served by SparkPipe: Qwen 3.8 Max 82/92 and Qwen 3.8 Flash 79/92 (greedy,
  16,000-token budget;
  [`qualification/ds4_eval/runs/`](qualification/ds4_eval/runs/)). The core
  models run the 92 once their prefill and decode reach 50% of roofline. For
  reference, Kimi K3 on Kimi's own API scores 81/92 (sampled).
- **Number formats** are accepted only by a teacher-forced A/B against a
  same-precision floor. GLM 5.3 Flash FP8 experts against BF16: KL 0.0087,
  96.8% top-1 agreement, no NLL change: accepted
  ([`qualification/ab/flash-w1/REPORT.md`](qualification/ab/flash-w1/REPORT.md)).
  K3 attention with a single bf16 probability matrix: KL 0.0042 against
  floors of 0.0013-0.0037 and NLL change −0.0009 [−0.0046, +0.0038] nats over
  1,713 positions up to 137K context: no measurable loss. In production
  since 2026-10-18.

## KV cache and long context

| | |
| --- | --- |
| Sharding | each node holds 1/16 of a sequence's MLA latent, split by context |
| Windows | K3 and GLM 5.3 Full 1,048,576 tokens on pools of 20,480 pages of 64 tokens per node (2.1 and 7.3 GiB); a needle at 998K (K3) and 1.01M (GLM 5.3 Full) is found after a cold prefill of 66 and 55 minutes |
| K3 1M prompt, prefill-only fleet | 990,881 tokens with a needle at the middle: streamed prefill of every prompt token but the last 16.2 minutes (971.6 s, two passes of 30,976 rows a node; MLA attention 694 s, KDA 137 s, MLP and experts 139 s on the GPU; faster nodes attend some of the slower nodes' rows), then the last token as a one-row wave; first token after 975.7 s, answer found 16.3 minutes (979.1 s) after the request; 258,339 tokens: one 144.8 s pass, first token after 147.3 s, answer after 150.0 s; the 16 nodes serve no decode meanwhile |
| Pages | lanes share one physical page pool; pages beyond it park on NVMe |
| K3 follow-up turn, cached prefix | 4.7-5.1 s at 137.7K (299-316 s cold); 8.0 s for 1,872 new tokens at 337K (982 s cold) |
| Prefix restored after a model swap | 137,600 tokens in 2.7 s |
| Short chat turn, cached | 0.3-0.9 s (6.6 s cold) |

Limits today: K3's recurrent-state store fills after about 977 checkpointed
requests in one conversation, after which the request fails, and the
snapshot store's chain links grow with the square of the chain length.

## First token of a turn

The first token of a request is the sum of five parts, which
`tools/turn_floor.py` reads from the engine's own log
([`docs/AGENT_TURN_BENCHMARK.md`](docs/AGENT_TURN_BENCHMARK.md)): the
request reaching the engine (send), its wait for a first admitted wave
(queue), its wait for a prefix to come back from NVMe (restore), the prefill
waves over the new tokens, and the one-row wave of the last prompt token,
whose result is the first token. An adapter without checkpoints (GLM 5.3
Full) has no separate last wave: its last token rides in the last prefill
wave.

Measured so far: one cold request (2026-11-21, release c2b714343, 16 Sparks;
receipt in
[`qualification/turn-floor-20261121/`](qualification/turn-floor-20261121/)).

| Qwen 3.8 Max, 20,000 tokens, nothing cached | |
| --- | ---: |
| First token | 31.83 s (628 tok/s over the prompt) |
| Send, queue, restore | 1.6 ms, 0.6 ms, none |
| Prefill, ten waves | 31.73 s; a 2,048-row wave takes 3.10-3.23 s of service (635-660 tok/s), and 3 ms pass between the waves in all |
| The last token's wave | 101 ms (92 ms of service) |
| Decode after it | 12.0 tok/s |

The prefill waves are 99.7% of that cold prompt's first token.

The engine's log of the same 33 seconds shows a second client's 5-token
request that arrived 2.4 s into the prefill, at the same priority. Its own
work was 155 ms for its prefill wave and 570 ms for a chain of 7 tokens.
They returned after 975 ms and 3.75 s: each step first waited for the long
request's wave in flight to return, 0.8 s of one and the whole 3.2 s of the
next. The API closed the request 11.1 s after accepting it.

### One rank on one GB10 (2026-11-22)

The turn floor of Qwen 3.8 27B FP8 on one rank
([receipts](qualification/turn-floor-20261122/README.md)). Nothing here
stands for a sixteen-rank lane.

One GB10, one rank, GPU alone:

| New tokens | First token at 8,000 tokens of context | at 120,000 | Largest part |
| --- | ---: | ---: | --- |
| 1 | 547 ms | 804 ms | the request's first wave, 404 and 518 ms |
| 40 | 551 ms | 823 ms | the request's first wave, 409 and 539 ms |
| 500 | 967 ms | 1,628 ms | the request's first wave, 821 and 1,337 ms |
| 5,000 | 5,853 ms | 11,241 ms | five prefill waves, 5,711 and 10,951 ms |
| none, whole prompt cached | 254 ms | 404 ms | the last token's wave, 250 and 390 ms |

A one-row wave is 135 ms of that rank's work at 8,000 tokens and 270 ms at
120,000. A request's first wave costs about 250 ms more at either length:
105 ms pass between its dispatch and the rank's work on it, and resuming a
session with new tokens makes the wave itself about 140 ms longer. On this
rank that start cost, not the new tokens, is the largest part of a small
turn. It is the session's recurrent state, 154.9 MB on a lane of one rank,
read through the state store at admission and written where the request
keeps a new state, with a SHA-256 over all of it each time
(`docs/AGENT_TURN_BENCHMARK.md`).

Decode ran at 7.3 tok/s plain and 18.5 as served at 8,000 tokens, 3.7 and
10.5 at 120,000. Prefill ran at 970 tok/s on a cold 8,000-token prompt, 618
while a session grew to 120,000, and 457 for 5,000 new tokens there. A
second request sharing 45,500 of an opening's 46,000 tokens resumed at
32,768, the last state checkpoint, and took 18.5 s where the first took
56.3 s. After an engine stop and start the first turn waited 121 ms for the
session's state and re-read no page.

An earlier run the same day, with the GPU shared, checked the instruments
against the engine's own log: `POST /v1/cache/state`, the `cache` object of
a completion and the miss ledger through a chat layer agreed with it. The
engine's wait behind a background wave did not: it read 0 for a request
that waited 538 ms at the rank. It is fixed, and on the timed run it read
142 ms for a probe sent during a background prefill and 0 for five sent
alone.

Not yet measured on the fleet: a turn on a cached session (first token
against context and new tokens), restores from NVMe, decode against context,
the session and subagent openings, and the other six models. The K3
follow-up line under "KV cache and long context" is from October and stays
until K3 is measured again.

## How the numbers are measured

- Tool: [`tools/api_serving_perf.py`](tools/api_serving_perf.py) against each
  model's engine endpoint. `b1_o256`: one greedy request, 256 tokens,
  decode rate after the first token. `ttft6000`: one cold prompt of about
  7,400 tokens, prompt tokens over time to first token. `streamsNxM`: N
  concurrent requests of M tokens, aggregate over the window in which every
  stream is decoding.
- Holds: one exclusive fleet lock per measurement, quiet fleet, arms
  interleaved, the KV snapshot tier wiped between arms of an A/B. B1 varies
  5-10% between holds, so ratios come from one hold.
- Speculation is always reported separately from plain decode, per workload.

## Planning projections

The following values guide architecture choices and are not measurements.

### GLM 5.3 Flash TP16 decode

The site's throughput figures come from this table. It assumes that the M1
and M2 work lands, but short of their exit targets: kernels at 75% of memory
bandwidth where M1 asks for 80%, and all-reduces that do not overlap compute.
None of the projected values is measured.

A step takes the bytes each rank reads, at 75% of 273 GB/s, plus 92
all-reduces, plus 0.5 ms of host work:

- **Kernels at 75% of memory bandwidth.** Today the batch harness reaches
  128 GB/s (47%) at B1 and 151 GB/s (55%) at B8, and its last recorded B256
  step, 302 ms, ran at about 30%. The skinny BF16 GEMV already runs at
  234 GB/s, and the grouped expert kernel at 260 GB/s on its own.
- **All-reduces on GPU-initiated RDMA**, at 25 µs per round: the "tens of
  microseconds" that [`docs/GLM5_NEXT_ROOFLINE.md`](docs/GLM5_NEXT_ROOFLINE.md)
  expects once the CPU relay leaves the critical path. B1 takes one direct
  round. From B8 up, a reduce-scatter plus all-gather is cheaper: two rounds,
  with 1.875 times the payload on the wire, 14/15 of it through the rank's
  100 Gb/s switched port.
- **0.5 ms of host work per step**, with several decode steps per submission.
- 1K context, and no speculative decoding.

| Streams | Bytes per rank | Kernels | All-reduces | Step | Projected tok/s | Per stream | Ceiling | Measured |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.18 GB | 10.7 ms | 3.2 ms | 14.4 ms | 70 | 70 | 125 | 55.0 |
| 8 | 5.6 GB | 27.4 ms | 5.4 ms | 33.3 ms | 240 | 30 | 390 | 174-176 |
| 64 | 18.6 GB | 90.8 ms | 11.4 ms | 102.7 ms | 623 | 9.7 | 940 | - |
| 128 | 22.3 GB | 108.9 ms | 18.1 ms | 127.5 ms | 1,004 | 7.8 | 1,560 | - |
| 256 | 25.1 GB | 122.6 ms | 31.6 ms | 154.7 ms | 1,655 | 6.5 | 2,780 | - |

The bytes and the ceiling are from the batch roofline in
`docs/GLM5_NEXT_ROOFLINE.md`. The measured column is the current build
(hold BW, 2026-10-18, below); B16 measures 226-227 tok/s.

At 70% or 80% of bandwidth the projections move by about 5% either way: 66 to
73 tok/s at B1, and 1,570 to 1,740 at B256. The M1 and M2 exit criteria in
[`docs/ROADMAP.md`](docs/ROADMAP.md) (100, 300, 750 and 2,200 tok/s) are 80% of
the ceiling for the whole step, collectives included, so they sit above this
projection. The site rounds it to 70, 240, 620, 1,000 and 1,650.

## Target gates

These are architecture requirements, not measured results:

| Gate | Target |
| --- | ---: |
| Promote a configured nonresident model to ready | at most 60 s |
| Read model shards from the external pooled tier | at least 20 Gb/s useful |
| Internal hot KV allocation | 2.5 TB per Spark |
| Internal active model-shard allocation | 1.0 TB per Spark |
| External direct model tier | at least 1.0 TB per Spark |
| Mixed fleet: Spark prefill with Mac Studio decode | faster end to end than either pool alone |

Promotion timing includes shard access, verification, rank-local placement,
driver and communicator binding, prewarm, all-rank agreement, and atomic ready
publication. A copy-only storage benchmark does not close the model-promotion
gate.

The mixed-fleet comparison runs the same checkpoint, precision, request shape,
context, output length, batching policy and timing boundary on the Sparks
alone, the Studios alone and the mixed fleet. No analytical bandwidth ratio
closes that gate.

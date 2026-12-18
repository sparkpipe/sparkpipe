# The `skl2` Programming Language

*A K&R-Style Manual and Reference for `skl2c-1.3` (`sklc-4.0`, Blackwell `sm_120a` / `sm_121a`)*

---

## Preface

`skl2` is a small, general-purpose GPU kernel language designed for high-performance inference and model training on NVIDIA Blackwell (`sm_120a` / `sm_121a`). Its compiler (`skl2/compiler_c/`, built as `./build/skl2c`) is a self-contained, 8-thread parallel pure C11 compiler that lowers `.skl2` source directly to native 128-bit SASS machine code, ELF64 cubins, kernel manifests, and C99 launch headers—without `nvcc`, without C++, without PTX, and without a register spiller.

Like C, `skl2` is not a "very high level" language, nor a "big" one. It provides only the fundamental abstractions that map cleanly onto Blackwell hardware: 32-bit and 64-bit register values, uniform datapath (`UDP`) offloading, short vectors, explicit global and shared memory operations with cache policies, warp shuffles, block and cluster barriers, asynchronous `LDGSTS` and `UTMALDG` (`TMA`) global-to-shared copies with `SYNCS` mbarrier phase tracking, global floating-point atomics and fire-and-forget reductions (`ATOMG`/`REDG`), Tensor Core matrix multiply-accumulate (`HMMA`, `QMMA.SF`, `OMMA.SF`), and Programmatic Dependent Launch (`PDL`). On top of this imperative core sits a small declarative layer—codecs, epilogues, versioned primitives, selection policies, and model manifests—that binds kernels into self-describing, reproducible C99 bundles.

`skl2` refuses to hide machine costs. Every kernel declares its exact thread-block size and register budget; exceeding that budget is a compile-time error (`E_REG_SPILL`), never a silent spill to local memory. Every kernel is checked statically for PDL ordering hazards, dead registers, excessive nesting or cyclomatic complexity, and copy-pasted code subtrees. Repository code-size budgets (`tests/test_code_size.py`) track inference (`SKL2_CEILING`) and training (`SKL2_TRAIN_CEILING` for `skl2/train/`) independently so training bring-up never crowds inference drivers.

This manual follows the organization of Kernighan and Ritchie's *The C Programming Language*. Chapter 1 is a tutorial introduction through working kernels. Chapters 2 through 6 cover types, expressions, control flow, macros and templates, memory and synchronization, and Tensor Core / numeric intrinsics. Chapter 7 describes the declarative architecture layer. Chapter 8 explains the Blackwell machine interface, uniform datapath offloading, instruction scheduling, cubin layout, and C99 integration. Chapter 9 documents the `kLLM 0.1` training kernel stack (`skl2/train/`), its C11 host bridge, and the `kLLM 0.1` -> `1.0` language and runtime roadmap once hardware qualification items in `TECHDEBT.md` close. Appendices A, B, and C provide the formal grammar, complete intrinsic and standard-library tables, and the `skl2c` CLI and diagnostic reference.

---

## Chapter 1. A Tutorial Introduction

The quickest way to learn a language is to write programs in it. Every example in this chapter compiles directly with `skl2c` into a runnable `sm_121a` cubin and a pure C99 header.

### 1.1 Getting Started

Here is a complete `skl2` kernel that scales a `bf16` vector `x` by `alpha`, adds `y`, and writes the `bf16` result to `out`—one element per thread:

```c
kernel[256, 32] axpy_bf16(
    global u32* x,
    global u32* y,
    global u32* out,
    f32 alpha,
    u32 n
) {
    reg u32 idx = ctaid_x() * 256 + tid_x();
    if (idx >= n) { return; }
    reg f32 xv = bf16_to_f32(ldg16_stream(ptr_add(x, idx, 2)));
    reg f32 yv = bf16_to_f32(ldg16_stream(ptr_add(y, idx, 2)));
    reg f32 rv = fma(xv, alpha, yv);
    stg16(ptr_add(out, idx, 2), f32_to_bf16(rv));
}
```

Save this as `axpy.skl2` and compile it for `sm_121a`:

```sh
./build/skl2c \
    --arch sm_121a --stats \
    -o axpy.cubin \
    --manifest axpy.manifest \
    --emit-c-header axpy_launch.h \
    axpy.skl2
```

The compiler prints a one-line resource summary for each kernel:

```text
skl2c: 1 kernels compiled for sm_121a (3008B, sha256=...)
  axpy_bf16: insns=23 regs=32 block=256 smem=0 barriers=0
```

Notice several things immediately:

1. **The kernel header specifies exact hardware resources:** `kernel[256, 32]` declares a 1D block of `256` threads (`maxntid 256 1 1`) and a hard budget of `32` registers per thread.
2. **Pointers carry no element stride.** `global u32* x` is a 64-bit global device address (`u64` in registers). Address arithmetic is always explicit via `ptr_add(base, index, stride_bytes)`. Here each `bf16` element is `2` bytes, so `ptr_add(x, idx, 2)` computes `x + (u64)idx * 2`.
3. **Memory operations are explicit intrinsics.** `ldg16_stream` loads 16 bits with an evict-first (`EF`) streaming cache policy; `stg16` stores 16 bits. There is no implicit pointer dereference `*p` or `p[i]` on global memory.
4. **Local variables are explicitly allocated in registers** via `reg <type> <name> = <expr>;`.

### 1.2 Vectorized Bandwidth and Cache Policies

Scalar 16-bit loads waste memory transactions. On Blackwell, a single `ldg256_stream` loads 32 bytes (16 `bf16` values) into an 8-register `u32x8` vector:

```c
kernel[256, 48] scale_bf16_vec16(
    global u32* x,
    global u32* out,
    f32 scale,
    u32 vec16_count
) {
    reg u32 i = ctaid_x() * 256 + tid_x();
    if (i >= vec16_count) { return; }
    reg u32x8 v = ldg256_stream(ptr_add(x, i, 32));
    reg u32 r[8];
    unroll (k = 0..8) {
        reg f32 a = bf16_lo(v[k]) * scale;
        reg f32 b = bf16_hi(v[k]) * scale;
        r[k] = pack_bf16x2(a, b);
    }
    reg u32x8 packed = pack_u32x8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    stg256(ptr_add(out, i, 32), packed);
}
```

Here `reg u32 r[8];` declares a **register array** of 8 scalar registers (`r__0` through `r__7`). Register arrays are indexed only by compile-time constants—such as the `unroll (k = 0..8)` induction variable `k`—and compile to zero-overhead direct register references.

### 1.3 Software-Pipelined Loops (`pipeline for`)

Memory-bound streaming kernels hide DRAM latency by double-buffering global loads across loop iterations. `skl2` provides `pipeline for` to perform this transformation automatically:

```c
const LANES = 32;

kernel[128, 64] dot_bf16_warp(
    global u32* w,
    global u32* a,
    global u32* out,
    u32 chunks
) {
    reg u32 lane = lane_id();
    reg u32 row = ctaid_x() * 4 + warp_id();
    ureg u64 w_row = ptr_add(w, row * chunks, 32);
    reg f32 acc0 = 0.0f;
    reg f32 acc1 = 0.0f;
    pipeline for (reg u32 c = lane; c < chunks; c += LANES) {
        reg u32x8 wv = ldg256_stream(ptr_add(w_row, c, 32));
        reg u32x8 av = ldg256_persist(ptr_add(a, c, 32));
        unroll (k = 0..8) {
            acc0 = fma(bf16_lo(wv[k]), bf16_lo(av[k]), acc0);
            acc1 = fma(bf16_hi(wv[k]), bf16_hi(av[k]), acc1);
        }
    }
    reg f32 sum = warp_sum(acc0 + acc1);
    if (lane == 0) {
        stg16(ptr_add(out, row, 2), f32_to_bf16(sum));
    }
}
```

Because the leading statements of the `pipeline for` body are `ldg*` declarations and the loop has the form `c < limit; c += step`, `skl2` automatically allocates two register banks (`bank0` and `bank1`), issues loads for iteration `c + step` onto scoreboard barrier 5 while computing on iteration `c` (waiting on barrier 4), swaps banks on alternate iterations, and emits the two epilogue drains. Deeper multi-stage software pipelines (`2` to `4` stages in flight) can be requested explicitly with `pipeline(K) for (...)` (`K` in `2..4`; see §3.6).

Notice also the two cache hints: `ldg256_stream` (`EF`, evict-first) for weights read once, and `ldg256_persist` (`EL`/constant cache) for activations reused across rows.

### 1.4 Shared Memory and Block Reductions

Static shared memory is declared with `shared T name[N];` at kernel scope and accessed through `lds32`/`sts32` (or 64/128-bit variants) with explicit `barrier()` synchronization:

```c
kernel[256, 48] rmsnorm_row_bf16(
    global u32* x,
    global u32* weight,
    global u32* out,
    u32 dim,
    f32 eps
) {
    shared f32 red[8];
    reg u32 row = ctaid_x();
    reg u32 tid = tid_x();
    reg u32 wid = warp_id();
    reg u32 lane = lane_id();
    reg u64 x_row = ptr_add(x, row * dim, 2);
    reg u64 o_row = ptr_add(out, row * dim, 2);
    reg f32 sq = 0.0f;
    for (reg u32 i = tid; i < dim; i += 256) {
        reg f32 v = bf16_to_f32(ldg16_stream(ptr_add(x_row, i, 2)));
        sq = fma(v, v, sq);
    }
    reg f32 wsum = warp_sum(sq);
    if (lane == 0) { sts32(red, wid, wsum); }
    barrier();
    reg f32 total = 0.0f;
    unroll (w = 0..8) { total = total + lds32(red, w); }
    reg f32 inv = rsqrt(total * rcp(u32_to_f32(dim)) + eps);
    for (reg u32 i = tid; i < dim; i += 256) {
        reg f32 v = bf16_to_f32(ldg16_stream(ptr_add(x_row, i, 2)));
        reg f32 wt = bf16_to_f32(ldg16_persist(ptr_add(weight, i, 2)));
        stg16(ptr_add(o_row, i, 2), f32_to_bf16(v * inv * wt));
    }
}
```

### 1.5 Macros and Kernel Templates

`skl2` enforces strict DRY discipline (no duplicated 8-statement subtrees, maximum 80 statements per kernel). Shared logic is factored into **hygienic macros** and **kernel templates**:

```c
macro scale_store_bf16(out_ptr, idx, val, gain) {
    reg f32 scaled = val * gain;
    stg16(ptr_add(out_ptr, idx, 2), f32_to_bf16(scaled));
}

template kernel[256, 48] elem_act_tpl<USE_SILU>(
    global u32* x,
    global u32* out,
    f32 gain,
    u32 n
) {
    reg u32 idx = ctaid_x() * 256 + tid_x();
    if (idx >= n) { return; }
    reg f32 v = bf16_to_f32(ldg16_stream(ptr_add(x, idx, 2)));
    if constexpr (USE_SILU == 1) { v = silu(v); }
    scale_store_bf16(out, idx, v, gain);
}

instantiate elem_act_tpl<0> as elem_scale_bf16;
instantiate elem_act_tpl<1> as elem_silu_scale_bf16;
```

`macro` arguments are substituted by AST (call-by-name / pass-by-reference for registers, so macros can write out-parameters), while all local `reg`, `ureg`, `reg_array`, `shared`, and `for`-loop variables declared inside a macro are automatically alpha-renamed (`__m<id>_<name>`) to prevent capture.

### 1.6 Calling `skl2` from C99

Compiling with `--emit-c-header axpy_launch.h` produces a self-contained C99 header with typed launchers that pack constant bank 0 with exact parameter alignment and offsets:

```c
#include "axpy_launch.h"

SparkStatus RunAxpy(SparkDeviceQueue *q, const Skl2Module *mod,
                    SparkDeviceAddress x, SparkDeviceAddress y,
                    SparkDeviceAddress out, float alpha, uint32_t n)
{
    uint32_t grid_x = (n + 255u) / 256u;
    return Skl2Launch_axpy_bf16(q, mod, grid_x, 1u, 1u, 0u, 0u, x, y, out, alpha, n);
}
```

Alternatively, `--emit-embedded-h` embeds the `.cubin` bytes, `.manifest` text, kernel names, and ordinal enum directly as `static const uint8_t` arrays for single-binary C99 deployment.

---

## Chapter 2. Types, Operators, and Expressions

### 2.1 Lexical Conventions

Whitespace (` `, `\t`, `\r`, `\n`), line comments (`// ...`), and block comments (`/* ... */`) separate tokens. (Note: Sparkpipe's repository-wide lint `tests/test_no_source_comments.py` forbids comments in checked-in production `.skl2` files even though the lexer accepts them.)

**Identifiers** match `[A-Za-z_][A-Za-z0-9_]*`.

**Keywords (36):**
```text
as        break     codec     concept   const     constexpr default
else      epilogue  extends   false     for       fuse      global
if        import    instantiate kernel  macro     model     override
pipeline  policy    primitive private   reg       return    shared
template  true      unroll    ureg      use       variant   when
while
```

**Built-in Type Names (11):**
```text
u8   u16   u32   i32   u64   f32   f32x2   f32x4   u32x2   u32x4   u32x8
```

**Literals:**
- Decimal integers: `0`, `42`, `256u` (optional trailing `u`/`U`, 64-bit integer literals).
- Hexadecimal integers: `0x7FFFFFFF`, `0xFFFF0000u`.
- Floating-point literals: `0.0f`, `1.4426950408889634`, `1e-6`, `1e-20f` (must contain a decimal point or exponent; optional trailing `f`/`F`).
- Boolean literals: `true` (evaluates to integer `1`), `false` (evaluates to integer `0`).
- String literals: `"..."` (used in `import`, `policy`, `codec`, `epilogue`, `primitive`, and `model` blocks).

### 2.2 Scalar and Vector Types

Every runtime value in `skl2` occupies one or more 32-bit Blackwell general-purpose registers (`R0`–`R247`). There is no hidden struct layout in registers and no stack frame (`stack_bytes == 0` always).

| Type | Width (bits) | Registers | Register Alignment | Kernel Parameter ABI |
| :--- | :---: | :---: | :---: | :--- |
| `u8` | 8 (in 32b reg) | 1 | 1 | `u8`, 1 byte, align 1 |
| `u16` | 16 (in 32b reg) | 1 | 1 | `u16`, 2 bytes, align 2 |
| `u32` | 32 | 1 | 1 | `u32`, 4 bytes, align 4 |
| `i32` | 32 (signed) | 1 | 1 | `i32`, 4 bytes, align 4 |
| `f32` | 32 (IEEE-754) | 1 | 1 | `f32`, 4 bytes, align 4 |
| `u64` | 64 | 2 | 2 (even pair) | `u64`, 8 bytes, align 8 |
| `u32x2` | 64 | 2 | 2 | *(register-only)* |
| `f32x2` | 64 | 2 | 2 | *(register-only)* |
| `u32x4` | 128 | 4 | 4 | *(register-only)* |
| `f32x4` | 128 | 4 | 4 | *(register-only)* |
| `u32x8` | 256 | 8 | 4 | *(register-only)* |
| `global T*` | 64 | 2 (`u64`) | 2 | `ptr`, 8 bytes, align 8 |
| `blob[B, A]` | `B * 8` | *(const bank 0)* | *(n/a)* | `b8`, `B` bytes, align `A` |

> [!NOTE]
> `u8` and `u16` live in full 32-bit registers once loaded; their narrower widths affect parameter ABI packing and `ldg8`/`ldg16`/`stg8`/`stg16` memory width. Similarly, `global T*` (or `T*`) is always represented in registers as a `u64` address regardless of `T`.

#### 2.2.1 Typing and Scope Rules (`skl2c-1.3`)

`skl2c-1.3` enforces explicit typing and lexical hygiene at compile time with source `file:line` diagnostics:

- **No implicit float/integer mixing (`E_TYPE`):** Binary arithmetic, comparisons, and ternary branches reject mixing `f32` with integer registers (`u8`, `u16`, `u32`, `i32`, `u64`) or literals. Assigning an integer literal to `f32` (`reg f32 x = 1;`) or a float literal in integer context (`u * 0.5`, `u < 0.5`) is rejected with `E_TYPE`. Convert explicitly with `u32_to_f32(x)` / `i32_to_f32(x)`, or reinterpret bits with `u32_as_f32(x)` / `f32_as_u32(x)`.
- **Signed `i32` propagation:** Arithmetic (`+`, `-`, `*`, unary `-`), shifts (`>>` via `SHF.R.S32.HI`), comparisons (`<`, `<=`, `>`, `>=`), and ternaries preserve `i32` signedness when either operand is `i32`.
- **Bounds & arity checks:** Constant shift counts must lie in `0..31` (or `0..63` for `u64`, else `E_SHIFT_RANGE`). Vector and register-array indices must lie in `0..N-1` (`E_VEC_INDEX`). Built-in intrinsic calls validate exact argument counts (`E_ARG_COUNT`), and `@` attributes must be one of `@concept`, `@pdl`, `@cluster`, `@export` (`E_ATTR`).
- **Shadowing & duplicate definitions:** Redeclaring a variable in the same scope (`E_REDECL`), naming a local after a module `const` (`E_CONST_SHADOW`), or declaring duplicate top-level macros/kernels (`E_DUP_DEF`) is a compile error. Plain `if (const_cond) { reg ... }` keeps its declarations block-scoped (unlike `if constexpr`, which intentionally conditionally declares registers into the enclosing scope).

### 2.3 Declarations, Storage Classes, and Register Arrays

Inside a kernel or macro block, variables are declared with one of three storage specifiers:

```c
reg   f32  acc = 0.0f;          // per-thread register
ureg  u64  row_ptr = ptr_add(w, row, stride); // uniform-hinted register
reg   f32x4 tile[4];            // compile-time indexed register array (4 x f32x4)
shared f32 smem_buf[256];       // static CTA shared memory array (1024 bytes)
```

- **`reg` vs. `ureg` and automatic UDP offloading:** `ureg` marks warp-uniform values (such as base row pointers, grid strides, or tile coordinates), while `reg` declares general per-lane values. In `skl2c-1.3`, the compiler reserves `UR4..UR8` for hardware descriptors (`UR4:UR5` global memory descriptor, `UR6` block-scaled MMA byte selector, `UR7` `SR_SWINHI`, `UR8` cluster CTA base) and automatically offloads warp-uniform constants, kernel parameters (`LDCU`), special registers (`S2UR`), and integer address/index expressions onto the Blackwell Uniform Datapath (`UR9..UR62`: `UIADD3`, `UIMAD`, `USHF`, `ULOP3`, `UMOV`, `R2UR`) in every kernel with `regs >= 16`, relieving vector register pressure and saving vector ALU issue slots.
- **Register arrays (`reg T a[N];`):** Expanded during lowering into `N` distinct scalar/vector declarations `a__0`, ..., `a__N-1`. Every subscript `a[expr]` must evaluate to a compile-time integer constant, or compilation fails with `E_CONST`.
- **Initialization:** `reg T x;` without an initializer allocates registers without emitting a `MOV`; assign before reading. A read that comes before the first assignment in source order is `E_UNINIT`; the check reads the source top to bottom and does not follow branches or loop back edges.
- **Zero-cost SR aliases:** A declaration `reg u32 tid = tid_x();` where `tid` is never reassigned binds directly to the cached special-register `Val` without allocating a second register or emitting a `MOV`.
- **Automatic last-use freeing:** The compiler performs last-use analysis at both kernel scope and nested block scope, immediately returning dead parameter registers, cached special registers, and locals to the LRU allocator once their last referencing statement finishes.

### 2.4 Constants and Compile-Time Meta-Expressions

Top-level `const` declarations are evaluated at compile time:

```c
const LANES = 32;
const TILE_BYTES = 16 * 128;
```

Meta-expressions support:
- Integer, float, boolean (`true`/`false`), and string literals.
- `const` names, template parameters, `unroll` variables, and `codec`/`epilogue` objects.
- Field access on `codec`/`epilogue` definitions (e.g., `BF16.code`, `BF16.group`, `E.needs_aux`).
- Unary `-`, `~`, `!`; binary `+`, `-`, `*`, `/` (integer division truncating toward zero when both operands are `int`, float division if either is `float`), `<<`, `>>`, `&`, `|`, `^`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`; and ternary `c ? a : b`.
- Integer constant folding uses 64-bit two's-complement wrapping arithmetic and propagates an unsigned 64-bit (`is_u64`) tag from `u`-suffixed literals and constants above `INT64_MAX`, using unsigned shifts, comparisons, and division whenever either operand is `is_u64`. Two cases where folding would change 32-bit register semantics are refused instead of folded: integer division by zero, and a comparison between a negative signed constant and a non-`u64` constant in `[0x80000000, 0xFFFFFFFF]` (`~0 == 0xFFFFFFFF` is true on a 32-bit register and false in 64-bit signed arithmetic). Inside a kernel body such a comparison runs on registers; where a constant is required it is `E_CONST`.

Any subexpression in a kernel body that evaluates to a compile-time constant is folded automatically before code generation.

### 2.5 Operators and Precedence

From lowest precedence to highest:

| Level | Operators | Associativity | Notes |
| :---: | :--- | :---: | :--- |
| 1 | `?:` | Right | **Eager** at runtime (see §2.6) |
| 2 | `\|\|` | Left | Short-circuits in `if`, `while`, and `for`; eager in value exprs |
| 3 | `&&` | Left | Short-circuits in `if`, `while`, and `for`; eager in value exprs |
| 4 | `\|` | Left | Bitwise OR (`LOP3` LUT `0xFC`) |
| 5 | `^` | Left | Bitwise XOR (`LOP3` LUT `0x3C`) |
| 6 | `&` | Left | Bitwise AND (`LOP3` LUT `0xC0`) |
| 7 | `==` `!=` | Left | `ISETP` / `FSETP`; yields `u32` `0`/`1` in exprs |
| 8 | `<` `>` `<=` `>=` | Left | Signed for `i32`, unsigned for `u32`/`u64`, float for `f32` |
| 9 | `<<` `>>` | Left | `SHF.L`; `>>` is arithmetic (`SHF.R.S32.HI`) for `i32`, logical (`SHF.R.U32.HI`) for unsigned |
| 10 | `+` `-` | Left | `IADD3` / `IADD.64` / `FADD` |
| 11 | `*` `/` | Left | `IMAD` / `FMUL`; `/` is **only** for `f32` (and compile-time meta-exprs) |
| 12 | `-` `~` `!` (unary) | Right | `-` (incl. `u64` via `IADD.64`) and `~` at runtime; `!` in meta-exprs / `policy` |
| 13 | `f(...)` `a[i]` `a.x` | Left | Calls, vector/reg-array indexing, `.x/.y/.z/.w` fields |

**Assignment operators** (statement-level only, not expressions): `=`, `+=`, `-=`, `*=`, `&=`, `|=`.

**Important runtime arithmetic semantics:**
- **No integer `/` or `%` at runtime.** Integer division/modulo is intentionally absent from Blackwell SASS (emits `E_INT_DIV`). Use shifts/masks for powers of two, or `u32_divmod(num, den, out_q, out_r)` from `stdlib/math.skl2` for arbitrary runtime divisors. `u32_divmod` is exact for every 32-bit numerator and divisor and takes no loop over the bits: a power-of-two divisor is a shift and a mask (about 14 instructions executed); any other divisor takes a 32-bit reciprocal from `rcp`, lowered by one part in 65,536 so that it can never exceed 2^32/d, refined by one Newton step in integers, then one high multiply and at most a few conditional subtractions (about 45 instructions). A zero divisor gives quotient `0xFFFFFFFF` and remainder `num`. `tests/test_u32_divmod_cuda.py` checks it on the device against a bit-serial division and, for every one of the 2^32 divisors, at the numerators where a reciprocal that is too large would first show; `tests/test_u32_divmod.py` runs the same kernels on the CPU backend. A division whose divisor does not change inside a loop still belongs outside it.
- **Float division `a / b`** compiles to `MUFU.RCP` followed by `FMUL` (approximate fast reciprocal). For 1-ULP finite normal division, use `rcp_nr1_f32` / `div_nr1_f32` from `stdlib/math.skl2` (note: one Newton-Raphson + residual step produces `NaN` on `0` or `±Inf` divisors rather than IEEE `±Inf`/`0`).
- **`u64` runtime operators:** `+`, `-`, unary `-` (`IADD.64 Rd, RZ, -Rb`), `&`, `|`, `^`, constant-shift `<<` / `>>` (`0..63`), and all six comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`). For `u32 * u32 -> u64`, use `mul_wide_u32(a, b)` or `ptr_add(base, idx, stride)`.
- **No implicit `u32` <-> `f32` conversions (`E_TYPE`).** Use `u32_to_f32(x)` for numeric conversion, or `u32_as_f32(x)` / `f32_as_u32(x)` for zero-cost bit reinterpretation.
- **Assignment keeps the width (`E_TYPE`).** A one-register integer widens to `u64` with zero extension. Any other change of width is an error: narrow with `u64_lo(x)` / `u64_hi(x)` or a component, and build a vector with a pack.
- **Unary `!` at runtime:** Use `x == 0` instead of `!x` in runtime expressions (`E_UNSUPPORTED_OP`); runtime unary operators are `-` and `~`.
- **Integer shift `>>`:** Arithmetic sign-extending (`SHF.R.S32.HI`) on `i32`, logical zero-filling (`SHF.R.U32.HI`) on unsigned types (`u8`/`u16`/`u32`/`u64`). Constant shift counts outside `0..31` (or `0..63` for `u64`) fail with `E_SHIFT_RANGE`.

### 2.6 Conditional Expressions (`?:`) — The Eager Evaluation Rule

> [!CAUTION]
> **Runtime `cond ? a : b` evaluates BOTH `a` and `b` eagerly** and selects the result with hardware `SEL`.

If `cond` is a compile-time constant, `skl2` folds the ternary and evaluates only the chosen branch. At runtime, however, both `a` and `b` are emitted before `SEL`:

```c
// BUG: FAULTS when ptr is null or idx >= n!
reg u32 v = (idx < n) ? ldg32_stream(ptr_add(ptr, idx, 4)) : 0;

// CORRECT: guard memory loads with an if statement
reg u32 v = 0;
if (idx < n) {
    v = ldg32_stream(ptr_add(ptr, idx, 4));
}
```

Use `?:` freely for register arithmetic, clamping, and address clamping (e.g., `((valid != 0) ? row : 0)`), and always use `if (...) { ... }` around any global or shared load or store. `skl2c-1.2` rejects any memory operation (`ldg*`, `lds*`, `stg*`, `sts*`, `dyn_lds*`, `dyn_sts*`, `atomg*`, `ldsm_*`, `cluster_lds32`, `ldgsts*`) inside a non-constexpr ternary branch with `E_EAGER_TERNARY_MEM`.

### 2.7 Vector Elements, Packing, and Bit-Casts

Vector registers expose their component 32-bit registers with zero instructions via either `.x`, `.y`, `.z`, `.w` or constant subscript `[0]`..`[7]`:

```c
reg f32x4 q = pack_f32x4(0.0f, 1.0f, 2.0f, 3.0f);
reg f32 a = q.x + q[3];         // q.x is q[0], q.w is q[3]
q.y = fma(a, 0.5f, q.y);        // vector components are valid lvalues

reg u32x4 v4 = ldg128_stream(ptr);
reg u32x2 lo = lo_u32x2(v4);    // zero-cost view of regs[0..1]
reg u32x2 hi = hi_u32x2(v4);    // zero-cost view of regs[2..3]

reg u64 p = u64_pack(lo_word, hi_word);
reg u32 plo = u64_lo(p);        // also p[0]
reg u32 phi = u64_hi(p);        // also p[1]
```

Note that `u64` also supports `[0]` / `[1]` indexing (`(ptr[0] | ptr[1]) != 0` is the idiomatic null-pointer test).

---

## Chapter 3. Control Flow

### 3.1 Statements, Blocks, and Hardware Reconvergence

Statements end with `;` or a compound `{ ... }` block. Every runtime `if`, `for`, and `while` automatically emits Blackwell structured reconvergence pairs (`BSSY` / `BSYNC`) up to the hardware limit of 16 nested barriers; exceeding depth 16 is a hard compile error (`E_SYNC_DEPTH`).

### 3.2 `if` and `else`

```c
if (cond) {
    ...
} else if (other_cond) {
    ...
} else {
    ...
}
```

Braces `{ ... }` are **always required** around every `if`, `else`, `for`, `while`, and `unroll` body (except `else if`).

In `if`, `while`, and `for` conditions, `&&` and `||` **short-circuit** cleanly—the compiler lowers them into sequential guarded tests so `if (ptr != 0 && ldg32_stream(ptr) != 0)` and `while (i < n && ldg32_persist(ptr_add(p, i, 4)) != 0)` never evaluate the right-hand side when the left-hand side decides the outcome.

The code generator applies three fast-path optimizations for runtime `if` with no `else`:
1. **Predicated early exit:** `if (cond) { return; }` compiles to a single `@P0 EXIT` (or `@P0 BRA EPILOGUE` when the kernel uses `preexit()`/`@pdl`, so `PREEXIT` runs before `EXIT` on every exit path).
2. **Predicated early break:** `if (cond) { break; }` compiles to a single `@P0 BRA ENDLOOP`.
3. **Predicated store block:** An `if (cond)` containing 1–8 pure store calls (`stg*`, `sts*`, `dyn_sts*`) with no nested loads compiles to predicated stores `@P0 STG` / `@P0 STS` with zero branches and zero reconvergence overhead.

### 3.3 Compile-Time Branching (`if constexpr`)

```c
if constexpr (HAS_BIAS == 1) {
    acc = acc + bf16_to_f32(ldg16_persist(ptr_add(bias, col, 2)));
} else {
    // omitted entirely from SASS when HAS_BIAS == 1
}
```

`if constexpr` requires its condition to evaluate at compile time (otherwise `E_CONST`) and discards the untaken branch before code generation—so the untaken branch may reference template-conditional parameters that do not exist in the other instantiation. A plain `if (c)` whose condition folds to a constant is also pruned, but `if constexpr` asserts that folding must succeed.

### 3.4 `for`, `while`, `break`, and `return`

```c
for (reg u32 i = 0; i < count; i += 1) {
    if (i == stop) { break; }
    ...
}

while (1) {
    reg u64 flag = ldg64_acq_sys(flag_ptr);
    if (flag >= target) { break; }
    nanosleep(64);
}
```

- `for` always declares its induction variable (`for (reg T v = init; cond; step)` or `for (T v = init; ...)` where storage defaults to `reg`). The step must be an assignment (`+=`, `-=`, `=`, etc.); there is no `i++` syntax.
- `break` exits the innermost `for` or `while` loop (`E_BREAK` outside a loop; `E_PIPELINE_BREAK` inside `pipeline for`).
- `return;` emits `EXIT` (or branches to the shared `EPILOGUE: PREEXIT; EXIT` if the kernel uses `preexit()`/`pdl_release()`/`@pdl`).

### 3.5 Compile-Time `unroll`

```c
unroll (k = 0..4) {
    acc[k] = fma(x[k], w[k], acc[k]);
}
```

`unroll (var = start..end)` iterates over half-open integer range `[start, end)`. Both bounds must be compile-time constants. Whenever the body contains `if constexpr`, macro calls, or the kernel uses register arrays, unrolling happens in the expander so `var` can index register arrays (`acc[k]`) and drive `if constexpr`.

### 3.6 Software-Pipelined Loops (`pipeline for` and `pipeline(K) for`)

`pipeline for` (default `K = 2`) and `pipeline(K) for` (`K` in `2..4`) transform a streaming loop into a `K`-stage multi-buffered software pipeline using dedicated hardware scoreboards (`SB4..SB5` for `K = 2`, `SB3..SB5` for `K = 3`, `SB2..SB5` for `K = 4`).

A `pipeline for` / `pipeline(K) for` is eligible for pipelining when:
1. The condition has the exact form `var < limit`.
2. The step has the exact form `var += stride`.
3. The body starts with one or more `reg <T> name = ldg*(...);` declarations, followed by at least one compute statement.
4. At least one dynamic scoreboard remains available after reserving `K` pipeline barriers (and `SB0` if the kernel also uses `ldgdepbar()`).

When eligible, the compiler:
- Allocates `K` rotating register banks (`bank0` .. `bank{K-1}`) for all leading `ldg*` declarations.
- Issues up to `K - 1` prologue stages tagged with their per-stage write barriers (`SB{6-K}..SB5`).
- In each steady-state step, checks `inext < limit`, issues stage `t + K - 1` loads into the rotating bank, then executes the compute body on stage `t` with `forced_wait` on its barrier attached to the first consumer instruction.
- Emits the exact drain epilogues for arbitrary trip counts `0..N`.

If a `pipeline for` does not meet the eligibility pattern or scoreboard budget, `skl2c-1.3` fails loudly with `E_PIPELINE_SHAPE` (no silent fallback to an unpipelined `for` loop). Using `break` inside `pipeline for` fails with `E_PIPELINE_BREAK`.

**Memory independence precondition:** Because iteration `k + 1`'s leading `ldg*` instructions are issued *before* iteration `k`'s compute body and stores complete, the loop body must not store to any global address read by a subsequent iteration's leading `ldg*` loads.

**Warp divergence and ragged tails:** The loop-exit check `inext < limit` compiles to a predicated branch `@!P0 BRA PEPI0` inside a `BSSY`/`BSYNC` reconvergence region. On ragged per-lane tails where some lanes finish one iteration earlier than others, exiting lanes branch to the epilogue without issuing the speculative next-bank `ldg*`, while active lanes continue and reconverge at `BSYNC`. For full-warp throughput, keep `limit` and `stride` warp-uniform (such as `chunks` and `LANES`) and guard any non-aligned tail outside the steady-state loop.

---

## Chapter 4. Program Structure, Macros, and Templates

### 4.1 Compilation Units and `import`

An `skl2` program is built from one or more `.skl2` files connected by `import`:

```c
import "stdlib/codecs.skl2";
import "stdlib/math.skl2";
```

Imports are resolved relative to (1) the importing file's directory, (2) the current working directory, and (3) the `skl2/` root directory. Each file is loaded once (DAG / deduplicated by absolute path). All imported `const`, `codec`, `epilogue`, `concept`, `primitive`, `macro`, `template`, `instantiate`, `kernel`, and `model` declarations merge into the compilation unit.

### 4.2 Hygienic Macros

`skl2` has no device function calls (zero call-stack ABI). Instead, reusable code is structured with **hygienic macros**:

```c
@export
macro rcp_nr1_f32(denom, out_inv) {
    reg f32 inv = rcp(denom);
    out_inv = fma(inv, fma(-denom, inv, 1.0f), inv);
}
```

Rules for macros:
- Macros are invoked only as statements (`name(arg1, arg2, ...);`), not inside value expressions.
- Return values are written through out-parameter identifiers (`out_inv` above).
- Arguments are substituted as AST expressions; constants, register arrays, `shared` arrays, `codec`/`epilogue` objects, and registers can all be passed cleanly. Because arguments are substituted by AST, passing a memory load or atomic expression into a macro parameter referenced more than once is rejected by `E_MACRO_MULTI_EVAL` (bind the load to a `reg` first).
- Every `reg`, `ureg`, `reg_array`, `shared`, and `for` loop variable declared inside a macro is renamed to `__m<uid>_<name>` on each expansion, preventing accidental collisions with caller variables or sibling expansions. Referencing an undeclared free variable inside a macro body (neither parameter, macro local, nor module `const`) fails with `E_MACRO_HYGIENE`.
- `@export` exempts a library macro from the `E_DEAD_CODE` unused-macro error when compiling standalone library files.

### 4.3 Parameterized Kernels (`template kernel` and `instantiate`)

```c
@pdl
@concept(attention)
template kernel[256, REGS] my_attn_tpl<HAS_GATE, REGS>(
    global u32* q,
    global u32* k,
    if (HAS_GATE == 1) global u32* gate,
    global u32* out,
    u32 rows
) {
    acqbulk();
    ...
    if constexpr (HAS_GATE == 1) {
        // safe to reference `gate` here
    }
    preexit();
}

instantiate my_attn_tpl<0, 64> as my_attn_plain_256;
instantiate my_attn_tpl<1, 80> as my_attn_gated_256;
```

- **Template parameters** (`<P1, P2, ...>`) can appear in `[block, regs]`, conditional parameter guards `if (COND)`, `blob[bytes, align]`, `shared` sizes, `reg_array` sizes, `unroll` bounds, `if constexpr`, and ordinary expressions.
- **Conditional parameters (`if (COND) ...`)** are omitted from both the cubin parameter ABI and the generated C99 launcher when `COND` evaluates to `0`.
- **`private kernel[...]`** is rejected unconditionally by the anti-slop linter (`E_DEAD_CODE`); use `template kernel` + `instantiate` instead.

### 4.4 Kernel Attributes

Attributes precede `macro`, `template kernel`, or `kernel`:

| Attribute | Target | Effect |
| :--- | :--- | :--- |
| `@pdl` | `kernel` / `template` | Enables static PDL hazard verification (`E_PDL_HAZARD`). |
| `@cluster(cx, cy, cz)` | `kernel` / `template` | Emits Blackwell CTA cluster metadata (`explicitcluster`, `reqnctapercluster cx cy cz`), reserves `0x400` bytes of shared memory base for cluster DSMEM, and initializes `UR8` with `SR_CGA_CTAID << 24`. |
| `@concept(name)` | `kernel` / `template` | Documents architectural concept membership (`linear`, `moe`, `attention`, `recurrent`, `norm_rope`, `route_topk`, `head`, `allreduce`). |
| `@export` | `macro` / `template` | Marks a reusable library definition as intentionally exported so `E_DEAD_CODE` does not flag it when unused in a standalone compile. |

### 4.5 Compiler-Enforced Anti-Slop Discipline

Before lowering any kernel to SASS, `skl2c` enforces hard structural laws:

| Rule | Error Code | Limit / Policy |
| :--- | :--- | :--- |
| Kernel length | `E_KERNEL_TOO_LONG` | Max **80 statements** per kernel/template body (compose with macros). |
| Complexity | `E_COMPLEXITY` | Max cyclomatic complexity **CCN ≤ 16** and runtime control-flow **nesting ≤ 4** per macro or kernel (`unroll` and `if constexpr` are compile-time constructs and do not increment CCN or runtime nesting depth). |
| Dead code | `E_DEAD_CODE` | No unreachable statements after `return`, no unused `reg`/`ureg`/`reg_array`/`shared`, no unused non-`@export` macros or uninstantiated templates, and no `private kernel`. |
| Duplication | `E_DUP_SUBTREE` | **Constant-blind** alpha-normalized 8-statement sliding-window duplicate detector across all macros and kernels (`DUP_WINDOW = 8`, `norm_consts = True`). Copy-pasting a block and tweaking constants fails the build. |
| Eager ternary mem | `E_EAGER_TERNARY_MEM` | No memory loads/stores/atomics inside non-constexpr ternary (`?:`) branches. |
| Macro hygiene & multi-eval | `E_MACRO_HYGIENE` / `E_MACRO_MULTI_EVAL` | No undeclared free variables inside macros; no memory load/atomic argument passed to a macro parameter used more than once. |
| PDL safety | `E_PDL_HAZARD` | Any kernel with `@pdl` or calling `acqbulk`/`pdl_wait`/`preexit`/`pdl_release` (directly or transitively through macros) must call `acqbulk()`/`pdl_wait()` before any global store/atomic (including `atomg_max_u32`) and must call `preexit()`/`pdl_release()` on every exit path. |
| Repo audit | `--audit-repo` | Reports `dup_total`, `dup_cross`, and forbids model-prefixed filenames (`dsv41_*`, `k3_*`, `glm5next_*`, `glm52_*`, `ling_*`, `gemma4_*`, `hy4_*`, `mimo26_*`, `motif_*`). |

**Performance unrolling and complexity:** `unroll (i = start..end)` and `if constexpr` are evaluated at compile time—they add **`0`** to cyclomatic complexity (CCN), do not count toward runtime nesting depth `MAX_NESTING = 4`, and `unroll`'s body is counted once in the source AST (not multiplied by the unroll factor). Use `unroll` freely for vectorization, register-array accumulators, and K-step MMA inner loops rather than writing out manual repeated statements.

---

## Chapter 5. Memory, Pointers, and Synchronization

### 5.1 Global Address Arithmetic (`ptr_add`)

```c
reg u64 p = ptr_add(base, index, stride_bytes);
```

`ptr_add(base, idx, stride)` computes `base + (u64)idx * stride` using Blackwell 64-bit `IMAD.WIDE` (or `IADD64` when `idx` is `u64` and `stride == 1`).

**Immediate-offset folding:** When `ptr_add(base, const_idx, const_stride)` is passed directly as the address argument to `ldg8..ldg128`, `stg8..stg128`, `stg*_rel_*`, `ldgsts32`, or `ldgsts128*`, and the byte offset lies in `[-0x800000, +0x800000)` (`[-0x8000, +0x8000)` for 16-bit displacement on `atomg_cas_u64`), the compiler folds the offset directly into the instruction's immediate displacement—emitting **zero** address-arithmetic instructions! (Note: `ldg256_*` and `stg256*` take a base register only, so `ptr_add` computes the address register.)

### 5.2 Global Loads and Stores

All global memory operations use the kernel's global descriptor in `UR4:UR5` (`C0_GLOBAL_DESC = 0x358`).

**Global Loads:**

| Intrinsic | Return Type | Width | Cache / Memory Scope |
| :--- | :--- | :---: | :--- |
| `ldg256_stream(p)` | `u32x8` | 256b | Evict-first (`EF`) |
| `ldg256_persist(p)` | `u32x8` | 256b | Evict-last (`EL`) |
| `ldg256_default(p)` | `u32x8` | 256b | Default |
| `ldg256_sys(p)` | `u32x8` | 256b | Strong system (`STRONG.SYS`) |
| `ldg128_stream(p)` / `_persist` / `_sys` | `u32x4` | 128b | `EF` / `CONSTANT` / `STRONG.SYS` |
| `ldg64_stream(p)` / `_persist` | `u32x2` | 64b | `EF` / `CONSTANT` |
| `ldg64_u64(p)` / `_sys` / `_gpu` | `u64` | 64b | `EF` / `STRONG.SYS` / `STRONG.GPU` |
| `ldg64_acq_sys(p)` / `_acq_gpu` | `u64` | 64b | `STRONG.SYS`/`GPU` + `CCTL.IVALL` acquire |
| `ldg32_stream(p)` / `_persist` / `_sys` | `u32` | 32b | `EF` / `CONSTANT` / `STRONG.SYS` |
| `ldg32_acq_sys(p)` | `u32` | 32b | `STRONG.SYS` + `CCTL.IVALL` acquire |
| `ldg16_stream(p)` / `_persist` / `_sys` | `u32` | 16b | Zero-extended `U16` |
| `ldg8_stream(p)` / `_persist` / `_sys` | `u32` | 8b | Zero-extended `U8` |

**Global Stores:**

| Intrinsic | Value Type | Width | Cache / Ordering |
| :--- | :--- | :---: | :--- |
| `stg256(p, v)` / `stg256_sys(p, v)` | `u32x8` | 256b | Default / `STRONG.SYS` |
| `stg128(p, v)` / `_stream` / `_sys` | `u32x4` or `f32x4` | 128b | Default / `EF` / `STRONG.SYS` |
| `stg64(p, v)` / `_sys` / `_gpu` | `u64` or `u32x2` | 64b | Default / `STRONG.SYS` / `STRONG.GPU` |
| `stg32(p, v)` / `_stream` / `_sys` | `u32` or `f32` | 32b | Default / `EF` / `STRONG.SYS` |
| `stg16(p, v)` / `_sys` | `u32` (low 16b) | 16b | Default / `STRONG.SYS` |
| `stg8(p, v)` / `_sys` | `u32` (low 8b) | 8b | Default / `STRONG.SYS` |
| `stg64_rel_sys(p, v)` / `stg64_rel_gpu(p, v)` | `u64` | 64b | `MEMBAR.ALL` + `ERRBAR` + `CGAERRBAR` + `STG.STRONG` |
| `stg32_rel_sys(p, v)` | `u32` | 32b | `MEMBAR.ALL.SYS` + `ERRBAR` + `CGAERRBAR` + `STG.STRONG.SYS` |

**Alignment rule:** Every `N`-byte global load/store must target an `N`-byte aligned address (e.g., 8-byte for `stg64`, 16-byte for `stg128`, 32-byte for `stg256`). For potentially odd-strided 64-bit writes, issue two `stg32` calls instead of `stg64`.

### 5.3 Static and Dynamic Shared Memory

**Static shared arrays** are laid out sequentially from offset `0` (or `0x400` in `@cluster` kernels), aligned to `max(4, elem_bytes)`:

```c
shared f32 tile[256];
sts32(tile, tid, val);
barrier();
reg f32 x = lds32(tile, tid ^ 1);
```

- **Typed array accessors:** `lds32(arr, idx)`, `lds64(arr, idx)`, `lds128(arr, idx)`, `sts32(arr, idx, val)`, `sts64(arr, idx, val)`, `sts128(arr, idx, val)`. Constant offsets inside `idx` (including `i + CONST`) are folded into the instruction's immediate offset.
- **Raw byte-address accessors:** `smem_base(arr)` returns the byte offset of `arr`; `lds8_addr(byte_off)`, `lds32_addr(byte_off)`, `lds128_addr(byte_off)`, `sts32_addr(byte_off, val)`, `sts128_addr(byte_off, val)` operate on explicit shared-memory byte offsets (essential for XOR-swizzled MMA tiles).
- **Dynamic shared memory** starts immediately after static shared memory, rounded up to a 16-byte boundary:
  - `dyn_smem_base()` — byte offset of dynamic shared memory.
  - `dyn_lds32(word_idx)`, `dyn_lds32_f32(word_idx)`, `dyn_lds32_bf32(byte_off)`, `dyn_lds128(word_idx)`, `dyn_lds128_f32(word_idx)`.
  - `dyn_sts32(word_idx, val)`, `dyn_sts128(word_idx, val)`.

> [!WARNING]
> `lds128`/`sts128` (and `*_addr` / `dyn_*128`) require **16-byte alignment** in shared memory. Misaligned 128-bit shared accesses trigger hardware faults (`compute-sanitizer` misaligned shared address).

### 5.4 Asynchronous Global-to-Shared Copies (`LDGSTS` and `TMA` / `mbarrier`)

Blackwell MMA pipelines stream tiles asynchronously from global memory directly into shared memory without passing through vector registers, either per-thread via `LDGSTS` or warp-uniformly via the Tensor Memory Accelerator (`UTMALDG.2D` + `SYNCS` shared-memory mbarriers):

| Intrinsic | Semantics |
| :--- | :--- |
| `ldgsts128(arr, idx, gptr)` | Async 16-byte copy from `gptr` into `arr[idx]`. |
| `ldgsts128_addr(smem_byte_off, gptr)` | Async 16-byte copy from `gptr` into raw shared byte offset `smem_byte_off`. |
| `ldgsts128_z(smem_byte_off, gptr, valid_cond)` | Async 16-byte copy into raw shared byte offset `smem_byte_off`, **zero-filling** shared memory when `valid_cond == 0` (hardware `ZFILL` predicate). |
| `ldgsts32(smem_byte_off, gptr)` | Async 4-byte copy into raw shared byte offset `smem_byte_off`. |
| `ldgdepbar()` | Commits all previously issued `ldgsts*` operations into an async group (`LDGDEPBAR` on `SB0`). |
| `depbar_le(N)` | Stalls until at most `N` committed `ldgsts` groups remain in flight (`DEPBAR.LE SB0, N`). Call `barrier()` afterward before other warps read the tile. |
| `mbar_init(mbar_smem_off, arrive_count)` | Initializes a 64-bit shared-memory mbarrier at byte offset `mbar_smem_off` (`u64`-aligned) with expected arrival count `arrive_count` (`SYNCS.EXCH.64`). |
| `mbar_arrive_tx(mbar_smem_off, tx_bytes)` | Arrives on the mbarrier at `mbar_smem_off` and arms an expected byte-transaction count `tx_bytes` (`SYNCS.ARRIVE.TRANS64`). |
| `mbar_wait_parity(mbar_smem_off, parity_bit)` | Spins with `SYNCS.PHASECHK.TRANS64.TRYWAIT` + `NANOSLEEP 64` until phase `parity_bit` (`0` or `1`) completes on `mbar_smem_off`. |
| `tma_load_2d(smem_off, tmap_ptr, coord_x, coord_y, mbar_smem_off)` | Marshals `(smem_off, mbar_smem_off, coord_x, coord_y)` and 64-bit `CUtensorMap` pointer `tmap_ptr` into uniform registers via `R2UR` and issues `UTMALDG.2D` (typically elected on one lane per warp after `mbar_arrive_tx`). *(Live GB10 silicon qualification tracked in `TECHDEBT.md`.)* |

### 5.5 Struct Blobs in Constant Bank 0 (`blob[bytes, align]`)

To pass a C struct by value without exploding parameter lists, declare a `blob[bytes, align]` parameter and read its fields directly from constant bank 0 (`LDC`):

```c
kernel[256, 64] decode_step(blob[56, 8] kv_view, u32 rows) {
    reg u64 k_base = param_u64(kv_view, 0);
    reg u64 v_base = param_u64(kv_view, 8);
    reg u32 stride = param_u32(kv_view, 48);
    reg f32 scale  = param_f32(kv_view, 52);
    ...
}
```

`param_u32(blob, byte_off)`, `param_f32(blob, byte_off)`, and `param_u64(blob, byte_off)` require a compile-time constant `byte_off` that is naturally aligned (4 or 8 bytes) and strictly in bounds of `bytes`. In the generated C99 launcher, a `blob` parameter takes `const void *` and `memcpy`s `bytes` into constant bank 0 at the exact aligned offset.

### 5.6 Atomics, Global Reductions, Memory Fences, Cache Invalidation, and Timers

| Intrinsic | Return | Description |
| :--- | :---: | :--- |
| `atomg_add_u32(p, v)` / `atomg_max_u32(p, v)` / `atomg_exch_u32(p, v)` | `u32` | GPU-scope 32-bit integer global atomic returning old value. |
| `atomg_add_u64(p, v)` / `atomg_max_u64(p, v)` | `u64` | GPU-scope 64-bit integer global atomic returning old value. |
| `atomg_cas_u64(p, cmp, val)` | `u64` | Global 64-bit compare-and-swap returning old value. |
| `atomg_add_f32(p, val_f32)` | `f32` | GPU-scope `FP32` global atomic add (`ATOMG.E.ADD.F32.STRONG.GPU`) returning old `f32`. |
| `atomg_add_bf16x2(p, packed_bf16x2)` | `u32` | GPU-scope packed `bf16x2` global atomic add (`ATOMG.E.ADD.BF16x2`) returning old `u32`. |
| `redg_add_f32(p, val_f32)` | — | Fire-and-forget global `FP32` reduction add (`REDG.E.ADD.F32`, no return register or scoreboard stall; used for gradient accumulation such as `dK`/`dV`, `dWeight`, and split-K `dW`). |
| `redg_add_bf16x2(p, packed_bf16x2)` | — | Fire-and-forget global packed `bf16x2` reduction add (`REDG.E.ADD.BF16x2`). |
| `membar_gpu()` | — | `MEMBAR.SC.GPU` + `CCTL.IVALL`. |
| `membar_all_gpu()` | — | `MEMBAR.ALL.GPU`. |
| `membar_sys()` / `membar_all_sys()` | — | `MEMBAR.SC.SYS` / `MEMBAR.ALL.SYS` (for RDMA / host visibility). |
| `errbar()` | — | `ERRBAR` + `CGAERRBAR` (memory-error barrier). |
| `cctl_ivall()` | — | Invalidate all L1 data cache lines (`CCTL.IVALL`). |
| `globaltimer_u64()` | `u64` | Reads Blackwell 64-bit nanosecond global clock (`CS2R SR_GLOBALTIMERHI`/`LO` with wraparound retry). |
| `nanosleep(ns_const)` | — | Sleeps warp for compile-time constant `ns_const` nanoseconds (`NANOSLEEP`). |

### 5.7 Warp Primitives, Block Barriers, and Cluster DSMEM

**Thread & Grid Coordinates:**
- `tid_x()` — `SR_TID_X` (thread index in CTA)
- `lane_id()` — `SR_LANEID` (`0..31`)
- `warp_id()` — `tid_x() >> 5`
- `ctaid_x()`, `ctaid_y()`, `ctaid_z()` — `SR_CTAID_{X,Y,Z}`
- `ntid_x()`, `ntid_y()` — `C0_NTID_{X,Y}`
- `grid_x()`, `grid_y()` — `C0_NCTAID_{X,Y}`

**Warp Collective Intrinsics:**
- `shfl_xor(val, mask_const)`, `shfl_down(val, delta_const)`, `shfl_up(val, delta_const)` — 32-bit warp shuffle (`f32` or `u32`); emits `SHFL.*` directly **without** `WARPSYNC.ALL`.
- `shfl_idx(val, lane)` — emits `WARPSYNC.ALL` + indexed shuffle (`lane` may be `0` or runtime register).
- `shfl_idx_u64(val64, lane)` / `shfl_xor_u64(val64, mask_const)` — 64-bit warp shuffles (`shfl_idx_u64` emits `WARPSYNC.ALL`; `shfl_xor_u64` does not).
- `ballot(cond)` — emits `WARPSYNC.ALL` + `VOTE.ANY`, returning 32-bit lane mask (`u32`).
- `warpsync()` — emits `WARPSYNC.ALL` (`0xFFFFFFFF` mask) to synchronize intra-warp shared-memory accesses without a full CTA `barrier()`.
- Built-in butterfly reductions (`f32`, no implicit `WARPSYNC.ALL`):
  - `warp_sum(v)`, `warp_max(v)` (masks `16, 8, 4, 2, 1` — 32 lanes)
  - `oct_sum(v)`, `oct_max(v)` (masks `4, 2, 1` — 8-lane groups)
  - `quad_sum(v)`, `quad_max(v)` (masks `2, 1` — 4-lane groups)

> [!NOTE]
> Because `shfl_xor`, `shfl_down`, `shfl_up`, `warp_sum`/`max`, `oct_*`, and `quad_*` do not emit `WARPSYNC.ALL`, call them only at warp-converged points (outside divergent per-lane branches where participating lanes could be out of lockstep; inside `BSSY`/`BSYNC` reconverged code all active lanes reconverge automatically after any prior `if`/`for`/`while`).

**CTA & Cluster Synchronization:**
- `barrier()` — Full CTA barrier (`WARPSYNC.ALL` + `BAR.SYNC 0` + `NOP.YIELD`). Automatically sets the kernel's `barriers >= 1` metadata.
- `@cluster(cx, cy, cz)` + `cluster_sync()` — Full Blackwell cluster barrier (`WARPSYNC.ALL` + `MEMBAR.ALL.GPU` + `ERRBAR` + `CGAERRBAR` + `UCGABAR.ARV` + `UCGABAR.WAIT` + `CCTL.IVALL`).
- `cluster_lds32(arr, target_cta_rank, elem_idx)` — Reads `arr[elem_idx]` from peer CTA `target_cta_rank`'s distributed shared memory (DSMEM) by constructing the peer's generic shared-window address (`(target_cta_rank << 24) + base_off + idx * elem_bytes`, high word from `SR_SWINHI`).

### 5.8 Programmatic Dependent Launch (`@pdl`)

Blackwell's Programmatic Dependent Launch overlaps the prologue of kernel `N+1` (address math, constant loads, weight prefetches) with the tail of kernel `N`:

```c
@pdl
kernel[256, 48] fused_stage(global u32* in, global u32* out, u32 n) {
    reg u32 idx = ctaid_x() * 256 + tid_x();
    acqbulk();                       // alias: pdl_wait()
    if (idx < n) {
        reg u32 v = ldg32_stream(ptr_add(in, idx, 4));
        stg32(ptr_add(out, idx, 4), v);
    }
    preexit();                       // alias: pdl_release()
}
```

- `acqbulk()` / `pdl_wait()` emits `ACQBULK` at the call site, stalling until the predecessor kernel's `PREEXIT` completes.
- `preexit()` / `pdl_release()` is a **non-positional kernel marker**: it emits no instruction at the line where it is written. Instead, its presence (or `@pdl`) causes the code generator to emit a shared `EPILOGUE: PREEXIT; EXIT` (stall ≥ 8) at the end of the kernel and route every fallthrough and early `return;` (including `if (cond) { return; }`) through `EPILOGUE`, ensuring `PREEXIT` always fires strictly after the kernel's final `STG` and before `EXIT`.
- **Static verification (`E_PDL_HAZARD`):** The linter traces all control-flow paths (including transitively through macros, even if `@pdl` was omitted on a kernel that calls `acqbulk()`/`preexit()`) and rejects any global store or atomic (including all `atomg_*`) before `acqbulk()` or any exit path without `preexit()`.

---

## Chapter 6. Tensor Cores, Quantization, and Low-Level Compute

### 6.1 Dense Tensor Core MMA (`HMMA` & `LDSM`)

Warp-level matrix multiply-accumulate operates on `16x8x16` (`bf16`) and `16x8x8` (`tf32`) fragments loaded from shared memory via `LDSM`:

| Intrinsic | Signature | Description |
| :--- | :--- | :--- |
| `ldsm_x4(smem_byte_off)` | `(u32) -> u32x4` | Warp-cooperative `LDSM.16.M88.4` loading four `8x8` tiles from shared memory. |
| `ldsm_x4_t(smem_byte_off)` | `(u32) -> u32x4` | Transposed `LDSM.16.MT88.4`. |
| `ldsm_x2(smem_byte_off)` | `(u32) -> u32x2` | Warp-cooperative `LDSM.16.M88.2`. |
| `hmma16816_bf16(a, b, c)` | `(u32x4, u32x2, f32x4) -> f32x4` | `HMMA.16816.F32.BF16` (`D = A * B + C`, latency 28 cycles). |
| `hmma1688_tf32(a, b, c)` | `(u32x4, u32x2, f32x4) -> f32x4` | `HMMA.1688.F32.TF32`. |

Use `lo_u32x2(b4)` and `hi_u32x2(b4)` to slice a `u32x4` B-tile loaded with `ldsm_x4` into two `u32x2` `hmma16816_bf16` B operands.

### 6.2 Blackwell Block-Scaled MMA (`QMMA.SF` & `OMMA.SF`)

Blackwell (`sm_120a`/`sm_121a`) provides native microscaling Tensor Core instructions with per-block `UE8M0` / `UE4M3` scale factors:

| Intrinsic | Signature | Description |
| :--- | :--- | :--- |
| `qmma_mxf8_e4m3(a, b, c, sa, sb [, ba, bb])` | `(u32x4, u32x2, f32x4\|0, u32, u32 [, c, c]) -> f32x4` | `QMMA.SF` FP8 (`E4M3` × `E4M3`) with block scales `sa`, `sb`. |
| `qmma_mxf8_e2m1(a, b, c, sa, sb [, ba, bb])` | `(u32x4, u32x2, f32x4\|0, u32, u32 [, c, c]) -> f32x4` | `QMMA.SF` mixed `E4M3` × `E2M1` (FP8 activations × FP4 weights). |
| `omma_mxf4(a, b, c, sa, sb [, ba, bb])` | `(u32x4, u32x2, f32x4\|0, u32, u32 [, c, c]) -> f32x4` | `OMMA.SF` MXFP4 (`E2M1` × `E2M1`) with block scales `sa`, `sb`. |

- Pass literal `0` for `c` to accumulate against `RZ` without zeroing a register.
- Optional compile-time byte selectors `ba`, `bb` (`0..3`) pick which byte of the packed 32-bit scale registers `sa` and `sb` supplies the scale factor (encoded into `UR6` as `(bb << 3) | ba`, or `URZ` when both are `0`).

#### End-to-End Blackwell MXFP8 Block-Scaled MMA Kernel

The following complete, compile-verified `sm_121a` kernel (`383` SASS instructions, `96` registers, `8,448` bytes static shared memory, `1` barrier, `0` spills) computes a `32x32` output tile of `C = A * B^T` in MXFP8 (`E4M3` data with `UE8M0` per-32-element block scales; preconditions: `in_dim` is a multiple of `128`, `out_dim` is even for 4-byte-aligned `stg32` `bf16x2` stores, and `rows, out_dim >= 1`), illustrating XOR-swizzled `ldgsts128_z` tile staging, 64-bit `IMAD.WIDE` row base addressing (`ptr_add(base, row, stride)` so tensors exceeding 4 GiB never wrap `u32`), `ldgsts32` scale staging, `ldgdepbar()`/`depbar_le(0)`, `ldsm_x4`, and `qmma_mxf8_e4m3` with explicit `UR6` scale-byte selection across 4 K-steps (`K_TILE = 128`):

```c
kernel[128, 96] mxfp8_gemm_32x32_k128(
    global u32* act_fp8,
    global u32* act_scale,
    global u32* w_fp8,
    global u32* w_scale,
    global u32* out_bf16,
    u32 rows,
    u32 out_dim,
    u32 in_dim
) {
    shared u32 smem[2112];
    reg u32 tid = tid_x();
    reg u32 wid = warp_id();
    reg u32 lane = lane_id();
    reg u32 row0 = ctaid_y() * 32;
    reg u32 col0 = ctaid_x() * 32;
    reg u32 sbase = smem_base(smem);
    reg u32 sc_cols = in_dim >> 5;
    reg u32 k_tiles = in_dim >> 7;
    reg u32 wm = (wid >> 1) * 16;
    reg u32 wn = (wid & 1) * 16;
    reg f32x4 acc[2];
    unroll (j = 0..2) { acc[j] = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f); }
    for (reg u32 k = 0; k < k_tiles; k += 1) {
        unroll (q = 0..2) {
            reg u32 ch = tid + q * 128;
            reg u32 r = ch >> 3;
            reg u32 c = ch & 7;
            reg u32 live_a = (row0 + r < rows) ? 1 : 0;
            reg u32 live_b = (col0 + r < out_dim) ? 1 : 0;
            reg u32 swz = (c ^ (r & 7)) << 4;
            reg u64 a_row = ptr_add(act_fp8, (live_a != 0) ? (row0 + r) : 0, in_dim);
            reg u64 b_row = ptr_add(w_fp8, (live_b != 0) ? (col0 + r) : 0, in_dim);
            ldgsts128_z(sbase + (r << 7) + swz, ptr_add(a_row, (k << 7) + (c << 4), 1), live_a);
            ldgsts128_z(sbase + 4096 + (r << 7) + swz, ptr_add(b_row, (k << 7) + (c << 4), 1), live_b);
        }
        if (tid < 32) {
            reg u32 ar = (row0 + tid < rows) ? (row0 + tid) : 0;
            ldgsts32(sbase + 8192 + (tid << 2), ptr_add(ptr_add(act_scale, ar, sc_cols), k << 2, 1));
        } else if (tid < 64) {
            reg u32 br = (col0 + (tid - 32) < out_dim) ? (col0 + (tid - 32)) : 0;
            ldgsts32(sbase + 8320 + ((tid - 32) << 2), ptr_add(ptr_add(w_scale, br, sc_cols), k << 2, 1));
        }
        ldgdepbar();
        depbar_le(0);
        barrier();
        reg u32 grp = lane >> 2;
        reg u32 sa = lds32_addr(sbase + 8192 + ((wm + grp + ((lane & 1) << 3)) << 2));
        reg u32 sb0 = lds32_addr(sbase + 8320 + ((wn + grp) << 2));
        reg u32 sb1 = lds32_addr(sbase + 8320 + ((wn + 8 + grp) << 2));
        reg u32 ar0 = wm + (((lane >> 3) & 1) << 3) + (lane & 7);
        reg u32 br0 = wn + ((lane >> 4) << 3) + (lane & 7);
        unroll (step = 0..4) {
            reg u32x4 af = ldsm_x4(sbase + (ar0 << 7) + ((((step << 1) + (lane >> 4)) ^ (ar0 & 7)) << 4));
            reg u32x4 bf = ldsm_x4(sbase + 4096 + (br0 << 7) + ((((step << 1) + ((lane >> 3) & 1)) ^ (br0 & 7)) << 4));
            acc[0] = qmma_mxf8_e4m3(af, lo_u32x2(bf), acc[0], sa, sb0, step, step);
            acc[1] = qmma_mxf8_e4m3(af, hi_u32x2(bf), acc[1], sa, sb1, step, step);
        }
        barrier();
    }
    reg u32 grp = lane >> 2;
    reg u32 quad = lane & 3;
    unroll (j = 0..2) {
        unroll (h = 0..2) {
            reg u32 r = row0 + wm + grp + (h << 3);
            reg u32 c = col0 + wn + (j << 3) + (quad << 1);
            if (r < rows && c < out_dim) {
                stg32(ptr_add(ptr_add(out_bf16, r, out_dim << 1), c, 2), pack_bf16x2(acc[j][h * 2], acc[j][h * 2 + 1]));
            }
        }
    }
}
```

Shared memory layout (`2,112` `u32` words = `8,448` bytes): `[0..4095]` holds the `32x128` FP8 `A` tile (16-byte chunks XOR-swizzled by `c ^ (r & 7)` to eliminate bank conflicts); `[4096..8191]` holds the `32x128` FP8 `B` tile; `[8192..8319]` and `[8320..8447]` hold four packed `UE8M0` scale bytes per row for `A` and `B`. Each `unroll (step = 0..4)` iteration consumes 32 K-elements via `qmma_mxf8_e4m3(..., step, step)`, selecting byte `step` of `sa` and `sb0`/`sb1` in `UR6`.

### 6.3 Packed Formats, Codecs, and Bit Manipulation

**BF16 / FP8 / FP4 / Integer Conversions:**
- `u32_to_f32(u32)` / `i32_to_f32(i32)` — Unsigned / signed 32-bit integer to `f32`.
- `u32_to_u64(u32)` / `i32_to_u64(i32)` — Zero-extending / sign-extending widen to `u64`.
- `min_u32(a, b)`, `max_u32(a, b)`, `min_i32(a, b)`, `max_i32(a, b)` — Branchless integer min/max (`ISETP` + `SEL`).
- `bf16_lo(u32)` / `bf16_to_f32(u32)` — Low 16 bits of `u32` shifted left by 16 (`f32`).
- `bf16_hi(u32)` — High 16 bits of `u32` masked with `0xFFFF0000` (`f32`).
- `f32_to_bf16(f32)` — Round-to-nearest-even `F2FP.BF16` into low 16 bits (`u32`).
- `pack_bf16x2(lo_f32, hi_f32)` — Packs two `f32` values into one `bf16x2` word (`u32`).
- `hmul2_bf16(a_bf16x2, b_bf16x2)` — Packed dual-lane `HMUL2.BF16` (`u32`, immediate or register second operand).
- `cvt_f32x2_e4m3x2(lo_f32, hi_f32)` — Packs two `f32` values into two FP8 `E4M3` bytes (`u32`, `F2FP.SATFINITE.E4M3`).
- `cvt_f32x2_e2m1x2(lo_f32, hi_f32)` / `cvt_f32x4_e2m1x4(vec_f32x4)` — Hardware `F2FP.E2M1` packing of 2 or 4 `f32` values into packed FP4 `E2M1` nibbles (`u32`).
- `cvt_e4m3x4_f32x4(u32)` — Hardware `F2FP` unpack of 4 packed FP8 `E4M3` bytes into `f32x4`.
- `cvt_e4m3x2_bf16x2(u32, sel16_const)` / `cvt_e4m3x4_bf16x4(u32)` — Fast bitwise + `HMUL2.BF16` conversion of 2 selected (`PRMT` selector `sel16_const`) or all 4 FP8 `E4M3` bytes into packed `bf16x2` (`u32` / `u32x2`).
- `cvt_e2m1x2_f32x2(u32)` — Hardware `F2FP` unpack of low 2 packed FP4 `E2M1` nibbles into `f32x2`.
- `cvt_e2m1x4_f32x4(u32, shift_const)` — Unpacks 4 packed FP4 `E2M1` nibbles starting at bit `shift_const` (`0` or `16`) into `f32x4`.
- `e4m3_to_f32(u32)` — Scalar IEEE-exact signed FP8 `E4M3` byte (with subnormals and NaN) to `f32`.
- `ue4m3_to_f32(u32)` — Scalar unsigned `UE4M3` scale byte (NVFP4 block scale) to `f32`.
- `ue8m0_to_f32(u32)` — Scalar `UE8M0` exponent byte (MXFP4/MXFP8 block scale) to `f32`.
- `pow2_ceil_e8m0_bits(amax_f32)` — Computes `UE8M0` exponent bits `ceil_pow2(amax / 448.0)` clamped to `[0, 254]`.

**Packing & Bit Operations:**
- `pack_u16x2(lo, hi)` — `PRMT 0x5410`.
- `pack_u32x2(a, b)`, `pack_u32x4(a, b, c, d)`, `pack_f32x4(a, b, c, d)`, `pack_u32x8(r0..r7)`.
- `prmt_i(lo, hi, sel16_const)` — General byte-permute (`PRMT`).
- `popc(x)` — Population count (`POPC`).
- `brev(x)` — Bit reverse (`BREV`).
- `ctz(x)` — Count trailing zeros (`BREV` + `FLO.U32.SH`).
- `bswap32(x)` / `bswap64(x)` — Byte-swap endianness (`PRMT 0x0123`).
- `mul_wide_u32(a, b)` — `u32 * u32 -> u64` (`IMAD.WIDE`).
- `u32_to_u64(x)`, `u64_pack(lo, hi)`, `u64_lo(x)`, `u64_hi(x)`.
- `prefetch_l2(p)` — Reserved no-op hint.

### 6.4 Floating-Point Math & Transcendentals

| Intrinsic | SASS | Accuracy / Notes |
| :--- | :--- | :--- |
| `fma(a, b, c)` | `FFMA` | Single-rounding fused `a * b + c` (folds `c == 0.0` to `FMUL`). |
| `maxf(a, b)` / `minf(a, b)` | `FMNMX` | IEEE NaN-dropping hardware min/max (check NaN explicitly if NaN propagation is required). |
| `fmul_rz(a, const_f)` | `FMUL.RZ` | Multiply by constant with round-toward-zero. |
| `fabsf(x)` | `LOP3 0x7FFFFFFF` | Bitwise clear of sign bit. |
| `rcp(x)` | `MUFU.RCP` | Fast ~23-bit reciprocal (`1 / x`). |
| `rsqrt(x)` | `MUFU.RSQ` | Fast ~23-bit reciprocal square root (`1 / sqrt(x)`). |
| `exp2_ftz(x)` | `MUFU.EX2` | Fast `2^x` (flush-to-zero). |
| `lg2_ftz(x)` | `MUFU.LG2` | Fast `log2(x)` (flush-to-zero). |
| `sin_ftz(x)` / `cos_ftz(x)` | `MUFU.SIN` / `MUFU.COS` | Fast `sin(2*pi*x)` / `cos(2*pi*x)` (hardware quadrant-scaled argument; see `sincos_exact_f32` in `stdlib/math.skl2` for radian `sin`/`cos`). |
| `expf_fast(x)` | `FMUL log2(e)` + `MUFU.EX2` | Fast `exp(x)`. |
| `silu(x)` | `FMUL` + `EX2` + `FADD` + `RCP` + `FMUL` | Fast `x / (1 + exp(-x))`. |

For refined FP32 math (`rcp_nr1_f32`, `rcp_nr2_f32`, `div_nr1_f32`, `exp_exact_f32`, `tanh_exact_f32`, `silu_exact_f32`, `sigmoid_exact_f32`, `softplus_exact_f32`, `sincos_exact_f32`), import `stdlib/math.skl2`. Here `"exact"` denotes **single-precision (`f32`) accumulation with explicit FMA contraction discipline and Newton-refined reciprocal (`rcp_nr1_f32`)** matching Blackwell `MUFU.EX2`-based inference kernels (avoiding BF16 intermediate rounding or unrefined `MUFU.RCP` drift). Note that `rcp_nr1_f32`/`div_nr1_f32` apply one Newton-Raphson step plus residual correction (accurate to ~1 ULP on finite normal divisors, returning `NaN` on `0` or `±Inf` divisors), and `exp_exact_f32`/`silu_exact_f32` use Blackwell `MUFU.EX2` rather than libm `expf`.

---

## Chapter 7. Architecture Descriptions: Codecs, Epilogues, Primitives, and Models

Beyond individual kernels, `skl2` includes a declarative layer that replaces ad-hoc build scripts and duplicated C++ dispatch tables with checked, versioned, hash-locked specifications.

### 7.1 `codec` and `epilogue` Declarations

```c
codec MXFP4_UE8M0 {
    code = 2;
    bits = 4;
    group = 32;
    scale = ue8m0;
    scale_bytes = 2;
    has_gscale = 0;
    load = ldg256_stream;
    unpack = f2fp_e2m1;
}

epilogue silu_mul {
    code = 3;
    op = silu_gate;
    needs_aux = 1;
}
```

Codec and epilogue blocks become first-class compile-time records in the meta-expression environment. Templates and macros can take a codec or epilogue as a parameter and switch on `C.code`, `C.bits`, `E.needs_aux`, etc. via `if constexpr`.

### 7.2 Versioned `primitive`, `variant`, `policy`, and `fuse`

Primitives group related kernels under one of the 8 core architectural concepts (`linear`, `moe`, `attention`, `recurrent`, `norm_rope`, `route_topk`, `head`, `allreduce`) with explicit `@vN` versioning:

```c
primitive std.linear @v1 {
    concept = linear;
    arch = sm_121a;
    bundle_select = ["std_linear_*", "std_gemm_*", "std_cell_mma_*", "std_proj_*"];
    variant skinny_gemv {
        kernel = skinny_bf16_b1;
        max_batch = 8;
        codecs = [BF16, FP8_E4M3, MXFP4_UE8M0, NVFP4_UE4M3];
    }
    variant mma_gemm {
        kernel = mma_bf16_gemm_bf16;
        min_batch = 16;
    }
    policy {
        when batch <= 8 => skinny_gemv;
        default => mma_gemm;
    }
    fuse {
        w1 + w3 + silu -> swiglu_linear;
    }
}
```

- **`bundle_select`** is a list of `fnmatch` glob patterns (`"prefix_*"`, or `"!exclude_*"` to subtract) selecting which compiled kernels belong to the primitive's cubin bundle.
- **`policy`** rules (`when <expr> => <variant>; ... default => <variant>;`) are validated against the restricted integer/string-tag policy subset (`E_POLICY_EXPR` rejects floats, ternaries, unsupported operators, or unknown policy variables) so build-time evaluation and generated inline C99 selectors (`Skl2Select_<concept>(...)` and `Skl2Ordinal_<concept>(...)`) via `--emit-c-header` or `--emit-policy-h` always agree.
- **`@latest`** resolves to the highest integer `@vN` version; explicit `@v3` pins an exact version. Passing `--model <name>` with `--emit-policy-h` or `--primitive <p> --emit-header` resolves the model's pinned or `@latest` version, and `--fallback-include <path>` emits a 1-line `#include` forwarder whenever the model resolves to `@latest`.

### 7.3 `model` Inheritance (`extends`, `override`, `use`)

Models inherit from shared reference architectures (`ReferenceTransformer`, `ReferenceMoeTransformer`, `ReferenceMlaTransformer`, `ReferenceHybridTransformer`) and declare only their diff:

```c
model deepseek_v41_flash extends ReferenceMlaTransformer@latest {
    hidden = 5120;
    layers = 40;
    vocab = 129280;
    heads = 64;
    head_dim = 512;
    q_lora_rank = 1280;
    moe_experts = 384;
    moe_topk = 6;
    moe_intermediate = 2304;
    rms_eps = 1e-20;
    index_heads = 32;
    index_topk = 512;
    bundle_select = ["d41_*", "ngram_*", "hc_expand_streams_256"];
}
```

- `extends Parent@ver` performs a deep merge of fields, `uses`, `fusions`, and `override { ... }` blocks; cyclic inheritance fails with `E_CYCLE`.
- `skl2c --model <name> --emit-header out.h` automatically loads `models/families.skl2` and `kernels/*.skl2`, selects the model's `bundle_select` kernels, compiles them to `sm_121a`, and emits an embedded C99 header.

### 7.4 Lockfiles (`skl2c lock` and `--verify-lock`)

```sh
./build/skl2c lock -o skl2.lock.json skl2/models/families.skl2
./build/skl2c --verify-lock skl2.lock.json ...
```

Lockfiles (`schema: "skl2.lock.v1"`) record canonical SHA-256 digests of every primitive, model, codec, epilogue, `const`, `macro`, `template`, `instantiate`, `kernel` AST, and resolved model plan in the compilation unit, and `--verify-lock` verifies all sections bidirectionally (missing, added, or modified definitions all fail with `E_LOCK_MISMATCH`). The repository commits no lockfile: a lock is generated on demand, and a release is pinned by the cubin digest in each embedded manifest.

---

## Chapter 8. The Machine Interface: ABI, Scheduling, and C99 Integration

### 8.1 Blackwell Register Model, UDP Offloading, and Zero-Spill Contract

- **Register file:** `R0`–`R247` (248 allocatable 32-bit registers); `RZ` (`0xFF`) is the hardwired zero register.
- **Predicate file:** `P0` (control flow / branches), `P1` (ternary / comparisons), `P2` (ballot / codec helpers / `mbar_wait_parity`), `P1..P4` (rotating `ldgsts128_z` zfill predicates), `PT` (`7`, always true).
- **Uniform register file & UDP offloading (`skl2c-1.3`):** `UR4:UR5` holds the global memory descriptor (`c[0x0][0x358]`), `UR6` holds the `QMMA.SF`/`OMMA.SF` scale byte selector, `UR7` caches `SR_SWINHI` for `cluster_lds32`, `UR8` caches `SR_CGA_CTAID << 24` in `@cluster` kernels, and `UR9..UR62` form the general **Uniform Datapath (`UDP`)** pool (with `UR56..UR61` used as scratch descriptors for `UTMALDG.2D` / `SYNCS` marshaling). For every kernel with `regs >= 16`, `skl2c-1.3` automatically promotes warp-uniform scalar parameters (`LDCU`), grid/block special registers (`S2UR`), and 32-bit uniform integer arithmetic (`UIADD3`, `UIMAD`, `USHF`, `ULOP3`, `UMOV`, `R2UR`) onto `UR9..UR62`, freeing vector registers and overlapping uniform scalar math with vector `FFMA`/`HMMA`/`QMMA` issue.
- **Strict register budget:** After compiling a kernel, `needed_regs = align_up_even(max(peak_r + 3, 16))`. In `skl2c` (`strict_reg_budget=True`), if `needed_regs > declared_regs`, compilation aborts with `E_REG_SPILL`. `stack_bytes`, `spill_stores`, and `spill_loads` are **guaranteed identically `0`** in every emitted cubin and manifest.

### 8.2 List Scheduling, Scoreboards, Stall Control, and `cmetric`

Every emitted 128-bit Blackwell SASS instruction carries an explicit hardware control word:
- **`stall` (`0..15` cycles)** and **`yield`** (enabled automatically for `stall == 0` or `stall > 11`)
- **Write barrier `wr` (`0..5`, or `7` = none)**
- **Read barrier `rd` (`0..5`, or `7` = none)**
- **Wait bitmask `wait` (6 bits, `SB0..SB5`)**

The compiler schedules each basic block (delimited by labels, branches, exits, barriers, and forced waits) in three passes:
1. **Critical-path list scheduler (`list_schedule_block`):** Builds the full RAW/WAR/WAW/memory-ordering DAG and prioritizes variable-latency loads (`LDG`/`LDS`/`LDSM`/`MUFU`/`SHFL`) and highest-latency critical paths—including hoisted branch-terminator predicate producers (`ISETP`/`FSETP` height `26`)—to overlap memory, predicate generation, and ALU work.
2. **Scoreboard allocator (`schedule_and_encode`):** Assigns the 6 hardware scoreboards (`SB0..SB5`):
   - `SB0` is reserved for `LDGDEPBAR` when asynchronous copies are used.
   - `SB{6-K}..SB5` are reserved for `K`-stage `pipeline(K) for` loops (`SB4..SB5` for default 2-stage `pipeline for`).
   - The highest dynamic slot serves as the shared `rd` address-read barrier; remaining slots rotate round-robin across variable-latency `wr` producers (capped at 28 outstanding ops per barrier).
   - Inserts `NOP` wait points only on self-conflicting barrier reuse or predicated branches with pending dynamic barriers.
3. **Exact fixed-latency stall insertion:** Tracks producer readiness (`fp32 -> fp32`: 4 cycles; `gen`: 5 cycles; `int64`: +3 cycles; `pred -> unpredicated SEL / ISETP`: **5-cycle fast data-predicate bypass**, empirically characterized on GB10 hardware and enforced in `tests/test_skl2c.py`; `pred -> @Pg guard / VOTE.ANY / BRA / EXIT / LSU / MIO`: 13 cycles; `LDGDEPBAR`: 1-cycle issue + 5-cycle `SB0 -> DEPBAR.LE`; `mma`: 28 cycles RAW / 18 cycles WAR; `var_lat` WAR: 6 cycles; `bar_issue -> wait`: 5 cycles) and sets each instruction's `stall` count (or emits `NOP` if the gap exceeds 15 cycles).

Code-generation quality across all 1,535 production inference kernels is scored against CUDA 13.0 (`ptxas 13.0.88`) by `tests/cmetric_lib.py` (`100.0` = CUDA parity, weighted by runtime inference share across GEMV/MoE, attention, recurrent delta-rule, norm/RoPE, and collective pillars; target `110.0` tracked in `TECHDEBT.md`).

### 8.3 Constant Bank 0 Parameter ABI and Cubin ELF Layout

Kernel parameters are laid out sequentially in `.nv.constant0.<kernel>` starting at `C0_PARAM_BASE = 0x380` (following the standard Blackwell driver header words: `0x358` global descriptor, `0x360` `ntid_x`, `0x364` `ntid_y`, `0x370` `nctaid_x`, `0x374` `nctaid_y`), each naturally aligned to its ABI alignment:

```text
offset = align_up(offset, palign)
const0_address = 0x380 + offset
offset += pbytes
```

Every `.cubin` emitted by `sklc` is a standard 64-bit little-endian NVIDIA CUDA ELF (`EM_CUDA = 190`, `EI_OSABI = 0x41`, `EI_ABIVERSION = 8`, `e_flags = 0x06007902` for `sm_121a` or `0x06007802` for `sm_120a`) containing `.note.nv.tkinfo`, `.note.nv.cuinfo`, `.nv.compat`, `.nv.info`, per-kernel `.nv.info.<k>`, 128-byte-aligned `.text.<k>` (terminated with a self-branch `BRA -16` and padded to 128 bytes), optional `SHT_NOBITS` `.nv.shared.<k>`, and `.nv.constant0.<k>`. It loads natively through both Sparkpipe's `nvrm` backend and NVIDIA's `cuModuleLoadData` / `nvdisasm`.

### 8.4 Generated C99 Outputs and `.skl2bin` Hot-Swap Bundles

| Flag | Output | Contents |
| :--- | :--- | :--- |
| `-o file.cubin` | Binary ELF | Compiled Blackwell cubin. |
| `--manifest file.manifest` | Text | `nvcc sklc-4.0` manifest with SHA-256 digests, register/barrier/smem counts, parameter offsets, `maxntid`, and cluster bounds. |
| `--emit-bundle file.skl2bin` | Binary bundle | Self-contained `SKL2BIN` container (header + SHA-256 + kernel table + manifest + cubin) for NVRM hot-swapping via `SPARKPIPE_SKL2_BUNDLE_DIR` and `sparkpipe_cli verify-bundle`. |
| `--emit-c-header file.h` | C99 header | `Skl2KernelOrdinal`, `Skl2Module`, `Skl2ModuleLoad`/`Unload`, `Skl2KernelLayout`, typed `Skl2Launch_<kernel>(...)` wrappers, model `#define`s, and `Skl2Select_<concept>` policy selectors. |
| `--emit-embedded-h file.h` | C99 header | Embedded `k<Prefix>Names[]`, `k<Prefix>Cubin[]`, `k<Prefix>Manifest[]`, `enum <Prefix>Id`, `<Prefix>LaunchArgs(...)`, `<UPPER>_LAUNCH(...)`, and typed `<Prefix>_<kernel>(...)` launchers (with `--prefix`). |
| `--emit-policy-h file.h` | C99 header | Standalone policy selector enums, `#define` constants, and `Skl2Select_<concept>` functions without compiling SASS. |
| `--dump-ir file.json` | JSON | Canonical lowered AST / `consts` / `kernels` IR dump for CPU backend execution (`tests/skl2_ast_c99.py`) and compiler inspection. |
| `--emit-deps file.d` | Makefile dep | `target: file1.skl2 file2.skl2 ...` dependency rule. |

For post-link binary verification across mixed CUDA and `skl2` artifacts, `python3 -I skl2/tools/kernel_spill_audit.py [--cuobjdump PATH] [--print-pending] [--kernel NAME] ARTIFACT...` parses `cuobjdump -res-usage` output and refuses stack frames or local memory in hot-path kernel families (`skinny`, `cell`, `stream GEMM`, `attention`).

---

## Chapter 9. Training Kernels, Host Bridge, and `kLLM 0.1` -> `1.0` Roadmap

While Chapters 1–8 cover the core language used by SparkPipe's inference drivers, `skl2` also serves as the native Blackwell kernel layer for SparkPipe's model-training and post-training stack (`kLLM 0.1` on external Megatron / DeepSeek / Nemotron orchestration today, leading to self-hosted `kLLM 1.0`). Training sources live under `skl2/train/` with their own dedicated line budget (`SKL2_TRAIN_CEILING = 1800` in `tests/test_code_size.py`), separate from inference (`SKL2_CEILING`).

> [!IMPORTANT]
> **Current verification boundary:** All 32 kernels in `skl2/train/` compile cleanly to zero-spill `sm_121a` and `sm_120a` cubins via `./build/skl2c` and pass end-to-end numerical gradient and collective checks on the C99 CPU execution backend (`tests/test_skl2_cpu_exec.py`). Live GB10 (`sm_121a`) / RTX 5090 (`sm_120a`) silicon qualification of newly added opcodes, writable `weightd` VMM leases, and `kLLM 1.0` language extensions are tracked in `TECHDEBT.md`.

### 9.1 In-Tree `kLLM 0.1` Training Stack (`skl2/train/`)

#### Training Standard Library (`skl2/train/train_stdlib.skl2`)

- **Refined FP32 math:** `exp_train_f32`, `log_train_f32`, `sqrt_train_f32` (Newton-refined `MUFU` helpers for numerically stable cross-entropy, KL divergence, and AdamW second-moment square roots).
- **Counter-based PRNG & stochastic rounding:** `philox2x32_7(seed_lo, seed_hi, ctr0, ctr1, out_r0, out_r1)` (7-round Philox-2x32), `sr_perturb_f32(x, rnd_u32, drop_bits, out_y)` (unbiased mantissa-noise injection before low-precision conversion), and `hadamard32_lane(val)` (5-stage `shfl_xor` warp Walsh-Hadamard transform with `1/sqrt(32)` normalization for outlier rotation).
- **Stochastic block-scaled quantization & MMA packing:** `quant_sr_mxfp8_warp32` (32-lane `UE8M0` block scale + stochastic `E4M3` quantization) and `qmma_pack_mxfp8_{a,b}_frag` (shared-memory fragment packers for `qmma_mxf8_e4m3`).

#### `kLLM 0.1` Centralized Training Kernel Catalog (`32` Kernels)

| Source File | Kernel (`[block, regs]`) | Concept | Role in `kLLM 0.1` Forward / Backward / Optimizer Step |
| :--- | :--- | :--- | :--- |
| `skl2/train/train_elem_bwd.skl2` | `swiglu_bwd_bf16` (`[256, 48]`) | `train_elem` | Fused SwiGLU activation backward (`dGate`, `dUp`) with `FP32` sigmoid/SiLU recomputation. |
| `skl2/train/train_elem_bwd.skl2` | `rope_bwd_exact` (`[256, 48]`) | `train_elem` | Exact inverse rotary-embedding rotation (`cos`/`-sin` transpose) on `dQ`/`dK`. |
| `skl2/train/train_elem_bwd.skl2` | `fused_residual_rmsnorm_bwd_f32` (`[256, 64]`) | `train_elem` | Fused residual + RMSNorm backward producing `dX` and atomic `redg_add_f32` `dWeight` (`FP32`). |
| `skl2/train/train_elem_bwd.skl2` | `embed_ktok_engram_fwd` (`[256, 48]`) | `train_elem` | Cartridge `Span-A` token embedding + 3-bucket `kTOK` (`tau1`, `tau2`, `fac`) + `Engram` forward lookup. |
| `skl2/train/train_elem_bwd.skl2` | `embed_ktok_engram_bwd` (`[256, 48]`) | `train_elem` | Sparse `redg_add_f32` gradient scatter into `dw_tok`, 3-bucket `dw_ktok`, and `dw_engram`. |
| `skl2/train/train_loss.skl2` | `fused_chunked_vocab_ce_kl_bwd` (`[256, 64]`) | `train_loss` | Online log-sum-exp chunked vocabulary cross-entropy + top-`K` sparse teacher KL distillation forward loss & in-place `dLogits` without materializing full-vocab probabilities. |
| `skl2/train/train_optim.skl2` | `adamw_master_f32_repack_mxfp` (`[256, 64]`) | `train_optim` | Fused decoupled-decay `FP32` master-weight AdamW step (`m`, `v`, bias correction) + immediate in-place `UE8M0` + `MXFP8` (`E4M3`) or `MXFP4` (`E2M1`) live serving-weight repack. |
| `skl2/train/train_optim.skl2` | `grad_norm_sq_f32` (`[256, 32]`) | `train_optim` | Vectorized 128-bit `FP32` block sum-of-squares + `redg_add_f32` global L2 norm-squared for gradient clipping. |
| `skl2/train/train_optim.skl2` | `adamw_step_bf16_shadow` (`[256, 72]`) | `train_optim` | Vectorized 128-bit `FP32` master-weight AdamW step + in-place `grad = 0` reset + optional live `BF16` shadow-weight sync. |
| `skl2/train/train_moe_bwd.skl2` | `moe_combine_unpermute_bwd` (`[256, 64]`) | `train_moe` | Top-`K` MoE weighted combine backward producing permuted `dExpertOut` and `dGateProb` dot products. |
| `skl2/train/train_moe_bwd.skl2` | `moe_expert_count_hist_256` (`[256, 32]`) | `train_moe` | Shared-memory + global atomic token-load histogram across up to 256 routed experts. |
| `skl2/train/train_moe_bwd.skl2` | `moe_router_bias_update_auxfree` (`[256, 48]`) | `train_moe` | DeepSeek-style auxiliary-loss-free router bias sign-step update from expert token counts. |
| `skl2/train/train_attn_bwd.skl2` | `flash_mla_fwd_train` (`[64, 64]`) | `train_attn` | Online-softmax Flash-MLA training forward saving `O` and log-sum-exp `LSE` (`FP32`) for recomputation. |
| `skl2/train/train_attn_bwd.skl2` | `flash_mla_bwd_dkv_dq` (`[64, 80]`) | `train_attn` | Flash-MLA backward recomputing attention probabilities from `(Q, K, V, O, LSE, dO)` and accumulating `dQ`, `dK`, `dV` (`redg_add_f32`). |
| `skl2/train/train_attn_bwd.skl2` | `recurrent_gdn_kda_bwd` (`[32, 64]`) | `train_attn` | Reverse-time recurrent Gated DeltaNet / KDA linear-attention backward propagating recurrent state adjoint `dS` and emitting `dQ`, `dK`, `dV`, `dDecay`. |
| `skl2/train/train_attn_bwd.skl2` | `gqa_spectree_fwd` (`[256, 72]`) | `train_attn` | 8-warp `32`-key SMEM-tiled GQA forward supporting both causal-with-`prefix_len` and `0x40` 64-bit SpecTree ancestor bitmasks (`tree_mask`). |
| `skl2/train/train_attn_bwd.skl2` | `gqa_spectree_bwd_dq` (`[256, 72]`) | `train_attn` | 8-warp `32`-key SMEM-tiled SpecTree/causal GQA `dQ` and `ddelta = dot(O, dO)` backward pass. |
| `skl2/train/train_attn_bwd.skl2` | `gqa_spectree_bwd_dkv` (`[256, 72]`) | `train_attn` | 8-warp `32`-query SMEM-tiled deterministic atomic-free `dK`/`dV` backward pass summing across GQA query heads. |
| `skl2/train/train_gemm_bwd.skl2` | `mxfp8_transpose_quant_k128` (`[256, 64]`) | `train_gemm` | `32x32` shared-memory bank-conflict-free transpose + columnwise `UE8M0` / stochastic `E4M3` re-quantization for `dW` / `dX` `QMMA.SF` operands. |
| `skl2/train/train_gemm_bwd.skl2` | `grouped_moe_bwd_dx_mxfp8` (`[32, 96]`) | `train_gemm` | Grouped-expert `dX = dY * W` block-scaled `qmma_mxf8_e4m3` Tensor Core backward GEMM indexed by `group_off`. |
| `skl2/train/train_gemm_bwd.skl2` | `grouped_moe_bwd_dw_splitk` (`[32, 96]`) | `train_gemm` | Variable-token grouped-expert `dW = dY^T * X` split-K `qmma_mxf8_e4m3` Tensor Core GEMM accumulating into `FP32` master gradients via `redg_add_f32`. |
| `skl2/train/train_gemm_bwd.skl2` | `bf16_pack_pad64` (`[128, 48]`) | `train_gemm` | Vectorized 128-bit `FP32 -> BF16x2` 64-element `K`-padded packer for `HMMA16816` training GEMM operands. |
| `skl2/train/train_gemm_bwd.skl2` | `f32_trans_pack_pad64_bf16` (`[256, 48]`) | `train_gemm` | `32x32` `33`-stride SMEM transpose + `FP32 -> BF16x2` `K`-pad64 packer for `dW` (`TN`) backward operands. |
| `skl2/train/train_gemm_bwd.skl2` | `bf16_trans_pad64` (`[256, 48]`) | `train_gemm` | `32x32` `33`-stride SMEM transpose + `BF16 -> BF16x2` `K`-pad64 packer for `dX` (`NN`) backward shadow weights. |
| `skl2/train/train_gemm_bwd.skl2` | `qmma_nt_bf16_f32` (`[128, 128]`) | `train_gemm` | 2-stage async `ldgsts128_z` + `HMMA16816` (`qmma_setup_and_run`) `64x64x128` `BF16 -> FP32` training GEMM (`alpha * A * B^T + beta * C`). |
| `skl2/train/train_gemm_bwd.skl2` | `graft_gemm_fp8_e4m3_nt_fwd` (`[256, 64]`) | `train_gemm` | Tiled `32x16` Cartridge-graft forward GEMM against frozen block-scaled `FP8 E4M3` backbone weights (`cvt_e4m3x4_f32x4`). |
| `skl2/train/train_gemm_bwd.skl2` | `graft_gemm_int4_group_nt_fwd` (`[256, 64]`) | `train_gemm` | Tiled `32x16` Cartridge-graft forward GEMM against frozen `32`-group signed/zero-point `INT4` backbone weights. |
| `skl2/train/train_collective.skl2` | `mesh_allreduce_sum_f32` (`[256, 48]`) | `train_collective` | Fixed rank-`0..degree-1` ordered `FP32` all-reduce sum (`blob[128, 8]` peer pointers, up to 16 ranks) for bit-deterministic gradient synchronization. |
| `skl2/train/train_collective.skl2` | `mesh_reduce_scatter_sum_f32` (`[256, 48]`) | `train_collective` | Fixed rank-ordered `FP32` reduce-scatter sum producing each rank's ZeRO-1 optimizer gradient shard. |
| `skl2/train/train_collective.skl2` | `ar_pack_f32_to_bf16_sys` (`[256, 48]`) | `train_collective` | Vectorized `FP32 -> stg64_sys BF16x4` PCIe/NIC-coherent RoCEv2 RDMA ring packer + `membar_sys()`. |
| `skl2/train/train_collective.skl2` | `ar_accum_bf16_sys` (`[256, 48]`) | `train_collective` | System-scope 128-bit `ldg128_sys` + `stg128_sys` `BF16x8` RDMA ring peer gradient chunk accumulation + `membar_sys()`. |
| `skl2/train/train_collective.skl2` | `ar_unpack_bf16_sys_to_f32` (`[256, 48]`) | `train_collective` | System-scope `ldg32_sys BF16x2` unpack + `1/W` scale into vectorized 128-bit `FP32` gradient buffers. |

#### C11 Host & External Trainer Bridge (`skl2/train/spark_megatron_skl2_bridge.h`)

`skl2/train/spark_megatron_skl2_bridge.h` and `skl2/train/spark_megatron_skl2_bridge.c` expose a pure C11 (`extern "C"`) loader and typed dispatch interface over `SparkDeviceLibrary` / `SparkDeviceKernelLaunch` (zero CUDA toolkit headers):
- `Skl2TrainBridgeOpen` / `Skl2TrainBridgeClose` loads all 32 `Skl2TrainKernelId` symbols from a compiled `skl2_train` cubin.
- `Skl2TrainArenaBinding` + `SPARK_WEIGHTD_ARENA_TRAINABLE` (`0x100u`) binds an `FP32` master-weight buffer directly alongside a live `MXFP8` (`SKL2_TRAIN_REPACK_MXFP8_E4M3`) or `MXFP4` (`SKL2_TRAIN_REPACK_MXFP4_E2M1`) serving weight/scale arena so `Skl2TrainLaunchAdamwRepack` updates both in one pass, while `Skl2TrainLaunchAdamwBf16Shadow` updates `FP32` master weights + live `BF16` shadow weights + zeroes gradients in a single vectorized pass.
- Typed C11 launchers are wired and manifest-ABI verified for all 32 `Skl2TrainKernelId` kernels (`Skl2TrainLaunchSwigluBwd`, `Skl2TrainLaunchRopeBwd`, `Skl2TrainLaunchRmsnormBwd`, `Skl2TrainLaunchVocabCeKlBwd`, `Skl2TrainLaunchAdamwRepack`, `Skl2TrainLaunchMoeCombineBwd`, `Skl2TrainLaunchMoeExpertHist`, `Skl2TrainLaunchMoeRouterBiasAuxfree`, `Skl2TrainLaunchFlashMlaFwd`, `Skl2TrainLaunchFlashMlaBwd`, `Skl2TrainLaunchGdnKdaBwd`, `Skl2TrainLaunchMxfp8TransposeQuant`, `Skl2TrainLaunchGroupedMoeBwdDx`, `Skl2TrainLaunchGroupedMoeBwdDw`, `Skl2TrainLaunchDeterministicAllreduceF32`, `Skl2TrainLaunchDeterministicReduceScatterF32`, `Skl2TrainLaunchEmbedKtokEngramFwd`, `Skl2TrainLaunchEmbedKtokEngramBwd`, `Skl2TrainLaunchGradNormSqF32`, `Skl2TrainLaunchAdamwBf16Shadow`, `Skl2TrainLaunchGqaSpectreeFwd`, `Skl2TrainLaunchGqaSpectreeBwdDq`, `Skl2TrainLaunchGqaSpectreeBwdDkv`, `Skl2TrainLaunchBf16PackPad64`, `Skl2TrainLaunchF32TransPad64Bf16`, `Skl2TrainLaunchBf16TransPad64`, `Skl2TrainLaunchQmmaNtBf16F32`, `Skl2TrainLaunchGraftGemmFp8NtFwd`, `Skl2TrainLaunchGraftGemmInt4NtFwd`, `Skl2TrainLaunchArPackF32ToBf16Sys`, `Skl2TrainLaunchArAccumBf16Sys`, `Skl2TrainLaunchArUnpackBf16SysToF32`); standalone `Makefile` bundle packaging and external trainer FFI shims are tracked in `TECHDEBT.md`.

### 9.2 What `skl2` Will Provide Once Debugged (`kLLM 0.1` -> `kLLM 1.0`)

Developers integrating training workflows, online RL / Lc0 counterfactual loops, or fast-weight updates can target the following capabilities as the engineering items in `TECHDEBT.md` close:

1. **First-Class `tmap` Descriptors and Warp-Specialized Producer/Consumer Pipelines:**
   - Kernel-parameter `tmap` types backed by `SparkDeviceTensorMapEncode` on the host, paired with `tma_load_{1d,2d,3d}`, `tma_store_2d`, and `tma_red_add_2d` (`UTMASTG` / TMA atomic tile reduction for split-K `dW` epilogues without per-lane `REDG` traffic).
   - Named partial-CTA warp-group barriers (`bar_arrive(bar_id, thread_count)` / `bar_wait(bar_id, thread_count)`) so dedicated DMA producer warps stream multi-stage `TMA` rings into shared memory while consumer warps issue back-to-back `QMMA.SF` / `OMMA.SF` / `HMMA` tiles without full-CTA `BAR.SYNC 0` stalls.
2. **Hardware Stochastic-Rounding Pack & Single-Pass Dual-Layout Quantization:**
   - Hardware `.RS` (stochastic rounding with explicit entropy register) variants of Blackwell `F2FP` FP8/FP4 pack instructions (`cvt_f32x4_e4m3x4_rs`, `cvt_f32x4_e2m1x4_rs`), replacing software Philox mantissa perturbation on silicon.
   - Single-pass fused Hadamard + dual-layout (`1x32` rowwise for forward/`dX` + `32x1` transposed columnwise in shared memory for `dW`) `MXFP8`/`MXFP4` quantization, halving activation HBM traffic during backward GEMMs.
3. **Full-Throughput Multi-Warp Tensor Core Attention & Chunk-Parallel Linear-Attention Backward:**
   - Multi-warp `HMMA`/`QMMA` tiled Flash-MLA forward/backward at full `512` latent + `64` decoupled-RoPE head dimensions with deterministic workspace-reduced `dK`/`dV` (replacing atomic contention at small `kv_heads`).
   - `64`-token WY-factorized chunk-parallel Gated DeltaNet / KDA backward running intra-chunk gradients on Tensor Cores while carrying inter-chunk recurrent state adjoints in `FP32`.
4. **Declarative `@train_pair` Contracts in `skl2/models/families.skl2`:**
   - Paired forward / saved-activation / backward `primitive` and `model` specifications (`@train_pair`) that type-check saved activation layouts (`LSE`, recompute checkpoints, router indices/gates) at compile time and emit matched forward + backward + optimizer C99 bundles from one model manifest.
5. **Zero-Reload Writable `weightd` VMM Arenas, Deterministic RoCE Grad Mesh, and `kLLM 1.0` Heads:**
   - End-to-end `SPARK_WEIGHTD_ARENA_TRAINABLE` support in `node/weightd.c` and `runtime/spark_weightd.c` so `adamw_master_f32_repack_mxfp` updates live `MXFP8`/`MXFP4` serving pages in place—enabling zero-reload transitions between Lc0 / rollout generation and gradient steps.
   - Multi-node dual-rail RoCE `weightd_mesh` integration for rank-ordered bit-deterministic `FP32` gradient reduce-scatter, ZeRO-1 shard all-gather, and expert-parallel gradient all-to-all, plus native `kLLM 1.0` kernels for sparse Engram / fast-weight episodic adapter updates and Lc0 counterfactual value/policy heads.

---

## Appendix A. Formal Grammar Reference

```ebnf
unit          ::= { attr* top_decl } EOF ;

top_decl      ::= "import" STRING ";"
                | "use" versioned_ref ";"
                | "const" IDENT "=" expr ";"
                | ( "codec" | "epilogue" | "concept" ) ident_like kv_block
                | "primitive" versioned_ref kv_block
                | "model" versioned_ref [ "extends" versioned_ref ] kv_block
                | "macro" IDENT "(" [ IDENT { "," IDENT } ] ")" block
                | "template" kernel_head "<" IDENT { "," IDENT } ">" param_list block
                | "instantiate" IDENT [ "<" shift_expr { "," shift_expr } ">" ] "as" IDENT ";"
                | [ "private" ] kernel_head param_list block ;

attr          ::= "@" ident_like [ "(" [ token { "," token } ] ")" ] ;
versioned_ref ::= ident_like { ( "." | "::" ) ident_like } [ "@" ident_like ] ;

kernel_head   ::= "kernel" "[" expr "," expr "]" IDENT ;
param_list    ::= "(" [ param { "," param } ] ")" ;
param         ::= [ "if" "(" expr ")" ]
                  ( "blob" "[" expr "," expr "]" IDENT
                  | [ "global" ] TYPE [ "*" ] IDENT ) ;

kv_block      ::= "{" { kv_item } "}" ;
kv_item       ::= "use" versioned_ref ";"
                | "variant" ident_like kv_block
                | "policy" "{" { "when" expr "=>" ident_like ";" | "default" "=>" ident_like ";" } "}"
                | "fuse" "{" { ident_like { "+" ident_like } "->" ident_like ";" } "}"
                | "override" kv_block
                | ident_like ( "=" kv_val ";" | kv_block ) ;

kv_val        ::= STRING | "true" | "false" | "[" [ kv_val { "," kv_val } ] "]"
                | kv_block | const_expr | dotted_ident [ "(" [ kv_val { "," kv_val } ] ")" ] ;

block         ::= "{" { stmt } "}" ;
stmt          ::= "shared" TYPE IDENT "[" expr "]" ";"
                | ( "reg" | "ureg" ) TYPE IDENT ( "[" expr "]" | [ "=" expr ] ) ";"
                | "return" ";"
                | "break" ";"
                | "while" "(" expr ")" block
                | if_stmt
                | "unroll" "(" IDENT "=" expr ".." expr ")" block
                | [ "pipeline" [ "(" expr ")" ] ] "for" "(" [ "reg" | "ureg" ] TYPE IDENT "=" expr ";" expr ";" expr assign_op expr ")" block
                | expr [ assign_op expr ] ";" ;

if_stmt       ::= "if" [ "constexpr" ] "(" expr ")" block [ "else" ( if_stmt | block ) ] ;
assign_op     ::= "=" | "+=" | "-=" | "*=" | "&=" | "|=" ;

expr          ::= bin_expr [ "?" expr ":" expr ] ;
bin_expr      ::= unary { bin_op unary } ;
bin_op        ::= "||" | "&&" | "|" | "^" | "&" | "==" | "!="
                | "<" | "<=" | ">" | ">=" | "<<" | ">>" | "+" | "-" | "*" | "/" ;
shift_expr    ::= unary { ( "<<" | ">>" | "+" | "-" | "*" | "/" ) unary } ;
const_expr    ::= expr ;
unary         ::= ( "-" | "!" | "~" ) unary | postfix ;
postfix       ::= primary { "(" [ expr { "," expr } ] ")" | "[" expr "]" | "." ident_like } ;
primary       ::= INT | HEX | FLOAT | STRING | "true" | "false" | IDENT | "(" expr ")" ;
ident_like    ::= IDENT | KEYWORD | TYPE ;
dotted_ident  ::= ident_like { ( "." | "::" ) ident_like } ;
token         ::= IDENT | KEYWORD | TYPE | INT | HEX | FLOAT | STRING ;
```

*(Note: inside `instantiate name<...>`, template arguments are parsed at shift precedence `parse_bin(7)` so `>` terminates the argument list unambiguously; wrap relational expressions in parentheses if needed.)*

---

## Appendix B. Built-In Intrinsics and Standard Library Summary

### B.1 Complete Built-In Intrinsics Catalog

| Category | Intrinsics |
| :--- | :--- |
| **Coordinates** | `tid_x()`, `lane_id()`, `warp_id()`, `ctaid_x()`, `ctaid_y()`, `ctaid_z()`, `ntid_x()`, `ntid_y()`, `grid_x()`, `grid_y()` |
| **Address / Params** | `ptr_add(base, idx, stride)`, `param_u32(blob, off)`, `param_f32(blob, off)`, `param_u64(blob, off)`, `smem_base(arr)`, `dyn_smem_base()` |
| **Global Loads** | `ldg256_{stream,persist,default,sys}`, `ldg128_{stream,persist,sys}`, `ldg64_{stream,persist,u64,sys,gpu,acq_sys,acq_gpu}`, `ldg32_{stream,persist,sys,acq_sys}`, `ldg16_{stream,persist,sys}`, `ldg8_{stream,persist,sys}` |
| **Global Stores** | `stg256`, `stg256_sys`, `stg128`, `stg128_stream`, `stg128_sys`, `stg64`, `stg64_sys`, `stg64_gpu`, `stg64_rel_sys`, `stg64_rel_gpu`, `stg32`, `stg32_stream`, `stg32_sys`, `stg32_rel_sys`, `stg16`, `stg16_sys`, `stg8`, `stg8_sys` |
| **Shared Memory** | `lds32`, `lds64`, `lds128`, `sts32`, `sts64`, `sts128`, `lds8_addr`, `lds32_addr`, `lds128_addr`, `sts32_addr`, `sts128_addr`, `dyn_lds32`, `dyn_lds32_f32`, `dyn_lds32_bf32`, `dyn_lds128`, `dyn_lds128_f32`, `dyn_sts32`, `dyn_sts128` |
| **Async Copy & TMA** | `ldgsts128(arr, idx, p)`, `ldgsts128_addr(sm_off, p)`, `ldgsts128_z(sm_off, p, valid)`, `ldgsts32(sm_off, p)`, `ldgdepbar()`, `depbar_le(n)`, `tma_load_2d(sm_off, tmap_ptr, cx, cy, mbar_off)`, `mbar_init(mbar_off, cnt)`, `mbar_arrive_tx(mbar_off, bytes)`, `mbar_wait_parity(mbar_off, par)` |
| **Atomics, Reductions & Sync** | `atomg_{add,max,exch}_u32`, `atomg_{add,max}_u64`, `atomg_cas_u64`, `atomg_add_f32`, `atomg_add_bf16x2`, `redg_add_f32`, `redg_add_bf16x2`, `barrier()`, `cluster_sync()`, `cluster_lds32(arr, rank, idx)`, `membar_gpu()`, `membar_all_gpu()`, `membar_sys()`, `membar_all_sys()`, `errbar()`, `cctl_ivall()`, `acqbulk()` / `pdl_wait()`, `preexit()` / `pdl_release()`, `globaltimer_u64()`, `nanosleep(ns)`, `prefetch_l2(p)` |
| **Warp Ops** | `warpsync`, `shfl_xor`, `shfl_down`, `shfl_up`, `shfl_idx`, `shfl_idx_u64`, `shfl_xor_u64`, `ballot`, `warp_sum`, `warp_max`, `oct_sum`, `oct_max`, `quad_sum`, `quad_max` |
| **Tensor Cores** | `ldsm_x4`, `ldsm_x4_t`, `ldsm_x2`, `hmma16816_bf16`, `hmma1688_tf32`, `qmma_mxf8_e4m3`, `qmma_mxf8_e2m1`, `omma_mxf4` |
| **Math & Int Min/Max** | `fma`, `maxf`, `minf`, `min_u32`, `max_u32`, `min_i32`, `max_i32`, `fmul_rz`, `fabsf`, `rcp`, `rsqrt`, `exp2_ftz`, `lg2_ftz`, `sin_ftz`, `cos_ftz`, `expf_fast`, `silu`, `hmul2_bf16` |
| **Conversions / Pack** | `u32_to_f32`, `i32_to_f32`, `u32_as_f32`, `f32_as_u32`, `bf16_lo`, `bf16_to_f32`, `bf16_hi`, `f32_to_bf16`, `pack_bf16x2`, `pack_u16x2`, `cvt_f32x2_e4m3x2`, `cvt_f32x2_e2m1x2`, `cvt_f32x4_e2m1x4`, `cvt_e4m3x4_f32x4`, `cvt_e4m3x2_bf16x2`, `cvt_e4m3x4_bf16x4`, `cvt_e2m1x2_f32x2`, `cvt_e2m1x4_f32x4`, `e4m3_to_f32`, `ue4m3_to_f32`, `ue8m0_to_f32`, `pow2_ceil_e8m0_bits`, `pack_u32x2`, `pack_u32x4`, `pack_f32x4`, `pack_u32x8`, `lo_u32x2`, `hi_u32x2`, `u64_pack`, `u64_lo`, `u64_hi`, `u32_to_u64`, `i32_to_u64` |
| **Bit Ops / Int64** | `mul_wide_u32`, `prmt_i`, `popc`, `brev`, `ctz`, `bswap32`, `bswap64` |

### B.2 Standard Library (`skl2/stdlib/`)

| File | Purpose & Key Exports |
| :--- | :--- |
| `stdlib/codecs.skl2` | Declarative codecs: `BF16`, `FP8_E4M3`, `MXFP4_UE8M0`, `NVFP4_UE4M3`. |
| `stdlib/epilogues.skl2` | Declarative epilogues: `plain`, `bias`, `residual_add`, `silu_mul`, `gelu_mul`, `rmsnorm`, `rope`. |
| `stdlib/concepts.skl2` | Versioned primitives: `std.linear@v1`, `std.moe@v1`, `std.attention@v1`, `std.recurrent@v1`, `std.norm_rope@v1`, `std.route_topk@v1`, `std.head@v1`. |
| `stdlib/allreduce.skl2` | Versioned `std.allreduce@v1..v4` collective transport variants and policies. |
| `stdlib/allreduce_ops.skl2` | Reusable RDMA/mailbox/mesh synchronization and combine macros (`mesh_*`). |
| `stdlib/math.skl2` | Exact arithmetic & reductions (`u32_divmod`, `rcp_nr1_f32`, `rcp_nr2_f32`, `div_nr1_f32`, `rsqrt_exact_div`, `exp_exact_f32`, `tanh_exact_f32`, `silu_exact_f32`, `sigmoid_exact_f32`, `softplus_exact_f32`, `sincos_exact_f32`, `block_reduce_sum_exact`, `warp_argmax_tiebreak`, `warp_prefix_u32`, `bf16x8_*`, `kv_shard_*`, `route_warp_*`). |
| `stdlib/mma.skl2` | Multi-stage `LDGSTS` + `LDSM` + `HMMA` GEMM pipeline macros (`qmma_*`, `std_mma_*`). |

### B.3 Training Library & Kernel Modules (`skl2/train/`)

| File | Purpose & Key Exports |
| :--- | :--- |
| `skl2/train/train_stdlib.skl2` | `exp_train_f32`, `log_train_f32`, `sqrt_train_f32`, `philox2x32_7`, `hadamard32_lane`, `sr_perturb_f32`, `quant_sr_mxfp8_warp32`, `qmma_pack_mxfp8_{a,b}_frag`, `train_row2_init`. |
| `skl2/train/train_elem_bwd.skl2` | `swiglu_bwd_bf16`, `rope_bwd_exact`, `fused_residual_rmsnorm_bwd_f32`. |
| `skl2/train/train_loss.skl2` | `fused_chunked_vocab_ce_kl_bwd` (online LSE cross-entropy + top-`K` sparse teacher KL backward). |
| `skl2/train/train_optim.skl2` | `adamw_master_f32_repack_mxfp` (`FP32` master AdamW + live `MXFP8`/`MXFP4` repack). |
| `skl2/train/train_moe_bwd.skl2` | `moe_combine_unpermute_bwd`, `moe_expert_count_hist_256`, `moe_router_bias_update_auxfree`. |
| `skl2/train/train_attn_bwd.skl2` | `flash_mla_fwd_train`, `flash_mla_bwd_dkv_dq`, `recurrent_gdn_kda_bwd`. |
| `skl2/train/train_gemm_bwd.skl2` | `mxfp8_transpose_quant_k128`, `grouped_moe_bwd_dx_mxfp8`, `grouped_moe_bwd_dw_splitk`. |
| `skl2/train/train_collective.skl2` | `mesh_allreduce_sum_f32`, `mesh_reduce_scatter_sum_f32` (rank-ordered deterministic `FP32` reductions). |
| `skl2/train/spark_megatron_skl2_bridge.h` | Pure C11 loader, `SPARK_WEIGHTD_ARENA_TRAINABLE` binding validation, and typed `Skl2TrainLaunch*` host API (`skl2/train/spark_megatron_skl2_bridge.c`). |

---

## Appendix C. `skl2c` CLI and Diagnostic Reference

### C.1 Command-Line Flags

```text
skl2c [lock] [inputs...]
  -o, --output PATH           Write compiled ELF .cubin (or lockfile JSON with `lock`)
  --manifest PATH             Write sklc-4.0 kernel manifest
  --arch ARCH                 sm121 | sm121a | sm_121 | sm_121a | sm120 | sm120a | sm_120 | sm_120a
  --only NAME                 Compile only named kernel(s) (repeatable)
  --rename SRC=DST            Rename emitted kernel symbol(s) (repeatable)
  --model NAME                Resolve/compile model(s) from models/families.skl2 (or `all`)
  --primitive REF             Select kernels from versioned primitive (e.g. std.linear@latest)
  --emit-model-manifest PATH  Write resolved model plan JSON
  --emit-c-header PATH        Emit standalone C99 loader/launcher/policy header
  --emit-embedded-h PATH      Emit embedded cubin+manifest C99 header (alias: --emit-header)
  --emit-bundle PATH          Emit self-contained SKL2BIN hot-swap bundle (.skl2bin)
  --emit-policy-h PATH        Emit policy-only C99 header
  --dump-ir PATH              Emit canonical lowered IR JSON
  --fallback-include PATH     Emit 1-line #include forwarder when model resolves to @latest
  --prefix NAME               Symbol prefix for --emit-embedded-h (default: Skl2Embedded)
  --emit-deps PATH            Emit Makefile .d dependency file
  --verify-lock PATH          Verify unit against skl2.lock.v1 lockfile
  --audit-repo DIR            Run repository-wide DRY & filename-policy audit (JSON)
  --check                     Compile and print stats without writing output files
  --stats                     Print per-kernel instruction, register, block, smem, barrier counts
```

### C.2 Compiler Diagnostics (`E_*`)

All compile-time diagnostics include `file:line` source locations where available.

| Code | Stage | Meaning |
| :--- | :--- | :--- |
| `E_SYNTAX` | Frontend | Unexpected token or malformed syntax. |
| `E_IMPORT` | Loader | Imported `.skl2` file could not be found in search roots. |
| `E_ATTR` | Frontend / Lint | Unknown `@attribute` name (allowed: `@concept`, `@pdl`, `@cluster`, `@export`). |
| `E_DUP_DEF` | Frontend / Lowering | Duplicate top-level macro, template, or kernel name. |
| `E_CONST` | Lowering | Non-constant expression where compile-time constant is required (`const`, `if constexpr`, `reg_array` index). |
| `E_CONST_SHADOW` | Lowering / Codegen | Local variable shares a module `const` name. |
| `E_REDECL` | Codegen | Local variable redeclared in the same scope. |
| `E_UNDEF` | Codegen | Reference to an undefined variable or symbol. |
| `E_ASSIGN_PARAM` | Codegen | Attempt to assign to a read-only kernel parameter. |
| `E_TYPE` | Codegen | Mixed `f32`/integer arithmetic, comparison, or ternary; integer literal into `f32`; float literal in integer context; an assignment that changes the width, other than a one-register integer into `u64`. |
| `E_UNINIT` | Codegen | Register declared without an initializer and read before its first assignment in source order. |
| `E_SHIFT_RANGE` | Codegen | Constant shift count outside `0..31` (`0..63` for `u64`). |
| `E_VEC_INDEX` | Codegen | Negative or out-of-range vector / register-array index or field. |
| `E_ARG_COUNT` | Codegen | Built-in intrinsic called with wrong number of arguments. |
| `E_INTRINSIC` | Codegen | Call to an unknown built-in intrinsic. |
| `E_INT_DIV` | Codegen | Runtime integer division `/` (not in Blackwell SASS; use shifts or `u32_divmod`). |
| `E_UNSUPPORTED_OP` | Codegen | Unsupported runtime operator (e.g., unary `!` on runtime register). |
| `E_BREAK` | Codegen | `break` outside any enclosing `for` or `while` loop. |
| `E_PIPELINE_SHAPE` | Codegen | `pipeline for` does not match the double-buffered eligibility shape. |
| `E_PIPELINE_BREAK` | Lint / Codegen | `break` inside a `pipeline for` loop. |
| `E_SYNC_DEPTH` | Codegen | Structured reconvergence (`BSSY`/`BSYNC`) nesting exceeds hardware limit 16. |
| `E_PARAM_BOUNDS` | Codegen | Constant-bank `param_*` offset exceeds `blob` bounds or 64 KiB `c[0]` limit. |
| `E_SHARED` | Codegen | `shared` array element count `<= 0` or total static shared memory exceeds 131,072 bytes. |
| `E_MACRO_ARITY` | Lowering | Macro called with wrong number of arguments. |
| `E_MACRO_RECURSION` | Lowering | Cyclic or recursive macro expansion. |
| `E_MACRO_HYGIENE` | Linter | Free undeclared identifier referenced inside a macro body. |
| `E_MACRO_MULTI_EVAL` | Linter | Memory load or atomic passed to a macro parameter evaluated more than once. |
| `E_EAGER_TERNARY_MEM` | Linter | Memory load, store, or atomic inside a non-constexpr ternary (`?:`) branch. |
| `E_TEMPLATE` | Lowering | Unknown template name or template argument count mismatch. |
| `E_EMPTY` | Lowering | No kernels selected to compile. |
| `E_REF` | Resolver | Unknown primitive or model name. |
| `E_VERSION` | Resolver | Requested `@vN` version does not exist. |
| `E_CYCLE` | Resolver | Cyclic `model ... extends ...` inheritance chain. |
| `E_POLICY_EXPR` | Resolver / C99 | Unsupported expression (float, ternary, unknown variable) in a `policy` rule. |
| `E_LOCK_MISMATCH` | Lockfile | Source AST or specification differs from `--verify-lock` digest. |
| `E_KERNEL_TOO_LONG` | Linter | Kernel or template exceeds 80 statements. |
| `E_COMPLEXITY` | Linter | Macro or kernel exceeds CCN 16 or runtime nesting depth 4. |
| `E_DEAD_CODE` | Linter | Unreachable statement after `return`, unused local/shared array, unused macro/template, or `private kernel`. |
| `E_DUP_SUBTREE` | Linter | Constant-blind duplicate 8-statement subtree detected across macros/kernels. |
| `E_PDL_HAZARD` | Linter | Kernel with `@pdl` or PDL calls writes global memory/atomic before `acqbulk()`/`pdl_wait()` or exits without `preexit()`/`pdl_release()`. |
| `E_REG_SPILL` | Codegen | Kernel requires more registers than its declared `kernel[block, regs]` budget (zero-spill invariant violated). |

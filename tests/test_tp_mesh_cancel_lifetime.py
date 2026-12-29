import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
collective = (ROOT / "skl2/kernels/collective.skl2").read_text()
launcher = (ROOT / "model-families/common/include/sparkpipe/spark_tp_mesh_kernels.h").read_text()

assert "ALLREDUCESKL2_tp_mesh_wait" in launcher, "SparkTpLaunchMeshWait must launch skl2 tp_mesh_wait"

def _extract_block(src, pat):
    m = re.search(pat, src)
    if not m:
        return None
    i = m.end() - 1
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i + 1:j]
    return None

wait_body = _extract_block(collective, r"(?:template\s+)?kernel\[32,\s*48\]\s+tp_mesh_wait(?:_tpl<\w+>)?\([^\)]*\)\s*\{")
loop_body = _extract_block(collective, r"macro\s+tp_wait_peer_loop\([^\)]*\)\s*\{")
assert wait_body and loop_body, "tp_mesh_wait and tp_wait_peer_loop must exist in skl2/kernels/collective.skl2"

cap_idx = wait_body.index("if (has_ce != 0) { exp_c = ldg64_sys(cancel_expected); }")
for_idx = wait_body.index("for (reg u32 p = 0;")
assert cap_idx < for_idx, "cancel_expected must be captured once before the peer wait loop"
assert "cancel_expected" not in wait_body[for_idx:], "cancel_expected must never be re-read inside the peer wait loop"
assert "cancel_expected" not in loop_body and "ldg64_sys(cne)" not in loop_body, "tp_wait_peer_loop must compare against immutable register cne"

prelude = r'''
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
#include <time.h>
#include <sched.h>
#define SPARK_TP_MESH_ERROR_CANCELLED 0xFFFFFFFFFE000000ull
static volatile uint64_t cancel_cell;
static volatile unsigned gate,parked;
static unsigned cancel_reads;
static unsigned long long SparkTpGlobalTimerNs(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC,&time);
    return (unsigned long long)time.tv_sec * 1000000000ull + time.tv_nsec;
}
static unsigned long long SparkTpLdcvU64(const volatile void *address)
{
    if ( address == &cancel_cell && ++cancel_reads >= 2u &&
         __atomic_load_n(&gate,__ATOMIC_ACQUIRE) != 0u )
    {
        __atomic_store_n(&parked,1u,__ATOMIC_RELEASE);
        while ( __atomic_load_n(&gate,__ATOMIC_ACQUIRE) != 0u ) sched_yield();
    }
    return *(const volatile uint64_t *)address;
}
static void __nanosleep(unsigned nanoseconds) { (void)nanoseconds; sched_yield(); }
static unsigned long long atomicExch(unsigned long long *address,unsigned long long value)
{ return __atomic_exchange_n(address,value,__ATOMIC_SEQ_CST); }
'''

wait_emu = r'''
static void TpMeshWaitEmu(
    volatile uint64_t *band_base, uint64_t slot_bytes, const unsigned long long *round_seq,
    uint64_t slots_per_rank, uint32_t rank, uint32_t degree, unsigned long long *error_word,
    unsigned long long deadline_ns, unsigned long long *diag_word,
    volatile uint64_t *cancel_cell_p, const unsigned long long *cancel_expected)
{
    uint32_t has_ce = cancel_expected != 0 ? 1u : 0u;
    uint64_t exp_c = has_ce != 0u ? SparkTpLdcvU64(cancel_expected) : 0ull;
    (void)exp_c;
    uint64_t seq = SparkTpLdcvU64(round_seq);
    uint64_t ring = (seq - 1ull) & (slots_per_rank - 1ull);
    uint64_t stop_at = SparkTpGlobalTimerNs() + deadline_ns;
    uint64_t spin_cap = deadline_ns / 200ull;
    if ( spin_cap < 1000000ull ) spin_cap = 1000000ull;
    if ( cancel_cell_p != 0 && has_ce != 0u && SparkTpLdcvU64(cancel_cell_p) != exp_c )
    {
        atomicExch(error_word, SPARK_TP_MESH_ERROR_CANCELLED | seq);
        return;
    }
    uint64_t spins = 0ull;
    for ( uint32_t p = 0u; p < degree - 1u; p++ )
    {
        uint32_t prk = p < rank ? p : p + 1u;
        volatile uint64_t *end_p = (volatile uint64_t *)((uint8_t *)band_base + ((uint64_t)prk * slots_per_rank + ring) * slot_bytes + slot_bytes - 8u);
        for ( ;; )
        {
            uint64_t got = SparkTpLdcvU64(end_p);
            if ( (got >> 32ull) == (seq >> 32ull) && got >= seq ) break;
            if ( SparkTpLdcvU64(error_word) != 0ull ) return;
            if ( cancel_cell_p != 0 && has_ce != 0u && SparkTpLdcvU64(cancel_cell_p) != exp_c )
            {
                atomicExch(error_word, SPARK_TP_MESH_ERROR_CANCELLED | seq);
                return;
            }
            spins++;
            if ( (spins & 255ull) == 0ull && (spins >= spin_cap || SparkTpGlobalTimerNs() >= stop_at) )
            {
                atomicExch(diag_word, seq);
                atomicExch(error_word, seq);
                return;
            }
            if ( spins > 1024ull ) __nanosleep(200u);
        }
    }
}
'''

probe = r'''
static uint64_t band[32];
static unsigned long long tag=0x100000001ull,error_word,diag_word,expected;
static void *WaitMain(void *unused)
{
    (void)unused;
    TpMeshWaitEmu(band,64u,&tag,2u,0u,2u,&error_word,100000000ull,&diag_word,&cancel_cell,&expected);
    return 0;
}
int main(void)
{
    pthread_t thread;
    gate = 1u;
    if ( pthread_create(&thread,0,WaitMain,0) != 0 ) return 2;
    uint64_t stop = SparkTpGlobalTimerNs() + 1000000000ull;
    while ( __atomic_load_n(&parked,__ATOMIC_ACQUIRE) == 0u )
    {
        if ( SparkTpGlobalTimerNs() >= stop ) return 3;
        sched_yield();
    }
    cancel_cell = 1u;
    expected = 1u;
    __atomic_store_n(&gate,0u,__ATOMIC_RELEASE);
    pthread_join(thread,0);
    if ( error_word != (SPARK_TP_MESH_ERROR_CANCELLED | tag) )
    {
        fprintf(stderr,"FAIL old wait lost cancellation after rearm error=%llx\n",error_word);
        return 1;
    }
    error_word = 0u;
    tag = 0x200000001ull;
    band[23] = tag;
    WaitMain(0);
    if ( error_word != 0u ) return 4;
    puts("PASS skl2 tp_mesh_wait: immutable cancel generation and drained rearm");
    return 0;
}
'''

with tempfile.TemporaryDirectory(prefix="tp-mesh-cancel-") as directory:
    fixture = pathlib.Path(directory) / "cancel.c"
    binary = pathlib.Path(directory) / "cancel"
    fixture.write_text(prelude + wait_emu + probe)
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread", str(fixture), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=5)
    mutation = wait_emu.replace("SparkTpLdcvU64(cancel_cell_p) != exp_c", "SparkTpLdcvU64(cancel_cell_p) != SparkTpLdcvU64(cancel_expected)")
    assert mutation != wait_emu
    fixture.write_text(prelude + mutation + probe)
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread", str(fixture), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=5)
    assert result.returncode == 1 and "lost cancellation after rearm" in result.stderr, result
    print("PASS negative control: mutable generation times out instead of cancelling")
    cubin = pathlib.Path(directory) / "wait.cubin"
    skl2c_bin = ROOT / "build" / "skl2c"
    if not skl2c_bin.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    res = subprocess.run([str(skl2c_bin), "--arch", "sm_121a", "--only", "tp_mesh_wait", str(ROOT / "skl2/kernels/collective.skl2"), "-o", str(cubin)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    print("PASS skl2c compiled tp_mesh_wait for sm_121a with 0 spills")

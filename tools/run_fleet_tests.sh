#!/usr/bin/env bash
set -uo pipefail
: "${SPARK_FLEET_NODE:?set SPARK_FLEET_NODE to the Spark the node tests drive}"
: "${SPARK_FLEET_API_HOST:?set SPARK_FLEET_API_HOST}"
: "${SPARK_FLEET_API_PORT:?set SPARK_FLEET_API_PORT}"
: "${SPARK_FLEET_API_RESTART:?set SPARK_FLEET_API_RESTART to the command that restarts the API on its host}"
: "${SPARK_FLEET_HUB:?set SPARK_FLEET_HUB to the host holding the fleet heartbeats}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
failures=0
for test in test_neon_dc_dev_runner test_neon_git_mediator_mcp test_ds4_spark_brickproof test_node_baseline_audit test_run_1h_thermal_soak test_expert_io_perf test_jit_kv_page_fault test_lossless_doorbell; do
    if python3 "$root/tests/$test.py" "$SPARK_FLEET_NODE"; then
        echo "PASS $test node=$SPARK_FLEET_NODE"
    else
        echo "FAIL $test node=$SPARK_FLEET_NODE"
        failures=$((failures + 1))
    fi
done
if python3 "$root/tests/test_transport_stability.py" "${SPARK_FLEET_STABILITY_MINUTES:-5}" "${SPARK_FLEET_STABILITY_SEED:-42}"; then
    echo "PASS test_transport_stability"
else
    echo "FAIL test_transport_stability"
    failures=$((failures + 1))
fi
if [ -n "${SPARK_RTX5090_NODE:-}" ]; then
    if python3 "$root/tests/test_rtx5090_sm120_skl2.py" "$SPARK_RTX5090_NODE"; then
        echo "PASS test_rtx5090_sm120_skl2 node=$SPARK_RTX5090_NODE"
    else
        echo "FAIL test_rtx5090_sm120_skl2 node=$SPARK_RTX5090_NODE"
        failures=$((failures + 1))
    fi
fi
if make -C "$root" -s build/test_zero_cuda_deployment_gate && "$root/build/test_zero_cuda_deployment_gate"; then
    echo "PASS test_zero_cuda_deployment_gate node=$SPARK_FLEET_NODE"
else
    echo "FAIL test_zero_cuda_deployment_gate node=$SPARK_FLEET_NODE"
    failures=$((failures + 1))
fi
echo "fleet tests failures=$failures"
exit $((failures != 0))

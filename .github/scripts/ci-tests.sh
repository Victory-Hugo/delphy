#!/usr/bin/env bash
# Run all GoogleTests, keeping complete per-process logs even on failure.
set -euo pipefail
mkdir -p ci-logs
case "$1" in
  release|coverage)
    export binary="./build/$1/tests/tests"
    # Keep the longest stationarity tests in separate shards.
    seq 0 7 | xargs -P "$2" -I{} bash -euo pipefail -c '
      export GTEST_TOTAL_SHARDS=8 GTEST_SHARD_INDEX=$1
      "$binary" --gtest_output="xml:ci-logs/$1.xml" 2>&1 | tee "ci-logs/$1.log"
    ' _ {}
    ;;
  wasm-release)
    # Pass filters explicitly instead of relying on host environment forwarding.
    # Split the two expensive families and their exact complement via argv.
    lr='Boundary_order_stationarity.lr_first*'
    block='Boundary_order_stationarity.block_first*'
    printf '%s\n' "$lr" "$block" "*-$lr:$block" |
      xargs -P "$2" -I{} bash -euo pipefail -c '
        ./build/wasm-release/tests/tests --gtest_filter="$1" 2>&1 | tee "ci-logs/wasm-$$.log"
      ' _ {}
    ;;
  *) exit 2 ;;
esac

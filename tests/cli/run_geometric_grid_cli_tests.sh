#!/usr/bin/env bash
# CLI checks for --v0-coal-prior-cell-growth (geometric coalescent grid, off by default): unsupported
# configurations are refused with a message that says what to change, the supported ones run and report the
# grid, and the default is unchanged.
# Usage: tests/cli/run_geometric_grid_cli_tests.sh PATH/TO/delphy WORKDIR
set -u
DELPHY=$(readlink -f "$1")
WORK=$2
HERE=$(cd "$(dirname "$0")" && pwd)
D="$WORK/data"
mkdir -p "$WORK"
[ -f "$D/truth.json" ] || python3 "$HERE/simulate_mtdna_coalescent.py" "$D" --samples 20 --seed 1 --mu-site-year 1.7e-8 \
    --coal-timescale-years 75000 --dates same --mask 303-315,16184-16193 > /dev/null \
    || { echo "FAIL: could not generate the test data"; exit 1; }
fail=0
base=("$DELPHY" --v0-human-mode --v0-in-fasta "$D/samples.fasta" --v0-human-reference-standard rCRS
      --v0-human-reference-fasta "$D/reference.fasta" --v0-human-mask-file "$D/mask.txt"
      --v0-human-audit-report "$WORK/audit.json" --v0-human-uniform-sample-date 2020-01-01
      --v0-mu-prior-mean 1.7e-8 --v0-mu-prior-stddev 5.1e-9 --v0-steps 200000 --v0-seed 1
      --v0-in-tree "$D/true_tree.nwk" --v0-in-tree-branch-lengths years)

expect_error() {  # expect_error NAME PATTERN args...
  local name=$1 pat=$2; shift 2
  "${base[@]}" "$@" > /dev/null 2> "$WORK/err.txt"; local rc=$?
  if [ $rc -ne 0 ] && grep -q -- "$pat" "$WORK/err.txt"; then echo "PASS: $name"; else echo "FAIL: $name (rc=$rc)"; sed -n 1,3p "$WORK/err.txt"; fail=$((fail+1)); fi
}
expect_ok() {
  local name=$1; shift
  "${base[@]}" "$@" > /dev/null 2> "$WORK/err.txt"; local rc=$?
  if [ $rc -eq 0 ]; then echo "PASS: $name"; else echo "FAIL: $name (rc=$rc)"; sed -n 1,3p "$WORK/err.txt"; fail=$((fail+1)); fi
}

expect_error "a geometric grid without a pinned grid is refused" "needs the grid pinned" --v0-coal-prior-cell-growth 1.01
expect_error "a growth ratio below 1 is refused" "at least 1" --v0-coal-prior-fixed-t-step 50 --v0-coal-prior-cell-growth 0.99
expect_error "a geometric grid with the Skygrid model is refused" "Skygrid" \
    --v0-coal-prior-fixed-t-step 50 --v0-coal-prior-cell-growth 1.01 \
    --v0-pop-model skygrid --v0-skygrid-cutoff 400000 --v0-skygrid-num-parameters 41 --v0-skygrid-tau 2.08 \
    --v0-skygrid-disable-low-pop-barrier true --v0-skygrid-inv-nbar-prior-alpha 0 --v0-skygrid-inv-nbar-prior-beta 0

expect_ok "a geometric grid runs" --v0-coal-prior-fixed-t-step 50 --v0-coal-prior-cell-growth 1.02 \
    --v0-out-log-file "$WORK/geo.log" --v0-out-trees-file "$WORK/geo.trees"
grep -q "geometric cells, the youngest 50 years wide, growth ratio 1.02" "$WORK/err.txt" \
    && echo "PASS: the grid is reported" || { echo "FAIL: grid report"; fail=$((fail+1)); }
expect_ok "a geometric grid runs on several threads" --v0-threads 3 --v0-coal-prior-fixed-t-step 50 \
    --v0-coal-prior-cell-growth 1.02 --v0-out-log-file "$WORK/geo3.log" --v0-out-trees-file "$WORK/geo3.trees"
expect_ok "a geometric grid runs with the exact correction on threshold partitions" --v0-threads 3 \
    --v0-threshold-partition --v0-exact-coalescent-correction=true --v0-coal-prior-fixed-t-step 50 \
    --v0-coal-prior-cell-growth 1.02 --v0-out-log-file "$WORK/geox.log" --v0-out-trees-file "$WORK/geox.trees"
grep -q "Exact coalescent correction: ON" "$WORK/err.txt" && echo "PASS: the correction is reported" \
    || { echo "FAIL: correction report"; fail=$((fail+1)); }

# A growth ratio of exactly 1 is the uniform grid: byte-identical output
expect_ok "uniform, implicit" --v0-coal-prior-fixed-t-step 50 --v0-out-log-file "$WORK/u0.log" --v0-out-trees-file "$WORK/u0.trees"
expect_ok "uniform, explicit" --v0-coal-prior-fixed-t-step 50 --v0-coal-prior-cell-growth 1 \
    --v0-out-log-file "$WORK/u1.log" --v0-out-trees-file "$WORK/u1.trees"
if diff <(grep -v '^#' "$WORK/u0.log") <(grep -v '^#' "$WORK/u1.log") > /dev/null \
   && diff <(grep -v '^#' "$WORK/u0.trees") <(grep -v '^#' "$WORK/u1.trees") > /dev/null; then
  echo "PASS: a growth ratio of 1 equals the default"
else
  echo "FAIL: a growth ratio of 1 changes the output"; fail=$((fail+1))
fi
if diff <(grep -v '^#' "$WORK/u0.log") <(grep -v '^#' "$WORK/geo.log") > /dev/null; then
  echo "FAIL: the geometric grid changed nothing"; fail=$((fail+1))
else
  echo "PASS: the geometric grid gives a different chain"
fi

echo "failures: $fail"
[ "$fail" = 0 ]

#!/usr/bin/env bash
# End-to-end checks of the uncorrelated lognormal relaxed clock (doc/extended/relaxed_clock.md) through the delphy
# CLI, on the example data of doc/extended/examples/calibration, which ships a rooted tree.  The prior values on
# the command line are test-only placeholders.
#
# Usage: tests/cli/run_relaxed_clock_cli_tests.sh PATH/TO/delphy WORKDIR
set -u
DELPHY=$(readlink -f "$1")
WORK=$2
HERE=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$HERE/../../doc/extended/examples/calibration" && pwd)
CLEN=$(grep -v '>' "$E/reference.fasta" | tr -d '\n' | wc -c)
mkdir -p "$WORK"
fail=0

check() {  # check DESCRIPTION CONDITION-EXIT-STATUS
  if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; fail=$((fail + 1)); fi
}

common=(--v0-human-mode --v0-human-reference-standard custom --v0-human-expected-length "$CLEN"
        --v0-human-reference-fasta "$E/reference.fasta" --v0-human-metadata "$E/metadata.tsv"
        --v0-in-fasta "$E/samples.fasta" --v0-in-tree "$E/tree.nwk" --v0-in-tree-branch-lengths years --v0-fix-topology
        --v0-fix-mutation-rate --v0-init-mutation-rate 1e-7
        --v0-seed 7 --v0-threads 1 --v0-steps 40000 --v0-log-every 2000 --v0-tree-every 40000)

body() { grep -v '^# \(Produced by\|Invocation\)' "$1"; }
header() { grep -v '^#' "$1" | head -1; }  # the column names come after the comment block

expect_error() {  # expect_error NAME PATTERN args...
  local name=$1 pat=$2; shift 2
  "$DELPHY" "${common[@]}" "$@" > /dev/null 2> "$WORK/err.txt"; local rc=$?
  if [ $rc -ne 0 ] && grep -q -- "$pat" "$WORK/err.txt"; then echo "PASS: $name"
  else echo "FAIL: $name (rc=$rc)"; sed -n 1,4p "$WORK/err.txt"; fail=$((fail + 1)); fi
}

# 1. Off by default
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-out-log-file "$WORK/plain.log" \
    > "$WORK/plain.out" 2> "$WORK/plain.err"
check "no option at all: CLI exits 0" $?
head -1 "$WORK/plain.log" > /dev/null
header "$WORK/plain.log" | grep -q "relaxed.s"; st=$?
[ $st -ne 0 ]; check "no relaxed-clock columns by default" $?
grep -q "Relaxed clock" "$WORK/plain.err"; st=$?
[ $st -ne 0 ]; check "nothing is said about the clock when it is off" $?

# 2. On, with the default dispersion
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-relaxed-clock --v0-out-log-file "$WORK/relaxed.log" \
    > "$WORK/relaxed.out" 2> "$WORK/relaxed.err"
check "--v0-relaxed-clock: CLI exits 0" $?
grep -q "Relaxed clock: ON" "$WORK/relaxed.err"
check "start-up names the relaxed clock" $?
header "$WORK/relaxed.log" | grep -q "relaxed.s"
check "the log carries relaxed.s" $?
header "$WORK/relaxed.log" | grep -q "relaxed.rhoMean"
check "the log carries relaxed.rhoMean" $?
header "$WORK/relaxed.log" | grep -q "relaxed.rhoCoefVar"
check "the log carries relaxed.rhoCoefVar" $?
awk -F'\t' '/^#/ {next} !c {for (i = 1; i <= NF; ++i) { if ($i == "relaxed.rhoCoefVar") c = i } next }
            {if ($c + 0 > 0) {found = 1}} END {exit found ? 0 : 1}' "$WORK/relaxed.log"
check "the multipliers move apart from each other" $?
cmp -s <(body "$WORK/plain.log") <(body "$WORK/relaxed.log"); st=$?
[ $st -ne 0 ]; check "the relaxed clock changes the chain" $?

# 3. The dispersion can be fixed, and the prior mean is honoured
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-relaxed-clock --v0-relaxed-clock-initial-dispersion 0.25 \
    --v0-relaxed-clock-fix-dispersion --v0-out-log-file "$WORK/fixed.log" > /dev/null 2> "$WORK/fixed.err"
check "--v0-relaxed-clock-fix-dispersion: CLI exits 0" $?
grep -q "dispersion 0.25 (fixed)" "$WORK/fixed.err"
check "start-up names the fixed dispersion" $?
awk -F'\t' '/^#/ {next} !c {for (i = 1; i <= NF; ++i) { if ($i == "relaxed.s") c = i } next }
            {if ($c + 0 != 0.25) {bad = 1}} END {exit bad ? 1 : 0}' "$WORK/fixed.log"
check "the fixed dispersion never moves" $?

# 4. A saved run carries the clock.  The CLI has no way to read a .dphy back, so the round trip itself is checked
# by Relaxed_clock_run_test.saved_runs_restore_the_clock_and_old_files_mean_strict; here the file is only written.
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-relaxed-clock --v0-out-delphy-file "$WORK/saved.dphy" \
    --v0-out-log-file "$WORK/saved.log" > /dev/null 2> "$WORK/saved.err"
check "writing a .dphy with the relaxed clock: CLI exits 0" $?
[ -s "$WORK/saved.dphy" ]
check "the .dphy of a relaxed-clock run is written" $?

# The trees file carries one rate per branch, and nothing of the sort with a strict clock
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-relaxed-clock --v0-out-trees-file "$WORK/relaxed.trees" \
    --v0-out-log-file "$WORK/relaxed2.log" > /dev/null 2> "$WORK/relaxed2.err"
check "writing a .trees with the relaxed clock: CLI exits 0" $?
grep -q "rate=" "$WORK/relaxed.trees"
check "the trees file annotates the branch rates" $?
"$DELPHY" "${common[@]}" --v0-history-gibbs --v0-out-trees-file "$WORK/plain.trees" \
    --v0-out-log-file "$WORK/plain2.log" > /dev/null 2> "$WORK/plain2.err"
grep -q "rate=" "$WORK/plain.trees"; st=$?
[ $st -ne 0 ]; check "a strict-clock trees file has no rate annotation" $?

# 5. Refused combinations
expect_error "no history Gibbs is refused" "history-gibbs" --v0-relaxed-clock
# The long-range regraft and the local block need a free topology, which the relaxed clock already refuses, so
# their own check fires first; Run::check_relaxed_clock_supported refuses them again for callers of the API, and
# Relaxed_clock_run_test.unsupported_combinations_are_refused covers that layer.
expect_error "the long-range regraft is refused" "long-range-regraft" --v0-history-gibbs --v0-relaxed-clock \
    --v0-exact-coalescent-correction --v0-coal-prior-fixed-t-step 100 --v0-long-range-regraft-every 1
expect_error "the local block is refused" "local-block" --v0-history-gibbs --v0-relaxed-clock \
    --v0-local-block-every 1
expect_error "the node-age HMC is refused" "relaxed-clock" --v0-history-gibbs --v0-relaxed-clock \
    --v0-exact-coalescent-correction --v0-coal-prior-fixed-t-step 100 --v0-node-hmc-trajectories 2
expect_error "the joint time-scale move is refused" "relaxed-clock" --v0-history-gibbs --v0-relaxed-clock \
    --v0-exact-coalescent-correction --v0-coal-prior-fixed-t-step 100 --v0-global-scale-move
expect_error "a dispersion of zero is refused" "dispersion" --v0-history-gibbs --v0-relaxed-clock \
    --v0-relaxed-clock-initial-dispersion 0
expect_error "the options need the clock" "v0-relaxed-clock" --v0-history-gibbs \
    --v0-relaxed-clock-initial-dispersion 0.2

# The free-topology case above drops --v0-fix-topology, which `common` carries, so it is run separately
"$DELPHY" --v0-human-mode --v0-human-reference-standard custom --v0-human-expected-length "$CLEN" \
    --v0-human-reference-fasta "$E/reference.fasta" --v0-human-metadata "$E/metadata.tsv" \
    --v0-in-fasta "$E/samples.fasta" --v0-fix-mutation-rate --v0-init-mutation-rate 1e-7 \
    --v0-seed 7 --v0-threads 1 --v0-steps 2000 --v0-history-gibbs --v0-relaxed-clock \
    > /dev/null 2> "$WORK/free.err"; rc=$?
if [ $rc -ne 0 ] && grep -q -- "fix-topology" "$WORK/free.err"; then echo "PASS: a free topology names --v0-fix-topology"
else echo "FAIL: a free topology names --v0-fix-topology (rc=$rc)"; sed -n 1,4p "$WORK/free.err"; fail=$((fail + 1)); fi

echo
if [ $fail -eq 0 ]; then echo "ALL RELAXED CLOCK CLI TESTS PASSED"; else echo "$fail RELAXED CLOCK CLI TEST(S) FAILED"; fi
exit $((fail > 0))

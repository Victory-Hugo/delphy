#!/usr/bin/env bash
# The step schedule of the command line: the sub-batch note, --v0-batch-aligned-output and
# --v0-skip-redundant-repartition.
#
# Usage: run_schedule_cli_tests.sh PATH/TO/delphy
set -u
DELPHY=$(readlink -f "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
PASS=0; FAIL=0
check() { if eval "$2"; then PASS=$((PASS+1)); else FAIL=$((FAIL+1)); echo "FAIL: $1"; fi; }

python3 "$HERE/simulate_hky_joint.py" "$W/d" --samples 10 --seed 31 --sites 3000 > /dev/null || exit 1
# 10 tips: 19 nodes, so one batch is 50 x 19 = 950 local moves
BATCH=950
BASE=(--v0-human-mode --v0-in-fasta "$W/d/samples.fasta" --v0-human-reference-standard custom
      --v0-human-expected-length 3000 --v0-human-reference-fasta "$W/d/reference.fasta"
      --v0-human-metadata "$W/d/metadata.tsv" --v0-human-uniform-sample-date 2020-01-01
      --v0-mu-prior-mean 2e-8 --v0-mu-prior-stddev 1.4e-8 --v0-coal-prior-fixed-t-step 40 --v0-seed 9)
run() { local tag=$1; shift; "$DELPHY" "${BASE[@]}" "$@" --v0-out-log-file "$W/$tag.log" \
          --v0-out-trees-file "$W/$tag.trees" > "$W/$tag.out" 2> "$W/$tag.err"; echo $? > "$W/$tag.rc"; }
states() { grep -v '^#' "$1" | tail -n +2 | cut -f1; }
tree_states() { grep -o 'STATE_[0-9]*' "$1" | sed 's/STATE_//'; }
all_multiples() { local s; for s in $(cat); do [ $((s % $1)) = 0 ] || return 1; done; }

# 1. Intervals whose greatest common divisor is far below one sweep of the tree: the note names the remedy
run trap --v0-threads 1 --v0-steps 9999 --v0-log-every 3333 --v0-tree-every 9999 --v0-delphy-snapshot-every 7
check "a tiny step granularity runs" "[ \$(cat $W/trap.rc) = 0 ]"
check "a tiny step granularity prints the note" "grep -q 'each batch of 950 local moves is cut into' $W/trap.err"
check "the note names the option" "grep -q -- '--v0-batch-aligned-output' $W/trap.err"
check "without the option the log keeps its exact states" \
      "[ \"\$(states $W/trap.log | tr '\n' ' ')\" = '0 3333 6666 9999 ' ]"

# 2. Intervals that are multiples of a batch: no note
run whole --v0-threads 1 --v0-steps $((BATCH * 20)) --v0-log-every $((BATCH * 2)) --v0-tree-every $((BATCH * 10)) \
    --v0-delphy-snapshot-every $((BATCH * 20))
check "whole-batch intervals print no note" "! grep -q 'NOTE: the chain advances' $W/whole.err"

# 3. Batch-aligned output: every entry at a batch boundary, the first at or after each multiple of its interval
run aligned --v0-threads 1 --v0-steps 9999 --v0-log-every 3333 --v0-tree-every 9999 --v0-delphy-snapshot-every 7 \
    --v0-batch-aligned-output
check "batch-aligned output runs" "[ \$(cat $W/aligned.rc) = 0 ]"
check "batch-aligned output prints no note" "! grep -q 'NOTE: the chain advances' $W/aligned.err"
check "every log state is a batch boundary" "states $W/aligned.log | all_multiples $BATCH"
check "every tree state is a batch boundary" "tree_states $W/aligned.trees | all_multiples $BATCH"
# 0, then the first boundaries at or after 3333, 6666 and 9999: 3800, 7600, 10450
check "log states are the first boundaries after each multiple" \
      "[ \"\$(states $W/aligned.log | tr '\n' ' ')\" = '0 3800 7600 10450 ' ]"
check "the run ends at the first boundary at or after --v0-steps" "[ \"\$(tree_states $W/aligned.trees | tail -n1)\" = 10450 ]"
run aligned2 --v0-threads 1 --v0-steps 9999 --v0-log-every 3333 --v0-tree-every 9999 --v0-delphy-snapshot-every 7 \
    --v0-batch-aligned-output
check "batch-aligned output is reproducible" "diff <(grep -v '^#' $W/aligned.log) <(grep -v '^#' $W/aligned2.log) > /dev/null && diff <(grep -v '^#' $W/aligned.trees) <(grep -v '^#' $W/aligned2.trees) > /dev/null"

# 4. With the exact correction, one accept/reject step per whole batch
run exact --v0-threads 1 --v0-steps 9999 --v0-log-every 3333 --v0-tree-every 9999 --v0-delphy-snapshot-every 7 \
    --v0-batch-aligned-output --v0-exact-coalescent-correction
check "batch-aligned output with the exact correction runs" "[ \$(cat $W/exact.rc) = 0 ]"
check "one exact accept/reject step per batch" \
      "grep -q 'Exact coalescent correction: batches proposed *11,' $W/exact.err"

# 5. Skipping the redundant repartition: one repartition per batch instead of two, and a valid run on several parts
run rep --v0-threads 2 --v0-steps $((BATCH * 20)) --v0-log-every $BATCH --v0-tree-every $((BATCH * 10)) \
    --v0-delphy-snapshot-every $((BATCH * 20)) --v0-report-timing
run skip --v0-threads 2 --v0-steps $((BATCH * 20)) --v0-log-every $BATCH --v0-tree-every $((BATCH * 10)) \
    --v0-delphy-snapshot-every $((BATCH * 20)) --v0-report-timing --v0-skip-redundant-repartition
calls() { grep 'repartition ' "$1" | sed 's/.*per batch, *\([0-9]*\) calls.*/\1/'; }
check "two repartitions per batch without the option" "[ \"\$(calls $W/rep.err)\" = 40 ]"
check "one repartition per batch with the option" "[ \"\$(calls $W/skip.err)\" = 20 ]"
check "the run with the option succeeds" "[ \$(cat $W/skip.rc) = 0 ] && [ \$(states $W/skip.log | wc -l) = 21 ]"

echo "schedule CLI checks: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]

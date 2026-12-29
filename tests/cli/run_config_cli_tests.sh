#!/usr/bin/env bash
# End-to-end checks of the run configuration (doc/extended/run_config.md) and of the FreeRate entry point
# (doc/extended/freerate.md) through the delphy CLI, on the example data of doc/extended/examples/observation
# (300 sites, 12 samples).  Prior values on the command line are test-only placeholders.
#
# Usage: tests/cli/run_config_cli_tests.sh PATH/TO/delphy WORKDIR
set -u
DELPHY=$(readlink -f "$1")
WORK=$2
HERE=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$HERE/../../doc/extended/examples/observation" && pwd)
mkdir -p "$WORK"
cd "$WORK" || exit 1
fail=0

check() {  # check DESCRIPTION CONDITION-EXIT-STATUS
  if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; fail=$((fail + 1)); fi
}

body() { grep -v 'Invocation\|Produced by' "$1"; }
settings() { awk '/^\[resolved\./{skip=1} /^\[/{if ($0 !~ /^\[resolved\./) skip=0} !skip && !/^#/ && NF' "$1"; }
columns() { grep -v '^#' "$1" | head -1 | tr '\t' '\n'; }

data=(--v0-human-mode --v0-human-reference-standard custom --v0-human-expected-length 300
      --v0-human-reference-fasta "$E/reference.fasta" --v0-human-metadata "$E/metadata.tsv"
      --v0-human-max-missing-fraction 0.5 --v0-in-fasta "$E/samples.fasta")
sched=(--v0-seed 4 --v0-threads 1 --v0-steps 20000 --v0-log-every 1000 --v0-tree-every 5000)
python3 "$HERE/make_pathogen_regression_fasta.py" pathogen.fasta --tips 30 --sites 1000
C=$(cd "$HERE/../../doc/extended/examples/calibration" && pwd)
clen=$(grep -v '>' "$C/reference.fasta" | tr -d '\n' | wc -c)

# Three different models on three inputs, each run from the command line, written as a configuration, and run
# again from the configuration alone: the outputs must be byte-identical.
#  a: human observation input, HKY85, strict clock with a rate prior, exponential population (the defaults)
#  b: pathogen input, GTR with estimated frequencies, continuous Gamma site rates, Skygrid
#  c: human input with exact dates, TN93, FreeRate with 3 categories, fixed clock, exact Kingman coalescent
model_a=("${data[@]}" --v0-mu-prior-mean 1e-7 --v0-mu-prior-stddev 5e-8)
model_b=(--v0-in-fasta pathogen.fasta --v0-subst-model GTR+FO --v0-site-rate-heterogeneity --v0-pop-model skygrid
         --v0-skygrid-cutoff 2 --v0-skygrid-num-parameters 5)
model_c=(--v0-human-mode --v0-human-reference-standard custom --v0-human-expected-length "$clen"
         --v0-human-reference-fasta "$C/reference.fasta" --v0-human-metadata "$C/metadata.tsv"
         --v0-in-fasta "$C/samples.fasta" --v0-subst-model TN93 --v0-site-rate-model freerate
         --v0-freerate-categories 3 --v0-fix-mutation-rate --v0-init-mutation-rate 1e-7
         --v0-exact-coalescent-correction --v0-coal-prior-fixed-t-step 100)
for m in a b c; do
  eval "spec=(\"\${model_$m[@]}\")"
  "$DELPHY" "${sched[@]}" "${spec[@]}" --v0-out-log-file "cli_$m.log" --v0-out-trees-file "cli_$m.trees" \
      >"cli_$m.out" 2>"cli_$m.err"
  check "model $m: CLI run exits 0" $?
  "$DELPHY" "${sched[@]}" "${spec[@]}" --v0-out-log-file "cfg_$m.log" --v0-out-trees-file "cfg_$m.trees" \
      --v0-write-config "$m.cfg" --dry-run >"w_$m.out" 2>"w_$m.err"
  check "model $m: --v0-write-config with --dry-run exits 0" $?
  [ ! -e "cfg_$m.log" ]; check "model $m: dry run writes no log" $?
  "$DELPHY" --v0-config "$m.cfg" >"cfg_$m.out" 2>"cfg_$m.err"
  check "model $m: run from the configuration exits 0" $?
  cmp -s <(body "cli_$m.log") <(body "cfg_$m.log"); check "model $m: log identical to the CLI run" $?
  cmp -s <(body "cli_$m.trees") <(body "cfg_$m.trees"); check "model $m: trees identical to the CLI run" $?
  # Round trip: the configuration written by the configuration run has the same settings
  "$DELPHY" --v0-config "$m.cfg" --v0-write-config "$m.again.cfg" --dry-run >/dev/null 2>&1
  cmp -s <(settings "$m.cfg") <(settings "$m.again.cfg"); check "model $m: settings round-trip" $?
done

grep -qx "subst-model = GTR+FO" b.cfg; check "model b: GTR+FO under the site model" $?
awk '/^\[site_model\]/{s=1;next} /^\[/{s=0} s' b.cfg | grep -qx "site-rate-heterogeneity = true"
check "model b: Gamma switch in [site_model]" $?
awk '/^\[population\]/{s=1;next} /^\[/{s=0} s' b.cfg | grep -qx "pop-model = skygrid"
check "model b: Skygrid in [population]" $?
grep -q "^site_rates = continuous Gamma" b.cfg; check "model b: resolved site rates are Gamma" $?
grep -q "^model = Skygrid (staircase), 5 knots" b.cfg; check "model b: resolved Skygrid with 5 knots" $?
grep -q "^site_rates = FreeRate, 3 categories" c.cfg; check "model c: resolved site rates are FreeRate" $?
grep -q "^coalescent = exact Kingman density" c.cfg; check "model c: resolved target is the exact coalescent" $?
grep -q "^rate = 2.739726027e-10 per day = 1e-07 per year (fixed)" c.cfg
check "model c: the fixed rate is reported per day and per year" $?
grep -q "^seed = 4" a.cfg; check "the seed is reported" $?
columns cli_c.log | grep -qx "freerate.weight3"; check "model c: log has freerate.weight3" $?
columns cli_c.log | grep -qx "freerate.rate1"; check "model c: log has freerate.rate1" $?
columns cli_a.log | grep -q "freerate"; [ $? -ne 0 ]; check "model a: no FreeRate columns" $?

# An option given on the command line replaces the configuration's value, with a message
"$DELPHY" --v0-config a.cfg --v0-steps 2000 --v0-out-log-file over.log --v0-print-config --dry-run >over.out 2>over.err
check "override: exits 0" $?
grep -q "v0-steps given on the command line replaces 'steps = 20000'" over.err; check "override: reported" $?
grep -qx "steps = 2000" over.out; check "override: printed configuration has the new value" $?

# Without a seed the drawn seed is noted
"$DELPHY" --v0-threads 1 --v0-steps 1000 "${model_a[@]}" --v0-print-config --dry-run >seed.out 2>&1
grep -q "^# note: the seed was drawn at random; add 'seed = " seed.out; check "a random seed is noted" $?

# Invalid configurations and invalid combinations are rejected with a reason
printf '[schedule]\nsubst-model = GTR\n' > wrong_section.cfg
"$DELPHY" --v0-config wrong_section.cfg >ws.out 2>ws.err; [ $? -ne 0 ]; check "key in the wrong section: rejected" $?
grep -q "belongs in section \[site_model\], not \[schedule\]" ws.err; check "key in the wrong section: reason" $?
printf '[schedule]\nno-such = 1\n' > unknown.cfg
"$DELPHY" --v0-config unknown.cfg >uk.out 2>uk.err; [ $? -ne 0 ]; check "unknown key: rejected" $?
"$DELPHY" --v0-config missing.cfg >mi.out 2>mi.err; [ $? -ne 0 ]; check "missing file: rejected" $?
"$DELPHY" "${data[@]}" "${sched[@]}" --v0-site-rate-model freerate --v0-freerate-categories 2 \
    --v0-site-rate-heterogeneity --dry-run >x1.out 2>x1.err; [ $? -ne 0 ]
check "FreeRate with Gamma: rejected" $?
grep -q "cannot be combined with --v0-site-rate-heterogeneity" x1.err; check "FreeRate with Gamma: reason" $?
"$DELPHY" "${data[@]}" "${sched[@]}" --v0-site-rate-model freerate --dry-run >x2.out 2>x2.err; [ $? -ne 0 ]
check "FreeRate without K: rejected" $?
"$DELPHY" "${data[@]}" "${sched[@]}" --v0-site-rate-model freerate --v0-freerate-categories 1 --dry-run \
    >x3.out 2>x3.err; [ $? -ne 0 ]; check "FreeRate with K = 1: rejected" $?
"$DELPHY" "${data[@]}" "${sched[@]}" --v0-freerate-categories 3 --dry-run >x4.out 2>x4.err; [ $? -ne 0 ]
check "FreeRate options without the model: rejected" $?

echo "run_config CLI tests: $fail failure(s)"
exit $((fail > 0))

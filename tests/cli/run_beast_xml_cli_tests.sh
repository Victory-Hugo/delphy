#!/usr/bin/env bash
# End-to-end checks of the BEAST input XML that --v0-out-beast-xml writes, on the six-sample
# synthetic data of doc/extended/examples/calibration (300 sites, 6 samples, three calibrations).
#
# The file is checked by parsing it and reading the model back out, item by item, with
# check_beast_xml.py.  A hash comparison or a well-formedness check would not catch the defect these
# tests exist for: an XML file that runs in BEAST but describes a different model than the run.
# Every numeric value on the command line below is a test-only input.
#
# Usage: tests/cli/run_beast_xml_cli_tests.sh PATH/TO/delphy WORKDIR
set -u
DELPHY=$(readlink -f "$1")
WORK=$2
HERE=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$HERE/../../doc/extended/examples/calibration" && pwd)
CHECK="$HERE/check_beast_xml.py"
mkdir -p "$WORK"
fail=0

check() {  # check DESCRIPTION CONDITION-EXIT-STATUS
  if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; fail=$((fail + 1)); fi
}

# The frequencies of the example reference sequence, which is where a model with estimated
# frequencies starts, and the rate the example's TRUTH.md states.
FREQS=0.3066666667,0.19,0.24,0.2633333333
RATE=1.6e-7

# A staircase Skygrid over the span of the example tree, with the smoothness stated explicitly as
# human-mode requires.
common=(--v0-human-mode --v0-in-fasta "$E/samples.fasta"
        --v0-human-reference-standard custom --v0-human-expected-length 300
        --v0-human-reference-fasta "$E/reference.fasta" --v0-human-metadata "$E/metadata.tsv"
        --v0-in-tree "$E/tree.nwk" --v0-in-tree-branch-lengths years
        --v0-seed 1 --v0-threads 1 --v0-steps 1000
        --v0-pop-model skygrid --v0-skygrid-type staircase --v0-skygrid-cutoff 200000
        --v0-skygrid-num-parameters 12 --v0-skygrid-prior-double-half-time 18000
        --v0-fix-mutation-rate --v0-init-mutation-rate "$RATE"
        --v0-out-beast-version X-10.5.0 --dry-run)
fixed=(--v0-fix-topology)
cal=(--v0-calibration-file "$E/calibration.cal")

# The three calibrations of calibration.cal, in BEAST's convention.  Ages are measured back from
# 1950-01-01 and node heights up from the most recent sample (2020-01-01), so each prior is shifted
# by 25567 days / 365 = 70.04657534 years.  mu of the root prior is log(140000 years) = 11.8493977.
CAL_ROOT="root:lognormal:taxa=6,mu=11.8493977,sigma=0.15,offset=70.04657534,lower=60070.04658,upper=400070.04658,monophyly=no"
CAL_M="M:normal:taxa=5,mean=100070.0466,stdev=12000,monophyly=yes"
CAL_N="N:uniform:taxa=3,lower=45070.04658,upper=75070.04658,monophyly=yes"

run_case() {  # run_case TAG EXTRA-ARGS...
  local tag=$1; shift
  "$DELPHY" "${common[@]}" "$@" --v0-out-beast-xml "$WORK/$tag.xml" \
      >"$WORK/$tag.out" 2>"$WORK/$tag.err"
}

# ---------------------------------------------------------------------------------------------
# 1. The four supported configurations: {HKY, GTR+FO} x {no calibrations, three calibrations},
#    all with a fixed topology and a staircase Skygrid.  Before this was fixed, all four files were
#    identical apart from the recorded invocation: every one of them said HKY, carried
#    topology-changing operators, and left out every calibration prior.
# ---------------------------------------------------------------------------------------------

run_case hky_nocal "${fixed[@]}" --v0-subst-model HKY85
check "HKY, no calibrations: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/hky_nocal.xml" --subst-model hky --frequencies "$FREQS" --kappa 1 \
    --estimate-exchangeabilities yes --estimate-frequencies yes --topology fixed \
    --no-calibrations --clock-rate "$RATE" --skygrid-grid-points 11
check "HKY, no calibrations: the XML says HKY, a fixed topology and no calibration" $?

run_case hky_cal "${fixed[@]}" --v0-subst-model HKY85 "${cal[@]}"
check "HKY, three calibrations: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/hky_cal.xml" --subst-model hky --frequencies "$FREQS" --kappa 1 \
    --estimate-exchangeabilities yes --estimate-frequencies yes --topology fixed \
    --calibration "$CAL_ROOT" --calibration "$CAL_M" --calibration "$CAL_N" \
    --clock-rate "$RATE" --skygrid-grid-points 11
check "HKY, three calibrations: the XML carries all three MRCA priors" $?

run_case gtr_nocal "${fixed[@]}" --v0-subst-model GTR+FO
check "GTR+FO, no calibrations: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/gtr_nocal.xml" --subst-model gtr --frequencies "$FREQS" \
    --gtr-rates 1,1,1,1,1 --estimate-exchangeabilities yes --estimate-frequencies yes \
    --topology fixed --no-calibrations --clock-rate "$RATE" --skygrid-grid-points 11
check "GTR+FO, no calibrations: the XML says GTR with five free exchangeabilities" $?

run_case gtr_cal "${fixed[@]}" --v0-subst-model GTR+FO "${cal[@]}"
check "GTR+FO, three calibrations: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/gtr_cal.xml" --subst-model gtr --frequencies "$FREQS" \
    --gtr-rates 1,1,1,1,1 --estimate-exchangeabilities yes --estimate-frequencies yes \
    --topology fixed --calibration "$CAL_ROOT" --calibration "$CAL_M" --calibration "$CAL_N" \
    --clock-rate "$RATE" --skygrid-grid-points 11
check "GTR+FO, three calibrations: the XML says GTR and carries all three MRCA priors" $?

# The four files must differ in substance, not only in the invocation comment.
body() { grep -v '^# \(Produced by\|Invocation\)' "$1" | grep -v '^\s*<!--'; }
differ=0
for a in hky_nocal hky_cal gtr_nocal gtr_cal; do
  for b in hky_nocal hky_cal gtr_nocal gtr_cal; do
    if [ "$a" != "$b" ] && cmp -s <(body "$WORK/$a.xml") <(body "$WORK/$b.xml"); then
      echo "  $a.xml and $b.xml are identical apart from comments"
      differ=1
    fi
  done
done
check "the four configurations give four different XML files" $differ

# ---------------------------------------------------------------------------------------------
# 2. Held parameters get no operator and no prior, and a free topology still gets its operators.
# ---------------------------------------------------------------------------------------------

run_case hky_fixed_params "${fixed[@]}" --v0-subst-model HKY85 \
    --v0-subst-fix-exchangeabilities --v0-subst-fix-frequencies
check "HKY with held exchangeabilities and frequencies: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/hky_fixed_params.xml" --subst-model hky --frequencies "$FREQS" \
    --estimate-exchangeabilities no --estimate-frequencies no --topology fixed --no-calibrations
check "held parameters carry neither an operator nor a prior" $?

run_case gtr_free --v0-subst-model GTR+FO
check "GTR+FO with a free topology: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/gtr_free.xml" --subst-model gtr --topology free --no-calibrations
check "a free topology keeps its topology operators and its simulated starting tree" $?

run_case hky_equal_freqs "${fixed[@]}" --v0-subst-model HKY85+FQ
check "HKY85+FQ: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/hky_equal_freqs.xml" --subst-model hky \
    --frequencies 0.25,0.25,0.25,0.25 --estimate-frequencies no --topology fixed
check "equal frequencies are exported as one quarter each and are not sampled" $?

# Five distinct exchangeabilities, so that a permutation of the pair order would show up.  Delphy
# orders them A-C, A-G, A-T, C-G, C-T, G-T (doc/extended/substitution_models.md), and BEAST X names
# the first five, holding G-T at the reference rate as Delphy does.
run_case gtr_distinct "${fixed[@]}" --v0-subst-model GTR+FO \
    --v0-subst-initial-exchangeabilities 2,3,5,7,11,1 --v0-subst-frequencies 0.1,0.2,0.3,0.4
check "GTR with five distinct exchangeabilities: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/gtr_distinct.xml" --subst-model gtr --gtr-rates 2,3,5,7,11 \
    --frequencies 0.1,0.2,0.3,0.4 --estimate-exchangeabilities yes --estimate-frequencies no \
    --topology fixed
check "each exchangeability reaches the BEAST rate of its own nucleotide pair" $?

run_case hky_kappa "${fixed[@]}" --v0-subst-model HKY85 \
    --v0-subst-initial-exchangeabilities 1,4.5
check "HKY with a non-default kappa: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/hky_kappa.xml" --subst-model hky --kappa 4.5 --topology fixed
check "the run's own kappa is exported, not a template default" $?

run_case k80 "${fixed[@]}" --v0-subst-model K80
check "K80: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/k80.xml" --subst-model hky --frequencies 0.25,0.25,0.25,0.25 \
    --kappa 1 --estimate-exchangeabilities yes --estimate-frequencies no --topology fixed
check "K80 is exported as HKY with equal, unsampled frequencies" $?

# ---------------------------------------------------------------------------------------------
# 2b. Truncation is exported only where the user asked for one.  A log-normal age prior is defined
#     only above the calibration's reference instant, but that floor is not a truncation, and
#     <logNormalPrior offset="..."> already has exactly that support.  Reading it as one would refuse
#     the documented minimal form of a log-normal calibration.
# ---------------------------------------------------------------------------------------------

cat > "$WORK/untruncated.cal" <<'CAL'
version 1

calibration root
  taxa all
  age_units ka
  age_reference_year 1950
  distribution lognormal
  median 140
  sigma 0.15
end
CAL
run_case untruncated "${fixed[@]}" --v0-subst-model HKY85 --v0-calibration-file "$WORK/untruncated.cal"
check "an untruncated log-normal calibration: CLI exits 0" $?
python3 -I "$CHECK" "$WORK/untruncated.xml" --subst-model hky --topology fixed \
    --calibration "root:lognormal:taxa=6,mu=11.8493977,sigma=0.15,offset=70.04657534,monophyly=no"
check "an untruncated log-normal exports its prior and no bounds" $?

cat > "$WORK/half.cal" <<'CAL'
version 1

calibration root
  taxa all
  age_units ka
  age_reference_year 1950
  distribution lognormal
  median 140
  sigma 0.15
  youngest 60
end
CAL
run_case half "${fixed[@]}" --v0-subst-model HKY85 --v0-calibration-file "$WORK/half.cal"
[ $? -ne 0 ]; check "a log-normal truncated on one side only exits non-zero" $?
grep -q "only one side" "$WORK/half.err"; check "the refusal says the truncation is one-sided" $?
[ ! -s "$WORK/half.xml" ]; check "a one-sided truncation leaves no XML file" $?

# ---------------------------------------------------------------------------------------------
# 3. A configuration BEAST X cannot express is refused with a non-zero exit status, and it does not
#    touch an existing file.  Silently writing an XML for a neighbouring model is the defect here.
# ---------------------------------------------------------------------------------------------

echo "ORIGINAL CONTENT" > "$WORK/keepme.xml"
run_case keepme "${fixed[@]}" --v0-subst-model TN93
[ $? -ne 0 ]; check "an unsupported substitution model (TN93) exits non-zero" $?
grep -q "^ORIGINAL CONTENT$" "$WORK/keepme.xml"
check "a refused export leaves an existing file untouched" $?
grep -q "010020" "$WORK/keepme.err"; check "the refusal names the model code that has no element" $?
grep -q -- "--v0-subst-model HKY85 or GTR" "$WORK/keepme.err"
check "the refusal says which models can be exported" $?

for spec in JC69 F81 TNe TPM2 TIM TVM; do
  run_case "unsup_$spec" "${fixed[@]}" --v0-subst-model "$spec"
  [ $? -ne 0 ]; check "an unsupported substitution model ($spec) exits non-zero" $?
  [ ! -s "$WORK/unsup_$spec.xml" ]; check "model $spec: no XML file is left behind" $?
done

# ---------------------------------------------------------------------------------------------
# 4. The BEAST2 templates are fixed BEAUti2 output and read nothing from the run's model, so a run
#    they cannot represent is refused rather than exported as the model the template happens to hold.
# ---------------------------------------------------------------------------------------------

for version in 2.6.2 2.7.7; do
  tag=${version//./_}
  "$DELPHY" "${common[@]}" "${fixed[@]}" --v0-subst-model HKY85 "${cal[@]}" \
      --v0-out-beast-version "$version" --v0-out-beast-xml "$WORK/b2_$tag.xml" \
      >"$WORK/b2_$tag.out" 2>"$WORK/b2_$tag.err"
  [ $? -ne 0 ]; check "BEAST2 $version with calibrations and a fixed topology exits non-zero" $?
  grep -q "X-10.5.0" "$WORK/b2_$tag.err"
  check "BEAST2 $version: the refusal points at the BEAST X exporter" $?
  grep -q "calibration" "$WORK/b2_$tag.err"
  check "BEAST2 $version: the refusal says the template carries no calibrations" $?
  grep -q "holds it fixed" "$WORK/b2_$tag.err"
  check "BEAST2 $version: the refusal says the template samples the topology" $?
done

"$DELPHY" "${common[@]}" --v0-subst-model GTR+FO --v0-out-beast-version 2.7.7 \
    --v0-out-beast-xml "$WORK/b2_gtr.xml" >"$WORK/b2_gtr.out" 2>"$WORK/b2_gtr.err"
[ $? -ne 0 ]; check "BEAST2 with a non-HKY model exits non-zero" $?
grep -q "012345" "$WORK/b2_gtr.err"; check "BEAST2: the refusal names the run's model code" $?

"$DELPHY" "${common[@]}" --v0-subst-model HKY85 --v0-out-beast-version 9.9.9 \
    --v0-out-beast-xml "$WORK/bad_version.xml" >"$WORK/bad_version.out" 2>"$WORK/bad_version.err"
[ $? -ne 0 ]; check "an unknown BEAST version exits non-zero" $?
[ ! -s "$WORK/bad_version.xml" ]; check "an unknown BEAST version leaves no XML file" $?

echo
echo "run_beast_xml_cli_tests: $fail failed"
exit $((fail > 0))

#!/usr/bin/env bash
set -euo pipefail
mkdir -p ci-logs
work=$(mktemp -d)
trap 'if (( $? != 0 )); then mv "$work" ci-logs/cli-work; fi' EXIT
for suite in run_external_tree_cli_tests run_calibration_cli_tests run_coalescent_cli_tests \
             run_exact_correction_cli_tests run_observation_cli_tests \
             run_site_partition_cli_tests run_subst_model_cli_tests run_beast_xml_cli_tests \
             run_history_gibbs_cli_tests run_cli_scale_tests run_clade_summary_cli_tests; do
  args=(build/release/delphy)
  if [[ $suite == run_clade_summary_cli_tests ]]; then
    args+=(build/release/delphy_clades build/release/delphy_mcc)
  fi
  log="ci-logs/$suite.log"
  bash "tests/cli/$suite.sh" "${args[@]}" "$work/$suite" 2>&1 | tee "$log"
  if grep -q '^FAIL' "$log" || ! grep -q '^PASS' "$log"; then
    echo "::error::$suite failed or reported no passing checks"
    exit 1
  fi
done

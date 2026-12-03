# Phase 0: build and baseline

Branch `fix/parallel-calibration-geogrid`, created from `release/delphy-extended-v0.1.0-alpha.1` at `0817dcf`.
Evidence labels: [R] run, [M] measurement.

## Environment

* Local: WSL2 (Linux 6.18), 24 logical cores, Ubuntu GLIBC 2.39, g++ 13 (`/usr/bin/g++`), CMake 3.28.3,
  Conan 2.34.0.  Release built statically (`-DCMAKE_EXE_LINKER_FLAGS=-static`) so that the same binary runs on
  the campaign cluster; Debug built with the repository's default AddressSanitizer flags.
* Campaign cluster: 96 cores, Debian 12 (glibc 2.36).  The Debug test binary was run there through the dynamic
  loader and shared libraries it was linked against (bundled with the binary), because AddressSanitizer cannot be
  linked statically.

## Results

| Check | Where | Result |
|---|---|---|
| Release unit tests, `0817dcf` | local | 802 / 802 passed, 4 disabled, 485 s [R] |
| Debug + ASan unit tests, `0817dcf` | cluster, 16 shards | 802 / 802 passed, 4 disabled [R] |
| 12 CLI suites (`tests/cli/run_*_tests.sh`) | cluster | 354 checks passed, 0 failed, every suite exit 0 [R] |
| Pathogen regression, upstream `3069065` vs `0817dcf` | cluster | 14 / 14 IDENTICAL (.log and .trees) [R] |

CLI checks per suite: calibration 19, clade summary 44, CLI scale 19, coalescent 30, exact correction 14, exact
Skygrid 8, external tree 13, history Gibbs 43, observation 20, population window 11, site partition 24,
substitution model 109.

Debug + ASan: 16 gtest shards (14 of 50 tests, 2 of 51), every one passed.

## Differences from the release notes

The release notes give 800 / 800 unit tests with 2 disabled and 344 CLI checks.  `0817dcf` has three later commits
on the release branch (`e0ff712`, `fd98805`, `0817dcf`); they add tests (the exact Skygrid recovery scoring and the
site-rate test trees), which accounts for 802 tests with 4 disabled and for the larger CLI count.  The pathogen
regression gate (14 / 14 byte-identical against upstream) holds as in the release notes.

## Artifacts

* Pathogen regression bodies and their SHA-256 hashes: cluster folder `86-Delphy-parallel-calibration-geogrid/phase0`
  (`out/pathogen_body_sha256.txt`); the regression input is `make_pathogen_regression_fasta.py` with its defaults.
* Driver: `audit/2026-12-03-pcg/phase0/run_phase0.sh` in the workspace that holds this worktree (not part of the
  repository).

## Open items

None blocking Phase 1.

# Step schedule and diagnostics of the command line

These options change when the command line stops the chain to write output, or report what the run spent its time
on.  None changes the target density.  All are off by default, and without them the output is byte-identical to the
earlier releases.

## 1. Sub-batches

The command line advances the chain by `g = gcd(--v0-steps, --v0-log-every, --v0-tree-every,
--v0-delphy-snapshot-every)` steps at a time.  `Run::do_mcmc_steps(g)` repartitions the tree, runs the local moves
of the parts until the next output point or the next global move step, and reassembles.  A batch of
`50 x (number of nodes)` local moves is therefore cut into sub-batches whenever `g` is smaller than a batch.  Each
sub-batch pays one repartition and one reassembly, and with `--v0-exact-coalescent-correction` it is its own
accept/reject step.

The default snapshot interval is `--v0-steps / 1000` even when no `.dphy` file is written.  When that number shares
no factor with the other intervals, `g` collapses to 1 and every local move becomes its own sub-batch: the run is
then dominated by repartitioning (measured on 1,000 samples: about 0.5 ms per repartition against about 7 us per
local move).

When `g` is smaller than both one batch and the number of tree nodes, the command line prints a `NOTE` naming the
two remedies: intervals that are multiples of the batch length, or `--v0-batch-aligned-output`.

## 2. `--v0-batch-aligned-output`

The chain advances one whole batch (one global move step) at a time.  An output is written at the first batch
boundary at or after each multiple of its interval, so the states in the `.log`, `.trees` and `.dphy` files are
multiples of the batch length, and the run ends at the first batch boundary at or after `--v0-steps`.  The sampled
target is unchanged; only the points at which the chain is observed move to batch boundaries.

## 3. `--v0-skip-redundant-repartition`

`Run::do_mcmc_steps` repartitions on entry so that any change made to the tree between two calls reaches the parts.
When a global move step is due before any local move, that step repartitions again, and the first partition is
never used.  With the option, the first repartition is skipped in exactly that case.  The default keeps it because
it draws a partition stencil from the random number stream, so skipping it changes the stream (not the target).
Threshold partitioning already skipped it.

## 4. Diagnostics

- `--v0-report-timing`: at the end of the run, the wall time of the MCMC loop split into local batches, reassembly,
  repartitioning, pushing global parameters, global moves and recomputing derived quantities; the share of each
  local move type; and the time spent re-identifying calibration targets after topology proposals.
- `--v0-log-coal-exact-delta`: the `.log` column `coalExactDelta = log P_exact - log P_cells` of the logged
  genealogy, computed whether or not the exact correction is on.  With a pinned grid
  (`--v0-coal-prior-fixed-t-step`) its posterior standard deviation bounds the bias of the cell prior and
  predicts the whole-batch acceptance of the correction; see `exact_coalescent.md`.

## 5. Validation

`tests/cli/run_schedule_cli_tests.sh`: the note on a collapsed step granularity and its absence for whole-batch
intervals; batch-aligned states in the `.log` and `.trees` files and reproducibility; one exact accept/reject step
per batch; one repartition per batch instead of two with `--v0-skip-redundant-repartition`.
`tests/run_diagnostics_tests.cpp`: the diagnostics change no sampled value, and the delta column is exact.

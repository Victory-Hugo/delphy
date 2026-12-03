# Phase 1: instrumentation and ablation of the sampling efficiency

Base: `9d2b8b1` (diagnostics only).  Evidence labels: [P] proof from the source, [N] independent numerical check,
[R] run, [M] measurement, [U] unverified.

## 1. Instrumentation (commit 9d2b8b1)

* `--v0-log-coal-exact-delta`: `.log` column `coalExactDelta = log P_exact - log P_cells` of the logged genealogy,
  whether or not the correction is on.
* `--v0-report-timing`: wall time of the MCMC loop by component (local batches, reassembly, repartition, pushing the
  global parameters, global moves, recomputing derived quantities), the share of each local move type, and the
  number and time of calibration-target searches.
* Both are off by default.  Unit tests: the column equals the exact density minus the cell prior, with and without
  the correction, on 1 and 2 parts; the chain with both diagnostics on is bit-identical to the chain without them
  (free topology with calibrations, 3 parts, fixed topology with calibrations and the correction) [R].  Pathogen
  regression of the instrumented binary against upstream 3069065: 14 / 14 identical [R].  Release unit suite 805 / 805 [R].

## 2. Data and configurations

Simulated with `tests/cli/simulate_mtdna_coalescent.py`: 1,000 samples, 16,569 sites, mu = 5e-8 / site / year,
constant population with coalescent time scale 75,000 years, 20 ancient samples (500 to 40,000 years), 1,398
mutation events, true root age 243,956 years.  Calibrations (normal, 10% width, measurement seed 7): the root, a
required-monophyly clade M (861 samples, true age 139,037), and a set N_set of 428 samples that need not be a clade
(true MRCA age 65,333).  Priors: mu ~ Gamma(mean 5e-8, sd 5e-8); exponential model with growth rate fixed at 0 and
n0 ~ InvGamma(mean 1e5, sd 1e5).  Grid pinned at 80 years (`--v0-coal-prior-fixed-t-step 80`, the documented rule of
at least 3n cells).  One log row per batch (99,950 local moves), one tree every 20 batches.

| Level | Coalescent | Calibrations | Topology | Threads |
|---|---|---|---|---|
| L1 | cell prior | no | free | 8 |
| L1t1 | cell prior | no | free | 1 |
| L2 | exact correction | no | free | 1 |
| L3 | exact correction + `--v0-threshold-partition` | no | free | 8 |
| L4 | cell prior | yes | free | 1 |
| L5 | exact correction | yes | free | 1 |
| L6 | exact correction | yes | fixed at the MCC tree of L4 seed 1 | 8 |

Two seeds each, about one hour of MCMC loop per chain on dedicated cores of a 96-core Debian 12 server
(cores pinned with `taskset`).  ESS: arviz bulk and tail ESS on one chain, first 20% of rows discarded.  Drivers:
`audit/2026-12-03-pcg/phase1/` in the workspace (not part of the repository).

## 3. A schedule defect found on the way [M]

The first timing pilot (`--v0-steps 999500`, log every 99,950) ran 999,500 local batches of one move each.  The
command line advances the chain by gcd(steps, log, tree, snapshot intervals) and the default snapshot interval is
steps / 1000 = 999, so the granularity was 1: every local move paid a repartition (0.5 ms), a reassembly (0.2 ms)
and, with the correction, its own accept/reject step.  All chains below set `--v0-delphy-snapshot-every` to the log
interval.  The fix is Phase 2 task A (`doc/extended/schedule.md`).

## 4. Results

Mean of two seeds unless both are given.  ESS/h is bulk ESS per hour of MCMC loop.

| Level | steps/s | rootHeight ESS/h | TMRCA(M) ESS/h | mu ESS/h | rootHeight ESS / 1e6 steps | batch acceptance | sigma_Delta | corr(log mu, log root) |
|---|---|---|---|---|---|---|---|---|
| L1 | 1.96 M | 555 / 1031 | 371 / 900 | 543 / 913 | 0.078 / 0.146 | - | 2.22 | -0.78 |
| L1t1 | 1.22 M | 795 / 611 | 658 / 495 | 712 / 599 | 0.181 / 0.139 | - | 2.23 | -0.79 |
| L2 | 1.11 M | 322 / 325 | 320 / 206 | 312 / 295 | 0.080 / 0.081 | 0.584 / 0.587 | 1.91 | -0.80 |
| L3 | 1.82 M | 276 / 359 | 256 / 310 | 231 / 296 | 0.042 / 0.054 | 0.578 / 0.588 | 1.98 | -0.82 |
| L4 | 0.194 M | 182 / 266 | 120 / 180 | 156 / 257 | 0.259 / 0.385 | - | 2.01 | -0.67 |
| L5 | 0.191 M | 153 / 104 | 117 / 93 | 152 / 116 | 0.221 / 0.154 | 0.593 / 0.610 | 1.74 | -0.67 |
| L6 | 1.90 M | 6 / 74 | 6 / 67 | 13 / 54 | 0.001 / 0.011 | 0.064 / 0.470 | 7.59 / 4.98 | -0.89 / -0.70 |

TMRCA(M) for L1 to L3 comes from the sampled trees (`delphy_clades`), for L4 to L6 from the `calAge(M)` column.
Peak resident memory: 27 MB on one thread, 66 to 84 MB on eight [M].

Wall-time split over 200 batches (timing pilot, seed 1) [M]:

| Level | local batches | global moves | repartition | calibration-target search (share of local move time) |
|---|---|---|---|---|
| L1 | 70% | 21% | 4% | - |
| L2 | 84% | 12% | 1% | - |
| L3 | 54% | 33% | 6% | - |
| L4 | 98.5% | 0.9% | 0.3% | 85.6% (1.03 M calls, 76 us each) |
| L5 | 97% | 2% | 0.4% | 85.6% (1.04 M calls, 77 us each) |

In the one-hour chains the search took 85.6% to 85.9% of the local move time of L4 and L5 [M].

## 5. Posterior differences between the cell prior and the exact density [R]

Same data, same grid; posterior means, with the difference in units of the posterior standard deviation.

| Quantity | cell prior | exact | difference |
|---|---|---|---|
| root age, no calibrations (L1, L1t1 vs L2, L3) | 205.7 k | 223.5 k | -1.2 sd |
| TMRCA(M), no calibrations | 126.4 k | 136.8 k | -1.1 sd |
| TMRCA(N_set), no calibrations | 62.2 k | 65.8 k | -0.8 sd |
| popSize, no calibrations | 70.5 k | 83.6 k | -2.0 sd |
| mu, no calibrations | 5.57e-8 | 5.06e-8 | +1.45 sd |
| root age, calibrated (L4 vs L5) | 224.8 k | 233.4 k | -0.8 sd |
| TMRCA(M), calibrated | 137.3 k | 142.1 k | -0.6 sd |
| TMRCA(N_set), calibrated | 64.9 k | 67.1 k | -0.5 sd |
| popSize, calibrated | 75.4 k | 86.3 k | -1.7 sd |

The two exact configurations (L2 on one part, L3 on threshold partitions) agree with each other within 0.2 sd, and
the two seeds of every level agree within 0.15 sd.  The offset is a stable shift of the posterior toward younger
nodes, a smaller population and a faster clock, not a drift in time: the grid is pinned, so the cell-prior target is
fixed.  The direction matches the excess of the cell prior, sum_c (dt / 2 N) Var_c(K) >= 0, which is largest where
cells hold many events (the young end).  sigma_Delta is about 2 at this grid, far above the 0.1 below which the two
targets cannot be told apart.  Truth (one simulated genealogy, not a posterior mean): root 243,956, M 139,037,
N_set 65,333.

## 6. Diagnosis of the loss of ESS per hour

Reference: L1 (the default way to run upstream Delphy, 8 threads), rootHeight about 790 ESS/h.

* (b) Single thread: L1t1 against L1 is about 700 against 790 ESS/h [M].  Eight parts give 1.6x the steps per
  second but 0.7x the ESS per step, so the threads are worth about 1.1x on 1,000 samples.  Not a main cause.
* (c) Calibration-target search: L4 against L1t1 is 3.1x fewer ESS/h, entirely from wall time: 6.3x fewer steps
  per second, 86% of the local move time in `find_calibration_targets` [M].  Per step the calibrated chain mixes
  better (0.26 to 0.39 ESS / 1e6 steps against 0.14 to 0.18), because the calibrations narrow the rate-time ridge
  (correlation -0.67 against -0.79).  Main cause.
* (a) Batch rejection: L2 against L1t1 is 2.2x fewer ESS/h; 0.9x of it is steps per second (the correction's own
  cost) and 2x is ESS per step, with 41% of the batches rejected at sigma_Delta = 1.9 [M].  The second cause.
* (d) Rate-time ridge: |corr(log mu, log root)| is 0.66 to 0.82 in every free-topology level, below the 0.9
  threshold [M].  Not a main cause on these data.
* (e) Threshold partition: L3 against L2 is the same ESS/h; 1.6x the steps per second, 0.6x the ESS per step [M].
  The 8 threads buy nothing on 1,000 samples.

Fixed topology (L6) failed: seed 1 stayed at a 6% batch acceptance with sigma_Delta 7.6 and bulk ESS 5, and its
posterior (root 259 k, popSize 134 k, mu 3.5e-8) disagrees with seed 2 (root 236 k, popSize 90 k, mu 4.8e-8, 47%
acceptance) [R].  The cause is not established here; it is Phase 2 task 3.

Compared with upstream Delphy: without the new options the extension is byte-identical (pathogen regression
14 / 14), so the default sampler is unchanged [R].  The loss comes only from the opt-in features, in this order:
target search for calibrations with a free topology, then batch rejection of the exact correction.

## 7. Limits

One simulated data set of 1,000 samples, two seeds per level, one hour per chain; ESS on single chains.  The size
of the cell-prior offset at other sample sizes, sampling designs and population models is not measured here.

# Geometric coalescent grid

Option: `--v0-coal-prior-cell-growth R` together with `--v0-coal-prior-fixed-t-step W` (years).  Off by default
(R = 1, the uniform grid).  Evidence labels as in `README.md`.

## 1. What it changes

Delphy's coalescent prior is the cell prior of `coalescent_grid.md`: within each cell of the grid the lineage count
k(t) is replaced by its time average.  Its departure from the exact Kingman density is, for a population that is
constant within each cell, sum over cells of (w_c / 2 N_c) Var_c(k) >= 0, which is large where many coalescences fall
inside one cell: the young end of a genealogy of many samples.  A uniform grid spends as many cells on the deep part of
the tree, where one or two lineages remain, as on the young part.

With R > 1 the cells widen into the past.  The youngest cell ends at the latest sample and is W wide; every older cell
is R times wider than the next younger one.  In ages a before the latest sample, cell j covers [A(j), A(j+1)) with

    A(j) = W (R^j - 1) / (R - 1)        (core/coalescent_grid.h, geometric_cell_age_bound)

Ages after the latest sample (reachable only with uncertain tip dates) use cells of width W.  The grid depends on the
latest sample time, W and R only, never on the sampled state, so the target is one fixed density, as with a pinned
uniform grid.  Every place the uniform width `t_step` entered a cell term now uses that cell's own width w_c: the
cell prior (`Scalable_coalescent_prior`), the per-part priors and the variance N_c / (m w_c) of the auxiliary variables
of the partitioned sampler (`Very_scalable_coalescent_prior_part`), and the reference functions of
`coalescent_grid.h`.  With R = 1 every one of these keeps its historical arithmetic, so the default is unchanged
bit for bit.

The exact correction (`--v0-exact-coalescent-correction`) is valid on either grid: it targets the exact density
whatever the cell prior is, and a better cell prior only makes its batches accepted more often.

The bounds A(j) are computed once per thread and reused (`detail::Geometric_bounds_view`), and the cell of an age is
found by bisection over them; both give the values of the closed forms, so chains are unchanged.  Without this the
`expm1` and `log` calls took about a quarter of the run time; with it, 1,000-sample chains with 3,000 geometric cells
run about twice as fast [M] (identical .log and .trees files with one thread, four threshold parts with calibrations,
and eight threads on a fixed topology).

## 2. Choosing W and R

Write a0 = W / (R - 1).  Then A(j) = a0 (R^j - 1): cells are roughly uniform, of width W, below the age a0, and grow in
proportion to the age above it.  For C cells to reach a root age T,

    R = (1 + T / a0)^(1 / C),   W = a0 (R - 1).

Under the Kingman coalescent with n samples and time scale N the lineage count falls from n to about 2N / a at age
a, so cell widths proportional to the age match the scale on which k(t) changes; a0 of the order of 2N / n is where
that regime starts.  The grid extends itself past T if the root moves older, with the same R.

Sensitivity to a0 [N] (mean of 5 simulated genealogies, same-date samples, constant or exponential population with
time scale 75,000 years, a0 relative to 2N / n):

| n | cells | a0 x 0.01 | x 0.1 | x 1 | x 10 | x 100 |
|---|---|---|---|---|---|---|
| 1,000 | 400 | 0.048 | 0.038 | 0.046 | 0.45 | 10.2 |
| 1,000 | 4,000 | 0.0027 | 0.0022 | 0.0021 | 0.0075 | 0.12 |
| 10,000 | 400 | 0.37 | 0.29 | 0.46 | 8.8 | 281 |
| 10,000 | 4,000 | 0.0076 | 0.0064 | 0.0078 | 0.093 | 3.5 |

(constant population; nats).  Too small an a0 costs almost nothing; too large an a0 does.  When N is unknown, take
the smallest plausible N.  In human mode the run prints the discretization excess of the starting genealogy
("Coalescent prior grid: ... geometric cells ...; discretization excess ... nats"); use it to check the choice.

## 3. Size of the cell-prior error, uniform against geometric [N]

Independent computation (numpy, not Delphy's classes) on simulated Kingman genealogies, excess = log P_cell -
log P_exact in nats, mean (sd) over 20 genealogies (8 at 50,000 samples), a0 = 2N / n, N = 75,000 years.  "Ancient":
2% of the samples at uniform ages 0.5 to 40 ka, the rest at age 0.  Bottleneck: N x 0.05 between 5 and 15 ka.

| n | design | population | cells | uniform | geometric |
|---|---|---|---|---|---|
| 1,000 | same date | constant | 400 | 77 (62) | 0.041 (0.008) |
| 1,000 | same date | constant | 4,000 | 1.9 (2.4) | 0.0020 (0.0004) |
| 1,000 | ancient | constant | 400 | 108 (50) | 0.062 (0.006) |
| 1,000 | same date | exponential | 400 | 23 (10) | 0.036 (0.004) |
| 1,000 | same date | bottleneck | 400 | 4.5 (8.8) | 2.3 (0.9) |
| 1,000 | same date | bottleneck | 4,000 | 0.18 (0.25) | 0.26 (0.14) |
| 10,000 | same date | constant | 400 | 5,320 (746) | 0.47 (0.04) |
| 10,000 | same date | constant | 4,000 | 941 (452) | 0.0079 (0.0006) |
| 10,000 | ancient | bottleneck | 4,000 | 1,170 (477) | 1.0 (0.5) |
| 50,000 | same date | constant | 400 | 39,100 (2,100) | 3.0 (0.19) |
| 50,000 | same date | constant | 4,000 | 17,500 (3,530) | 0.034 (0.002) |
| 50,000 | ancient | exponential | 4,000 | 12,100 (1,740) | 0.24 (0.01) |
| 50,000 | same date | bottleneck | 4,000 | 5,660 (6,830) | 0.59 (0.32) |

At a fixed number of cells the uniform grid's error grows steeply with the number of samples; the geometric grid
reduces it by one (100 samples) to five (50,000 samples) orders of magnitude for the constant and exponential models.
For a population that changes abruptly, the remaining error comes from N(t) varying inside a wide cell (terms II and
III of `coalescent_grid.h`), not from the lineage count, and the geometric grid does not remove it: with the
bottleneck it is 0.1 to 28 nats, and at 1,000 samples and 4,000 cells it is no better than the uniform grid (0.26
against 0.18).  Placing
cell boundaries on the change points of the population model would address that term; it is not implemented.

On the 1,000-sample data set of the Phase 1 report (true genealogy, N = 75,000 years): a uniform grid of 80 years
(3,050 cells) has an excess of 30.85 nats; a geometric grid with as many cells (a0 = 150 years) 0.0086 nats.  The
command line reports 30.85 and 0.008623 on the same genealogy, the independent computation 30.852 and 0.0086.

These are excesses at given genealogies.  What a Metropolis-Hastings ratio sees is the change of the excess
between states, and what the exact correction's batch acceptance sees is its spread over the batch; both are smaller
when the excess is smaller, but the posterior effect has to be measured, not read off this table.

## 4. Supported and refused

Supported: the constant and exponential population models; one or several tree partition parts (stencils or
`--v0-threshold-partition`); fixed or free topology; age calibrations; the exact correction; checkpoints (the field
`coal_prior_cell_growth` of the saved parameters; files without it read as R = 1).

Refused with a message: R < 1 or not finite; R != 1 without `--v0-coal-prior-fixed-t-step`; the Skygrid model, whose
moves read the uniform cells directly; `--v0-coal-prior-grid-tolerance`, which retargets the grid from the state.

## 5. Validation

Unit tests (`tests/coalescent_grid_tests.cpp`, `tests/very_scalable_coalescent_tests.cpp`,
`tests/exact_free_topology_tests.cpp`):

- every age falls in the cell whose bounds hold it, and bounds map to their own cell, for ratios from 1.0001 to 2;
- the production cell prior equals the standalone reference for four population models (constant, exponential,
  two Skygrid curves), 2 to 300 samples and 5 to 700 cells; a hand calculation on two samples; the incremental change
  of a coalescence move equals the difference of two full evaluations;
- the part priors add up to the cell prior times the density of the auxiliary variables, with per-cell widths;
- a geometric grid's excess is below the uniform grid's at the same cell count (below 1% of it from 1,000 samples);
- MCMC without the correction, on one part and on three threshold parts: chains started from (sampling-importance-
  resampled) draws of the geometric cell prior end where an importance-weighted reference of that cell prior says
  (|z| < 1.4 on root and first coalescence ages), and far from the exact prior (z of 7 to 14), so the test has power;
- MCMC with the correction, on one part (5 samples at 3 dates) and on three threshold parts with age calibrations
  (12 samples): stationary for the exact target (topology chi-squared, root, first coalescence, tree length and
  calibrated ages, all |z| < 2), batch acceptance 0.975 and 0.964;
- refusals, and a checkpoint round trip.

Command line (`tests/cli/run_geometric_grid_cli_tests.sh`): refusals, runs on one and three threads and with the
correction on threshold partitions, the grid report, R = 1 byte-identical to the default, and R > 1 a different chain.

Posterior bias against the exact correction (100 and 1,000 simulated samples): the geometric grid is within 0.13
posterior standard deviations on every data set whose chains converged, and passes the reweighting gate of
`reweight_exact.md` on all five data sets tested; the uniform grid of 3n cells fails it on all five
(phase 3 and 4 report, kept outside this repository).  No chain above 1,000 samples was run.

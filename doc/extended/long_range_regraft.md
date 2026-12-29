# Long-range regraft (experimental)

`--v0-long-range-regraft-every N --v0-long-range-regraft-count K` makes `K` proposals after every `N` batches of local
moves.  Each moves a subtree `X` to a branch anywhere in the tree.  Delphy's SPR move proposes targets near `X` and
redraws the hot-path histories.  This move integrates the histories of the affected branches out instead, so a
distant target with few differences from `X` can be proposed and accepted in one step.  Off by default; with the move
off, the chain is bit-for-bit the chain without it.

## State, exterior and ratio

`X` hangs from `P` on the branch `G -> S`; the proposal moves `P` onto `G2 -> S2` of the tree without `X`, at a new
time.  The exterior `U` is kept fixed: the sequences at `G, S, X, G2, S2` and every mutation outside the affected
branches.  Integrated: the state of `P` and the paths on `G->P, P->S, P->X, G2->S2` (before) and
`G->S, G2->P, P->S2, P->X` (after).

    log r = log Z(s') - log Z(s) + log prior(s') - log prior(s) + log q(s | s') - log q(s' | s)

- `Z` is the product over columns of the integrated branch densities.  Column `l` evolves under `nu_l Q_p(l)`, with
  `Q_p` the generator of its site partition (overall rate, partition rate and exchangeabilities included) and `nu_l` its
  rate multiplier under `--v0-site-rate-heterogeneity` (1 otherwise).
- `prior` is the full prior: the exact Kingman density of the node times for the current population curve (constant,
  exponential, staircase or log-linear Skygrid) and the calibration priors.  Only `P`'s time changes.  A proposal that
  would change the target node of a calibration is a self-transition.
- `q` is the choice of `X`, of the target branch and of `P`'s new time.  `X` is chosen with weight
  `1 + tension * D`, where `D` is the Poisson deviance of its branch's event count.  The target branch is drawn from a
  shortlist of the 32 branches closest to `X`, ranked by a mutation-distance score.  The new time comes from a
  piecewise-constant density with 32 bins.  The reverse proposal is evaluated from the proposed state with the same
  rules.  If `S` is not on the reverse shortlist, or `S` cannot be proposed, the step is a self-transition.
- After acceptance the paths are drawn from their exact conditional distribution given `U`, by thinning, so they
  cancel from `log r`.

The proposal shape is only an approximation of the target.  It uses the mean multiplier of the columns that share a
state pattern, rounded to a quarter octave.  The ratio uses the exact multipliers.

## Rate multipliers

For the constant columns appended after the explicit ones (restored constant sites, grouped per partition and base),
the integrated density of a group is a sum over its columns of `f(nu_l)`.  This function is analytic with `f(0) = 0`.
Its Taylor coefficients `d_n`, summed against power sums of the multipliers, give the group total for all columns
below a convergence level, i.e. those with `nu rate span < 1/4` and a truncation bound under `1e-13` at order 24.
Columns above that level are evaluated one by one.  The power sums are kept per level of `nu` (quarter octaves), so a
few large multipliers do not force the whole group onto the one-by-one path.

## Threads and the step schedule

The move runs on the whole tree between batches, at the same boundary as the exact correction.  It needs
`--v0-threshold-partition` with more than one thread.  After a decision the tree is repartitioned and every cache
rebuilt.  The move has its own random stream (`--v0-long-range-regraft-seed`, default derived from `--v0-seed`; mixed
with the step count on a restored run), so the other moves' streams do not depend on its use.

## Scope

Needs `--v0-exact-coalescent-correction`, a free topology and deterministic tip dates (heterochronous tips are
supported), and `--v0-threshold-partition` with more than one thread.  Works with site partitions with fixed or sampled
rates, `GTR` and the smaller models, continuous Gamma site rates, calibrations, missing data and restored constant
sites.  Refused: `--v0-mpox-hack`, `--v0-fix-topology`, tip date ranges, other population models.  The end-of-run
report gives proposals, acceptances, the stops by reason and the time spent.

## Evidence

- [N] `tests/lr_verify/lr_verify.cpp identity` compares `log r` with an independent reference (`lr_reference.h`: dense
  matrix exponentials, closed-form population intensities, explicit enumeration of the integrated states).  It covers
  15 scenarios: one to three partitions, Gamma, heterochronous tips, calibrations, missing data and the four
  population curves.  Worst absolute error 8.5e-13 against the pre-registered threshold 1e-8.  `enumerate` checks the
  proposal density by summing it over every target and bin.  `normal` checks that it integrates to 1 (error 3e-16).
- [N] Deliberate errors in the test instantiation (dropping the reverse selection probability, merging two branches,
  dropping the grouped tail, doubling a partition rate, pooling the Gamma multipliers) are all detected by `identity`.
  The production instantiation has no faulty path.
- [R] `stationary` runs the move alone from exact draws of a small posterior and tests the margins (KS and mean
  tests, Bonferroni family 0.01).  It rejects nothing for the scenarios above.
- [R] With the move off, chains are identical to the pre-move build.

# Reweighting an approximate-coalescent chain to the exact posterior

Tool: `tools/py/reweight_exact.py` (python 3 and numpy; Pareto k if arviz is installed).  Evidence labels as in
`README.md`.

## 1. Use

Run the chain without `--v0-exact-coalescent-correction` and with `--v0-log-coal-exact-delta`, then

    tools/py/reweight_exact.py --log chain1.log --log chain2.log [--clade-samples samples.tsv] --out table.tsv

The weights are w = exp(coalExactDelta), coalExactDelta = log P_exact - log P_cells, and E_exact f = E[f w] / E[w].
By the Cauchy-Schwarz inequality the shift of a mean is at most sd(f) CV(w), CV(w)^2 = 1 / efficiency - 1.  Clade ages
come from `delphy_clades --out-samples`, matched to log rows by chain and state.  A log of a run with the correction
on is refused.

Gate: the approximate posterior may be used as is when the importance-sampling efficiency (sum w)^2 / (n sum w^2)
exceeds 0.9 and every root and clade age moves by less than 0.1 posterior standard deviations (`--min-efficiency`,
`--max-shift`; `--fail-on-gate` exits with status 3).  The gate speaks about the coalescent approximation only, not
about convergence: check ESS and between-chain agreement separately.

## 2. Uniform against geometric grid [M]

Two one-hour chains each, first 20% discarded.  Uniform: the pinned 80-year grid on the 1,000-sample dated set, and
the grids of the Phase 2 bias study on the others; geometric: `--v0-coal-prior-cell-growth`.  Shift is that of the
root age.

| data set | uniform efficiency | uniform shift (sd) | geometric efficiency | geometric shift (sd) |
|---|---|---|---|---|
| 100 samples, same date | 0.23 | +1.62 | 1.0000 | +0.003 |
| 100 samples, dated | 0.96 | +0.11 | 0.999 | +0.019 |
| 1,000 samples, dated | 0.021 | +1.17 | 1.0000 | +0.000 |
| 1,000 samples, same date | 0.0000 | +0.44 | 1.0000 | +0.001 |
| 1,000 samples, same date, growing population | 0.0000 | +0.91 | 1.0000 | -0.000 |

Every uniform-grid run fails the gate and every geometric-grid run passes it.  On the 1,000-sample dated set the
reweighted uniform chains move towards the exactly corrected chains (root age 205,100 to 221,800 years against
224,000; clock rate 5.58e-8 to 5.10e-8 against 5.04e-8), but with an efficiency of 0.02 the reweighted values are not
reliable estimates.  The two same-date 1,000-sample sets with geometric grids have not converged in one hour; their
passing the gate says only that the coalescent approximation no longer matters there.

## 3. Checks

`tests/cli/test_reweight_exact.py WORKDIR` runs the tool on synthetic logs with known answers: constant weights,
two weight levels by hand with a large common offset, an exponentially tilted normal over two chains, clade ages
matched by state, and the refusals.

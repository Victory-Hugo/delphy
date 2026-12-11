# Intensity-preserving time move (experimental)

`--v0-global-warp-move` adds one proposal to every global step.  It is meant for data sets whose samples share one
date and whose time scale comes from calibrations or a rate prior, where the joint time-scale move
(`global_scale_move.md`) is held back by the fixed boundaries of a staircase Skygrid: scaling every age moves nodes
across boundaries into intervals of very different population size, and the coalescent density pays for it at first
order in the step.

## The map

Ages `h` are measured back from the common sampling date; `gamma(a)` is the log population size of the staircase curve
at age `a`, and `F(h) = int_0^h exp(-gamma(a)) da`.  For `u` uniform in `[-w, +w]`:

    gamma_k' = gamma_k + u                       (every knot value; the knot times do not move)
    h_i'     = F^-1(e^u F(h_i))                  (every inner node)
    mu'      = (T / T') mu                       (T: summed length of the non-root branches)
    mutation times keep their relative position on their branch

Since `F'(h) = e^-u F(h)` for the shifted curve, `F'(h_i') = F(h_i)`: the coalescent intensity accumulated before every
node, and so every waiting-time factor of the exact Kingman density, is unchanged, and the change of the coalescent term
cancels the Jacobian of the ages exactly (away from ages that sit on a boundary, a set of measure zero).  The reverse
proposal from the new state with `-u` restores the old one.

## Ratio

    log |J| = sum_i [u + gamma(h_i') - gamma(h_i)] + log(T / T') + sum_b M_b log(L_b' / L_b)
    log alpha = Delta log(target) + log |J|

with the old curve in the age term, `M_b` the mutations on branch `b`.  The target is the full posterior with the exact
correction: sequence likelihood, exact Kingman density, calibration priors and the priors on the global parameters.
The implementation recomputes every derived quantity of the proposed state and rolls back on rejection, like the joint
time-scale move.

## Scope

Refused unless every sample has the same certain date, the population model is a staircase Skygrid, the mutation rate
is sampled, the coalescent grid is pinned (`--v0-coal-prior-fixed-t-step`) and the exact correction is on.  Works with
a free or fixed topology and with calibrations.  The setting is not written to `.dphy` files; a restored run has the
move off.  Default window 0.05.

## Validation

`tests/global_warp_move_tests.cpp`: the accumulated intensity before every node, `mu T`, the relative mutation
positions, the ratio against freshly built runs with an independently reconstructed Jacobian, a finite-difference
determinant of the full map, the reverse proposal, the reduction to the joint time-scale move for a constant
population, exact rollback, refusals and the absence from saved parameters.  `tests/exact_free_topology_tests.cpp`
(`Global_warp_move_stationarity`): stationarity on exact joint draws with a free topology, with and without
calibrations, sampled smoothness and the low-population barrier, and a control that replaces the age Jacobian by the
uniform scaling's and must be detected.

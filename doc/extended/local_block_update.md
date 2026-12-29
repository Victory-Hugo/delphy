# Local block update (experimental)

`--v0-local-block-every N --v0-local-block-count K` makes `K` proposals after every `N` batches of local moves.  Each
changes the resolution of the three subtrees around an internal node `J` together with `J`'s time, with the histories
of the branches of the block integrated out.  It addresses the case where a nearest-neighbour change of topology needs
a coordinated change of a node time and of several mutation placements, which single-site moves reach only through
low-probability intermediate states.  Off by default; with the move off, the chain is unchanged.

## Block

`J` has parent `U` and grandparent `P`.  The three roots of the block are the two children of `J` and the sibling of
`J`.  A root that is a cherry (two tips) is expanded: its tips join the block and its own state is integrated.  Fixed
exterior: the sequences of `P`, of the unexpanded roots and of the tips of expanded roots, every node time except
`J`'s, and every path outside the block.

A proposal draws the resolution `r` (which root is outside the new `J` clade) and the new time `t` of `J` from

    (1 - eps) * binned exp(W(r, t)) + eps * uniform,   W(r, t) = log Z(r, t) + log prior(t),

where `Z` is the block likelihood given the exterior.  It is computed per site partition and per exterior pattern, with
restored constant sites grouped.  The prior is the full prior as a function of `J`'s time: the exact Kingman density
and the calibrations.  Defaults: 48 bins and `eps = 0.05`.

    log alpha = W(r', t') - W(r, t) + log q(r, t) - log q(r', t') + log p_sel(J | s') - log p_sel(J | s)

The proposal depends only on the exterior, which the move does not change.  The new paths are drawn from their exact
conditional distribution given the exterior, so they do not enter `log alpha`.

## Selection

`J` is chosen uniformly among the internal non-root nodes.  When calibrations exist, it is instead, with probability
`rho = 0.1`, the parent or the sibling of a uniformly chosen calibration node.  The selection probability enters the
ratio in both directions.  The move is a self-transition if `J` is a child of the root, a calibration node, or if the
proposed state would change which nodes the calibrations target.

## Scope

Needs `--v0-exact-coalescent-correction`, a free topology and `--v0-threshold-partition` with more than one thread.
Works with site partitions, every population model, calibrations, missing data and heterochronous tips.  Refused:
`--v0-site-rate-heterogeneity` (per-column multipliers), `--v0-mpox-hack`, `--v0-fix-topology`.  When both moves
are due at the same boundary, the long-range regraft runs first.  The move has three random streams of its own
(`--v0-local-block-seed`).

## Evidence

- [N] `tests/lr_verify/block_verify.cpp identity` compares `log alpha` with an independent reference.  The reference
  enumerates the internal states explicitly and recomputes the selection, the rewiring and the time density.  It covers
  9 scenarios, with worst error about 3e-15.  `enumerate` checks the time-proposal density against the reference.
  Negative controls (reverse selection dropped, prior dropped) are detected.
- [N] `block_research_step` checks the production move against the earlier research implementation on identical random
  streams.  Over 600 attempts, selection, proposal, variates, decisions and histories are identical; the worst
  `log alpha` difference is 2e-15.
- [R] Stationarity runs of the move alone (`block_verify stationary`) reject nothing in the base scenarios.

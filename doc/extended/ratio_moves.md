# Ratio moves on node ages

Experimental and off by default.  Two moves share one coordinate system: the ratio form of the joint time-scale move
(`--v0-ratio-root-move`, a global move) and the local ratio move (`--v0-ratio-move-weight`, a local move inside the
parts, section 3).

## 1. Coordinates

Ages are measured back from the latest sample: a = t_ref - t.  A node is *frozen* if the move may not change its
age: every sample, and with `--v0-ratio-anchor-calibrated` every calibrated inner node other than the root.  Everything
below a frozen node keeps its age as well.  For every other inner node v the *anchor* m_v is the age of the oldest
frozen node below v; it depends only on the topology, the sample dates and the frozen set, none of which the moves
change.  The coordinates of the ages of the moved nodes are

    eta = log(a_R - m_R)                                  (root)
    r_v = (a_v - m_v) / (a_p(v) - m_v)  in (0, 1)         (every other moved inner node, p(v) its parent)

and inversely a_R = m_R + exp(eta), a_v = m_v + r_v (a_p(v) - m_v) in pre-order.  Every node then stays above every
sample below it, whatever eta is.  A mutation on the branch from p down to c keeps its relative position
u_m = (a_m - a_c) / (a_p - a_c).

Jacobian of ages from coordinates: d a_R / d eta = a_R - m_R, d a_v / d r_v = a_p(v) - m_v (triangular in pre-order),
d a_m / d u_m = L_b, the length of the mutation's branch.

## 2. The ratio form of the joint time-scale move

Proposal: eta -> eta + u, u ~ Uniform(-w, w); every r_v and every u_m unchanged; of the global parameters those the run
samples move as in the joint time-scale move (doc/extended/global_scale_move.md): log mu -> log mu - u; exponential
model log n0 -> log n0 + u, g -> g exp(-u); Skygrid gamma_k -> gamma_k + u for every k.  The map is deterministic, and
the map of -u inverts the map of u.  In the variables of the target (ages, mutation ages, mu, n0, g, gammas),

    log |J| = u + sum_{moved v != R} log((a'_p(v) - m_v) / (a_p(v) - m_v)) + sum_b M_b log(L'_b / L_b)
              + ([n0] - [mu] - [g]) u,

with [x] = 1 if x is sampled (Delphy's priors are densities of mu and n0 themselves, so both of those terms are present
and, when both are sampled, cancel), and

    log alpha = log pi(x') - log pi(x) + log |J|.

pi is the full target: the sequence likelihood, the coalescent term (the exact Kingman density with
`--v0-exact-coalescent-correction`, the cell prior of the pinned grid without it), the calibration priors (a hard bound
gives a zero density) and the priors of the global parameters.  It is evaluated from scratch at the proposed state.

**One sampling date, no calibrated anchors.**  Every anchor is zero, a_v -> exp(u) a_v for every inner node and
L'_b / L_b = exp(u): this is the joint time-scale move.  The implementation copies the factor
lambda_v = (a'_p - m_v) / (a_p - m_v) from the parent when m_v = m_p (where it is mathematically equal) instead of
recomputing it, and counts the Jacobian terms equal to u, so that in this case the floating-point operations are those
of `Run::global_scale_move_with`; a unit test requires bit-identical results for the same u and accept draw.

**Support.**  Unlike the joint time-scale move, a shrinking proposal cannot move a node below a sample; what remains
outside the support is a growth rate outside its bounds, a Skygrid curve outside the representable range, and a root
older than the pinned grid can represent.

**Requirements.**  A pinned coalescent grid, the exponential or Skygrid model, no mpox hack (as for the joint
time-scale move).  Free or fixed topology, any sampling dates, with or without the exact correction, with or without
calibrations, one or several parts (the move acts on the assembled tree in the global step).

### 2.1 Validation

* Bit-identical to `global_scale_move_with` with one sampling date (exponential and Skygrid, with and without
  calibrations and the exact correction), 40 proposals each.
* Jacobian against the log-determinant of the Jacobian matrix of the map, written independently of `Run` from the
  definitions above and differentiated by a five-point central difference: 8 tips, one date and several, exponential
  (mu and g sampled or fixed), staircase and log-linear Skygrid, calibrations with and without calibrated anchors;
  largest difference 1.8e-12 (gate 1e-8).  The inverse proposal restores the state and has the opposite ratio.
* log alpha against the difference of the full posteriors of two freshly built runs plus the Jacobian, with and without
  the exact correction (relative 1e-7).
* Successive-conditional stationarity, 3,000 chains each, with mutations, mu, population parameters and genealogy
  sampled: one date, dated, staircase Skygrid, Skygrid with sampled smoothness and barrier, calibrations, calibrated
  anchors, three parts; every |z| below 1.9 (gate 4).  Negative control (the term u of eta left out): |z| up to 11.
* Thread invariance on three threshold parts with 1, 2 and 5 threads, with and without calibrated anchors.

# Node-age HMC in ratio coordinates

Experimental and off by default (`--v0-node-hmc-trajectories K`, K = 0).  A global move: once every global step,
after the population moves, K trajectories of randomized Hamiltonian Monte Carlo move every inner-node age of the
assembled tree together with the clock rate and the population parameters, in coordinates in which the time-scale ridge
(all ages longer, mu smaller, the population larger) is one coordinate.  Mutations keep their relative positions on
their branches; topology, mutation counts and states are fixed during a trajectory.

## 1. Coordinates

Ages are measured back in time, a = t_ref - t.  The anchors are the samples; for an inner node v, m_v is the age of
the oldest sample below it.  The coordinates are

    eta                      a_R = m_R + exp(eta)                               (root)
    x_v, v != R               a_v = m_v + r_v (a_p(v) - m_v),  r_v = sigma(x_v)   (pre-order)
    psi    (mu sampled)       mu  = exp(psi - eta)
    phi1   (n0 sampled)       n0  = exp(phi1 + eta)                              (exponential model)
    phi2   (g sampled)        g   = phi2 exp(-eta)                               (exponential model)
    phi0   (Skygrid)          gamma_k = delta_k + phi0 + eta

The Skygrid shape delta_k = gamma_k - mean_j gamma_j is invariant under the move (every gamma moves by the same
amount), so it is a function of the state and the same at both ends of a trajectory: only the level of the curve takes
part.  With eta at fixed psi, phi1 and phi0 every age above the anchors stretches, mu shrinks by the same factor and the
population grows by it: this is the direction the joint time-scale move proposes along, here followed continuously.

Every inner node stays above every sample below it whatever q is, so the only hard boundaries are those of the
target itself: calibration bounds, the bounds of g, the population floor of the exponential model and the
representable range of the Skygrid curve (section 4).

Invariants of a trajectory (functions of the state that the flow leaves unchanged): the topology, the anchors m_v, for
every branch b its mutation count M_b and the mutations' relative positions u_m and states, R_b (below), the Skygrid
shape delta, and the masses (section 3).

## 2. Target

With the mutations' relative positions held fixed the mutation ages are functions of the node ages, a_m = a_c +
u_m (a_p - a_c), with Jacobian prod_b L_b^{M_b}.  The density in q is

    log pi_q = log pi(a, a_m, mu, theta) + sum_b M_b log L_b + log |J(q)|

where pi is the target of the run with `--v0-exact-coalescent-correction` (the sequence likelihood, the exact Kingman
density, the calibration priors and the priors of mu and theta), and

    log |J(q)| = eta + sum_{v != R} [ log(a_p(v) - m_v) + log r_v + log(1 - r_v) ]
                 + [mu] log mu + [n0] log n0 - [g] eta.

([x] = 1 when x is sampled.)  The triangular structure gives the determinant: a_R depends on eta only, a_v on x_v and
the ages above it, mu on psi and eta, n0 on phi1 and eta, g on phi2 and eta, the Skygrid level on phi0 and eta.

**Branch rates.**  The branch term of the sequence likelihood (`calc_branch_log_G`) is, for a branch b from p down to
c with length L_b and the mutations at fractions f_m = (t_m - t_p) / L_b from its top,

    log G_b = -L_b (lambda_c + sum_m mu_l nu_l (q_l,from - q_l,to) f_m) + sum_m log(mu_l nu_l q_l,from->to).

Every rate is proportional to mu, so log G_b = -mu R_b L_b + M_b log mu + const with

    R_b = (lambda_c + sum_m mu_l nu_l (q_l,from - q_l,to) f_m) / mu,

a trajectory invariant.  `tests/node_hmc_tests.cpp` checks mu R_b L_b against `calc_branch_log_G` branch by branch.
The sequence part of log pi_q is therefore M log mu - mu sum_b R_b L_b + sum_b M_b log L_b + const.

**Correctness does not rest on the gradient.**  The Hamiltonian at both ends of a trajectory uses log pi of the run,
recomputed from scratch at the proposed state exactly as for the joint time-scale move, plus the two Jacobian terms
above.  The gradient below only steers the trajectory: an error in it costs acceptance, not correctness.

## 3. Gradient and masses

Write F for log pi plus sum_b M_b log L_b, as a function of the ages, mu and theta.

    dF/da_p += M_b / L_b - mu R_b,  dF/da_c -= M_b / L_b - mu R_b     (every branch b = (p, c); samples fixed)
    dF/da_v += -(K_v - 1) / N(a_v) - dlog N / da (a_v)                  (exact Kingman; K_v lineages just below v)
    dF/da_c += dlog f_c / da                                            (calibrations)
    dF/da_p(v) += 1 / (a_p(v) - m_v)                                    (the Jacobian terms of the ratios)

Accumulating in post-order, G_v = dF/da_v + sum_{inner children c} r_c G_c is the derivative with every ratio below v
held fixed, and

    d log pi_q / d x_v = G_v (a_p(v) - m_v) r_v (1 - r_v) + (1 - 2 r_v)
    d log pi_q / d psi = dF/dlog mu                     (= M - mu sum_b R_b L_b + dlog p(mu)/dlog mu + 1)
    d log pi_q / d phi1 = dF/dlog n0                    (= S/n0 - (n - 1) + dlog p(n0)/dlog n0 + 1)
    d log pi_q / d phi2 = exp(-eta) dF/dg
    d log pi_q / d phi0 = dF/dlevel                     (= I - (n - 1) + dlog p(gamma)/dlevel)
    d log pi_q / d eta = G_R exp(eta) + 1 - dF/dlog mu + dF/dlog n0 - g dF/dg - [g] + dF/dlevel

where S/n0 = sum_j c_j int 1/N over the coalescent intervals (c_j = K_j (K_j - 1)/2) and I is the same integral for
the Skygrid curve.  For the exponential model dF/dg = -sum_i (t_i - t0) - (1/n0) dS/dg + dlog p(g)/dg.

Masses depend only on the invariants and on constants of the run:

    m_x[v] = 1 + (M_b[v] + M_sub[v] + I_sub[v]) / 4    (mutations on the branch above v, below v, inner nodes below v)
    m_psi = max(1, M),  m_phi1 = m_phi2 = m_phi0 = n - 1,
    m_eta = 1 + sum_c 1/w_c^2                           (w_c: relative width of calibration c, sigma for a lognormal,
                                                          sd/mean for a normal, (hi - lo)/(sqrt(12) mid) for a uniform)

## 4. Integrator and acceptance

Randomized HMC as in `Run::skygrid_gammas_hmc_move`: momenta p ~ N(0, M), a step dt ~ Expo(mean
dt_scale 2 pi / 100), S = 25 steps (`--v0-node-hmc-steps`) of position Verlet,

    q += (dt/2) M^-1 p;  p += dt grad log pi_q;  q += (dt/2) M^-1 p,

then accept with probability min(1, exp(-H(end) + H(start))), H = -log pi_q + p^T M^-1 p / 2.  The step and its
distribution are the same in both directions, so the proposal is reversible after a momentum flip and position Verlet
preserves volume: no further correction enters.

A trajectory is abandoned (the state is kept, counted as rejected) if at some step a calibrated node leaves its hard
support, g leaves its bounds, the exponential curve reaches its floor anywhere between the youngest and oldest event,
the Skygrid curve leaves its representable range, the root leaves the range of the pinned grid, an age, mu or a
population parameter stops being finite or positive (an exponential that underflows or overflows), or the times stop
being strictly ordered.  The last condition is that of the local ratio move, checked in time coordinates t = t_ref - a
(a branch that is positive in ages can round to zero length in times): every node strictly older than its children,
every mutation strictly inside its branch, and mutations that were strictly ordered stay so.  The mutation times are
computed exactly as they are written back at acceptance, and the write-back checks the same condition again.  The condition is a property of the whole path, which is the same path traversed backwards from the other end,
so it is symmetric and leaves detailed balance intact.

At acceptance the node times are written back, t = t_ref - a, every mutation at t_m = t_p + f_m (t_c - t_p) on its
branch (no clamping: the ordering condition holds), mu and the population parameters are set, and all derived quantities are recomputed.

## 5. Scope

* Requires `--v0-exact-coalescent-correction` (the gradient is that of the exact density) and a pinned grid; the
  exponential model (constant population: g fixed at 0) or the Skygrid.  The mpox hack is refused.
* Topology fixed or free: the trajectory is a global move on the assembled tree; threshold partitions and the exact
  correction of the local batches are unchanged.
* Calibrations enter through their densities; their nodes move with everything else.
* Samples with uncertain dates are held at their current dates during a trajectory.

## 6. Validation

`tests/node_hmc_tests.cpp` and the `Node_hmc_*` tests of `tests/exact_free_topology_tests.cpp`:

| Check | Result |
|---|---|
| gradient against a five-point finite difference; 10, 50 and 200 tips, one date and several, constant, exponential, staircase and log-linear Skygrid, with and without calibrations, HKY with two site partitions | largest relative difference 3.4e-7 over 4,740 coordinates |
| log-Jacobian (with the mutation term) against the numerical determinant of the full map, 8 tips | largest difference 1.3e-9 |
| mu R_b L_b against `calc_branch_log_G`, branch by branch | largest relative difference 1.8e-14 |
| q-space density minus `log_extra` against the target of freshly built runs | constant to 1e-11 |
| a trajectory and the reversed trajectory from its end | back at the start to 1e-10 |
| halving the step at a fixed integration time (constant population) | median ratio of the energy errors 4.02 |
| prior recovery: no mutations, negligible clock rate, trajectories only; root age (two-sample KS against exact draws) and last coalescent interval (one-sample KS), 10 and 50 tips | p = 0.75 / 0.58 and 0.28 / 0.40 |
| successive-conditional stationarity, 3,000 chains: one date and several, calibrations, staircase Skygrid, 20 tips on three threshold parts, with the other moves and with trajectories alone (exponential, calibrated, log-linear Skygrid) | 7 configurations, all \|z\| <= 2.11 |
| the same with the mutation term left out of the acceptance ratio | detected, \|z\| up to 96 |
| 1, 2 and 5 threads | identical chains |
| Debug + AddressSanitizer (17 tests; the Debug build also checks at every trajectory end that the q-space density and the recomputed target differ by the same constant as at the start); ThreadSanitizer (7 tests) | pass, no report |

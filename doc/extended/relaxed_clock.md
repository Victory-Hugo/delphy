# Uncorrelated lognormal relaxed clock

An uncorrelated lognormal relaxed clock (Drummond et al 2006) lets every branch of the tree run at its own rate
multiplier.  It is opt-in and, in this release, only with a fixed topology.

    --v0-in-tree T --v0-fix-topology --v0-history-gibbs W --v0-relaxed-clock
    [--v0-relaxed-clock-initial-dispersion s]     (default 0.3)
    [--v0-relaxed-clock-s-prior-mean m]           (default 0.3)
    [--v0-relaxed-clock-fix-dispersion]           (keep s at its initial value)

## Model

* The branch that ends at node b evolves at `mu x r_p x nu_l x rho_b`: the clock rate, the relative rate of the
  site partition, the site rate and the branch multiplier each enter the rate once.
* `rho_b` are independent draws from `LogNormal(-s^2/2, s)`, whose mean is one, so the clock rate `mu` keeps the
  whole rate scale and the multipliers add no scale of their own.  The dispersion `s` has an `Exponential(mean m)`
  prior and is sampled unless it is fixed.
* The root has no incoming branch and no multiplier.  Multipliers are stored by the node at the lower end of
  their branch; the entry at the root is kept at one and never enters a density or a prior.
* `s -> 0` is the strict clock: all the mass of `log rho` concentrates at zero.  With `rho_b = 1` on every branch
  the posterior is exactly the strict-clock posterior.
* The absolute time scale still comes only from the sample dates, the calibrations or the prior on `mu`.  A
  relaxed clock does not make near-contemporaneous samples informative about absolute ages, and rescaling the
  times of a posterior tree is not a relaxed clock.

## Posterior

Delphy's genetic prior is the path measure of the explicit mutation histories.  On the branch that ends at `b`
with `M_b` explicit mutations and strict-clock exposure

    E_b = sum_l mu_l nu_l integral_b q_{s_l(t)} dt

the branch contributes

    log G_b = M_b log rho_b - rho_b E_b + sum over mutations of log(mu_l nu_l q_ab) + const,

so the multiplier scales the exposure of the branch, the exposure of every segment between its explicit
mutations, and the rate of each of those mutations.  `lambda_i`, the mutation rate at a node, does not depend on
`rho`: the multiplier belongs to the branch, not to the node, which leaves its caches and incremental updates
untouched.  The exposure statistics that the Gibbs steps of `mu` and of the site rates use (`Ttwiddle`) become
`rho`-weighted, which keeps those steps conjugate: `rho` and `mu` multiply once.

## Sampler

At every global step where the substitution model is updated:

1. One Metropolis-Hastings proposal per branch on `log rho_b`: `rho' = rho exp(N(0, sigma^2))` with `sigma` drawn
   uniformly from {0.5, 0.2, 0.08, 0.03}, independently of the state.  The walk is symmetric in `log rho`, so the
   acceptance ratio is

       M_b (log rho' - log rho) - (rho' - rho) E_b + log LN(rho'; s) - log LN(rho; s) + log(rho'/rho),

   the last term being the Jacobian of the log coordinate.  `E_b` and `M_b` are constants of the sweep: the tree,
   the histories and every other parameter are held fixed.
2. One proposal on `log s` in the same way, whose target is `prod_b LN(rho_b; s) Exponential(s; m)` and whose
   Jacobian term is `log(s'/s)`.

A rejected proposal changes nothing: the sweep touches no part of the genealogy.  After the sweep the
`rho`-weighted exposure statistics are recomputed.

Node-time and mutation-history moves use the multipliers:

* The node-age and tip-age moves weight the derivative of `log G` on each incident branch by that branch's
  multiplier, so the exponential proposal stays proportional to the local likelihood.
* The branch mutation-time move and the local ratio move score every branch with its own multiplier.
* The single-site history Gibbs updates and the whole-site refresh run the conditional bridge of a branch at
  `mu_l nu_l rho_b`: within one branch the rate is constant, so a multiplier is a rate scale and the event times
  stay in real time.  The marginalized node-time move uses the same scaled matrices.

## What is refused

The relaxed clock is refused, with an error naming the option, together with:

| Option | Why |
|---|---|
| a free topology (no `--v0-fix-topology`) | a topology proposal hands a swept stretch of time from one branch to another, which under a relaxed clock changes the density of every site, not only the sites the graft treats as hot |
| `--v0-long-range-regraft-every`, `--v0-local-block-every` | the same, and their reference densities carry no multipliers |
| `--v0-global-scale-move`, `--v0-ratio-root-move`, `--v0-global-warp-move` | not yet derived with multipliers |
| `--v0-node-hmc-trajectories` | the q-space target of the node-age HMC carries no multipliers; it is refused rather than silently ignored |
| `--v0-mpox-hack` | its two-partition rate model is not combined with branch multipliers |
| no `--v0-history-gibbs` | the mutation history of the branch above the root is redrawn by the SPR machinery, which is refused here, so the single-site history Gibbs updates have to carry it |

Also refused: a non-positive dispersion or prior mean.  Allowed, and tested: continuous Gamma site rates,
FreeRate, site partitions, calibrations, the exact coalescent correction, Skygrid, whole-site history refreshes,
the marginalized node-time move, the local ratio move and several tree partition parts.

With the relaxed clock on, the subtree slide move leaves the mix: it relocates a node through the same SPR
machinery.  The node-age, tip-age, branch mutation-time, history-Gibbs, marginalized node-time and ratio moves
all stay.

## Output and saved runs

* Log columns `relaxed.s`, `relaxed.rhoMean` and `relaxed.rhoCoefVar`, written only when the clock is on.
* `.dphy` files carry `s`, the mean of its prior and every multiplier (optional fields 76-78 of `Params`).  A
  file without these fields, as every file written before they existed, restores a strict clock.  A file whose
  multipliers do not match the tree, or are not positive, is refused.
* With the clock on, every non-root node of a tree in the `.trees` file carries a `[&rate=...]` annotation: the
  multiplier of the branch above it.  Without the clock the trees are written as before.

## Limitations

* Fixed topology only.
* `rho_b` is identifiable only to the extent that its branch carries mutations: a short branch with no mutations
  is sampled from close to its prior, and the posterior of `s` is driven by the branches that do carry them.
* A large `s` lowers the identifiability of node ages: the data constrain the product of the rate and the branch
  length, and the multiplier takes part of that product.
* The exposure statistics are recomputed in full after each sweep rather than updated branch by branch.

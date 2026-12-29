# FreeRate site rates

FreeRate (Yang 1995; Soubrier et al 2012) is a finite mixture of site rates whose category weights and rates are
both estimated.  It is opt-in and an alternative to the continuous Gamma rates of `--v0-site-rate-heterogeneity`;
the two are never combined.

    --v0-site-rate-model freerate --v0-freerate-categories K
    [--v0-freerate-weight-prior-concentration a]   (default 1)
    [--v0-freerate-share-prior-concentration b]    (default 1)

## Model

* K categories (2 to 255 on the command line).  Every site l belongs to one category c_l for the whole tree,
  P(c_l = k) = w_k, and evolves at rate mu x r_p x r_{c_l}, where r_p is the relative rate of its site partition:
  the partition rate and the FreeRate rate multiply once.
* Constraints: w_k > 0, sum_k w_k = 1, r_k > 0, sum_k w_k r_k = 1, so that the clock rate keeps the whole rate
  scale, and r_1 < r_2 < ... < r_K, which removes the label symmetry.
* Parameters are sampled in the coordinates (w, x) with x_k = w_k r_k; both lie on the simplex.  Prior:

      pi(w, x) = K! Dirichlet(w; a) Dirichlet(x; b)   on the ordered region,

  a density on the first K-1 coordinates of each simplex.  By the symmetry of the two Dirichlet factors every
  ordering of the rates has probability 1/K!, so K! normalizes the ordered density.  Read as a prior on (w, r)
  instead, the density carries the Jacobian |dx/dr| = prod_k w_k.
* Restored constant sites (`--v0-human-snp-only-constant-sites`, `constant_sites` of a partition file) are
  ordinary sites of the analysed sequence and draw their categories like every other site.

## Sampler

Given the tree, the explicit mutation histories and every other parameter, the sequence density depends on the
rate of site l only through nu^{M_l} exp(-nu E_l), with M_l the number of mutations at l and
E_l = mu_l Ttwiddle_l (the statistics of the continuous Gamma Gibbs step).  At every global step where the
substitution model is updated:

1. Collapsed Metropolis-Hastings on (w, x) with every category summed out; the target is
   pi(w, x) prod_l sum_k w_k r_k^{M_l} exp(-r_k E_l).  Ten rounds of one proposal on w (x held) and one on x (w held):
   an ordered pair i != j is shifted by +d and -d, d ~ U(-eps, eps), eps drawn uniformly from
   {0.3, 0.1, 0.03, 0.01, 0.003} independently of the state.  The proposal is symmetric; one that leaves the
   simplex or the ordered region is rejected.  Sites with equal (M_l, E_l) are evaluated once and counted.
2. Gibbs draw of every category: P(c_l = k) proportional to w_k r_k^{M_l} exp(-r_k E_l); nu_l = r_{c_l}.

Step 1 leaves the marginal of (w, x) invariant and step 2 draws c from its full conditional, so the pair leaves the
joint posterior invariant.  Moves that only read nu_l (local moves, SPR, long-range regrafts, global time moves)
need no change.  The local block update rejects runs whose site rates are not all one, FreeRate included.

## Output and saved runs

* Log columns `freerate.weight1..K` and `freerate.rate1..K`.
* `.dphy` files carry the weights, the rates and the two concentrations (optional fields 72-75 of `Params`); the
  category of every site is the position of its saved rate `nu` among the rates.  Files without these fields,
  including every file written before they existed, mean no FreeRate.

# Correctness checks for existing history proposals

These checks apply to the kernel descended from a27ef8c. Older validation records refer to
the implementation that was run at the time. Existing CLI options, the cell-to-exact
correction, calibrations and the target posterior are unchanged. Fixed-seed trajectories
can change whenever a corrected sampler or acceptance calculation is used. Preserve the
executable and the input hashes for exact replay. Keep work from different builds separate.

## Conditional density of a graft

Let r(x) be the exit rate at the current part root, summed over present sites and divided
by their count. For a path of duration T with L eligible sites and m labeled ordered events,
write u = r T, p = (1 - exp(-4u/3))/4. The JC log proposal density is

    -u L + m log(r/3) - (L-d) log(1-3p) - d log(p)

for d differing endpoints. An open path omits both endpoint terms. A closed root path runs
from the sibling through the root to X. Its two exclusively observed subsets are separate
open paths. For the first inner path, start with sites present at X and subtract sites
handled by higher paths. This is invariant to moving a missing interval to a different edge.

In both SPR entry points the old history must be scored at r(y), with y the complete
candidate. The forward draw and score use r(x). Starting from the peeled candidate, add
the difference between the start and end partial rates of each open path. For a closed
path through the root, add the rate changes along its sibling-to-root prefix. The mask at
the proposed root gives the divisor. Two closed inner grafts leave the root intact. The
region study uses the rate at X and the X mask, both preserved by the move. This change
affects only the history factor. In the reference test, the rate is summed over individual
off-diagonal entries on a reconstructed root. The path at each site is traced to the
first observed side branch or to the root, independently of stored graft descriptors.

## Rare returns and uniformization

When the endpoints agree, let p0 and p1 be the Poisson masses at zero and one. The
probability of bypassing an attempt at two or more events is p0/(1-p1). The geometric
skip therefore uses an exponential rate of log(1 + expm1(u) - u). For u below 0.01,
sum the positive series starting at u squared over two. Use log1p and compare the unit
exponential to the remaining exposure before dividing. No genome-wide cutoff is needed.
A zero distance admits only the empty path with equal endpoints. Lower-tail sampling
subdivides the zero bin of a 64-bit uniform draw so probabilities below that bin can still
be reached within the floating-point range.

For a Poisson count conditioned to be at least k, when u < k, start at k. At j continue
with probability u/(j+1). The probability of reaching j is proportional to u^j/j!.
On stopping, keep j with probability (1-u/(k+1))/(1-u/(j+1)). This makes the probability
of stopping and keeping constant given arrival. Repeat until accepted. For u at least k,
ordinary rejection remains in place. There is no finite upper cap on this conditional
draw. The expected number of trials is bounded by 1/(1-u/(k+1)), less than k+1 for k>0.

In uniformization with Poisson mean x, after term k >= x the remaining mass is bounded
by p_k r/(1-r) for r = x/(k+1). The rounded value of one minus a running sum can already
be zero. Retain at least the first four terms, including all shortest paths on four
states, and use the geometric bound against the requested entry or smallest matrix
entry. For a jump draw accumulate from the tail, before adding a dominant zero term.
The relative tolerance remains 1e-13. This is a finite numerical approximation, subject
to underflow and finite precision. It does not give arbitrary-precision support to every
possible count. The directed cycle and integrated ordered-pair tests distinguish a
lost reachable endpoint from a small absolute error in an already positive probability.

## Reversibility of the random scan

A joint root-history update A followed by a single-branch time redistribution B can
preserve the cell target when both are valid. The adjoint uses BA. The outer exact
correction requires a reversible local batch to cancel the cell density.

The script tools/py/mixing/root_flow.py uses two unit branches, equal endpoint bases A,
and a return pair A-C-A on one branch in each state, changing sides between the states.
Choose a reversible rate matrix with exit(A) - exit(C) = 1. For example take equal base
frequencies and symmetric off-diagonal rates of 1 except A-G and G-A at 2. With separation
d, the target is proportional to exp(d). Both root states are A and the JC path density
is constant on these ordered time triangles. In a transition across triangles, B alone
cannot change sides. Thus the only intermediates that contribute have the specified
pair on the destination side for AB or on the source side for BA. A uniform ordered pair
induces gap density 2(1-d). Integrate both the accepted and rejected time moves. Common
positive target and proposal factors divide out. A random node is the root, the source
or the destination with probability one third each. Other scheduled moves have no
off-diagonal density on this fixed-time slice. At the actual root the reform now ends
after A. At a fixed partition boundary only the within-branch time step runs.

## Validation

Run the GoogleTest filter `Kernel_balance.*:Deterministic_hash*`. The optional environment
variable DELPHY_TEST_SITE_TRACE names a new TSV for the conditional count test. Run
`python -B tools/py/mixing/conditional_counts.py NEW --trace TRACE` to compare it with
independent pruning. A block upper triangular exponential computes Taylor coefficients
of exp((diag(Q)+z offdiag(Q))t) about z=1. Missing subtrees contribute one and no count.
For the observation mass Z, the count mean is (log Z)' and variance is (log Z)'' plus
the mean, evaluated at one. Fourth moments give the standard error of the unbiased
sample variance. Near-degenerate columns are checked in absolute units without an ESS.

The corrected-batch reference uses paired random streams, an independently integrated
constant-population Kingman and cell hazard, and a per-site traversal of the augmented
likelihood. Check against the state after global refresh and before the local batch.
A rejected batch rebuilds the parts and retains that refresh. An individual rejected
regraft may reverse the display order of two unordered children. Compare every parent,
every mutation in sequence, times and missing start states. The paired hard-bound case
checks that the same proposal succeeds with wide support. The reference does not imply a
general proof of convergence, accessibility or numerical accuracy on all data.

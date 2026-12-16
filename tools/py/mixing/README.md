# Native tree mixing checks

Use Python 3.10 or newer without optimization. The driver and historical reader use
NumPy. The independent mathematical checks also need SciPy. The summaries need
pandas, ArviZ and Rscript with posterior. Keep all paths and temporary files in an
authorized workspace. The two input profiles are validation fixtures. Never use their
sample dates, rates, completion counts or calibrations as defaults for other data.

Run from a fresh experiment directory with the current Release executable. Set
`KIT` to the absolute path of this directory, `BIN` to the executable, `SHA` to its
independently recorded SHA-256, and `SOURCE` to the full commit used for the build.
For real runs set `Y` and `MT` to the respective input directories. Each must contain
the profile alignment, reference.fasta and calibrations.cal.

```bash
set -euo pipefail
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1
python -B "$KIT/check_bundle.py"
common=(--binary "$BIN" --sha256 "$SHA" --source "$SOURCE" --seeds 1 2 3 4)
for profile in Y MT; do
    python -B "$KIT/drive.py" "$profile" "fixture-$profile" "${common[@]}" --batches 40 --stride 2 --flux
done
python -B "$KIT/drive.py" Y screenY "${common[@]}" --input "$Y" --batches 120 --jobs 4 --flux
python -B "$KIT/drive.py" MT screenMT "${common[@]}" --input "$MT" --batches 120 --jobs 4 --flux
python -B "$KIT/summarize.py" results --runs screenY screenMT
```

The default tree stride is ten batches. A batch has 20 (Y) or 12 (MT) times
the number of nodes in local steps. Log every batch. Keep all states at or above
30% of the final state. Seeds and cutoffs come from each manifest. `--jobs` limits
concurrent chains per configuration. Configurations run sequentially. Use the
same hardware and output grid for each arm. The group denominator includes
initialization and output, from the first process start to the last process exit.
Core time is the sum of user and system CPU time from GNU time. RSS is the
largest single-chain peak in KiB. Analysis is outside the measured interval.
Omit `--flux` for timing. Use separate directories. Each commands.sh lists the
actual CLI invocations. Use drive.py to reproduce scheduling and measurement.

In labels, t denotes threads, b the requested whole-site draws before deduplication,
w the wide fraction and e the substitution update interval in batches. Select a
single label with `--only`. MT `--follow 8` compares intervals 4 and 1 at B=8.
Y `--follow 32` compares 32 and 64 only after evidence of benefit at 32.
Local history Gibbs is off. All arms retain the sampled clock, exact correction,
free topology, scale moves, original site model and Skygrid settings. Two threads
also change the tree partition. Local acceptance counts precede the outer correction.
Whole-site flux counts the net change across one global refresh, so opposing changes
can cancel. Neither statistic identifies retained long SPR jumps.

## Interpretation and historical data

* Only complete, native, one-line binary Delphy trees with a numeric translation
  table and one-based mutation coordinates are supported. No extra masks or callable
  declarations are supported. All ambiguous observations become missing. Never
  observed sites are separate from observed constants. The appended state order
  is A,C,G,T. A root annotation is excluded. The reference can be rebased at runtime.
  The consistency check reverses the non-root paths up the tree and checks the
  observed endpoint states. This does not test event times or proposal probabilities.
* Each fitch.tsv retains the original states. The summary joins the log by state
  and checks M and total branch length. S is Fitch parsimony, excess is M minus S.
  The missing states can take all four bases. E can reflect both endpoint choices and
  multiple hits. Neither E nor S identifies a causal operator in isolation.
* Indicators use the exact calibration taxon sets. The MRCA may exist even when the
  set is absent as a clade. Bit i of each support mask denotes element i in tips.json,
  starting at zero. Support counts exclude the root and singletons. Divide by the
  retained tree count per chain. clades.tsv uses exploratory size cutoffs and a
  mean frequency of at least 0.1. rf.tsv reports unnormalized rooted symmetric
  differences averaged over distinct tree pairs within chains and across chains.
* history.py is specific to the archived Y, MT and interrupted MT runs. Supply the
  profile, input directory, raw chain parent and fresh output directory. For the MT
  merge, first use `history.py verify MERGED RAW` to compare the ordered row contents
  after removing renumbered states. Timed runs may lack the final End marker.
  Never concatenate interrupted or differently configured runs with other chains.
  Summarize with `summarize.py RESULTS --original ARCHIVE_OUTPUT RAW`.
* Descriptive statistics use the common state range. Regular historical logs use
  the longest 12-batch progression for Y and every sixth logged state for MT.
  Irregular series have no time-based ESS. Tiny relative tree interval variation
  below 0.001 permits an explicitly marked record-index diagnostic only.
  Lag one and change fraction are always for adjacent saved records.
* metrics.tsv uses ArviZ rank-normalized split R-hat (maximum of rank and folded),
  bulk and tail ESS. Constant series have undefined diagnostics. crosscheck.tsv keeps
  R posterior estimates alongside the primary results. Upper-tail ties, folding
  before or after splitting odd-length traces, and short autocorrelation truncation
  can lead to differences. alignedTailR uses the ArviZ quantile indicators.
  Inspect both libraries, state counts and chain means. Short chains with startup
  drift cannot establish stationarity or support a speedup claim.

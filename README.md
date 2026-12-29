# 🧬 Delphy-Extended

Delphy-Extended is a species- and genome-region-agnostic Bayesian phylogenetics tool built on Delphy's explicit
mutation-annotated tree (EMAT) engine, in which every extension is opt-in.

**Version:** v5.0.0-rc.1 (research pre-release), hosted at [Victory-Hugo/delphy](https://github.com/Victory-Hugo/delphy).
It is an unofficial, independently versioned fork of [broadinstitute/delphy](https://github.com/broadinstitute/delphy)
(Broad Institute) at commit `3069065f2984e37edbc5ca09b847b3ec074402ce` (Delphy 1.4.1); it is not a Delphy release and
is not endorsed by the Delphy authors. `delphy --version` prints both identities; output files record the upstream
version only, as before.

## ✨ Features

Delphy's architecture is kept: EMAT, explicit mutational histories, incremental likelihoods, mutation-guided topology
proposals and the Run/Subrun partitioning. Without the new options, `delphy` writes `.log` and `.trees`
byte-identical to upstream for the same input and seed (`tests/cli/run_pathogen_regression.sh`).

| Area | Options / tool | Design document |
|---|---|---|
| Reference-based sequence input; sampling dates as ISO, CE, BCE, BP, cal BP or uncalibrated C14 BP; site masks | `--v0-human-mode`, `--v0-human-*` | [input_contract.md](doc/extended/input_contract.md) |
| Observation models: callable sites, per-sample callability, variant lists, SNP ascertainment | `--v0-human-in-variants`, `--v0-human-snp-only-constant-sites` | [observation.md](doc/extended/observation.md) |
| External rooted tree; fixed-topology MCMC | `--v0-in-tree`, `--v0-fix-topology` | [external_tree.md](doc/extended/external_tree.md) |
| Sample-set MRCA age calibrations inside the posterior | `--v0-calibration-file`, `--v0-allow-free-topology-calibration` | [calibration.md](doc/extended/calibration.md), [calibration_free_topology.md](doc/extended/calibration_free_topology.md) |
| Posterior clade tMRCA summaries with shortest intervals | `delphy_clades` | [clade_summary.md](doc/extended/clade_summary.md) |
| Coalescent grid for deep time scales, cells widening into the past, exact Kingman correction | `--v0-coal-prior-*`, `--v0-exact-coalescent-correction` | [coalescent_grid.md](doc/extended/coalescent_grid.md), [geometric_grid.md](doc/extended/geometric_grid.md), [exact_coalescent.md](doc/extended/exact_coalescent.md) |
| Reversible nucleotide models (JC69 to GTR), Gamma and FreeRate site rates, site partitions with relative rates | `--v0-subst-*`, `--v0-site-rate-model`, `--v0-site-partition-*` | [substitution_models.md](doc/extended/substitution_models.md), [freerate.md](doc/extended/freerate.md), [site_partitions.md](doc/extended/site_partitions.md) |
| Single-site mutational-history updates | `--v0-history-gibbs*`, `--v0-site-history-refreshes` | [history_gibbs.md](doc/extended/history_gibbs.md) |
| Run configuration files: print, write and replay a command line | `--v0-print-config`, `--v0-write-config`, `--v0-config` | [run_config.md](doc/extended/run_config.md) |

Further samplers are experimental, marked so in `--help` and off by default: a [relaxed clock](doc/extended/relaxed_clock.md),
[node-age HMC](doc/extended/node_hmc.md), [ratio](doc/extended/ratio_moves.md) and [warp](doc/extended/global_warp_move.md)
time moves, [long-range regraft](doc/extended/long_range_regraft.md), [local block updates](doc/extended/local_block_update.md)
and the [threshold tree partition](doc/extended/threshold_partition.md). With a move off, the chain is unchanged.

**Scientific caveats.** Internal times are days since 2020-01-01 and rates are substitutions per site per day, as upstream,
converted to years at the input and output boundaries; no rate, age or calibration for any organism is built in. A shared
time tree assumes all sites follow one genealogy, so recombining data violate the model. Closely spaced sampling dates do
not identify an absolute clock: without informative ancient sample dates, explicit calibrations or an external rate prior,
node ages are not interpretable in years. The coalescent timescale parameter is not an effective population size without
assumptions on inheritance, ploidy and generation time. The `--v0-human-*` names are historical, not a species limit.

## 📦 Installation

Static Linux x86_64 executables (SSE3 required) are attached to the
[v5.0.0-rc.1 release](https://github.com/Victory-Hugo/delphy/releases/tag/delphy-extended-v5.0.0-rc.1). Download the
tarball and `SHA256SUMS` into an empty directory, then:

```bash
tag=delphy-extended-v5.0.0-rc.1
sha256sum -c SHA256SUMS && tar xzf "$tag-linux-x86_64.tar.gz"
(cd "$tag-linux-x86_64" && sha256sum -c SHA256SUMS && ./delphy --version)
```

Or build `delphy`, `delphy_mcc`, `delphy_clades` and the unit tests (`build/release/tests/tests`) from source
(tested on Ubuntu 24.04 x86_64 with GCC 13, CMake 3.28 and Conan 2.34.0; see [INSTALL.md](INSTALL.md) for
dependencies, macOS and WebAssembly):

```bash
git clone --recursive --branch delphy-extended-v5.0.0-rc.1 \
  https://github.com/Victory-Hugo/delphy.git delphy-extended && cd delphy-extended
conan install . --output-folder=build/release --build=missing --settings=build_type=Release
cmake --preset conan-release && cmake --build --preset conan-release
build/release/delphy --version
```

## 🚀 Quick Start

A short run on the synthetic [minimal example](doc/extended/examples/minimal) (5 samples, 300 sites, random data):

```bash
E=doc/extended/examples/minimal
build/release/delphy --v0-human-mode --v0-in-fasta $E/samples.fasta \
  --v0-human-reference-standard custom --v0-human-expected-length 300 \
  --v0-human-reference-fasta $E/reference.fasta --v0-human-metadata $E/metadata.tsv \
  --v0-human-mask-file $E/mask.txt --v0-human-audit-report audit.json \
  --v0-seed 1 --v0-threads 1 --v0-steps 2000 --v0-out-log-file ex.log --v0-out-trees-file ex.trees
```

This writes BEAST2-like `ex.log` and `ex.trees` plus a JSON audit report of how the input was read. Run
`delphy --help` for the full option list; the `--v0-` prefix marks the command line as unstable, as upstream.

## 📚 Documentation

* [doc/extended/README.md](doc/extended/README.md) -- index of the design documents: every model, its input, how
  it enters the posterior, what it refuses, and the evidence label of each claim.
* [doc/extended/examples/](doc/extended/examples) -- worked inputs; the suites in `tests/cli/` run on them.
* [INSTALL.md](INSTALL.md), [CONTRIBUTING.md](CONTRIBUTING.md) -- build options and coding style.
* [doc/dphy_file_format.md](doc/dphy_file_format.md) -- `.dphy` archive format;
  [benchmarks/mixing](benchmarks/mixing/README.md) -- mixing and timing comparisons of whole chains.

Validation status per configuration, accepted and unverified alike, is in the design documents and the release notes.
Development reports and campaign results are kept in a private repository, available from the author on request.

## 📖 Citation

Delphy-Extended has no publication of its own; cite upstream Delphy, and state the version and options used.

* Varilly, P., Schifferli, M., Yang, K. et al. Scalable near-real-time Bayesian phylogenetics for outbreaks with
  Delphy. _Nature_ (2026). <https://doi.org/10.1038/s41586-026-11012-6>
* [Whitepaper with an overview of the key ideas and accuracy and speed benchmarks](delphywp.pdf)

## 📄 License

MIT, Copyright (c) 2022-2025 Broad Institute, Inc. See [LICENSE](LICENSE) and [AUTHORS](AUTHORS).

Delphy is developed in the [Sabeti Lab](https://www.sabetilab.org/) at the [Broad Institute](https://www.broadinstitute.org/),
with [Fathom Information Design](https://fathom.info) for the [web interface](https://github.com/fathominfo/delphy-web),
and draws on [UShER](https://github.com/yatisht/usher), [BEAST](https://github.com/beast-dev/beast-mcmc),
[BEAST2](https://github.com/CompEvol/beast2), [MAPLE](https://github.com/NicolaDM/MAPLE) and
[IQ-TREE2](https://github.com/iqtree/iqtree2). The extensions in this fork are an independent contribution.

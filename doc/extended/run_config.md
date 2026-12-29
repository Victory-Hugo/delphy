# Run configuration

A run configuration is a text file holding the command-line options of a run, grouped by the model component
or sampler part that each option is responsible for, followed by a report of what the options resolved to once
the run was built.  It is a different spelling of the command line, not a second model language: every value is
handed to the same command-line parser, so a configuration builds exactly the run of the equivalent command
line.  Nothing changes for runs that do not use the three options below.

## Options

| Option | Effect |
|---|---|
| `--v0-print-config` | Print the configuration of this run to standard output before the run starts. |
| `--v0-write-config FILE` | Write it to `FILE`. |
| `--v0-config FILE` | Read options from `FILE`.  An option also given on the command line keeps its command-line value (a message on standard error says so). |

Combine `--v0-print-config` or `--v0-write-config` with `--dry-run` to inspect a configuration without running.

## Format

```
# comment
[site_model]
# unit: substitutions/site/year
subst-model = GTR+FO

[resolved.site_model]
substitution_model = GTR (code 012345), frequencies estimated
```

* Plain sections hold settings.  A key is a long command-line option without the leading `--v0-`, the value is
  everything after `=` with surrounding blanks removed, and a flag is written `true`.  Only the options that were
  given appear; defaults are never written as settings, because several options change behaviour by being
  present.  File names are interpreted relative to the working directory, as on the command line.
* `[resolved.<section>]` sections report the state of the built run: model components with the values in use, in
  the interface units next to the internal ones (days since 2020-01-01, per day), the terms of the target
  density, the seed actually used and the step count.  They are ignored on input.
* `# note:` lines list options whose prerequisite is not met (for example a Skygrid option with the exponential
  population model), options replaced from the command line, and a seed that was drawn at random.

Reading rejects, with the line number: an unknown section, an unknown key, a key in the wrong section, a duplicate
key, a line that is neither a comment, a section header nor `key = value`, and the meta options (`config`,
`print-config`, `write-config`).  Conflicts between options are then reported by the command-line parser with its
usual messages.

## Sections

| Section | Responsibility |
|---|---|
| `data` | input data, observation semantics, dates and the starting tree |
| `site_model` | substitution model, site rates (Gamma or FreeRate), site partitions |
| `clock` | clock rate and its prior |
| `population` | coalescent population curve and its priors |
| `calibration` | node-age calibrations |
| `target` | which coalescent density is targeted and how it is discretized |
| `schedule` | sampler: steps, threads, seed, fixed topology, moves and their frequencies |
| `output` | files, logging and diagnostics; no effect on the sampled chain |

The mapping of every option to its section and interface unit is the table `k_config_option_table` in
`core/run_config.cpp`; asking for a configuration checks that every registered option has a row and every row an
option.  The prerequisites in the notes are read from the bracketed prefix of each option's help text
(`[--v0-foo]`, `[pop-model == skygrid]`).

## Reproducing a run

`delphy ... --v0-write-config run.cfg --dry-run` followed by `delphy --v0-config run.cfg` builds the same run; with
a fixed seed the outputs are identical.  Without `--v0-seed` the seed is drawn at random, reported under
`[resolved.schedule]` and in a note; add `seed = N` to `[schedule]` to repeat the run.

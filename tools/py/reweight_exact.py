#!/usr/bin/env python3
"""Importance reweighting of a chain run without the exact coalescent correction to the exact Kingman posterior.

The chain samples the posterior with Delphy's cell coalescent prior.  With --v0-log-coal-exact-delta every row of
the .log file carries coalExactDelta = log P_exact - log P_cells of its state, so the weights w = exp(coalExactDelta)
turn expectations under the sampled posterior into expectations under the exact one: E_exact f = E[f w] / E[w].

Reported per quantity: unweighted and weighted mean, standard deviation and quantiles, and the difference of the
means in units of the unweighted standard deviation.  Overall: the importance-sampling efficiency
(sum w)^2 / (n sum w^2) and, if arviz is installed, the Pareto k of the weights.

The gate "the approximate posterior may be used as is" requires an efficiency above --min-efficiency and, for every
root age and clade age, a difference below --max-shift standard deviations.  Weighted estimates are not reliable
when the efficiency is low or Pareto k exceeds 0.7: rerun with --v0-exact-coalescent-correction or a finer grid
instead of using them.

Usage:
  reweight_exact.py --log chain1.log [--log chain2.log ...] [--clade-samples samples.tsv]
                    [--burn-in-fraction 0.2] [--out table.tsv] [--fail-on-gate]

--clade-samples is the table written by `delphy_clades --out-samples`; its chain numbers refer to the order of the
--log options (the order of the --trees options given to delphy_clades must be the same).  Its trees are matched to
log rows by state, so the .trees and .log intervals must share states.
"""
import argparse
import sys

import numpy as np

DELTA = "coalExactDelta"
SKIP = {"state", DELTA}


class Input_error(Exception):
    pass


def read_log(path):
    header, rows, corrected = None, [], False
    with open(path) as f:
        for line_number, line in enumerate(f, 1):
            if line.startswith("#"):
                corrected = corrected or "v0-exact-coalescent-correction" in line
                continue
            if not line.strip():
                continue
            fields = line.rstrip("\n").rstrip("\t").split("\t")
            if header is None:
                header = fields
                continue
            if len(fields) != len(header):
                break  # a partly written last line of a running chain
            try:
                rows.append([float(x) for x in fields])
            except ValueError:
                raise Input_error("%s line %d: not a number" % (path, line_number))
    if header is None or not rows:
        raise Input_error("%s holds no samples" % path)
    if corrected:
        raise Input_error("%s was run with --v0-exact-coalescent-correction: it already samples the exact posterior "
                          "and must not be reweighted" % path)
    if DELTA not in header:
        raise Input_error("%s has no %s column: run delphy with --v0-log-coal-exact-delta" % (path, DELTA))
    if "state" not in header:
        raise Input_error("%s has no state column" % path)
    return header, np.array(rows)


def read_clade_samples(path):
    """{(clade_id, chain): {state: age_years}}"""
    header, out = None, {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if header is None:
                header = {name: i for i, name in enumerate(fields)}
                for needed in ("clade_id", "chain", "state", "age_years"):
                    if needed not in header:
                        raise Input_error("%s has no %s column" % (path, needed))
                continue
            key = (fields[header["clade_id"]], int(fields[header["chain"]]))
            out.setdefault(key, {})[int(fields[header["state"]])] = float(fields[header["age_years"]])
    if not out:
        raise Input_error("%s holds no samples" % path)
    return out


def normalized_weights(delta):
    w = np.exp(delta - np.max(delta))
    return w / np.sum(w)


def efficiency(delta):
    w = normalized_weights(delta)
    return 1.0 / (len(w) * np.sum(w * w))


def quantiles(x, w, probs):
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    centres = np.cumsum(w) - 0.5 * w
    return np.interp(probs, centres, x)


def pareto_k(delta):
    try:
        import arviz
    except ImportError:
        return None
    if np.all(delta == delta[0]):
        return float("-inf")
    _, k = arviz.psislw(np.array(delta, dtype=float) - np.max(delta))
    return float(np.asarray(k))


def summarize(name, x, delta):
    n = len(x)
    uniform = np.full(n, 1.0 / n)
    w = normalized_weights(delta)
    mean, wmean = float(np.mean(x)), float(np.sum(w * x))
    sd = float(np.std(x))
    wsd = float(np.sqrt(np.sum(w * (x - wmean) ** 2)))
    q = quantiles(x, uniform, [0.025, 0.5, 0.975])
    wq = quantiles(x, w, [0.025, 0.5, 0.975])
    shift = 0.0 if wmean == mean else (wmean - mean) / sd if sd > 0 else float("inf")
    return {"quantity": name, "samples": n, "efficiency": efficiency(delta), "mean": mean, "weighted_mean": wmean,
            "sd": sd, "weighted_sd": wsd, "q025": q[0], "weighted_q025": wq[0], "median": q[1],
            "weighted_median": wq[1], "q975": q[2], "weighted_q975": wq[2], "shift_in_sd": shift}


def is_age(name):
    return name in ("rootHeight", "age(root)") or name.startswith("calAge(") or name.startswith("tmrca(")


def run(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", action="append", required=True)
    p.add_argument("--clade-samples")
    p.add_argument("--burn-in-fraction", type=float, default=0.2)
    p.add_argument("--out")
    p.add_argument("--min-efficiency", type=float, default=0.9)
    p.add_argument("--max-shift", type=float, default=0.1)
    p.add_argument("--fail-on-gate", action="store_true")
    args = p.parse_args(argv)
    if not 0.0 <= args.burn_in_fraction < 1.0:
        raise Input_error("--burn-in-fraction must be in [0, 1)")

    chains, header = [], None
    for path in args.log:
        h, rows = read_log(path)
        if header is None:
            header = h
        elif h != header:
            raise Input_error("%s and %s have different columns" % (args.log[0], path))
        state = rows[:, h.index("state")]
        keep = rows[state > args.burn_in_fraction * state[-1]]
        if len(keep) < 2:
            raise Input_error("%s has fewer than 2 samples after burn-in" % path)
        chains.append(keep)
    data = np.concatenate(chains)
    delta = data[:, header.index(DELTA)]
    if not np.all(np.isfinite(delta)):
        raise Input_error("%s holds non-finite values" % DELTA)

    results = []
    for i, name in enumerate(header):
        if name in SKIP or np.all(data[:, i] == data[0, i]):
            continue
        results.append(summarize(name, data[:, i], delta))

    if args.clade_samples:
        samples = read_clade_samples(args.clade_samples)
        rows_by_state = [{int(r[header.index("state")]): r[header.index(DELTA)] for r in chain} for chain in chains]
        for clade in sorted({c for c, _ in samples}):
            x, d = [], []
            for (c, chain), ages in samples.items():
                if c != clade:
                    continue
                if not 0 <= chain < len(chains):
                    raise Input_error("%s names chain %d but %d --log files were given" %
                                      (args.clade_samples, chain, len(chains)))
                for state, age in sorted(ages.items()):
                    if state in rows_by_state[chain]:
                        x.append(age)
                        d.append(rows_by_state[chain][state])
            if len(x) < 2:
                raise Input_error("fewer than 2 trees of clade %s share a state with the logs after burn-in" % clade)
            results.append(summarize("tmrca(%s)" % clade, np.array(x), np.array(d)))

    eff = efficiency(delta)
    k = pareto_k(delta)
    ages = [r for r in results if is_age(r["quantity"])]
    if not ages:
        raise Input_error("no root age or clade age to apply the gate to")
    worst = max(ages, key=lambda r: abs(r["shift_in_sd"]))
    worst_eff = min([eff] + [r["efficiency"] for r in ages])
    passed = worst_eff > args.min_efficiency and abs(worst["shift_in_sd"]) < args.max_shift

    columns = list(results[0].keys())
    lines = ["\t".join(columns)]
    for r in results:
        lines.append("\t".join(r[c] if c == "quantity" else "%.10g" % r[c] for c in columns))
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    else:
        print("\n".join(lines))
    print("chains %d, samples %d, %s: mean %.4g, sd %.4g" % (len(chains), len(delta), DELTA, np.mean(delta),
                                                             np.std(delta)))
    print("importance-sampling efficiency %.4f (per chain: %s)" %
          (eff, ", ".join("%.4f" % efficiency(c[:, header.index(DELTA)]) for c in chains)))
    print("Pareto k: %s" % ("not computed (arviz is not installed)" if k is None else "%.3f" % k))
    print("largest age shift: %s %+.4f sd" % (worst["quantity"], worst["shift_in_sd"]))
    print("GATE %s (efficiency > %g and every age shift below %g sd)" %
          ("PASS" if passed else "FAIL", args.min_efficiency, args.max_shift))
    return 0 if passed or not args.fail_on_gate else 3


def main():
    try:
        sys.exit(run(sys.argv[1:]))
    except (Input_error, OSError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

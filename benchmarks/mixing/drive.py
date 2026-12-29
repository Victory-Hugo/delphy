"""Isolated CLI contrasts for the two validation profiles. No production shell is sourced."""
import argparse
import concurrent.futures
import csv
import json
import math
import platform
import random
import shlex
import subprocess
import time
from pathlib import Path

from delphy_fitch import Alignment, fasta, require, sha, targets, trace

PROFILES = {
    "Y": ("chrY_1043.fasta", 1043, 66315, (1841399, 2539443, 2572713, 1865006),
          "8.333e-10", 200000, 50, 20, "0.03"),
    "MT": ("mtDNA_1000.fasta", 1000, 16554, (0, 0, 0, 0),
           "2.53e-8", 160000, 100, 12, "0.008"),
}


def matrix(key, follow):
    if key == "Y":
        return [(t, b, ".001", 1) for t in (1, 2) for b in ((32, 64) if follow else (0, 32))] + (
            [] if follow else [(2, 0, ".01", 1)])
    if follow:
        require(follow in (8, 16, 32), "pick the MT B to follow")
        return [(1, follow, ".001", e) for e in (4, 1)]
    return [(1, b, ".001", 4) for b in (8, 16, 32)] + [(1, 8, ".01", 4)]


def fixture(folder, key):
    folder.mkdir()
    rng = random.Random(1242)
    ref = "ACGT" * 256
    (folder / "reference.fasta").write_text(">Ref\n" + ref + "\n")
    with (folder / PROFILES[key][0]).open("x") as f:
        for i in range(16):
            row = list(ref)
            row[i] = rng.choice("ACGT".replace(row[i], ""))
            row[16 + i // 4] = "ACGT"[(i // 4 + 1) % 4]
            row[24 + i] = "N"
            f.write(f">tip{i}\n{''.join(row)}\n")
    (folder / "calibrations.cal").write_text(
        "version 1\n\ncalibration root\n  taxa all\n  age_units years_bp\n"
        "  age_reference_year 2020\n  distribution normal\n  mean 90000\n  stddev 12000\nend\n")


def command(key, inp, binary, path, n, length, counts, cfg, seed, batches, stride, flux):
    threads, b, wide, every = cfg
    name, _, _, _, mu, cutoff, grid, per_node, window = PROFILES[key]
    batch = per_node * (2 * n - 1)
    opts = dict.fromkeys(("human-mode skygrid-infer-prior-smoothness exact-coalescent-correction "
                          "allow-free-topology-calibration threshold-partition global-scale-move "
                          "skip-fixed-tip-moves report-timing batch-aligned-output global-scale-batch "
                          "global-scale-refit-skygrid").split())
    opts.update({
        "local-moves-per-node-per-global-move": per_node, "spr-wide-fraction": wide,
        "global-scale-moves-per-global-move": 8, "global-scale-window": window,
        "seed": seed, "in-fasta": inp / name, "human-reference-fasta": inp / "reference.fasta",
        "human-reference-standard": "custom", "human-expected-length": length,
        "human-uniform-sample-date": "2020-01-01", "calibration-file": inp / "calibrations.cal",
        "subst-model": "GTR+FO" if key == "Y" else "GTR", "init-mutation-rate": mu,
        "mu-prior-mean": mu, "mu-prior-stddev": mu, "pop-model": "skygrid", "skygrid-type": "staircase",
        "skygrid-cutoff": cutoff, "skygrid-num-parameters": grid,
        "skygrid-tau-prior-alpha": "0.001", "skygrid-tau-prior-beta": "0.001",
        "skygrid-low-pop-barrier-loc": 10, "coal-prior-fixed-t-step": 20,
        "threads": threads, "steps": batch * batches, "log-every": batch, "tree-every": batch * stride,
        "delphy-snapshot-every": 100000000 if key == "Y" else 1000000000,
        "out-delphy-file": path / "chain.dphy", "out-log-file": path / "chain.log",
        "out-trees-file": path / "chain.trees", "human-audit-report": path / "chain.audit.json"})
    if key == "Y":
        opts["human-max-missing-fraction"] = "0.20"
        opts["human-snp-only-constant-sites"] = ",".join(f"{k}={v}" for k, v in counts.items())
        opts["out-trees-digits"] = 9
    else:
        opts["site-rate-heterogeneity"] = None
        opts["substitution-moves-every"] = every
    if b:
        opts.update({"site-history-refreshes": b, "site-history-refresh-mode": "parallel",
                     "site-history-refresh-weights": "alignment-variable",
                     "site-history-refresh-uniform-fraction": "0.05" if key == "Y" else "0.25"})
    if flux:
        opts["report-mutation-flux"] = None
    args = [str(binary)]
    for k, v in opts.items():
        args.append("--v0-" + k)
        if v is not None:
            args.append(str(v))
    return args


def run_one(job):
    path, args, digest, steps = job
    path.mkdir()
    require(sha(args[0]) == digest, "binary changed")
    start = time.time()
    with (path / "stdout.txt").open("x") as stdout, (path / "stderr.txt").open("x") as stderr:
        code = subprocess.call(["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(path / "time.txt"),
                                *args], cwd=path, stdout=stdout, stderr=stderr)
    stop = time.time()
    (path / "exit.txt").write_text(f"exit {code}\n")
    (path / "times.json").write_text(json.dumps([start, stop]))
    require(code == 0, f"exit {code} in {path}")
    with (path / "chain.log").open() as stream:
        states = [int(line.split()[0]) for line in stream if line[0].isdigit()]
    require(states == list(range(0, steps + 1, int(args[args.index("--v0-log-every") + 1]))), "log grid")
    return stop - start


def analyze(root, manifest, aln, groups):
    for label in manifest["configs"]:
        group = root / label
        support = {}
        for seed in manifest["seeds"]:
            d = group / f"chain_s{seed}"
            aln.audit(d / "chain.audit.json")
            support[seed] = trace(d, d / "fitch.tsv", aln, groups, manifest["cutoff"])
            with (d / "fitch.tsv").open() as f:
                states = [int(r["state"]) for r in csv.DictReader(f, delimiter="\t")]
            require(states == list(range(0, manifest["steps"] + 1, manifest["tree_interval"])), "tree grid")
        with (group / "support.tsv").open("x") as f:
            print("taxaHex", "size", *support, sep="\t", file=f)
            for mask in sorted(set().union(*support.values())):
                print(hex(mask), mask.bit_count(), *(v[mask] for v in support.values()), sep="\t", file=f)
        print("validated", label, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--input", type=Path, help="omit for a generated smoke fixture")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--batches", type=int, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--flux", action="store_true")
    p.add_argument("--follow", type=int, choices=(8, 16, 32), help="MT selected B or Y 32 after evidence of benefit")
    p.add_argument("--only", help="run just this configuration name")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--source", required=True)
    a = p.parse_args()
    key = a.profile
    binary = a.binary.resolve(strict=True)
    require(sha(binary) == a.sha256, "wrong binary")
    version = subprocess.check_output([str(binary), "--version"], stderr=subprocess.STDOUT, text=True)
    require(len(a.source) == 40 and ("commit " + a.source[:7]) in version, "unexpected commit")
    require(0 < a.stride <= a.batches and a.batches % a.stride == 0 and a.jobs > 0, "check batch grid")
    require(len(set(a.seeds)) == len(a.seeds) and min(a.seeds) > 0, "unique positive seeds required")
    require(not a.follow or key != "Y" or a.follow == 32, "Y follow-up requires B32")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    name, n, length, bases, *_, per_node, window = PROFILES[key]
    if a.input:
        inp = a.input.resolve(strict=True)
    else:
        inp = root / "input"
        fixture(inp, key)
        n, length = 16, 1024
        if key == "Y":
            bases = (50000,) * 4
    counts = dict(zip("ACGT", bases))
    ref, = fasta(inp / "reference.fasta").values()
    aln = Alignment(fasta(inp / name), ref, counts)
    require((aln.n, aln.L) == (n, length), "unexpected input dimensions")
    groups = targets(inp / "calibrations.cal", aln)
    (root / "tips.json").write_text(json.dumps(aln.ids))
    batch = per_node * (2 * n - 1)
    steps = a.batches * batch
    manifest = dict(profile=key, synthetic=not a.input, source=a.source, version=version, binary=str(binary),
                    sha256=a.sha256, platform=platform.platform(), seeds=a.seeds, batch=batch, steps=steps,
                    tree_interval=batch * a.stride, cutoff=math.ceil(steps * 3 / 10), burn=0.30,
                    jobs=a.jobs, flux=a.flux, configs={}, inputs={str(inp / f): sha(inp / f)
                    for f in [name, "reference.fasta", "calibrations.cal"]},
                    targets={k: hex(v) for k, v in groups.items()}, variable=aln.variable,
                    constant=int(aln.constant.sum()), unseen=int(aln.unseen.sum()), appended=aln.appended,
                    missing=sum(v[0] for v in aln.qc.values()), differences=sum(v[1] for v in aln.qc.values()))
    commands = []
    for cfg in matrix(key, a.follow):
        label = "t%d_b%d_w%s_e%d" % cfg
        if a.only and label != a.only:
            continue
        manifest["configs"][label] = cfg
        group = root / label
        group.mkdir()
        jobs = []
        for seed in a.seeds:
            path = group / f"chain_s{seed}"
            args = command(key, inp, binary, path, n, length, counts, cfg, seed, a.batches, a.stride, a.flux)
            jobs.append((path, args, a.sha256, steps))
        commands.append(jobs)
    require(commands, "unknown configuration")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (root / "commands.sh").open("x") as f:
        print("#!/bin/bash\nset -eu\n# Audit trail. Use drive.py with a fresh output for a rerun.", file=f)
        for jobs in commands:
            for path, args, digest, _ in jobs:
                print("mkdir", shlex.quote(str(path)), file=f)
                print("echo", shlex.quote(digest + "  " + args[0]), "| sha256sum -c -", file=f)
                print(shlex.join(args), ">", shlex.quote(str(path / "stdout.txt")),
                      "2>", shlex.quote(str(path / "stderr.txt")), file=f)
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        for jobs in commands:
            print(jobs[0][0].parent, list(pool.map(run_one, jobs)), flush=True)
    analyze(root, manifest, aln, groups)


if __name__ == "__main__":
    main()

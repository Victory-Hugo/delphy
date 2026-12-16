"""Prove the historical merge using row contents, then use original states only."""
import argparse
import json
import re
from pathlib import Path

from delphy_fitch import Alignment, fasta, require, sha, targets, trace
from drive import PROFILES


def payload(path, tree):
    with path.open("rb") as f:
        for row in f:
            if tree and row.startswith(b"tree STATE_"):
                yield row.split(b" = ", 1)[1]
            if not tree and row[:1].isdigit():
                yield row.split(b"\t", 1)[1]


def verify(merged, raw):
    for suffix in ["log", "trees"]:
        tree = suffix == "trees"
        rows = payload(merged / ("combine-chain." + suffix), tree)
        total = 0
        for seed in range(101, 125):
            orig = list(payload(raw / f"final_s{seed}/chain.{suffix}", tree))
            for row in orig[len(orig) * 3 // 10:]:
                require(next(rows, None) == row, f"merge differs at {seed}, row {total}")
                total += 1
        require(next(rows, None) is None, "extra merged records")
        print("Matched", total, suffix)


def audit(key, inp, raw, out, partial):
    out.mkdir()
    name, n, length, bases, *_ = PROFILES[key]
    ref, = fasta(inp / "reference.fasta").values()
    aln = Alignment(fasta(inp / name), ref, dict(zip("ACGT", bases)))
    groups = targets(inp / "calibrations.cal", aln)
    require((aln.n, aln.L) == (n, length), "unexpected alignment")
    y = key == "Y"
    seeds = list(range(1, 8)) if y else [42, 7] if partial else list(range(101, 125))
    prefix = "chain_s" if y or partial else "final_s"
    sources = {}
    ends = []
    invocations = set()
    for seed in seeds:
        d = raw / f"{prefix}{seed}"
        with (d / "chain.log").open() as f:
            header = [next(f).strip() for _ in range(4)]
            states = [int(row.split()[0]) for row in f if row[0].isdigit()]
        require(header[2] == f"# Seed: {seed}" and header[3] == "# Parallelism: 1", "chain identity")
        command = header[1].replace("<DASH-DASH>", "--")
        invocations.add((header[0], re.sub(r"(v0-seed |chain_s|final_s)\d+", r"\1X", command)))
        require("--v0-threads 1 " in command and "--v0-spr-wide-fraction 0.001 " in command, "settings")
        require(states[0] == 0 and all(i < j for i, j in zip(states, states[1:])), "invalid log")
        ends.append(states[-1])
        if y or partial:
            require((d / "exit.txt").read_text().strip() == ("exit 0" if y else "exit 143"), "exit")
        if y:
            aln.audit(d / "chain.audit.json")
        else:
            with (d / "chain.trees").open() as f:
                next(f)
                require([next(f).strip() for _ in range(4)] == header, "tree vs log provenance")
            with (d / ("stderr.txt" if partial else "err")).open() as f:
                audit_line = "".join(next(f) for _ in range(4))
            require("7216e9badd0ed2fe" in audit_line and "0 masked, 0 not callable" in audit_line, "MT audit")
        sources[seed] = dict(end=states[-1], rows=len(states), header=header,
                             hashes={p.name: sha(p) for p in d.iterdir() if p.is_file()})
    require(len(invocations) == 1, "mixed run settings")
    cutoff = (min(ends) * 3 + 9) // 10
    (out / "manifest.json").write_text(json.dumps(dict(
        profile=key, raw=str(raw), seeds=seeds, cutoff=cutoff, common_end=min(ends), burn=.30,
        inputs={str(p): sha(p) for p in inp.iterdir() if p.is_file()}, sources=sources,
        targets={k: hex(v) for k, v in groups.items()}, variable=aln.variable,
        constant=int(aln.constant.sum()), unseen=int(aln.unseen.sum()), appended=aln.appended,
        missing=sum(v[0] for v in aln.qc.values()), differences=sum(v[1] for v in aln.qc.values())), indent=2))
    (out / "tips.json").write_text(json.dumps(aln.ids))
    print(key, seeds, cutoff, min(ends), max(ends), flush=True)
    if y:
        return
    support = {}
    for seed in seeds:
        support[seed] = trace(raw / f"{prefix}{seed}", out / f"s{seed}.tsv", aln, groups, cutoff, timed=True)
        print("validated", seed, flush=True)
    with (out / "support.tsv").open("x") as f:
        print("taxaHex", "size", *support, sep="\t", file=f)
        for mask in sorted(set().union(*support.values())):
            print(hex(mask), mask.bit_count(), *(v[mask] for v in support.values()), sep="\t", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=("Y", "MT", "partial", "verify"))
    p.add_argument("input", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    a = p.parse_args()
    if a.profile == "verify":
        verify(a.input, a.raw)
    else:
        audit("Y" if a.profile == "Y" else "MT", a.input, a.raw, a.out, a.profile == "partial")

"""Exact string joins and matched-state decomposition for the 3598-batch Y replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from delphy_fitch import require

SEEDS = list(range(1, 8))
LABEL = "t1_b0_w.001_e1"
CUT = 45010980
END = 150036600
STEP = 41700
TREE = 7 * STEP
COLS = ["numMuts", "S", "excess", "appendedEvents"]
OBS = ["numMuts", "clock.rate", "rootHeight", "treeLength", "calAge(NO)", "calAge(GT)"]


def raw(path):
    with path.open() as f:
        rows = csv.reader((x for x in f if not x.startswith("#")), delimiter="\t")
        header = next(rows)
        data = {}
        for row in rows:
            state = int(row[0])
            require(len(row) == len(header) and (not data or state > last), f"malformed row {state} in {path}")
            data[state] = row
            last = state
    return header, data


def compare(old, replay, dest):
    differences = []
    summary = []
    with (dest / "matched.tsv").open("x") as f:
        print("seed", "state", "equal", "fields", sep="\t", file=f)
        for seed in SEEDS:
            chain = f"chain_s{seed}"
            a, b = old / chain, replay / LABEL / chain
            for directory in (a, b):
                require((directory/"exit.txt").read_text().strip() == "exit 0", "bad exit")
            header, orig = raw(a / "chain.log")
            names, run = raw(b / "chain.log")
            require(header == names, "printed header mismatch")
            require(len(orig) == 1501 and max(orig) == END and list(run) == list(range(0, END+1, STEP)), "log grid")
            require(sum(s >= CUT for s in run) == 2519, "retained log grid")
            fields = sum(bool(x) for x in header)
            first, eq = None, 0
            for state, left in orig.items():
                right = run.get(state)
                if left == right:
                    eq += 1
                elif first is None:
                    first = state
                    key = next(i for i, x in enumerate(left) if right is None or x != right[i])
                    differences.append(dict(seed=seed, state=state, column=header[key],
                                            old=left[key], replay=right[key] if right else "ABSENT"))
                print(seed, state, int(left == right), fields, sep="\t", file=f)
            summary.append(dict(seed=seed, old=len(orig), replay=len(run), match=eq,
                                firstMismatch=first, end=max(run), fields=fields))
    write(dest, "identity", summary)
    write(dest, "mismatches", pd.DataFrame(differences, columns=["seed", "state", "column", "old", "replay"]))
    print("Matched", sum(r["match"] for r in summary), "of", 7*1501, "rows.", differences)


def write(dest, name, rows):
    pd.DataFrame(rows).to_csv(dest / (name + ".tsv"), sep="\t", index=False, mode="x")


def decomposition(x, tag):
    c = x[COLS[:3]].cov().to_numpy()
    residual = c[0, 0] - c[1, 1] - c[2, 2] - 2*c[1, 2]
    require(abs(residual) < 1e-8, "variance identity")
    return dict(scope=tag, n=len(x), varM=c[0, 0], varS=c[1, 1], varE=c[2, 2], twiceCov=2*c[1, 2], residual=residual)


def common_states(replay, grid, dest):
    traces, checks, decomp, logs, windows = [], [], [], [], []
    for seed in SEEDS:
        folder = replay / LABEL / f"chain_s{seed}"
        frame = pd.read_table(folder/"chain.log", comment="#", index_col="state")[OBS]
        logs.append(frame.loc[CUT:END].assign(seed=seed).reset_index())
        fitch = pd.read_table(folder/"fitch.tsv", index_col="state")
        ages = pd.read_table(grid/f"s{seed}"/"ages.tsv", index_col="state")
        require(list(ages.index) == list(fitch.index) == list(range(0, END+1, TREE)), "wrong tree grid")
        require((fitch.keep == (fitch.index >= CUT)).all() and sum(fitch.keep) == 360, "bad cutoff")
        require((ages.M == fitch.numMuts).all() and (fitch.numMuts == frame.loc[fitch.index, "numMuts"]).all(),
                "counts diverge")
        require((fitch.S + fitch.excess == fitch.numMuts).all() and (fitch.excess >= fitch.appendedEvents).all()
                and not fitch.constantEvents.any(), "bad excess")
        require(np.allclose(fitch.lengthFromTree, ages.treeLength, rtol=1e-12, atol=0), "length diverges")
        for cal in ("NO", "GT"):
            require((fitch["clade_"+cal] == 1).all(), "lost target")
            require((ages[cal+"Log"] == frame.loc[fitch.index, f"calAge({cal})"]).all(), "age log mismatch")
        checks.append(dict(seed=seed, trees=len(fitch), kept=sum(fitch.keep),
                           maxLengthRel=(ages.lengthError / ages.treeLength).abs().max(),
                           maxRootCalendarAbs=ages.rootCalendarError.abs().max(),
                           maxNOAbs=ages.NOMidError.abs().max(), maxGTAbs=ages.GTMidError.abs().max()))
        x = fitch.loc[CUT:END].join(frame.drop(columns="numMuts")).assign(seed=seed)
        traces.append(x.reset_index())
        decomp.append(decomposition(x, f"seed{seed}"))
        for j in range(6):
            part = x.iloc[60*j:60*(j+1)]
            windows.append(dict(seed=seed, block=j+1, first=min(part.index), last=max(part.index),
                                **part[COLS].mean().to_dict()))
    t, w = pd.concat(traces, ignore_index=True), pd.DataFrame(windows)
    means = t.groupby("seed")[COLS+OBS[1:]].mean()
    decomp.append(decomposition(means, "between_chain_means"))
    decomp.append(decomposition(t, "pooled"))
    diff = []
    for tag, count in (("all", 360), ("last_half", 180), ("last_third", 120),
                       ("last_sixth", 60), ("last_30", 30), ("last_10", 10)):
        sub = t.groupby("seed").tail(count)
        values = sub.groupby("seed")[COLS].mean()
        d = values.loc[6] - values.loc[4]
        diff.append(dict(window=tag, n=count, first=min(sub.state), last=max(sub.state), **d.to_dict()))
    for j in range(1, 7):
        b = w.loc[w.block == j].set_index("seed")
        diff.append(dict(window=f"block{j}", n=60, first=b["first"].min(), last=b["last"].max(),
                         **(b.loc[6, COLS] - b.loc[4, COLS]).to_dict()))
    write(dest, "validation", checks)
    write(dest, "tree_traces", t)
    write(dest, "batch_traces", pd.concat(logs, ignore_index=True))
    write(dest, "windows", w)
    write(dest, "decomposition", decomp)
    write(dest, "means", means.reset_index())
    write(dest, "six_minus_four", diff)
    print(means.to_string(), pd.DataFrame(diff).to_string(), sep="\n")


def topology(replay, grid, dest, manifest):
    support = pd.read_table(replay/LABEL/"support.tsv", dtype={'taxaHex': str}).set_index("taxaHex")
    names = json.loads((replay/"tips.json").read_text())
    constrained = set(manifest['targets'].values())
    masks = set()
    runs = {}
    for i in SEEDS:
        f = pd.read_table(grid/f"s{i}"/"branches.tsv", dtype={"mask": str, "seriesHex": str})
        require(f["mask"].is_unique, "duplicate clade")
        masks.update(f["mask"])
        runs[i] = dict(zip(f["mask"], (int(v, 16) for v in f.seriesHex)))
    require(masks == set(support.index), "support inventory mismatch")
    all_rows, selected, rf, stats = [], [], [], []
    freq = support[[str(i) for i in SEEDS]].to_numpy(dtype=np.int64)
    for i in SEEDS:
        for j in SEEDS:
            if j < i:
                continue
            a, b = freq[:, i-1], freq[:, j-1]
            den = 360 * (359 if i == j else 360)
            value = (a*(360-b) + b*(360-a)).sum() / den
            rf.append(dict(seedA=i, seedB=j, kind="within" if i == j else "between", RF=value))
    write(dest, "rf_pairs", rf)
    for mask, row in support.iterrows():
        if mask in constrained:
            continue
        bits = [runs[i].get(mask, 0) for i in SEEDS]
        require([v.bit_count() for v in bits] == [row[str(i)] for i in SEEDS], "support differs "+mask)
        for tag, n in (("retained", 360), ("last_third", 120)):
            if tag == "last_third" and sum(x.bit_count() for x in bits) < 252:
                continue
            series = [x >> (360-n) for x in bits]
            frequencies = [x.bit_count()/n for x in series]
            transitions = [((x ^ (x >> 1)) & ((1 << (n-1))-1)).bit_count() for x in series]
            all_rows.append(dict(mask=mask, size=int(row['size']), period=tag,
                                 meanFreq=np.mean(frequencies), gap=np.ptp(frequencies),
                                 s6minus4=frequencies[5]-frequencies[3],
                                 **{f"p{i}": frequencies[i-1] for i in SEEDS},
                                 **{f"changes{i}": transitions[i-1] for i in SEEDS}))
    table = pd.DataFrame(all_rows)
    full = table.loc[(table.period == "retained") & (table.meanFreq >= .10) & (table.meanFreq <= .90)]
    chosen = {}
    for size in (2, 10, 50):
        ok = full.loc[full["size"] >= size]
        stats.append(dict(minSize=size, candidates=len(ok), gapAtLeastHalf=(ok.gap >= .5).sum(),
                          maxGap=ok.gap.max(), maxAbsS6minus4=ok.s6minus4.abs().max()))
        if ok.empty:
            continue
        for metric in ("gap", "s6minus4"):
            top = ok.loc[ok[metric].abs().nlargest(2).index]
            for mask in top["mask"]:
                chosen.setdefault(mask, []).append(f"{metric} size>={size}")
    require(chosen, "no exploratory clades")
    for key, mask in enumerate(chosen, 1):
        for _, row in table.loc[table["mask"] == mask].iterrows():
            selected.append(dict(label=f"B{key}", selection=" / ".join(chosen[mask]), **row.to_dict()))
    write(dest, "unconstrained", table)
    write(dest, "selected", selected)
    write(dest, "branch_screen", stats)
    write(dest, "branch_members", [dict(label=f"B{k}", taxon=name) for k, mask in enumerate(chosen, 1)
                                  for i, name in enumerate(names) if (int(mask, 16) >> i) & 1])
    write(dest, "branch_traces", [dict(seed=i, state=(155+j)*TREE,
                                      **{f"B{k}": (runs[i].get(mask, 0) >> j) & 1
                                         for k, mask in enumerate(chosen, 1)})
                                  for i in SEEDS for j in range(360)])
    print(pd.DataFrame(rf).groupby("kind").RF.mean(), stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--logs-only", action="store_true")
    args = p.parse_args()
    m = json.loads((args.replay/"manifest.json").read_text())
    require((m["steps"], m["batch"], m["tree_interval"], m["cutoff"], m["jobs"]) == (END, STEP, TREE, CUT, 4)
            and not m["flux"] and m["configs"] == {LABEL: [1, 0, ".001", 1]} and m["seeds"] == SEEDS
            and m["sha256"] == "14f54bc503bb345bd9451085928ae1061c9e612e211e48ee1c813d33396148ff"
            and m["source"] == "2a2e037cc0c45c2d826257f7fe911965c59c121b", "unexpected replay")
    args.out.mkdir(parents=True, exist_ok=False)
    compare(args.old, args.replay, args.out)
    if not args.logs_only:
        common_states(args.replay, args.replay.parent/"grid", args.out)
        topology(args.replay, args.replay.parent/"grid", args.out, m)


if __name__ == "__main__":
    main()

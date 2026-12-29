"""Build common-state summaries. Keep descriptive and time-grid statistics distinct."""
import argparse
import json
import re
import subprocess
import warnings
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from delphy_fitch import require, sha


def metrics(frames, sample, tag, denom=None):
    seeds = list(frames)
    grid = frames[seeds[0]].index.to_numpy()
    require(all(np.array_equal(frame.index, grid) for frame in frames.values()), "unequal state grids")
    intervals = np.diff(grid)
    regular = len(set(intervals)) == 1
    allowed = regular or (sample == "trees" and np.ptp(intervals) / intervals.mean() < .001)
    for col in frames[seeds[0]]:
        x = np.stack([v[col].to_numpy(float) for v in frames.values()])
        require(np.isfinite(x).all(), "nonfinite " + col)
        data = dict(group=tag, stream=sample, variable=col, chains=len(x), n=len(grid),
                    first=grid[0], last=grid[-1], minStep=intervals.min(), maxStep=intervals.max(),
                    grid="regular" if regular else "index_only" if allowed else "irregular")
        for seed, row in zip(seeds, x):
            lag = np.nan
            if np.ptp(row[1:]) and np.ptp(row[:-1]):
                lag = np.corrcoef(row[:-1], row[1:])[0, 1]
            one = dict(data, seed=seed, mean=row.mean(), sd=row.std(ddof=1), lag1_record=lag,
                       change_record=(np.diff(row) != 0).mean())
            if allowed and np.ptp(row) and len(row) >= 4:
                one.update(bulk=az.ess(row, method="bulk"), tail=az.ess(row, method="tail"))
            chains.append(one)
        result = dict(data, mean=x.mean(), sd=x.std(ddof=1), minMean=x.mean(1).min(), maxMean=x.mean(1).max())
        if allowed and len(grid) >= 4 and len(x) > 1 and np.ptp(x):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result.update(rhat=az.rhat(x, method="rank"), zsplit=az.rhat(x, method="z_scale"),
                              folded=az.rhat(x, method="folded"), bulk=az.ess(x, method="bulk"),
                              tail=az.ess(x, method="tail"), mcse=np.asarray(az.mcse(x, method="mean")).item())
            if denom:
                result.update(bulkPerWallHour=result["bulk"] * 3600 / denom[0],
                              bulkPerCoreHour=result["bulk"] * 3600 / denom[1])
            check.append([tag, sample, col, len(x), *x.ravel()])
        pooled.append(result)


def variance(frame, tag, seed):
    cov = frame[["numMuts", "S", "excess"]].cov().to_numpy()
    error = cov[0, 0] - cov[1, 1] - cov[2, 2] - 2 * cov[1, 2]
    require(abs(error) < 1e-8, "variance identity")
    decomposition.append(dict(group=tag, seed=seed, n=len(frame), varM=cov[0, 0], varS=cov[1, 1],
                              varE=cov[2, 2], twiceCov=2 * cov[1, 2], error=error))


def read_log(path):
    frame = pd.read_table(path, comment="#", index_col="state")
    require(frame.index.is_unique and frame.index.is_monotonic_increasing, "invalid states")
    return frame[[k for k in frame if k in ("numMuts", "clock.rate", "rootHeight", "treeLength", "alpha")
                  or k.startswith("calAge(")]]


def summarize(tag, manifest, files, support=None, denom=None, historical=False):
    logs, trees = {}, {}
    for seed, (logfile, treefile) in files.items():
        log = read_log(logfile)
        end = manifest.get("common_end", log.index[-1])
        cut = manifest["cutoff"]
        logs[seed] = log.loc[cut:end]
        if treefile:
            tree = pd.read_table(treefile, index_col="state")
            paired = log.loc[tree.index]
            require(np.array_equal(paired.numMuts, tree.numMuts), "mutation mismatch")
            require(np.array_equal(tree.keep, (tree.index >= cut).astype(int)), "burn mismatch")
            require(np.allclose(tree.lengthFromTree, paired.treeLength, rtol=2e-5), "tree length mismatch")
            matched.append(dict(group=tag, seed=seed, matched=len(tree), retained=int(tree.keep.sum()),
                                maxRelativeLengthError=abs(tree.lengthFromTree / paired.treeLength - 1).max()))
            joint = tree.drop(columns=["keep", "lengthFromTree"]).join(paired.drop(columns="numMuts"))
            joint.to_csv(out / f"{tag}-{seed}.tsv", sep="\t")
            trees[seed] = joint.loc[cut:end].drop(columns="cladesLost")
            variance(trees[seed], tag, seed)
    metrics(logs, "log", tag, denom)
    if historical:
        states = logs[seed].index
        if manifest["profile"] == "Y":
            # Longest run at 12 batches (the closest integer to five nominal log intervals).
            diff = 12 * 41700
            present = set(states)
            runs = []
            for s in states:
                if s - diff not in present:
                    run = []
                    while s in present:
                        run.append(s)
                        s += diff
                    runs.append(run)
            grid = max(runs, key=len)
        else:
            grid = states[::6]  # six 499750-step log intervals are exactly 125 batches
        if len(grid) >= 4 and len(set(np.diff(grid))) == 1:
            metrics({k: f.loc[grid] for k, f in logs.items()}, "regularLog", tag)
    if not trees:
        return
    variance(pd.concat(trees.values()), tag, "pooled")
    metrics(trees, "trees", tag, denom)
    freq = pd.read_table(support, dtype={"taxaHex": str})
    values = freq.iloc[:, 2:].to_numpy() / len(trees[seed])
    require(values.max() <= 1, "support counts")
    # Compare all pairs of distinct trees within chains and between chains.
    # Each unshared rooted clade contributes one to the symmetric difference.
    draws, n = len(trees[seed]), len(trees)
    if n > 1:
        within = 2 * (values * (1 - values)).sum() * draws / ((draws - 1) * n)
        across = 2 * (values.sum(1) * (n - values.sum(1)) -
                      (values * (1 - values)).sum(1)).sum() / (n * (n - 1))
        topology.append(dict(group=tag, draws=draws, chains=n, withinRF=within, betweenRF=across,
                             betweenMinusWithin=across - within))
    spread = np.ptp(values, axis=1)
    sd = values.std(axis=1, ddof=1)
    for minimum in [2, 10, 50]:
        ok = (freq["size"] >= minimum) & (values.mean(1) >= .1)
        if not ok.any():
            continue
        idx = np.argmax(np.where(ok, spread, -1))
        branch.append(dict(group=tag, minSize=minimum, n=int(ok.sum()), meanSD=sd[ok].mean(),
                           maxGap=spread[idx], gapGEhalf=int((spread[ok] >= .5).sum()),
                           largestGapMask=freq.taxaHex.iloc[idx], size=freq["size"].iloc[idx],
                           frequencies=",".join(map(str, values[idx]))))


def resource(tag, path, seed, cfg):
    wall, user, system, rss = map(float, (path / "time.txt").read_text().split())
    start, stop = json.loads((path / "times.json").read_text())
    stderr = (path / "stderr.txt").read_text()
    def match(pattern, default=None):
        m = re.search(pattern, stderr)
        if not m:
            require(default is not None, "missing timing " + pattern)
            return default
        return float(m.group(1))
    record = dict(group=tag, seed=seed, threads=cfg[0], B=cfg[1], wide=cfg[2], substEvery=cfg[3],
                  start=start, stop=stop, wall=wall, cpu=user + system, rssKiB=rss,
                  treeBytes=(path / "chain.trees").stat().st_size,
                  loop=match(r"MCMC loop ([\d.]+) s"), refresh=match(r"whole-site history refresh\s+([\d.]+) s"),
                  draws=match(r"whole-site refreshes\s+(\d+)", 0),
                  selected=match(r"spr1\s+selected\s+(\d+)"), localAccepted=match(r"spr1\s+selected\s+\d+, accepted\s+(\d+)"),
                  sprSeconds=match(r"spr1\s+([\d.]+) s"), exactBatches=match(r"batches proposed\s+(\d+)"),
                  keptBatches=match(r"batches proposed\s+\d+, accepted\s+(\d+)"),
                  keptMChanges=match(r"mutation count kept\s+changed in (\d+)"),
                  localSprFlux=match(r"spr1\s+moves changing it\s+(\d+)", np.nan),
                  refreshFlux=match(r"site_refresh \(C3\)\s+steps changing it\s+(\d+)", np.nan))
    require((record["draws"] > 0) == bool(cfg[1]), "refresh mismatch")
    costs.append(record)
    return record


def runs(folder):
    m = json.loads((folder / "manifest.json").read_text())
    for label, cfg in m["configs"].items():
        tag = folder.name + "_" + label
        group = folder / label
        paths = {s: group / f"chain_s{s}" for s in m["seeds"]}
        usage = pd.DataFrame([resource(tag, d, s, cfg) for s, d in paths.items()])
        wall = usage.stop.max() - usage.start.min()
        cpu = usage.cpu.sum()
        budgets.append(dict(group=tag, chains=len(paths), wall=wall, cpu=cpu, coreHours=cpu/3600,
                            peakKiB=usage.rssKiB.max(), meanLoop=usage.loop.mean(), meanSPR=usage.sprSeconds.mean(),
                            meanRefresh=usage.refresh.mean(), localAccept=usage.localAccepted.sum()/usage.selected.sum(),
                            batchAccept=usage.keptBatches.sum()/usage.exactBatches.sum(), keptChanges=usage.keptMChanges.sum(),
                            treesMiB=usage.treeBytes.sum()/1048576))
        files = {s: (d / "chain.log", d / "fitch.tsv" if m["tree_interval"] < m["steps"] else None)
                 for s, d in paths.items()}
        summarize(tag, m, files, group / "support.tsv", (wall, cpu))


def original(folder, raw):
    m = json.loads((folder / "manifest.json").read_text())
    y = m["profile"] == "Y"
    prefix = "final_s" if folder.name == "originalMT" else "chain_s"
    files = {}
    for s in m["seeds"]:
        d = raw / f"{prefix}{s}"
        for key, digest in m["sources"][str(s)]["hashes"].items():
            require(sha(d / key) == digest, "historical input changed " + key)
        files[s] = d / "chain.log", None if y else folder / f"s{s}.tsv"
    summarize(folder.name, m, files, folder / "support.tsv", historical=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", nargs=2, action="append", type=Path, default=[])
    parser.add_argument("--runs", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    out = args.output
    out.mkdir()
    chains, pooled, decomposition, matched, costs, budgets, branch, check = ([] for _ in range(8))
    topology = []
    for source, raw in args.original:
        original(source, raw)
    for folder in args.runs:
        runs(folder)
    for name, rows in [("metrics", pooled), ("per_chain", chains), ("variance", decomposition),
                       ("matches", matched), ("resources", costs), ("budgets", budgets), ("clades", branch), ("rf", topology)]:
        if rows:
            pd.DataFrame(rows).to_csv(out / (name + ".tsv"), sep="\t", index=False, na_rep="NA")
    if check:
        with (out / "matrices.tsv").open("x") as f:
            for row in check:
                print(*row, sep="\t", file=f)
        subprocess.run(["Rscript", "--vanilla", str(Path(__file__).with_name("verify.R")), str(out)], check=True)

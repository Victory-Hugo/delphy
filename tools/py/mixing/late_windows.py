"""Separate time grids and distinguish appended from variable-site events in the Y replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_late import CUT, END, OBS, SEEDS, write
from delphy_fitch import require


def describe(grid, tag):
    rows = []
    for seed in SEEDS:
        x = grid[grid.seed == seed]
        intervals = np.diff(x.state)
        rows.append(dict(grid=tag, seed=seed, n=len(x), first=x.state.min(), last=x.state.max(),
                         minGap=intervals.min(), maxGap=intervals.max(),
                         **x[OBS].mean().to_dict()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tables", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    batch = pd.read_table(a.tables/"batch_traces.tsv")
    trees = pd.read_table(a.tables/"tree_traces.tsv")
    old = pd.concat([pd.read_table(a.old/f'chain_s{i}'/'chain.log', comment='#').assign(seed=i)
                     for i in SEEDS])
    old = old[old.state.between(CUT, END)]
    comparisons = []
    for grid, name, n in [(old, 'historical', 1051), (batch, 'batch', 2519), (trees, 'tree', 360)]:
        require(len(grid) == n*7, "grid length")
        comparisons.extend(describe(grid, name))
    write(a.out, "grids", comparisons)
    trees['variableE'] = trees.excess - trees.appendedEvents
    require(trees.variableE.min() >= 0, "negative variable-site excess")
    fields = ['numMuts', 'S', 'excess', 'variableE', 'appendedEvents']
    summaries, changes = [], []
    for seed, t in trees.groupby('seed'):
        for part, window in [('retained', t), ('last_third', t.tail(120)), ('last_sixth', t.tail(60))]:
            for k in fields:
                step = np.diff(window[k].to_numpy())
                summaries.append(dict(seed=seed, window=part, variable=k, n=len(window), mean=window[k].mean(),
                                      sd=window[k].std(ddof=1), minimum=window[k].min(), maximum=window[k].max(),
                                      distinct=window[k].nunique(), changes=np.count_nonzero(step),
                                      sumAbs=np.abs(step).sum(), net=step.sum()))
        for j in range(6):
            s = t.iloc[60*j:60*(j+1)]
            changes.append(dict(seed=seed, block=j+1, first=s.state.min(), last=s.state.max(),
                                **s[fields].mean().to_dict()))
    write(a.out, "changes", summaries)
    write(a.out, "blocks", changes)
    seed6 = trees.loc[trees.seed == 6].set_index('state')
    seed4 = trees.loc[trees.seed == 4].set_index('state')
    d = seed6[fields] - seed4[fields]
    require(len(d) == 360 and not d.isna().any().any(), 'missing tree')
    write(a.out, "six_minus_four_series", d.reset_index())
    stats = []
    for tail in [360, 180, 120, 60, 30, 10, 1]:
        for k in fields:
            x = d[k].tail(tail)
            stats.append(dict(n=tail, first=x.index.min(), variable=k, mean=x.mean(), median=x.median(),
                              positive=(x > 0).sum(), equal=(x == 0).sum(), negative=(x < 0).sum()))
    write(a.out, "six_minus_four_counts", stats)
    # Count transitions on adjacent saved trees, excluding the two required groups.
    selected = pd.read_table(a.tables/"selected.tsv")
    labels = pd.read_table(a.tables/"branch_traces.tsv")
    for r in selected.itertuples():
        for i in SEEDS:
            x = labels.loc[labels.seed == i, r.label].tail(360 if r.period == 'retained' else 120)
            require(abs(x.mean()-getattr(r, f'p{i}')) < 1e-12 and
                    np.count_nonzero(np.diff(x)) == getattr(r, f'changes{i}'), 'clade series mismatch')
    branches = pd.read_table(a.tables/"unconstrained.tsv")
    rows = []
    for size in (2, 10, 50):
        retained = branches.loc[(branches.period == 'retained') & branches.meanFreq.between(.1, .9)
                                & (branches['size'] >= size)]
        for period in ('retained', 'last_third'):
            x = branches.loc[(branches.period == period) & branches['mask'].isin(retained['mask'])]
            require(len(x) == len(retained), 'missing branch')
            count = x[[f'changes{i}' for i in SEEDS]].to_numpy()
            rows.append(dict(minSize=size, period=period, n=len(x), maxGap=x.gap.max(),
                             gapAtLeastHalf=(x.gap >= .5).sum(), maxAbsS6minus4=x.s6minus4.abs().max(),
                             noSwitchAnyChain=(count.sum(axis=1) == 0).sum(),
                             switchInEveryChain=(count.min(axis=1) > 0).sum(),
                             fixedOpposite6and4=(x.s6minus4.abs() == 1).sum()))
    write(a.out, 'clade_windows', rows)
    print('Checked', len(selected), 'clade series x 7 chains. Compared three state grids.')


if __name__ == '__main__':
    main()

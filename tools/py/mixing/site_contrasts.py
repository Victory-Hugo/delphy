"""Join the per-site sums to the diagnostic states, keeping appended coordinates separate."""
from pathlib import Path
import argparse

import pandas as pd
import numpy as np

from check_late import LABEL, SEEDS, COLS, write
from delphy_fitch import require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("remote_copy", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=False)
    frames, inventory = {}, []
    for i in SEEDS:
        folder = a.remote_copy / 'sites' / f's{i}'
        states = pd.read_table(folder/'states.tsv', index_col='state')
        ref = pd.read_table(a.remote_copy/'lateY'/LABEL/f'chain_s{i}'/'fitch.tsv', index_col='state')
        require(states.equals(ref.loc[ref.keep == 1, COLS]), f'Fitch comparison failed for seed {i}')
        sites = pd.read_table(folder/'sites.tsv', index_col='site')
        require(sites.index.is_unique and (sites.sumM >= sites.sumS).all(), 'site counts')
        require(sites.sumM.sum() == states.numMuts.sum() and sites.sumS.sum() == states.S.sum(), 'sums')
        frames[i] = pd.DataFrame({'M': sites.sumM, 'S': sites.sumS, 'E': sites.sumM-sites.sumS})
        inventory.append(dict(seed=i, verified=len(states), originalChangingS=(sites.changesS > 0).sum(),
                              originalChangingE=(sites.changesE > 0).sum(), anyE=(sites.nEpositive > 0).sum(),
                              persistentE=(sites.nEpositive == len(states)).sum(),
                              appendedSitesWithEvents=(sites.index > 66315).sum()))
    write(a.out, 'coverage', inventory)
    table = pd.concat(frames, axis=1).fillna(0).astype('int64').sort_index()
    x = pd.DataFrame(index=table.index)
    counts = []
    for label in 'MSE':
        values = table.xs(label, axis=1, level=1)
        delta = values[6] - values[4]
        x[label+'Gap'] = delta / 360
        x[label+'Range'] = (values.max(axis=1) - values.min(axis=1)) / 360
        for i in SEEDS:
            x[f'{label}{i}'] = values[i] / 360
        for set_name, mask in [('alignment', x.index <= 66315), ('appended', x.index > 66315)]:
            z = delta.loc[mask]
            counts.append(dict(component=label, sites=set_name, positive=int((z>0).sum()),
                               negative=int((z<0).sum()), positiveSum=z.clip(lower=0).sum()/360,
                               negativeSum=z.clip(upper=0).sum()/360, net=z.sum()/360,
                               fullPositive=int((z>=360).sum()), fullNegative=int((z<=-360).sum())))
    require(np.max(np.abs(x.MGap-x.SGap-x.EGap)) < 1e-12, 'per-site identity')
    write(a.out, 'attribution', counts)
    x['appended'] = x.index > 66315
    write(a.out, 'all_sites', x.reset_index())
    write(a.out, 'differences', x.loc[(x.SRange > 0) | (x.ERange > 0)].reset_index())
    for label in 'SE':
        top = x.loc[x[label+'Gap'].abs().nlargest(20).index]
        write(a.out, 'top_'+label, top.reset_index())
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == '__main__':
    main()

"""Link between-chain Fitch contrasts to the observed binary site splits in the Y replay."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from check_late import SEEDS, TREE, write
from delphy_fitch import fasta, require, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("remote", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument("alignment", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    m = json.loads((a.remote/'lateY/manifest.json').read_text())
    require(sha(a.alignment) in m['inputs'].values(), 'unrecognized alignment')
    names = json.loads((a.remote/'lateY/tips.json').read_text())
    data = fasta(a.alignment)
    require(set(names) == set(data), 'mismatched tips')
    a.out.mkdir(exist_ok=False)
    counts = pd.concat({i: pd.read_table(a.remote/f'sites/s{i}/sites.tsv', index_col='site')
                        .loc[:len(data[names[0]]), 'sumS'] for i in SEEDS}, axis=1)
    cols = counts.loc[counts.max(axis=1) != counts.min(axis=1)]
    observed = {}
    summary = []
    for site, row in cols.iterrows():
        bases = [chr(data[k][site-1]) for k in names]
        h = Counter(bases)
        alleles = sorted((x for x in h if x in 'ACGT'), key=lambda x: (h[x], x))
        require(len(alleles) == 2, 'binary site expected for this contrast')
        u, v = alleles
        x, y = [sum(1 << k for k, b in enumerate(bases) if b == z) for z in alleles]
        require(min(x.bit_count(), y.bit_count()) >= 2, 'terminal singleton')
        observed[site] = x, y
        summary.append(dict(site=site, minor=u, major=v, minorN=h[u], majorN=h[v],
                            missing=len(bases)-h[u]-h[v], s6minus4=(row[6]-row[4])/360))
    selected = pd.read_table(a.tables/'selected.tsv').query("period == 'retained'")
    keys = {int(row.mask, 16): row.label for row in selected.itertuples()}
    mask_ids = {}
    for x in keys:
        mask_ids[x] = keys[x]
    compatible, groups, series = [], [], []
    for i in SEEDS:
        rows = pd.read_table(a.remote/f'grid/s{i}/branches.tsv', dtype={'mask':str, 'seriesHex':str})
        runs = {int(k,16): int(v,16) for k, v in zip(rows['mask'], rows.seriesHex)}
        time_grid = {'seed':i, 'state':[(155+j)*TREE for j in range(360)]}
        for site, (x, y) in observed.items():
            hits = 0
            # With two observed states, S=1 iff a tree edge separates the two sets
            # after removing all missing tips. Both edge orientations are possible.
            for mask, bits in runs.items():
                present = mask & (x | y)
                if present != x and present != y:
                    continue
                if mask not in mask_ids:
                    mask_ids[mask] = 'C'+str(len(mask_ids)-len(keys)+1)
                hits |= bits
                groups.append(dict(seed=i, site=site, label=mask_ids[mask], size=mask.bit_count(),
                                   side='minor' if present == x else 'major', count=bits.bit_count()))
            lower = 720-hits.bit_count()
            score = int(counts.at[site,i])
            require(score >= lower, 'inconsistent Fitch lower bound')
            compatible.append(dict(seed=i, site=site, oneStepTrees=hits.bit_count(),
                                   changes=((hits^(hits>>1)) & ((1<<359)-1)).bit_count(),
                                   sumS=score, lowerBound=lower, extraBeyondTwo=score-lower))
            time_grid[str(site)] = [(hits>>j) & 1 for j in range(360)]
        series.append(pd.DataFrame(time_grid))
    write(a.out,'binary_columns', summary)
    write(a.out,'compatible_clades', groups)
    write(a.out,'compatibility', compatible)
    write(a.out,'one_step_series', pd.concat(series, ignore_index=True))
    write(a.out,'masks', [dict(label=v, mask=hex(k), size=k.bit_count()) for k,v in mask_ids.items()])
    print(len(cols), 'columns with differing mean S. Of these,',
          sum((cols[6] != cols[4])), 'differ for 6 vs 4.')
    s = pd.DataFrame(compatible)
    print('Sites that can need more than two steps:', sorted(s.loc[s.extraBeyondTwo>0,'site'].unique()))


if __name__ == '__main__':
    main()

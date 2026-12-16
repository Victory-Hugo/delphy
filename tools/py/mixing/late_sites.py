"""Independent per-column attribution on the retained Y tree grid."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np

from delphy_fitch import Alignment, BRANCH, fasta, nexus, require

SITES = re.compile(r"[ACGT](\d+)[ACGT],")


def columns(tree, table, aln):
    # Missing leaves allow all four bases. Branches are in Newick postorder.
    parts = []
    score = np.zeros(aln.L, dtype=np.int32)
    n = 0
    for m in BRANCH.finditer(tree):
        name = m[1]
        if name == ')':
            right, left = parts.pop(), parts.pop()
            common = right & left
            disjoint = common == 0
            score += disjoint
            parts.append(common | ((left | right) * disjoint))
        else:
            parts.append(aln.rows[table[name]])
            n += 1
        if m.end() == len(tree)-1:
            end = m.start()
    require(n == aln.n and len(parts) == 1, 'bad tree')
    idx = np.fromiter((int(x) for x in SITES.findall(tree, 0, end)), dtype=np.int32)
    require(idx.min() >= 1 and idx.max() <= aln.end, 'bad event index')
    extra = idx[idx > aln.L]
    events = np.bincount(idx[idx <= aln.L]-1, minlength=aln.L)
    require(np.all(events >= score) and np.all(score > 0), 'bad site scores')
    return events, score, Counter(map(int, extra))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("seed", type=int)
    args = p.parse_args()
    m = json.loads((args.replay/'manifest.json').read_text())
    require(m['cutoff'] == 45010980 and m['steps'] == 150036600, "grid")
    ref, = fasta(args.inputs/'reference.fasta').values()
    folder = args.replay/'t1_b0_w.001_e1'/f'chain_s{args.seed}'
    counts = json.loads((folder/'chain.audit.json').read_text())['constant_sites_appended']
    aln = Alignment(fasta(args.inputs/'chrY_1043.fasta'), ref, counts)
    aln.audit(folder/'chain.audit.json')
    with (folder/'chain.log').open() as f:
        log = {int(row['state']): int(row['numMuts']) for row in
               csv.DictReader((x for x in f if not x.startswith('#')), delimiter='\t')}
    args.out.mkdir(exist_ok=False)
    sums = np.zeros((5, aln.L), dtype=np.int64)
    extra_sum, extra_n = Counter(), Counter()
    kept = 0
    with (args.out/'states.tsv').open('x') as f:
        print("state", "numMuts", "S", "excess", "appendedEvents", sep="\t", file=f)
        for state, tree, table in nexus(folder/'chain.trees', aln):
            if state < m['cutoff']:
                continue
            ev, sc, ex = columns(tree, table, aln)
            total = int(ev.sum()) + sum(ex.values())
            require(total == log[state], f"M at {state}")
            print(state, total, int(sc.sum()), total-int(sc.sum()), sum(ex.values()), sep="\t", file=f)
            sums[0] += ev
            sums[1] += sc
            sums[2] += ev > sc
            if kept:
                sums[3] += sc != prev_s
                sums[4] += ev - sc != prev_e
            extra_sum.update(ex)
            extra_n.update(ex.keys())
            prev_s, prev_e = sc, ev - sc
            kept += 1
    require(kept == 360, 'retained count')
    with (args.out/'sites.tsv').open('x') as f:
        print("site", "sumM", "sumS", "nEpositive", "changesS", "changesE", sep="\t", file=f)
        for j in range(aln.L):
            print(j+1, *sums[:, j], sep="\t", file=f)
        for j, total in sorted(extra_sum.items()):
            print(j, total, 0, extra_n[j], 'NA', 'NA', sep="\t", file=f)
    print(args.seed, kept, int(sums[0].sum()), int(sums[1].sum()), sum(extra_sum.values()), len(extra_sum))


if __name__ == '__main__':
    main()

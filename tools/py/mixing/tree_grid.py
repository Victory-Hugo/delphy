"""Second pass on the seven replay trees. Check printed precision and retain each rooted clade series."""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

from delphy_fitch import BRANCH, nexus, require, targets


def radius(x, digits):
    return 0 if x == 0 else 0.5 * 10.0**(math.floor(math.log10(abs(x))) + 1 - digits) + abs(x)*2e-14


def calendar(height):
    """Delphy logs integral civil days, in proleptic Gregorian years relative to 2020."""
    def first(y):
        y -= 1
        return 365*y + y//4 - y//100 + y//400
    day = first(2020) + math.floor(-365*height)
    y = math.floor(day/365.2425) + 1
    while day < first(y):
        y -= 1
    while day >= first(y+1):
        y += 1
    return 2020 - y - (day-first(y))/(first(y+1)-first(y))


def check(tree, table, aln, groups, row):
    stack, clades, ages = [], set(), {}
    i = events = 0
    length = uncertainty = 0.
    while i < len(tree)-1:
        if tree[i] in "(,":
            stack.append(tree[i])
            i += 1
            continue
        m = BRANCH.match(tree, i)
        require(m, "unrecognized branch")
        label, raw, value = m.groups()
        i = m.end()
        if label == ')':
            b, comma, a, opening = (stack.pop() for _ in range(4))
            require(comma == "," and opening == "(" and not (a[0] & b[0]), "invalid bifurcation")
            mask = a[0] | b[0]
            lo, hi = max(a[1], b[1]), min(a[2], b[2])
            require(lo <= hi, f"tips incompatible with a shared age: {lo} > {hi}")
            for name, g in groups.items():
                if name not in ages and g & mask == g:
                    require(g == mask, "non-monophyletic target " + name)
                    ages[name] = (lo, hi)
            if i < len(tree)-1:
                clades.add(mask)
        else:
            mask = 1 << aln.index[table[label]]
            lo = hi = 0.
        d = float(value)
        err = radius(d, 9)
        if raw and i < len(tree)-1:
            events += (raw.count(',') + 1)//2
        length += d
        uncertainty += err
        stack.append((mask, lo + d - err, hi + d + err))
    require(len(stack) == 1 and stack[0][0] == (1 << aln.n)-1 and len(clades) == aln.n-2, "bad root")
    require(events == int(row["numMuts"]), "M does not match")
    logged = float(row["treeLength"])
    require(abs(length - logged) <= uncertainty + radius(logged, 6), "length mismatch")
    height = float(row["rootHeight"])
    require(calendar(lo) <= height + radius(height, 6) and calendar(hi) >= height - radius(height, 6),
            "calendar height mismatch")
    out = dict(state=row["state"], M=events, treeLength=length, lengthError=length-logged,
               rootCalendarError=calendar((lo+hi)/2)-height)
    for name in groups:
        low, high = ages[name]
        observed = float(row[f"calAge({name})"])
        require(low <= observed + .00005001 and high >= observed - .00005001, "age mismatch " + name)
        out.update({name+"Lower": low, name+"Upper": high, name+"Log": observed,
                    name+"MidError": (low+high)/2-observed})
    return out, clades


def main():
    p = argparse.ArgumentParser()
    p.add_argument('replay', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('calibrations', type=Path)
    p.add_argument('seed', type=int)
    args = p.parse_args()
    m = json.loads((args.replay/'manifest.json').read_text())
    ids = json.loads((args.replay/'tips.json').read_text())
    aln = SimpleNamespace(n=len(ids), ids=ids, index={k: i for i, k in enumerate(ids)})
    groups = targets(args.calibrations, aln)
    require(all(int(m['targets'][k], 16) == g for k, g in groups.items()) and
            set(groups) == {'GT', 'NO'}, "wrong calibration groups")
    require(args.calibrations.read_text().count('age_reference_year 2020') == 2, 'check reference year')
    folder = args.replay/'t1_b0_w.001_e1'/f'chain_s{args.seed}'
    require((folder/'exit.txt').read_text().strip() == 'exit 0', 'incomplete run')
    with (folder/'chain.log').open() as f:
        log = {int(row['state']): row for row in csv.DictReader((x for x in f if not x.startswith('#')), delimiter='\t')}
    present = {}
    kept = 0
    args.out.mkdir(exist_ok=False)
    with (args.out/'ages.tsv').open('x') as f:
        for j, (state, tree, table) in enumerate(nexus(folder/'chain.trees', aln)):
            require(state == 291900*j, 'bad grid')
            record, clades = check(tree, table, aln, groups, log[state])
            if not j:
                writer = csv.DictWriter(f, fieldnames=list(record), delimiter='\t')
                writer.writeheader()
            writer.writerow(record)
            if 45010980 <= state <= 150036600:
                bit = 1 << kept
                for g in clades:
                    present[g] = present.get(g, 0) | bit
                kept += 1
    require(j == 514 and kept == 360, 'wrong record count')
    with (args.out/'branches.tsv').open('x') as f:
        print('mask', 'size', 'count', 'changes', 'seriesHex', sep='\t', file=f)
        for g in sorted(present):
            series = present[g]
            changes = ((series ^ (series >> 1)) & ((1 << (kept-1))-1)).bit_count()
            print(hex(g), g.bit_count(), series.bit_count(), changes, hex(series), sep='\t', file=f)
    print(args.seed, j+1, kept, len(present))


if __name__ == '__main__':
    main()

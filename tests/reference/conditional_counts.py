"""Independent count PGFs for the four-tip GTR regression in kernel_balance_tests.cpp."""
import argparse
import csv
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import expm

COLUMNS = ("AAGG", "CNCC", "NNCG", "TTTT", "NNNN", "AAAA")
NU = (1, .6, .9, 3.5, .8, 1e-6)


def reference(tips, nu):
    pi = np.array([.12, .48, .25, .15])
    r = 1 + .2 * np.add.outer(np.arange(4), np.arange(4))
    off = .4 * nu * r * pi
    np.fill_diagonal(off, 0)
    q = off - np.diag(off.sum(axis=1))
    # z = 1 + h. The upper block diagonal of the exponential gives
    # Taylor coefficients in h, diagonal holding times are unchanged.
    block = np.kron(np.eye(5), q) + np.kron(np.eye(5, k=1), off)
    transitions = {t: expm(block*t)[:4].reshape(4, 5, 4).transpose(1, 0, 2) for t in (1, 2)}

    def edge(partial, duration):
        if partial is None:
            value = np.zeros((5, 4))
            value[0] = 1
            return value
        return np.array([sum(transitions[duration][i] @ partial[k-i] for i in range(k+1))
                         for k in range(5)])

    def merge(a, b, t, u):
        if a is None and b is None:
            return None
        left, right = edge(a, t), edge(b, u)
        return np.array([sum(left[i]*right[k-i] for i in range(k+1)) for k in range(5)])

    def leaf(x):
        if x == 'N':
            return None
        p = np.zeros((5, 4))
        p[0, 'ACGT'.index(x)] = 1
        return p

    a, b, c, d = map(leaf, tips)
    root = merge(merge(a, b, 1, 1), merge(c, d, 2, 2), 2, 1)
    if root is None:
        return 1., 0., 0., 0.
    z = root @ pi
    m, f2, f3, f4 = z[1:] / z[0] * [1, 2, 6, 24]
    var = f2 - m*m + m
    fourth = f4 + 6*f3 + 7*f2 + m - 4*m*(f3 + 3*f2 + m) + 6*m*m*(f2+m) - 3*m**4
    return z[0], m, var, fourth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ref = [reference(t, nu) for t, nu in zip(COLUMNS, NU)]
    with (args.out / "pgf.tsv").open('x') as f:
        print('site', 'tips', 'nu', 'Z1', 'mean', 'variance', 'fourthCentral', sep='\t', file=f)
        for l, row in enumerate(ref):
            print(l, COLUMNS[l], NU[l], *row, sep='\t', file=f)
    if args.trace is None:
        return
    with args.trace.open() as f:
        rows = list(csv.reader(f, delimiter='\t'))
    data = np.array(rows[1:], dtype=int)
    assert data.shape == (30000, 6*3+4)
    now, change, timed = [data[:, 4+i::3] for i in range(3)]
    assert np.array_equal(change.sum(axis=1), data[:, 2])
    assert np.array_equal(np.abs(change).sum(axis=1), data[:, 3])
    assert not (timed * change).any()
    for seed in (17, 37, 83):
        sel = data[:, 0] == seed
        assert np.array_equal(data[sel, 1], np.arange(10000))
        assert np.array_equal(np.diff(now[sel], axis=0), change[sel][1:])
    with (args.out / 'batch.tsv').open('x') as f:
        print('batches', 'netNonzero', 'anyCountChange', 'netZeroWithCancellation', 'sumAbs', 'net', sep='\t', file=f)
        print(len(data), (data[:, 2] != 0).sum(), (data[:, 3] > 0).sum(),
              ((data[:, 2] == 0) & (data[:, 3] > 0)).sum(), data[:, 3].sum(), data[:, 2].sum(), sep='\t', file=f)
    with (args.out / 'comparison.tsv').open('x') as f:
        print('seed', 'site', 'tips', 'n', 'mean', 'meanRef', 'mcseMean', 'variance', 'varRef', 'mcseVar',
              'meanZ', 'varZ', 'countChanges', 'sumAbs', 'net', 'timeOnly', sep='\t', file=f)
        for seed in (17, 37, 83, 0):
            mask = (data[:, 0] == seed) if seed else np.ones(len(data), dtype=bool)
            for l, (_, mean, var, m4) in enumerate(ref):
                x = now[mask, l]
                n = len(x)
                se, sv = sqrt(var/n), sqrt((m4 - (n-3)/(n-1)*var**2)/n)
                avg, v = x.mean(), x.var(ddof=1)
                delta = change[mask, l]
                z = [(avg-mean)/se, (v-var)/sv] if var > 1e-8 else ['NA', 'NA']
                print(seed or 'all', l, COLUMNS[l], n, avg, mean, se, v, var, sv, *z, (delta != 0).sum(),
                      np.abs(delta).sum(), delta.sum(), timed[mask, l].sum(), sep='\t', file=f)
                if var > 1e-8:
                    assert max(map(abs, z)) < 6
                else:
                    assert abs(avg-mean) <= 6*se and abs(v-var) <= 6*sv


if __name__ == '__main__':
    main()

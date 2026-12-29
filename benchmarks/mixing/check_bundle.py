"""Independent mathematical checks and native-tree regression fixtures."""
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from delphy_fitch import Alignment, score, trace


def four_edges():
    rng = np.random.default_rng(916)
    worst = relative = 0.
    for trial in range(496):
        q = rng.uniform(0.1, 1, (4, 4))
        q -= np.diag(q.sum(axis=1))
        t = 10 ** rng.uniform(-2, 0.5, 5)
        a, b, c, d, x = [expm(q * s) for s in t]
        u, s, v, w, h = rng.integers(4, size=5)
        old = sum(a[u, i] * b[i, s] * x[i, h] * c[v, j] * d[j, w]
                  for i, j in itertools.product(range(4), repeat=2))
        new = sum(a[u, i] * b[i, s] * c[v, j] * d[j, w] * x[j, h]
                  for i, j in itertools.product(range(4), repeat=2))
        zo = (a[u] * b[:, s] @ x[:, h]) * expm(q * (t[2] + t[3]))[v, w]
        zn = (c[v] * d[:, w] @ x[:, h]) * expm(q * (t[0] + t[1]))[u, s]
        r = zn / zo
        diff = abs(old * min(1, r) - new * min(1, 1 / r))
        worst, relative = max(worst, diff), max(relative, diff / min(old, new))
    assert worst < 1e-12 and relative < 1e-10
    print("496 four-edge cases", worst, relative)


def threshold(omit):
    m = np.array([1, 0, 3, 1, 2, 0])
    pi = np.arange(1., 7.) / 21
    rho = .63
    p = np.zeros((6, 6))
    for i in range(6):
        for b in range(m[i], m.max() + 1):
            mass = rho ** int(b - m[i]) * (1 if b == m.max() else 1 - rho)
            cells = [j for j in range(6) if max(m[min(i, j):max(i, j) + 1]) <= b]
            w = np.exp(-.6 * m)
            for j in cells:
                q = mass * w[j] / sum(w[cells])
                r = pi[j] / pi[i] * w[i] / w[j] * (1 if omit else rho ** int(m[i] - m[j]))
                p[i, j] += q * min(1, r)
                p[i, i] += q * (1 - min(1, r))
    flow = pi[:, None] * p
    assert np.max(abs(p.sum(axis=1) - 1)) < 1e-12
    return np.max(abs(pi @ p - pi)), np.max(abs(flow - flow.T))


def trees(work):
    a = Alignment({"a": b"AAN", "b": b"CAR", "c": b"AA-"}, b"AAA",
                  dict(A=1, C=0, G=0, T=0))
    table = dict(zip("123", a.ids))
    lines = ["Translate", "1 a,", "2 b,", "3 c", ";"]
    logs = ["state\tnumMuts"]
    for i in range(30):
        changes = ["A2G,0.1", "G2A,0.2"] * (i % 2) + ["A4T,0.3", "T4A,0.4"]
        tree = "((1:[&mutations={" + ",".join(changes) + "}]1,2:[&mutations={A1C,0.5}]1):1,3:2):[&mutations={T1A,0}]0;"
        r, _ = score(tree, table, a, {"ab": 3})
        assert r["rootDeltas"] == r["S"] == r["clade_ab"] == 1
        assert r["appendedEvents"] == 2 and r["constantEvents"] == 2 * (i % 2)
        assert r["numMuts"] == 1 + len(changes) and r["excess"] == len(changes)
        lines.append(f"tree STATE_{i * 5} = {tree}")
        logs.append(f"{i * 5}\t{1 + len(changes)}")
    (work / "chain.trees").write_text("\n".join(lines + ["End;"]))
    (work / "chain.log").write_text("\n".join(logs))
    assert trace(work, work / "trace.tsv", a, {}, 45)[3] == 21
    for bad in ["A1A", "A5C", "C2A", "A3C"]:
        try:
            score(tree.replace("A1C", bad), table, a, {})
        except ValueError:
            continue
        raise AssertionError(bad)
    (work / "chain.log").write_text("\n".join(logs[:-1] + ["145\t1"]))
    try:
        trace(work, work / "bad.tsv", a, {}, 45)
    except ValueError as e:
        assert "M mismatch" in str(e)
    else:
        raise AssertionError("accepted mismatched log")
    print("30 native trees, 4 invalid annotations, 1 log mismatch OK")


if __name__ == "__main__":
    if not __debug__ or sys.version_info < (3, 10):
        raise RuntimeError("Use Python >=3.10 without -O")
    four_edges()
    correct, negative = threshold(False), threshold(True)
    assert max(correct) < 1e-12 and min(negative) > 1e-4
    print("six positions, stationary and flow errors", correct, "negative", negative)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        trees(Path(tmp))

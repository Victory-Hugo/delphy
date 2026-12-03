#!/usr/bin/env python3
"""Checks of tools/py/reweight_exact.py against synthetic logs with known answers.
Usage: test_reweight_exact.py WORKDIR"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "..", "tools", "py", "reweight_exact.py")
WORK = sys.argv[1]
os.makedirs(WORK, exist_ok=True)
failures = 0


def write_log(name, state, columns, comment="# Invocation: delphy"):
    path = os.path.join(WORK, name)
    with open(path, "w") as f:
        f.write(comment + "\nstate\t" + "\t".join(columns) + "\t\n")
        for i, s in enumerate(state):
            f.write("%d\t" % s + "\t".join("%.17g" % columns[c][i] for c in columns) + "\t\n")
    return path


def call(*args):
    p = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def table(path):
    rows = [ln.rstrip("\n").split("\t") for ln in open(path)]
    return {r[0]: {h: float(v) for h, v in zip(rows[0][1:], r[1:])} for r in rows[1:]}


def check(name, ok, detail=""):
    global failures
    print("%s: %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))
    failures += 0 if ok else 1


out = os.path.join(WORK, "out.tsv")
state = np.arange(1, 101) * 10
x = np.linspace(1.0, 2.0, 100)

# Constant weights change nothing
log = write_log("const.log", state, {"rootHeight": x, "coalExactDelta": np.full(100, -123456.5)})
rc, so, se = call("--log", log, "--out", out, "--burn-in-fraction", "0", "--fail-on-gate")
r = table(out)["rootHeight"]
check("constant weights", rc == 0 and abs(r["weighted_mean"] - r["mean"]) < 1e-12 and abs(r["efficiency"] - 1) < 1e-12
      and "GATE PASS" in so, so + se)

# Two weights, by hand: rows at x = 1 have weight 1, rows at x = 3 weight 3, and a huge common offset
y = np.repeat([1.0, 3.0], 50)
log = write_log("two.log", state, {"rootHeight": y, "coalExactDelta": -4e4 + np.log(np.repeat([1.0, 3.0], 50))})
rc, so, se = call("--log", log, "--out", out, "--burn-in-fraction", "0", "--fail-on-gate")
r = table(out)["rootHeight"]
check("two-level weights", rc == 3 and abs(r["weighted_mean"] - 2.5) < 1e-9 and abs(r["efficiency"] - 0.8) < 1e-9
      and abs(r["shift_in_sd"] - 0.5) < 1e-9 and "GATE FAIL" in so, "%s %s %s" % (rc, r, se))

# An exponential tilt of a normal sample moves its mean by the tilt; two chains are pooled; burn-in drops rows
rng = np.random.default_rng(5)
paths = []
for i in range(2):
    z = rng.standard_normal(200000)
    z[:1000] = 1e6   # burn-in rows that would spoil the means
    paths.append(write_log("tilt%d.log" % i, np.arange(1, 200001), {"rootHeight": z, "coalExactDelta": 0.3 * z}))
rc, so, se = call("--log", paths[0], "--log", paths[1], "--out", out, "--burn-in-fraction", "0.01")
r = table(out)["rootHeight"]
check("tilted normal", rc == 0 and abs(r["weighted_mean"] - r["mean"] - 0.3) < 0.01 and abs(r["mean"]) < 0.01
      and abs(r["efficiency"] - np.exp(-0.09)) < 0.01 and r["samples"] == 2 * 198000, "%s %s" % (r, se))

# Clade ages are matched to log rows by state and chain
log = write_log("clade.log", state, {"rootHeight": x, "coalExactDelta": np.log(np.repeat([1.0, 3.0], 50))})
with open(os.path.join(WORK, "samples.tsv"), "w") as f:
    f.write("# note\nclade_id\tchain\tstate\tage_years\n")
    for i in (40, 60, 5000):
        f.write("A\t0\t%d\t%g\n" % (10 * (i + 1) if i < 100 else i * 10, 1.0 if i < 50 else 3.0))
rc, so, se = call("--log", log, "--clade-samples", os.path.join(WORK, "samples.tsv"), "--out", out,
                  "--burn-in-fraction", "0")
r = table(out)["tmrca(A)"]
check("clade ages by state", rc == 0 and r["samples"] == 2 and abs(r["weighted_mean"] - 2.5) < 1e-9, "%s %s" % (r, se))

# Refusals
log = write_log("corr.log", state, {"rootHeight": x, "coalExactDelta": x},
                comment="# Invocation: delphy <DASH-DASH>v0-exact-coalescent-correction")
rc, so, se = call("--log", log)
check("refuses a corrected chain", rc == 2 and "must not be reweighted" in se, se)
log = write_log("nodelta.log", state, {"rootHeight": x})
rc, so, se = call("--log", log)
check("refuses a log without the delta column", rc == 2 and "--v0-log-coal-exact-delta" in se, se)
rc, so, se = call("--log", os.path.join(WORK, "absent.log"))
check("missing file", rc == 2 and "ERROR" in se, se)

sys.exit(1 if failures else 0)

"""Read native Delphy binary trees. Check observations by reversing branch paths."""
import csv
import hashlib
import json
import math
import re
from collections import Counter

import numpy as np

BASE = dict(zip("ACGT", (1, 2, 4, 8)))
CODE = bytes([BASE.get(chr(i), 15 if chr(i) in "N?-.RYSWKMBDHV" else 0) for i in range(256)])
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
BRANCH = re.compile(r"(\d+|\)):(?:\[&mutations=\{([^}]+)\}\])?(" + NUMBER + ")")
EVENT = re.compile(r"([ACGT])([1-9]\d*)([ACGT]),(" + NUMBER + ")")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fasta(path):
    records = {}
    for item in path.read_bytes().split(b">"):
        if not item.strip():
            continue
        head, body = item.split(b"\n", 1)
        name = head.split()[0].decode()
        seq = b"".join(body.split()).upper()
        require(name not in records and seq and 0 not in seq.translate(CODE), "invalid FASTA " + name)
        records[name] = seq
    require(len(set(map(len, records.values()))) == 1, "unaligned or empty FASTA")
    return records


class Alignment:
    def __init__(self, samples, ref, counts):
        self.ids = list(samples)
        self.index = {name: i for i, name in enumerate(samples)}
        self.n = len(samples)
        self.L = len(ref)
        self.counts = counts
        self.appended = sum(counts.values())
        self.end = self.L + self.appended
        require(all(i in b"ACGT" for i in ref), "ambiguous reference")
        self.ref = ref
        self.rows = {}
        self.qc = {}
        obs = np.zeros(self.L, dtype=np.uint8)
        reference = np.frombuffer(ref.translate(CODE), np.uint8)
        for name, seq in samples.items():
            require(len(seq) == self.L, "length mismatch")
            row = np.frombuffer(seq.translate(CODE), np.uint8)
            require(row.min() > 0, "invalid sequence")
            self.rows[name] = row
            missing = row == 15
            obs |= np.where(missing, np.uint8(0), row)
            self.qc[name] = (int(missing.sum()), int(((row != reference) & ~missing).sum()))
        self.constant = (obs != 0) & ((obs & (obs - 1)) == 0)
        self.unseen = obs == 0
        self.variable = int((~(self.constant | self.unseen)).sum())

    def appended_base(self, site):
        for base in BASE:
            site -= self.counts[base]
            if site <= self.L:
                return BASE[base]
        raise ValueError("site outside appended range")

    def audit(self, path):
        a = json.loads(path.read_text())
        s = a["sites"]
        require(not (s["masked"] or s["not_callable"] or any(a["callable_declaration"].values())),
                "restore mask and callable data before analysis")
        require(a["constant_sites_appended"] == self.counts and
                s["variable"] == self.variable and s["never_observed"] == int(self.unseen.sum())
                and s["invariant_observed"] == int(self.constant.sum()) + self.appended, "site audit")
        r = a["reference"]
        h = 0xcbf29ce484222325
        for c in self.ref:
            h = ((h ^ c) * 0x100000001b3) & ((1 << 64) - 1)
        require(r["num_input_sites"] == self.L and r["num_sites"] == self.end and
                r["checksum_fnv1a64"] == f"{h:016x}", "reference audit")
        require(a["num_samples"] == self.n == len(a["samples"]) and
                {v["sample_id"]: (v["missing"], v["differences"]) for v in a["samples"]} == self.qc,
                "tip audit")
        require(all(v["t_min_days"] == v["t_max_days"] == 0 for v in a["samples"]), "unexpected dates")


def targets(path, aln):
    groups = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "calibration":
            label = fields[1]
            require(label not in groups, "duplicate calibration")
            groups[label] = 0
        if fields[0] == "taxa":
            for taxon in (aln.ids if fields[1:] == ["all"] else fields[1:]):
                bit = 1 << aln.index[taxon]
                require(not groups[label] & bit, "duplicate target member")
                groups[label] |= bit
    require(groups and all(groups.values()), "missing calibration targets")
    return groups


def nexus(path, aln, timed=False):
    table = {}
    reading = False
    last = -1
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line == "Translate":
                reading = True
            elif reading and line == ";":
                reading = False
                require(len(table) == aln.n and set(table.values()) == set(aln.ids), "taxon mismatch")
            elif reading:
                i, name = line.removesuffix(",").split(maxsplit=1)
                require(i not in table, "duplicate translation")
                table[i] = name.strip("'").replace("''", "'")
            elif line.startswith("tree "):
                header, tree = line.split(" = ", 1)
                state = int(header.removeprefix("tree STATE_"))
                require(state > last and tree.endswith(";"), "bad state or incomplete tree")
                last = state
                yield state, tree, table
    require(last >= 0 and (line == "End;" or (timed and line.startswith("tree ") and line.endswith(";"))), "empty or incomplete tree file")


def score(tree, table, aln, groups):
    # Only appended sites with an event need storage. All others have M = S = 0.
    extra = sorted({int(i) for i in re.findall(r"[ACGT](\d+)[ACGT]", tree) if int(i) > aln.L})
    coords = {site: j + aln.L for j, site in enumerate(extra)}
    extra_row = np.array([aln.appended_base(i) for i in extra], np.uint8)
    counts = np.zeros(aln.L + len(extra), np.int32)
    score_by_site = np.zeros(aln.L, np.int32)
    clades = set()
    stack = []
    length = 0.
    i = 0
    root_events = 0
    while i < len(tree) - 1:
        if tree[i] in "(,":
            stack.append(tree[i])
            i += 1
            continue
        m = BRANCH.match(tree, i)
        require(m, f"invalid branch at offset {i}")
        node, raw, dist = m.groups()
        i = m.end()
        root = i == len(tree) - 1
        d = float(dist)
        require(math.isfinite(d) and d >= 0 and (not root or d == 0), "invalid length")
        length += d
        if node == ")":
            right, comma, left, opening = (stack.pop() for _ in range(4))
            require(comma == "," and opening == "(", "expected binary tree")
            x, a, u = left
            y, b, v = right
            require(not x & y, "duplicate tip")
            mask = x | y
            clades.add(mask)
            fitch = a & b
            change = fitch == 0
            score_by_site += change
            fitch |= (a | b) * change
            # A separate pass at each merge checks that observed states agree
            # after reversing the two annotated paths. Missing leaves allow all bases.
            observed = u & v
            require(observed.min() > 0, "inconsistent child histories")
        else:
            name = table[node]
            mask = 1 << aln.index[name]
            fitch = aln.rows[name]
            observed = np.concatenate((fitch, extra_row))
        if raw:
            events = []
            j = 0
            while j < len(raw):
                hit = EVENT.match(raw, j)
                require(hit, "bad mutation annotation")
                before, site, after, t = hit.groups()
                site = int(site)
                require(before != after and site <= aln.end and math.isfinite(float(t)), "bad event")
                events.append((site - 1 if site <= aln.L else coords[site], BASE[before], BASE[after]))
                j = hit.end()
                if j < len(raw):
                    require(raw[j] == "," and j + 1 < len(raw), "bad mutation separator")
                    j += 1
            if root:
                root_events = len(events)
            else:
                for l, before, after in reversed(events):
                    require(observed[l] == after, f"inconsistent event at {l + 1}")
                    observed[l] = before
                    counts[l] += 1
        stack.append((mask, fitch, observed))
    require(tree.endswith(";") and len(stack) == 1 and mask == (1 << aln.n) - 1, "incomplete tree")
    require(np.all(counts[:aln.L] >= score_by_site), "M < S at a site")
    num = int(counts.sum())
    minimum = int(score_by_site.sum())
    result = dict(numMuts=num, S=minimum, excess=num - minimum, rootDeltas=root_events,
                  constantEvents=int(counts[:aln.L][aln.constant].sum()), lengthFromTree=length)
    if aln.appended:
        result["appendedEvents"] = int(counts[aln.L:].sum())
    result.update({"clade_" + k: int(v in clades) for k, v in groups.items()})
    clades.remove(mask)
    return result, clades


def trace(directory, out, aln, groups, cutoff, timed=False):
    log = {}
    with (directory / "chain.log").open() as f:
        for row in csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"):
            state = int(row["state"])
            require(not log or state > last, "invalid log order")
            log[state] = int(row["numMuts"])
            last = state
    freq = Counter()
    previous = None
    with out.open("x") as f:
        for state, tree, table in nexus(directory / "chain.trees", aln, timed):
            result, clades = score(tree, table, aln, groups)
            require(state in log and log[state] == result["numMuts"], f"{directory} M mismatch at {state}")
            keep = state >= cutoff
            result["cladesLost"] = "" if previous is None or not keep else len(previous - clades)
            if keep:
                freq.update(clades)
                previous = clades
            if f.tell() == 0:
                writer = csv.DictWriter(f, ["state", "keep", *result], delimiter="\t")
                writer.writeheader()
            writer.writerow(dict(state=state, keep=int(keep), **result))
    return freq

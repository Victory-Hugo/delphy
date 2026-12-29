#!/usr/bin/env python3
"""Check the model semantics of a BEAST X input file written by --v0-out-beast-xml.

The point of this checker is that a BEAST XML can be well formed, and can even run, while
describing a different model than the Delphy run it came from: the substitution model, the
operators and the node age calibrations all have to be read out of the file and compared with what
was asked for.  Comparing files by hash or by a schema check would not notice any of that.

Usage:
  check_beast_xml.py FILE --subst-model {hky,gtr} [options]

Options (each one is an assertion; the checker fails on the first one that does not hold):
  --subst-model {hky,gtr}     Which substitution model element the file must carry.
  --frequencies A,C,G,T       The stationary frequencies, compared to 1e-6 relative.
  --kappa VALUE               Value of the kappa parameter (hky only).
  --gtr-rates AC,AG,AT,CG,CT  Values of the five free exchangeabilities (gtr only).
  --estimate-exchangeabilities {yes,no}
  --estimate-frequencies {yes,no}
  --topology {fixed,free}     Fixed means: no topology-changing operator, a <newick> starting tree,
                              and operators that still move every node time.
  --calibration NAME:DIST:KEY=VALUE,...
                              One per calibration.  DIST is normal, lognormal or uniform.  Keys:
                              taxa (count), mean, stdev, mu, sigma, offset, lower, upper,
                              monophyly (yes/no).  Numbers are compared to 1e-6 relative.
  --no-calibrations           The file must carry no calibration statistic or prior at all.
  --clock-rate VALUE          Value of the strict clock rate parameter.
  --skygrid-grid-points N     Number of Skygrid grid points.

Exits 0 and prints nothing when every assertion holds.
"""

import argparse
import math
import sys
import xml.etree.ElementTree as ET

problems = []


def complain(message):
    problems.append(message)


def close(got, want, what, rel=1e-6):
    if got is None:
        complain(f"{what}: missing")
        return
    try:
        got_value = float(got)
    except ValueError:
        complain(f"{what}: {got!r} is not a number")
        return
    if not math.isclose(got_value, want, rel_tol=rel, abs_tol=1e-12):
        complain(f"{what}: got {got_value!r}, want {want!r}")


def parameter_value(root, parameter_id):
    """The value attribute of <parameter id="..."> wherever it is declared."""
    for p in root.iter("parameter"):
        if p.get("id") == parameter_id:
            return p.get("value")
    return None


def has_parameter(root, parameter_id):
    return any(p.get("id") == parameter_id for p in root.iter("parameter"))


def operators_on(root, tag, parameter_id):
    """Operators of `tag` that act on <parameter idref="parameter_id">."""
    found = []
    for ops in root.iter("operators"):
        for op in ops:
            if op.tag != tag:
                continue
            for child in op.iter("parameter"):
                if child.get("idref") == parameter_id:
                    found.append(op)
    return found


def prior_block(root):
    for prior in root.iter("prior"):
        if prior.get("id") == "prior":
            return prior
    return None


def priors_on_statistic(prior, tag, statistic_id):
    found = []
    if prior is None:
        return found
    for element in prior.iter(tag):
        for child in element:
            if child.tag == "statistic" and child.get("idref") == statistic_id:
                found.append(element)
    return found


def priors_on_parameter(prior, tag, parameter_id):
    found = []
    if prior is None:
        return found
    for element in prior.iter(tag):
        for child in element:
            if child.tag == "parameter" and child.get("idref") == parameter_id:
                found.append(element)
    return found


GTR_RATE_IDS = ["ac", "ag", "at", "cg", "ct"]


def check_subst_model(root, args):
    kind = args.subst_model
    wanted_element = "HKYModel" if kind == "hky" else "gtrModel"
    other_element = "gtrModel" if kind == "hky" else "HKYModel"

    models = [e for e in root.iter(wanted_element) if e.get("id") is not None]
    if len(models) != 1:
        complain(f"expected exactly one declared <{wanted_element}>, found {len(models)}")
    if any(e.get("id") is not None for e in root.iter(other_element)):
        complain(f"<{other_element}> is declared, but the run uses {kind}")

    # The site model must reference the model that was declared, not some other one.
    site_models = [e for e in root.iter("siteModel") if e.get("id") is not None]
    if len(site_models) != 1:
        complain(f"expected exactly one <siteModel>, found {len(site_models)}")
    else:
        referenced = [
            child.tag
            for parent in site_models[0].iter("substitutionModel")
            for child in parent
        ]
        if referenced != [wanted_element]:
            complain(f"the site model references {referenced}, want ['{wanted_element}']")

    if args.frequencies is not None:
        want = [float(x) for x in args.frequencies.split(",")]
        got = parameter_value(root, "frequencies")
        if got is None:
            complain("no <parameter id=\"frequencies\">")
        else:
            got_values = [float(x) for x in got.split()]
            if len(got_values) != 4:
                complain(f"frequencies: expected 4 values, got {got_values}")
            else:
                for letter, g, w in zip("ACGT", got_values, want):
                    close(g, w, f"frequency of {letter}")
                close(sum(got_values), 1.0, "sum of the frequencies", rel=1e-9)

    if kind == "hky":
        if args.kappa is not None:
            close(parameter_value(root, "kappa"), float(args.kappa), "kappa")
        for rate_id in GTR_RATE_IDS:
            if has_parameter(root, rate_id):
                complain(f"HKY model declares the GTR rate parameter {rate_id!r}")
    else:
        if args.gtr_rates is not None:
            want = [float(x) for x in args.gtr_rates.split(",")]
            for rate_id, w in zip(GTR_RATE_IDS, want):
                close(parameter_value(root, rate_id), w, f"exchangeability {rate_id}")
        if has_parameter(root, "kappa"):
            complain("GTR model declares a kappa parameter")
        # G-T carries the relative scale in both conventions, so it is not a parameter.
        if has_parameter(root, "gt"):
            complain("the G-T exchangeability is a parameter, but it must be held at one")


def check_estimation(root, args):
    prior = prior_block(root)
    sampled_ids = ["kappa"] if args.subst_model == "hky" else GTR_RATE_IDS

    if args.estimate_exchangeabilities is not None:
        want = args.estimate_exchangeabilities == "yes"
        for rate_id in sampled_ids:
            ops = operators_on(root, "scaleOperator", rate_id)
            if want and not ops:
                complain(f"{rate_id} is sampled by the run but has no operator")
            if not want and ops:
                complain(f"{rate_id} is held fixed by the run but has {len(ops)} operator(s)")
            prs = priors_on_parameter(prior, "logNormalPrior", rate_id)
            if want and not prs:
                complain(f"{rate_id} is sampled but has no log-normal prior")
            if not want and prs:
                complain(f"{rate_id} is held fixed but carries a prior")

    if args.estimate_frequencies is not None:
        want = args.estimate_frequencies == "yes"
        ops = operators_on(root, "deltaExchange", "frequencies")
        prs = priors_on_parameter(prior, "dirichletPrior", "frequencies")
        if want and not ops:
            complain("the frequencies are sampled but have no operator")
        if not want and ops:
            complain("the frequencies are held fixed but have an operator")
        if want and not prs:
            complain("the frequencies are sampled but have no Dirichlet prior")
        if not want and prs:
            complain("the frequencies are held fixed but carry a prior")


# Operators that change the rooted topology.  None of them may appear with a fixed topology.
TOPOLOGY_OPERATORS = [
    "subtreeLeap",
    "subtreeSlide",
    "subtreeJump",
    "narrowExchange",
    "wideExchange",
    "wilsonBalding",
    "fixedHeightSubtreePruneRegraft",
    "subtreePruneRegraft",
]


def check_topology(root, args):
    present = []
    for ops in root.iter("operators"):
        for op in ops:
            if op.tag in TOPOLOGY_OPERATORS:
                present.append(op.tag)

    starting_newick = [e for e in root.iter("newick") if e.get("id") == "startingTree"]
    simulated = [e for e in root.iter("coalescentSimulator") if e.get("id") == "startingTree"]

    if args.topology == "fixed":
        if present:
            complain(f"the topology is fixed but these operators change it: {sorted(set(present))}")
        if not starting_newick:
            complain("the topology is fixed but the starting tree is not an explicit <newick> tree")
        if simulated:
            complain("the topology is fixed but the starting tree is a random coalescent simulation")
        # The node times must still move, or the chain samples fewer parameters than Delphy does.
        if not operators_on(root, "scaleOperator", "treeModel.rootHeight"):
            complain("the topology is fixed but the root height has no operator")
        if not operators_on(root, "uniformOperator", "treeModel.internalNodeHeights"):
            complain("the topology is fixed but the internal node heights have no operator")
        if starting_newick:
            text = (starting_newick[0].text or "").strip()
            if not text.endswith(";"):
                complain("the <newick> starting tree is not terminated with ';'")
    else:
        if not present:
            complain("the topology is free but no operator changes it")
        if not simulated:
            complain("the topology is free but the starting tree is not a coalescent simulation")


def check_calibrations(root, args):
    prior = prior_block(root)
    statistics = {
        e.get("id"): e
        for e in root.iter("tmrcaStatistic")
        if (e.get("id") or "").startswith("calHeight(")
    }

    if args.no_calibrations:
        if statistics:
            complain(f"the run has no calibrations but the file declares {sorted(statistics)}")
        for tag in ("normalPrior", "uniformPrior"):
            if prior is not None and any(True for _ in prior.iter(tag)):
                complain(f"the run has no calibrations but the prior carries a <{tag}>")
        if any(e.get("id", "").startswith("monophyly(") for e in root.iter("monophylyStatistic")):
            complain("the run has no calibrations but the file constrains monophyly")
        return

    wanted_names = []
    for spec in args.calibration:
        name, dist, rest = spec.split(":", 2)
        wanted_names.append(name)
        fields = dict(
            item.split("=", 1) for item in rest.split(",") if item
        )
        statistic_id = f"calHeight({name})"
        element = statistics.get(statistic_id)
        if element is None:
            complain(f"calibration {name!r}: no <tmrcaStatistic id=\"{statistic_id}\">")
            continue

        # The statistic must be the height above the most recent sample, which is what the shifted
        # priors below are expressed on; `absolute="true"` would make it a calendar date instead.
        if element.get("absolute") != "false":
            complain(f"calibration {name!r}: the statistic is not absolute=\"false\"")

        # It must be taken over the calibration's own taxon set, and that set must be the sample set.
        referenced = [
            child.get("idref")
            for mrca in element.iter("mrca")
            for child in mrca
            if child.tag == "taxa"
        ]
        taxa_id = f"calibration({name})"
        if referenced != [taxa_id]:
            complain(f"calibration {name!r}: the statistic is taken over {referenced}, want [{taxa_id!r}]")
        else:
            blocks = [e for e in root.iter("taxa") if e.get("id") == taxa_id]
            if len(blocks) != 1:
                complain(f"calibration {name!r}: expected one <taxa id=\"{taxa_id}\">, found {len(blocks)}")
            elif "taxa" in fields:
                members = [c for c in blocks[0] if c.tag == "taxon"]
                if len(members) != int(fields["taxa"]):
                    complain(f"calibration {name!r}: the sample set has {len(members)} taxa, "
                             f"want {fields['taxa']}")
                if any(c.get("idref") is None for c in members):
                    complain(f"calibration {name!r}: a member of the sample set has no idref")

        if dist == "normal":
            got = priors_on_statistic(prior, "normalPrior", statistic_id)
            if len(got) != 1:
                complain(f"calibration {name!r}: expected one <normalPrior>, found {len(got)}")
            else:
                close(got[0].get("mean"), float(fields["mean"]), f"calibration {name!r} mean")
                close(got[0].get("stdev"), float(fields["stdev"]), f"calibration {name!r} stdev")
            if priors_on_statistic(prior, "logNormalPrior", statistic_id):
                complain(f"calibration {name!r}: a normal prior also carries a log-normal prior")
        elif dist == "lognormal":
            got = priors_on_statistic(prior, "logNormalPrior", statistic_id)
            if len(got) != 1:
                complain(f"calibration {name!r}: expected one <logNormalPrior>, found {len(got)}")
            else:
                close(got[0].get("mu"), float(fields["mu"]), f"calibration {name!r} mu")
                close(got[0].get("sigma"), float(fields["sigma"]), f"calibration {name!r} sigma")
                close(got[0].get("offset"), float(fields["offset"]), f"calibration {name!r} offset")
            if priors_on_statistic(prior, "normalPrior", statistic_id):
                complain(f"calibration {name!r}: a log-normal prior also carries a normal prior")
        elif dist == "uniform":
            if priors_on_statistic(prior, "normalPrior", statistic_id) or \
                    priors_on_statistic(prior, "logNormalPrior", statistic_id):
                complain(f"calibration {name!r}: a uniform prior also carries a shaped prior")
        else:
            complain(f"calibration {name!r}: unknown distribution {dist!r}")

        # Hard bounds, however they arise, are a uniformPrior on the same statistic.
        bounds = priors_on_statistic(prior, "uniformPrior", statistic_id)
        if "lower" in fields or "upper" in fields:
            if len(bounds) != 1:
                complain(f"calibration {name!r}: expected one <uniformPrior>, found {len(bounds)}")
            else:
                if "lower" in fields:
                    close(bounds[0].get("lower"), float(fields["lower"]),
                          f"calibration {name!r} lower bound")
                if "upper" in fields:
                    close(bounds[0].get("upper"), float(fields["upper"]),
                          f"calibration {name!r} upper bound")
        elif bounds:
            complain(f"calibration {name!r}: carries bounds {bounds[0].attrib} but none were expected")

        if "monophyly" in fields:
            monophyly_id = f"monophyly({name})"
            declared = [e for e in root.iter("monophylyStatistic") if e.get("id") == monophyly_id]
            enforced = [
                child.get("idref")
                for boolean in (prior.iter("booleanLikelihood") if prior is not None else [])
                for child in boolean
                if child.tag == "monophylyStatistic"
            ]
            if fields["monophyly"] == "yes":
                if len(declared) != 1:
                    complain(f"calibration {name!r}: monophyly is required but not declared")
                if monophyly_id not in enforced:
                    complain(f"calibration {name!r}: monophyly is declared but never enforced")
            else:
                if declared:
                    complain(f"calibration {name!r}: monophyly is not required but is constrained")

        # A calibrated age that is never logged cannot be compared with Delphy's own output.
        logged = [
            child.get("idref")
            for log in root.iter("log")
            if log.get("id") == "fileLog"
            for child in log
            if child.tag == "tmrcaStatistic"
        ]
        if statistic_id not in logged:
            complain(f"calibration {name!r}: the age statistic is not in the trace log")

    extra = sorted(set(statistics) - {f"calHeight({n})" for n in wanted_names})
    if extra:
        complain(f"the file declares calibration statistics that the run does not have: {extra}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--subst-model", choices=["hky", "gtr"], required=True)
    parser.add_argument("--frequencies")
    parser.add_argument("--kappa")
    parser.add_argument("--gtr-rates")
    parser.add_argument("--estimate-exchangeabilities", choices=["yes", "no"])
    parser.add_argument("--estimate-frequencies", choices=["yes", "no"])
    parser.add_argument("--topology", choices=["fixed", "free"])
    parser.add_argument("--calibration", action="append", default=[])
    parser.add_argument("--no-calibrations", action="store_true")
    parser.add_argument("--clock-rate")
    parser.add_argument("--skygrid-grid-points", type=int)
    args = parser.parse_args()

    try:
        root = ET.parse(args.file).getroot()
    except ET.ParseError as e:
        print(f"FAIL: {args.file} is not well-formed XML: {e}")
        return 1
    if root.tag != "beast":
        print(f"FAIL: {args.file} has root element {root.tag!r}, want 'beast'")
        return 1

    check_subst_model(root, args)
    check_estimation(root, args)
    if args.topology:
        check_topology(root, args)
    if args.calibration or args.no_calibrations:
        check_calibrations(root, args)
    if args.clock_rate is not None:
        close(parameter_value(root, "clock.rate"), float(args.clock_rate), "clock rate")
    if args.skygrid_grid_points is not None:
        close(parameter_value(root, "skygrid.numGridPoints"), float(args.skygrid_grid_points),
              "Skygrid grid points", rel=1e-9)

    if problems:
        for problem in problems:
            print(f"  {args.file}: {problem}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

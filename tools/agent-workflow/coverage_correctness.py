#!/usr/bin/env python3
"""K4 row correctness per lane, derived (ADR-0151 section 8): "X of Y rows are correct on B".

K4 is not run.  A row is correct on lane B when
  C2  the row is IMPLEMENTED on B (the declared join, coverage_join.join_rows),
  K1  its native op is correct (op-level tests over the descriptor dtypes),
  K2  the row's reference interpretation equals its native op (the catalog report's REFERENCE_CELL lines), and
  K3  every primitive of the row's closure on B is correct on B (the coverage ledger's `primitives` entry).

K1 has no tally yet (ADR-0151 section 8, "Where the current tools sit"), so no row is stated as correct: the strongest
statement is PROVEN_PENDING_K1 (C2, K2 and K3 hold).  A row is REFUTED on B when K2 failed for it or a primitive of its
closure is a DEFECT on B; otherwise it is OPEN, with what is missing named (K2 undecided, K3 primitives without
evidence).  Rows that are not IMPLEMENTED on B (C2) are outside B's K4 denominator.

Inputs are stated in the output with their paths and times; nothing is read from a census.

  coverage_correctness.py [--catalog-report PATH] [--primitives-report PATH] [--json OUT]

--catalog-report: a KernelSpec catalog report holding REFERENCE_CELL lines (default: the row-parity baseline of
  nd4j-native, ~/.dl4j/rowparity-baseline/nd4j-native/catalog-report.txt).
--primitives-report: the JSON report of a `coverage_ledger.py primitives` entry (default: the report that
  .kompile/coverage/latest-primitives.md names).
"""
import argparse
import collections
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

DEFAULT_CATALOG = os.path.expanduser("~/.dl4j/rowparity-baseline/nd4j-native/catalog-report.txt")
LATEST_PRIMITIVES_MD = os.path.join(REPO, ".kompile", "coverage", "latest-primitives.md")

# REFERENCE_CELL <row> <dtype> <variant> <mode> <verdict> kind=<RowProgramKind> [detail]
# (KernelSpecCatalogConsistencyTest's REFERENCE_CELL pattern)
REFERENCE_CELL = re.compile(r"^REFERENCE_CELL (\S+) (\S+) (\S+) (\S+) (\S+) kind=(\S+)(?: (.*))?$")
# verdicts that are a failure of the row's reference interpretation against its native op (the catalog test's hard
# failures: wrong bits, a lane that threw, a broken output contract, two modes that disagree)
K2_FAILED = ("MISMATCH", "LANE_THREW", "CONTRACT_VIOLATION", "MODE_DIVERGENCE")

PROVEN = "PROVEN_PENDING_K1"
REFUTED = "REFUTED"
OPEN = "OPEN"


def read_k2(path):
    """{row: {"state": EQUIVALENT | NOT_EQUIVALENT | UNDECIDED, "verdicts": Counter}} from the REFERENCE_CELL lines.
    EQUIVALENT: every cell MATCH.  NOT_EQUIVALENT: a cell failed (K2_FAILED).  UNDECIDED: no failure, but a cell was
    not compared (a decline, NO_PROGRAM, SAMPLE_INVALID, a native throw)."""
    per_row = collections.defaultdict(collections.Counter)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("REFERENCE_CELL "):
                continue
            m = REFERENCE_CELL.match(line.rstrip("\n"))
            if not m:
                raise ValueError("%s: malformed REFERENCE_CELL line: %s" % (path, line.strip()))
            per_row[m.group(1)][m.group(5)] += 1
    out = {}
    for row, verdicts in per_row.items():
        if any(v.startswith(K2_FAILED) for v in verdicts):
            state = "NOT_EQUIVALENT"
        elif set(verdicts) == {"MATCH"}:
            state = "EQUIVALENT"
        else:
            state = "UNDECIDED"
        out[row] = {"state": state, "verdicts": verdicts}
    return out


def default_primitives_report():
    """The JSON report path latest-primitives.md names on its `Report` lineage line."""
    with open(LATEST_PRIMITIVES_MD, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^Report `([^`]+)`", line)
            if m:
                return m.group(1)
    raise ValueError("%s names no Report" % LATEST_PRIMITIVES_MD)


def read_k3(path):
    """({lane: {"EXPR:name" | "TENSOR:name": state}}, report) from a primitives report; names and lanes lower-cased."""
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    if report.get("kind") != "primitives":
        raise ValueError("%s is a %r report, not a primitives report" % (path, report.get("kind")))
    out = collections.defaultdict(dict)
    for prim, lanes in (report.get("rows") or {}).items():
        family, _, name = prim.partition(":")
        for lane, cell in lanes.items():
            out[lane.lower()]["%s:%s" % (family.upper(), name.lower())] = cell["state"]
    return out, report


def join_c2(repo):
    """{chip: (rf, models, rows, facts path)} of the declared join, loaded exactly as coverage_matrix.join_section loads
    it for KERNELSPEC_COVERAGE.md (the prepared delegation half and the engine map included: a platform helper makes a
    lane row CONDITIONAL on its build), so K4's C2 denominator is the matrix's I column."""
    import coverage_join as join
    import coverage_matrix as cm
    specs = join.facts_specs(argparse.Namespace(row_facts=None), repo)
    facts = join.load_facts(specs, join.LiveExprNames(repo))
    data, errors, _universe = join.load_lane_data(repo, None)
    engine_map = join.read_engine_map(repo)
    delegation, _line = cm._prepared_delegation(join, repo, cm.live_delegation, with_profiles=True)
    out = {}
    for chip in sorted(facts):
        rf, path = facts[chip]
        models, _errs = join.models_for_chip(data, errors, chip)
        out[chip] = (rf, models, join.join_rows(rf, models, delegation, None, engine_map), path)
    return out


def derive(repo, k2, k3):
    import coverage_join as join
    result = {}
    for chip, (rf, models, rows, path) in join_c2(repo).items():
        lanes = {}
        for engine, model in models.items():
            lane_k3 = k3.get(engine.lower(), {})
            counts = collections.Counter()
            open_why = collections.Counter()
            refuted = []
            proven = []
            unmapped = set()
            for name, entry in rows.items():
                if entry["lanes"][engine]["verdict"] != join.IMPLEMENTED:
                    continue
                counts["C2"] += 1
                rec = rf.rows[name]
                needs = sorted("%s:%s" % (kind, prim.lower()) for kind, prim in join.row_needs(rec, model, None))
                states = dict((p, lane_k3.get(p)) for p in needs)
                for p, s in states.items():
                    if s is None and lane_k3:
                        unmapped.add(p)
                k2_state = (k2.get(name) or {}).get("state", "NO_REFERENCE_CELLS")
                defects = [p for p, s in states.items() if s == "DEFECT"]
                if k2_state == "NOT_EQUIVALENT" or defects:
                    counts[REFUTED] += 1
                    refuted.append({"row": name, "k2": k2_state, "k3Defects": defects})
                    continue
                untested = [p for p, s in states.items() if s != "CONFIRMED"]
                if k2_state == "EQUIVALENT" and not untested:
                    counts[PROVEN] += 1
                    proven.append(name)
                    if not needs:
                        # an empty closure (the join's emptyClosure): no primitive to be correct, K3 holds vacuously
                        counts["provenEmptyClosure"] += 1
                    continue
                counts[OPEN] += 1
                if k2_state != "EQUIVALENT":
                    open_why["K2 " + k2_state] += 1
                if untested:
                    open_why["K3 primitive without CONFIRMED evidence"] += 1
            lanes[engine] = {"counts": dict(counts), "openBecause": dict(open_why), "refuted": refuted,
                             "proven": proven, "k3Lane": bool(lane_k3), "primitivesNotInK3": sorted(unmapped)}
        result[chip] = {"factsFile": os.path.relpath(path, repo), "lanes": lanes}
    return result


def render(result, k2_path, k2, k3_path, k3_report):
    k2_states = collections.Counter(v["state"] for v in k2.values())
    out = ["# K4 row correctness per lane (derived, ADR-0151 section 8)", "",
           "K1 (native op correctness) has no tally, so no row is stated correct: `%s` = C2, K2 and K3 hold." % PROVEN,
           "",
           "- K2 source: `%s` (modified %s): %d rows; %s." % (
               k2_path, time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(k2_path))), len(k2),
               ", ".join("%s %d" % kv for kv in sorted(k2_states.items()))),
           "- K3 source: `%s` (recorded %s, tag `%s`): lanes with evidence: %s." % (
               k3_path, k3_report.get("recorded_at"), k3_report.get("tag"),
               ", ".join(k3_report.get("lanes") or []) or "none"), ""]
    for chip, data in sorted(result.items()):
        out += ["## chip `%s` (%s)" % (chip, data["factsFile"]), "",
                "| lane | C2 rows | %s (empty closure) | %s | %s | open because |" % (PROVEN, REFUTED, OPEN),
                "|---|---|---|---|---|---|"]
        for engine, lane in sorted(data["lanes"].items()):
            c = lane["counts"]
            why = "; ".join("%s: %d" % kv for kv in sorted(lane["openBecause"].items())) or "-"
            out.append("| `%s` | %d | %d (%d) | %d | %d | %s |" % (
                engine, c.get("C2", 0), c.get(PROVEN, 0), c.get("provenEmptyClosure", 0), c.get(REFUTED, 0),
                c.get(OPEN, 0), why))
        out.append("")
        for engine, lane in sorted(data["lanes"].items()):
            if lane["refuted"]:
                out.append("- `%s` refuted: %s" % (engine, ", ".join(
                    "%s (K2 %s%s)" % (r["row"], r["k2"], "; K3 DEFECT " + ",".join(r["k3Defects"]) if r["k3Defects"] else "")
                    for r in lane["refuted"])))
            if lane["primitivesNotInK3"]:
                out.append("- `%s` closure primitives the K3 report has no row for: %s" % (
                    engine, ", ".join(lane["primitivesNotInK3"])))
        out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--catalog-report", default=DEFAULT_CATALOG)
    ap.add_argument("--primitives-report")
    ap.add_argument("--json")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args(argv)
    k3_path = args.primitives_report or default_primitives_report()
    k2 = read_k2(args.catalog_report)
    k3, k3_report = read_k3(k3_path)
    result = derive(args.repo, k2, k3)
    print(render(result, args.catalog_report, k2, k3_path, k3_report))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

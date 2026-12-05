#!/usr/bin/env python3
"""Aggregate per-lane COVERAGE verdicts from a kernelSpecCatalogReport log.

Usage: python3 tools/agent-workflow/coverage_summary.py <log path> [<log path> ...]
   [--expect-lane NAME ...] [--distinct-rows] [--json]

Prints distinct row/dtype cells by verdict and decline cause. Empty reports,
conflicting cells and absent --expect-lane values fail. --distinct-rows retains
the legacy overlapping row view. Admission is never execution evidence.

Verdict classes (single canonical grammar, shared with coverage_ledger.py; the admitted
set is coverage_tables.ADMIT, the one definition every reader imports):
  - admitted (the lane itself covers the cell): CENTRAL_TYPED_ADMISSION and its
    original spelling EMIT (ADR-0184 section 6);
  - SUPPLY: the lane runs the row's native op as a native region -- never
    admitted, counted in its own SUPPLY column;
  - NATIVE_DEFERRED: a native slot handoff the lane owns, not a compiled body --
    never admitted, counted in its own NATDEF column;
  - DEVICE_BUILD_UNVERIFIED: the device build was never verified, so nothing is
    claimed -- counted in its own UNVERIFIED bucket, never as admitted and
    never folded into DECLINE;
  - DECLINE: explicit refusal with a cause/reason.
--json emits {cells, lanes:[{lane, admitted, admit, emit, supply, natdef,
unverified, decline, total, causes:{cause:count}, kinds:{kind:count}}]};
`admitted` counts the cells whose verdict is in coverage_tables.ADMIT (admit +
emit); totals per lane always satisfy admit+emit+supply+natdef+unverified+decline
== total (nothing silently dropped from the denominator). `kinds` groups DECLINE's own `causes`
into the ADR-0141 Phase 2 taxonomy (EMISSION_DEFECT/NOT_IMPLEMENTED/
DTYPE_NARROWED/LANE_LIMIT/OTHER; see decline_kind, the one authority for the
mapping) and excludes DEVICE_BUILD_UNVERIFIED (its own column already).
"""
import argparse
import collections
import json as _json
from pathlib import Path
import re
import sys

import coverage_tables

# Every verdict a COVERAGE cell can carry. The ones a lane covers are coverage_tables.ADMIT; SUPPLY,
# NATIVE_DEFERRED, DECLINE and DEVICE_BUILD_UNVERIFIED are never admitted (an unverified device build
# is evidence of nothing).
VERDICTS = ("CENTRAL_TYPED_ADMISSION", "EMIT", "SUPPLY", "NATIVE_DEFERRED",
            "DECLINE", "DEVICE_BUILD_UNVERIFIED")
# A real producer state (KernelLaneCoverage.cpp formatKernelLaneCoverageReport):
# the device build was never verified, so the cell carries its own verdict and a
# cause/reason exactly like DECLINE does. Canonical, not a legacy exception.
UNVERIFIED_VERDICT = "DEVICE_BUILD_UNVERIFIED"

VERDICT_RE = re.compile(
    r"COVERAGE (\S+) (\S+) (\S+) (" + "|".join(VERDICTS) + r")(?: (\S+)(?: (.*))?)?")

# ADR-0141 Phase 2 decline taxonomy. This is the one authority for the mapping
# (the census itself reports causes, never kinds): it dispatches on the
# already-structured `cause` token the COVERAGE line carries, never on the
# lane's free-form reason text. Anything not matched here is "OTHER".
DECLINE_KIND_PREFIXES = (
    ("EMISSION_DEFECT:", "EMISSION_DEFECT"),
    ("TOKEN_MISSING:", "NOT_IMPLEMENTED"),
    ("TEMPLATE:CONVOLUTION:UNSCHEDULED_EXPANSION:", "NOT_IMPLEMENTED"),
    ("CENTRAL_COMPUTE_TYPE:", "DTYPE_NARROWED"),
    ("DTYPE_DOMAIN:", "DTYPE_NARROWED"),
    ("TOKEN_DTYPE:", "DTYPE_NARROWED"),
    ("TEMPLATE:CONVOLUTION:DTYPE:", "DTYPE_NARROWED"),
    ("LANE_TABLE:STORAGE_", "DTYPE_NARROWED"),
    ("DEVICE_LIMIT:", "LANE_LIMIT"),
    ("LIBRARY_LIMIT:", "LANE_LIMIT"),
    ("TOKEN_REJECTED:", "LANE_LIMIT"),
    ("NATIVE_SLOT:", "LANE_LIMIT"),
    ("LANE_CARRIED_REGION:", "LANE_LIMIT"),
    ("LANE_MAPPING:", "LANE_LIMIT"),
)
DECLINE_KIND_EXACT = {"CENTRAL_NO_PROGRAM": "NOT_IMPLEMENTED"}
# The program-template tokens (TEMPLATE:<CATEGORY>:<TOKEN>) that name a facility
# the lane's interface does not give. The other tokens (POSITION_PROGRAM,
# PLATFORM_HELPER_ORDER, WORKSPACE_MATMUL_ORDER, FLOAT_KEY_ORDER) state a fact of
# native's reference or of the shared program that no lane reproduces: not a lane
# gap, so they stay OTHER.
LANE_FACILITY_TOKENS = frozenset((
    "WHOLE_SPACE_STAGES", "INDEX_BRIDGE", "INPUT_WRITE", "SCAN_MERGED_AXES", "DATA_DEPENDENT_EXTENT",
    "COUPLED_STATE"))


def decline_kind(cause):
    if cause in DECLINE_KIND_EXACT:
        return DECLINE_KIND_EXACT[cause]
    if cause.startswith("TEMPLATE:") and cause.rsplit(":", 1)[-1] in LANE_FACILITY_TOKENS:
        return "LANE_LIMIT"
    for prefix, kind in DECLINE_KIND_PREFIXES:
        if cause.startswith(prefix):
            return kind
    return "OTHER"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--distinct-rows", action="store_true", help="legacy view; buckets may overlap across dtypes")
    parser.add_argument("--expect-lane", action="append", default=[])
    parser.add_argument("--json", action="store_true", help="emit the aggregated lanes/cells as JSON on stdout")
    args = parser.parse_args(argv)
    cells = {}
    try:
        for path in args.logs:
            matched = 0
            for line in Path(path).read_text().splitlines():
                if not line.startswith("COVERAGE "):
                    continue
                m = VERDICT_RE.fullmatch(line)
                if not m:
                    raise ValueError(f"malformed COVERAGE line in {path}: {line}")
                lane, row, dtype, verdict, cause = m.group(1, 2, 3, 4, 5)
                key = (lane, row, dtype)
                value = (verdict, cause or "")
                if key in cells and cells[key] != value:
                    raise ValueError(f"conflicting coverage evidence for {key}; do not merge incompatible snapshots")
                cells[key] = value
                matched += 1
            if not matched:
                raise ValueError(f"no COVERAGE records in {path}")
        missing = set(args.expect_lane) - {key[0] for key in cells}
        if missing:
            raise ValueError(f"missing required lanes: {sorted(missing)}")
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    rows = collections.defaultdict(lambda: collections.defaultdict(set))
    causes = collections.defaultdict(lambda: collections.defaultdict(set))
    kinds = collections.defaultdict(lambda: collections.defaultdict(set))
    for (lane, row, dtype), (verdict, cause) in cells.items():
        identity = row if args.distinct_rows else (row, dtype)
        rows[lane][verdict].add(identity)
        if verdict in ("DECLINE", UNVERIFIED_VERDICT):
            causes[lane][cause or "UNSPECIFIED"].add(identity)
            # The decline-kind taxonomy is defined over DECLINE's structured
            # cause tokens (EMISSION_DEFECT/NOT_IMPLEMENTED/DTYPE_NARROWED/
            # LANE_LIMIT/OTHER); UNVERIFIED_VERDICT carries no such cause
            # family (its own cause is always DEVICE_BUILD_UNVERIFIED:<row>,
            # already its own column), so it is excluded here.
            if verdict == "DECLINE":
                kinds[lane][decline_kind(cause or "")].add(identity)
    # DEVICE_BUILD_UNVERIFIED keeps its own bucket and column: it must never be
    # counted as admission and never disappear into DECLINE. Sum over all six
    # buckets equals the cell total per lane (fail-closed denominator).
    def lane_row(lane):
        r = rows[lane]
        return {
            "lane": lane,
            "admitted": len(set().union(*(r.get(verdict, ()) for verdict in coverage_tables.ADMIT))),
            "admit": len(r.get("CENTRAL_TYPED_ADMISSION", ())),
            "emit": len(r.get("EMIT", ())),
            "supply": len(r.get("SUPPLY", ())),
            "natdef": len(r.get("NATIVE_DEFERRED", ())),
            "unverified": len(r.get(UNVERIFIED_VERDICT, ())),
            "decline": len(r.get("DECLINE", ())),
            "causes": {cause: len(ids) for cause, ids in causes[lane].items()},
            "kinds": {kind: len(ids) for kind, ids in kinds[lane].items()},
        }

    lanes = [lane_row(lane) for lane in sorted(rows)]
    for lane in lanes:
        lane["total"] = sum(lane[key] for key in ("admit", "emit", "supply", "natdef", "unverified", "decline"))
    if args.json:
        print(_json.dumps({"cells": {"|".join(key): list(value) for key, value in sorted(cells.items())},
                           "lanes": lanes}))
        return 0
    unit = "distinct rows; verdict buckets may overlap" if args.distinct_rows else "distinct row/dtype cells"
    print(f"{'lane':<14} {'ADMIT':>6} {'EMIT':>5} {'SUPPLY':>7} {'NATDEF':>7} {'UNVERIFIED':>10} {'DECLINE':>8}   "
          f"({unit}; admission, NOT execution; admitted = ADMIT + EMIT, SUPPLY and NATDEF are native "
          "handoffs and never admitted; UNVERIFIED = device build never verified, "
          "not admitted and not declined — persistent history: coverage_ledger.py show)")
    for lane in lanes:
        print(f"{lane['lane']:<14} {len(rows[lane['lane']].get('CENTRAL_TYPED_ADMISSION', ())):>6} "
              f"{lane['emit']:>5} {lane['supply']:>7} {lane['natdef']:>7} "
              f"{lane['unverified']:>10} {lane['decline']:>8}")
        ranked = sorted(((cause, count) for cause, count in lane["causes"].items()),
                        key=lambda pair: (-pair[1], pair[0]))
        if ranked:
            print(f"{lane['lane']} top decline causes: " + ", ".join(f"{c}({n})" for c, n in ranked[:6]))
        ranked_kinds = sorted(((kind, count) for kind, count in lane["kinds"].items()),
                              key=lambda pair: (-pair[1], pair[0]))
        if ranked_kinds:
            print(f"{lane['lane']} decline kinds: " + ", ".join(f"{k}({n})" for k, n in ranked_kinds))
    return 0


if __name__ == "__main__":
    sys.exit(main())

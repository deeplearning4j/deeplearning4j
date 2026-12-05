#!/usr/bin/env python3
"""Eager vendor-delegation (Layer A) coverage, folded into op_coverage.py's cell/status model.

op_coverage.py's existing cells measure Layer B: compiled graph-backend lanes (triton, vulkan,
cpu_mlir, onednn_graph, ...) registered via COVERAGE_LANES/COVERAGE_LANE_KIND. This module adds
Layer A: eager samediff::Engine PlatformHelper vendor delegation (ADR-0159/ADR-0163) -- oneDNN,
ARM Compute Library (acl), Apple Accelerate, Apple MPS, cuDNN, cuSOLVER, MIOpen -- as first-class
(artifact, lane=<vendor engine>, identity, dtype) cells in the SAME model, so a per-backend
renderer built from `model["cells"]` picks vendors up automatically, with no vendor-specific code.

Evidence sources (never printf/ad hoc; same ABI KernelLaneCoverage.cpp has always exported):
  - COVERAGE_DELEGATION_EAGER <vendor> <code> <row> <DERIVED|HAND_WRITTEN>: per-row census,
    the mapping *kind* for a row this vendor's eager mapping table names at all.
  - COVERAGE_DELEGATION_EAGER_DTYPE <vendor> <code> <row> <dtype>: per-dtype admission -- the
    vendor's mapping table actually resolves this (row, dtype), independent of whether it was
    ever exercised at runtime.
  - COVERAGE_DELEGATION_EAGER_ROUTES <vendor> derived=<n> hand_written=<m>: per-vendor aggregate.
  - COVERAGE_DELEGATION_DECLINE <vendor> <code> <op> count=<n> <reason>: runtime evidence, the
    latest admission decline of a derived helper (DerivedDelegationHelper.h delegationLastDeclines).
op_coverage.py's parse_report_text parses these four line kinds (new, additive dict keys:
"delegationEager", "delegationEagerDtype", "delegationEagerRoutes", "delegationDecline") out of
the SAME raw census report text already carried by every census-*.json; no new census input is
required. DelegationCatalogParityTest's own per-case receipts (PASS/FAIL/ABORT, already loaded by
op_coverage.py's --test-results via TestResultRecorderExtension JSONL) supply the runtime half.

Per (artifact, vendor, row/identity, dtype), build_delegation_cells resolves one of seven states,
reusing op_coverage.py's STATUS_ORDER vocabulary (EXECUTED_PASS, EXECUTED_FAIL, ADMITTED_UNTESTED,
DECLINED already exist there) plus three Layer-A-specific ones op_coverage.py must append to
STATUS_ORDER/GRID_SYMBOL/ADMITTED_STATUSES (see op_coverage.py's module docstring on the hook):
  - NOT_RUNNABLE: the vendor engine has ZERO COVERAGE_DELEGATION_EAGER/_DTYPE/_DECLINE records
    anywhere in this artifact's own census -- its library was never compiled into this artifact
    at all (ACL on x86, Accelerate/MPS off-macOS, cuDNN/MIOpen off-GPU). Distinct from DECLINED,
    which means the vendor WAS compiled in and considered this exact row.
  - UNMAPPED: the vendor engine IS compiled into this artifact (seen elsewhere in its census) but
    neither COVERAGE_DELEGATION_EAGER, COVERAGE_DELEGATION_EAGER_DTYPE nor COVERAGE_DELEGATION_DECLINE
    names this particular row for it at all.
  - DECLINED: the vendor's mapping table names this row (an EAGER or DECLINE record exists) but
    admitted zero dtypes for it.
  - ADMITTED_UNTESTED: a dtype is admitted (EAGER_DTYPE) but no DelegationCatalogParityTest case
    touched it yet.
  - ADMISSION_CONTRADICTION: the census admits this (row, dtype) but DelegationCatalogParityTest's
    own helperRan assumeTrue aborted it ("helper did not actually run with the engine enabled (not
    exercised)") -- the ONLY abort reason that is vendor-specific (see ABORT_DECLINED_RE). This is
    never silently folded into DECLINED: a census admission that the live helper contradicts is a
    real defect in the census/dispatch contract, worth its own ERROR finding
    (DELEGATION_ADMISSION_CONTRADICTION), distinct from a row the vendor never claimed at all.
  - EXECUTED_FAIL / EXECUTED_PASS: a DelegationCatalogParityTest case failed/passed for the dtype.
    FAIL always wins over a stale PASS or a declined-abort for the same (artifact, vendor, row,
    dtype); PASS wins over a declined-abort (a real pass proves the helper did run this time).

Each cell carries the same fields as a native/graph-lane cell (artifact, lane, identity, dtype,
declared, admitted, verdict, cause, reason, execution, status) PLUS the fields named in
EAGER_CELL_EXTRA_FIELDS -- a per-backend renderer built generically from model["cells"] should
read EAGER_CELL_EXTRA_FIELDS (and check cell.get("layer") == LAYER) to know there is more to show
for a vendor lane than for a compiled graph lane, without hardcoding vendor names:
  - layer: always LAYER ("EAGER_DELEGATION") -- absent/falsy on every Layer B/native cell.
  - vendorLibrary: human display name (VENDOR_LIBRARY_INFO), falling back to the raw engine token.
  - vendorVersion: optional, from the --vendor-library-versions overlay; None if not supplied.
  - mappingKind: "DERIVED" or "HAND_WRITTEN" (how many hand-written helpers remain per vendor is
    `sum(1 for c in cells if c["mappingKind"] == "HAND_WRITTEN")`, grouped by vendorLibrary).
  - vendorEngineCode: the small integer samediff::Engine ordinal KernelLaneCoverage.cpp's census
    line carries verbatim; opaque, kept only for cross-referencing raw COVERAGE_DELEGATION_EAGER*
    lines, never interpreted here.

An eager cell's `verdict` is its `status`: a vendor helper has no census verdict (CENTRAL_TYPED_ADMISSION
and SUPPLY name compiled-lane cells). Whether the vendor serves a call is therefore read from an
admission status (op_coverage.ADMITTED_STATUSES), never from the verdict -- backend_report.is_own_kernel.
Delegation is the vendor operation list plus automatic translation (ADR-0184), and an eager cell is
never a native supply: a lane running the slot's own native op is the census verdict SUPPLY, which
this layer does not produce.
"""
import re
from collections import defaultdict

LAYER = "EAGER_DELEGATION"
ERROR = "error"
GAP = "gap"

MAPPING_KINDS = {"DERIVED", "HAND_WRITTEN"}

# The three statuses this module can produce that do not already exist in op_coverage.py's
# STATUS_ORDER; op_coverage.py's minimal hook appends these (and matching GRID_SYMBOL entries,
# and ADMISSION_CONTRADICTION into ADMITTED_STATUSES -- the census DID admit it) once, at import
# time, rather than duplicating STATUS_ORDER's own list here.
EXTRA_STATUS_ORDER = ["ADMISSION_CONTRADICTION", "UNMAPPED", "NOT_RUNNABLE"]
EXTRA_GRID_SYMBOL = {"ADMISSION_CONTRADICTION": "X", "UNMAPPED": "u", "NOT_RUNNABLE": "n"}
EXTRA_ADMITTED_STATUSES = {"ADMISSION_CONTRADICTION"}

# Every status build_delegation_cells can assign to a cell's "status" field.
DELEGATION_STATUSES = {"EXECUTED_PASS", "EXECUTED_FAIL", "ADMISSION_CONTRADICTION",
                        "ADMITTED_UNTESTED", "DECLINED", "UNMAPPED", "NOT_RUNNABLE"}

# Fields a cell carries beyond op_coverage.py's native/graph-lane schema (artifact, lane,
# identity, dtype, declared, admitted, verdict, cause, reason, execution, status). Documented so
# a generic per-backend renderer built from model["cells"] can surface them for any cell whose
# "layer" field equals LAYER, without special-casing individual vendor names.
EAGER_CELL_EXTRA_FIELDS = ("layer", "vendorLibrary", "vendorVersion", "mappingKind", "vendorEngineCode")

# registerDelegationBackendProvider(..., &deviceFn, ...)'s deviceFn().engine string, one per
# vendor directory under libnd4j/include/ops/declarable/platform/ (grep-verified against
# mkldnn/onednnOps.cpp, armcompute/aclOps.cpp, accelerate/accelerateOps.cpp, mps/mps_blas.mm,
# cudnn/cudnnOps.cu, cusolver/cusolverOps.cu, miopen/miopenOps.cpp -- the same roster
# DelegationCatalogParityTest.java's own VENDOR_ENGINES comment names). pjrt/ and mlir/ are
# compiled-graph-backend directories (Layer B), not eager PlatformHelper vendors, and are
# deliberately absent here. A vendor token seen in evidence but absent from this table is still
# given a cell (library falls back to the raw token) plus a DELEGATION_UNKNOWN_VENDOR finding --
# new vendors must never be silently dropped, only flagged as needing a VENDOR_LIBRARY_INFO entry.
VENDOR_LIBRARY_INFO = {
    "oneDNN": {"library": "oneDNN", "platformDirectory": "mkldnn"},
    "acl": {"library": "ARM Compute Library", "platformDirectory": "armcompute"},
    "Accelerate": {"library": "Apple Accelerate", "platformDirectory": "accelerate"},
    "MPS": {"library": "Apple Metal Performance Shaders", "platformDirectory": "mps"},
    "cudnn_delegation_eager": {"library": "cuDNN", "platformDirectory": "cudnn"},
    "cusolver_delegation_eager": {"library": "cuSOLVER", "platformDirectory": "cusolver"},
    "miopen_delegation_eager": {"library": "MIOpen", "platformDirectory": "miopen"},
}

# TestResultRecorderExtension's "backend" field is the Maven artifactId (e.g. "nd4j-native");
# OpBackendCoverageCensusTest's census "artifact" field is the short chip token (e.g. "cpu").
# op_coverage.py itself has no single global alias table for this (see lane_family_for_artifact's
# own ad hoc "nd4j-cuda"/"cuda" handling) -- this is a minimal, independent table for the one join
# this module needs. An unresolvable backend token is kept as-is (never dropped) so evidence that
# cannot be joined to a known census artifact is still visible as its own key, not silently lost.
ARTIFACT_BACKEND_ALIASES = {
    "cpu": "nd4j-native", "vulkan": "nd4j-vulkan", "tpu": "nd4j-tpu",
}


def _artifact_for_backend(backend, known_artifacts):
    if backend in known_artifacts:
        return backend
    for artifact, alias in ARTIFACT_BACKEND_ALIASES.items():
        if alias == backend and artifact in known_artifacts:
            return artifact
    if backend and str(backend).startswith("nd4j-cuda") and "cuda" in known_artifacts:
        return "cuda"
    return backend


# Mirrors coverage_ledger.py's own DTYPE_DISPLAY_ALIASES / op_coverage.py's
# PRIMITIVE_DTYPE_DISPLAY_ALIASES byte-for-byte. Kept as an independent copy on purpose (same
# cross-tool-coupling reasoning op_coverage.py's module docstring already gives for its own
# copy): three tools reading the same DataType enum names should not share a mutable import.
DTYPE_DISPLAY_ALIASES = {
    "FLOAT": "F32", "HALF": "F16", "BFLOAT16": "BF16", "DOUBLE": "F64",
    "BYTE": "I8", "INT8": "I8", "SHORT": "I16", "INT16": "I16", "INT": "I32", "INT32": "I32",
    "LONG": "I64", "INT64": "I64", "UBYTE": "U8", "UINT8": "U8", "UINT16": "U16",
    "UINT32": "U32", "UINT64": "U64", "BOOL": "BOOL",
    "FLOAT8": "F8", "FLOAT8_E5M2": "F8_E5M2",
}

# DelegationCatalogParityTest.delegationMatchesNative's @ParameterizedTest(name = "{0}/{3}/{4}")
# display name shape: "<vendor>/<row>/<dtype>". <row> may itself contain "/" (legacy compound
# rows like "transform_strict/Erf"), so <vendor> splits off the first "/" and <dtype> off the
# last, with whatever remains in between kept whole as <row> -- same rule coverage_ledger.py's
# _case_tier5 uses for the identical display-name shape.
CASE_CLASS = "DelegationCatalogParityTest"
# The ONLY assumeTrue abort reason in delegationMatchesNative that is vendor-specific (the
# others -- "no COVERAGE_BUILD entry", "NEEDS_BUILDER", "no tensor inputs" -- mean the shared
# eager-construction harness could not build ANY case for the row, independent of vendor).
ABORT_DECLINED_RE = re.compile(r"helper did not actually run with the engine enabled \(not exercised\)")


class DelegationEvidenceError(Exception):
    pass


def case_identity_from_display_name(display_name):
    """-> (vendor, row, dtype-code) or None if display_name is not this class's shape."""
    vendor, sep, rest = display_name.partition("/")
    if not sep or not vendor:
        return None
    row, sep2, dtype_token = rest.rpartition("/")
    if not sep2 or not row:
        return None
    dtype = DTYPE_DISPLAY_ALIASES.get(dtype_token.upper())
    return (vendor, row, dtype) if dtype else None


def _later_test_result(candidate, incumbent):
    """Independent copy of op_coverage.py's own `_later_test_result` ordering rule (same
    rationale as this module's DTYPE_DISPLAY_ALIASES copy: three tools reading the same evidence
    should not share a mutable import). Compares raw ISO-8601 "ts" strings directly rather than a
    precomputed "tsSort" field, so it works whether or not the caller's records were built through
    op_coverage.py's own load_test_results (TestResultStore's Instant.toString() shape sorts
    correctly as plain text). A record with no ts can never outrank one that has one; between two
    untimestamped records, the incumbent (first one seen) keeps its place.
    """
    cand_ts, inc_ts = candidate.get("ts"), incumbent.get("ts")
    if not cand_ts:
        return False
    if not inc_ts:
        return True
    return cand_ts > inc_ts


def scan_parity_case_results(test_results, known_artifacts):
    """Per-(artifact, vendor, row, dtype) PASS/FAIL/declined-abort tallies from already-loaded
    TestResultRecorderExtension records (op_coverage.py's load_test_results/collect_test_results
    shape: dicts with testClass/testMethod/displayName/status/backend/error/ts/commit).

    Returns (tallies, unattributed_count). Evidence is first deduplicated to the single latest-by-
    "ts" record per concrete case identity (backend, testMethod, displayName) -- the same ordering
    rule op_coverage.py's build_primitive_model uses for primitive case evidence, and required so a
    tally reflects the --test-results run's evaluated scope (see op_coverage.py's
    test_results_scope) rather than an unbounded accumulation across every historical rerun a
    caller happens to pass in.
    """
    relevant = [rec for rec in test_results
                if (rec.get("testClass") or "").rsplit(".", 1)[-1] == CASE_CLASS
                and rec.get("status") in ("PASS", "FAIL", "ABORT")]
    latest_by_case = {}
    for rec in relevant:
        case_id = (rec.get("backend"), rec.get("testMethod"), rec.get("displayName"))
        winner = latest_by_case.get(case_id)
        if winner is None or _later_test_result(rec, winner):
            latest_by_case[case_id] = rec

    tallies = defaultdict(lambda: {"pass": 0, "fail": 0, "declined": 0, "abortedOther": 0, "failures": []})
    unattributed = 0
    for rec in latest_by_case.values():
        identity = case_identity_from_display_name(rec.get("displayName") or "")
        if identity is None:
            unattributed += 1
            continue
        vendor, row, dtype = identity
        artifact = _artifact_for_backend(rec.get("backend"), known_artifacts)
        tally = tallies[(artifact, vendor, row, dtype)]
        status = rec["status"]
        if status == "PASS":
            tally["pass"] += 1
        elif status == "FAIL":
            tally["fail"] += 1
            if rec.get("error") and len(tally["failures"]) < 10:
                tally["failures"].append(rec["error"])
        elif ABORT_DECLINED_RE.search(rec.get("error") or ""):
            tally["declined"] += 1
        else:
            tally["abortedOther"] += 1
    return tallies, unattributed


def _cell_key(artifact, lane, identity, dtype):
    return f"{artifact}|{lane}|{identity}|{dtype}"


def _row_to_identity_keys(identities):
    """native identity key -> KernelSpec row (identities[key]["row"]), inverted: row -> [keys].
    A row maps to more than one identity key only when several declarable-op aliases share one
    KernelSpec row; every alias gets its own cell so per-identity views never miss a vendor cell.
    """
    mapping = defaultdict(list)
    for key, entry in identities.items():
        row = entry.get("row")
        if row and row != "-":
            mapping[row].append(key)
    return mapping


def _add_cell(cells, findings, artifact, vendor, target_identities, dtype, *, status, declared, admitted,
              cause, reason, extra, execution=None):
    for identity in target_identities:
        key = _cell_key(artifact, vendor, identity, dtype)
        if key in cells:
            findings.append({"rule": "DELEGATION_DUPLICATE_CELL", "severity": ERROR, "artifact": artifact,
                             "lane": vendor, "identity": identity, "dtype": dtype,
                             "detail": "duplicate (artifact, vendor, identity, dtype) delegation cell"})
            continue
        cells[key] = {
            "artifact": artifact, "lane": vendor, "identity": identity, "dtype": dtype,
            "declared": declared, "admitted": admitted, "verdict": status, "cause": cause, "reason": reason,
            "execution": execution, "status": status,
            **extra,
        }


def build_delegation_cells(censuses, identities, test_results=(), vendor_library_versions=None):
    """Build Layer A cells + findings from already-loaded censuses (op_coverage.py's load_census
    shape: census["artifact"], census["report"]["delegationEager"/"delegationEagerDtype"/
    "delegationEagerRoutes"/"delegationDecline"], populated by op_coverage.py's parse_report_text
    hook), the model's own `identities` dict, and already-loaded test_results.

    Returns {"cells": {key: cell, ...}, "findings": [...], "unattributedCases": n,
             "extraFields": EAGER_CELL_EXTRA_FIELDS, "vendorLibraryInfo": VENDOR_LIBRARY_INFO,
             "artifactLanes": {artifact: [vendor, ...]}}.
    "artifactLanes" is every vendor lane this artifact's census has ANY evidence for (including
    the always-enumerated NOT_RUNNABLE roster) -- op_coverage.py's minimal hook folds this into
    `artifacts[artifact]["lanes"]` so backend_report.py's existing `list_backends()` (which reads
    exactly that field, nothing else) discovers vendor lanes automatically: no renderer change
    needed for "make eager delegation vendor libraries first-class backends".
    vendor_library_versions is an optional {vendor-engine-token: version-string} overlay (the
    --vendor-library-versions CLI input); a vendor absent from it gets vendorVersion=None, never a
    guess -- this census ABI carries no build-time library version string of its own.
    """
    vendor_library_versions = vendor_library_versions or {}
    known_artifacts = {c["artifact"] for c in censuses}
    case_tallies, unattributed = scan_parity_case_results(test_results, known_artifacts)

    cells = {}
    findings = []
    row_to_identities = _row_to_identity_keys(identities)
    known_vendor_findings = set()
    artifact_lanes = defaultdict(set)

    for census in censuses:
        artifact = census["artifact"]
        report = census["report"]
        eager = report.get("delegationEager") or []
        eager_dtype = report.get("delegationEagerDtype") or []
        routes = report.get("delegationEagerRoutes") or {}
        decline = report.get("delegationDecline") or []
        if not (eager or eager_dtype or routes or decline):
            continue  # this artifact's census carries no Layer A evidence at all

        vendors_seen = (set(routes) | {e["vendor"] for e in eager} | {e["vendor"] for e in eager_dtype}
                        | {d["vendor"] for d in decline})
        all_vendors = vendors_seen | set(VENDOR_LIBRARY_INFO)
        artifact_lanes[artifact] |= all_vendors

        mapping_kind, vendor_code = {}, {}
        eager_rows = defaultdict(set)
        for e in eager:
            key = (e["vendor"], e["row"])
            eager_rows[e["vendor"]].add(e["row"])
            if key in mapping_kind and mapping_kind[key] != e["mode"]:
                findings.append({"rule": "DELEGATION_EAGER_MODE_CONFLICT", "severity": ERROR, "artifact": artifact,
                                 "lane": e["vendor"], "identity": e["row"],
                                 "detail": f"row {e['row']!r}: conflicting mapping kinds "
                                           f"{mapping_kind[key]} and {e['mode']}"})
            else:
                mapping_kind[key] = e["mode"]
                vendor_code[key] = e["code"]

        admitted_dtypes = defaultdict(set)
        dtype_rows = defaultdict(set)
        for e in eager_dtype:
            admitted_dtypes[(e["vendor"], e["row"])].add(e["dtype"])
            dtype_rows[e["vendor"]].add(e["row"])
            vendor_code.setdefault((e["vendor"], e["row"]), e["code"])

        decline_rows, decline_reason = defaultdict(set), {}
        for d in decline:
            decline_rows[d["vendor"]].add(d["op"])
            decline_reason[(d["vendor"], d["op"])] = d["reason"]

        all_rows = set()
        for vendor in vendors_seen:
            all_rows |= eager_rows.get(vendor, set()) | dtype_rows.get(vendor, set()) | decline_rows.get(vendor, set())

        for row in sorted(all_rows):
            target_identities = row_to_identities.get(row)
            if not target_identities:
                target_identities = [f"row:{row}"]
                findings.append({"rule": "DELEGATION_ROW_UNRESOLVED", "severity": GAP, "artifact": artifact,
                                 "detail": f"row {row!r} has delegation evidence but no matching native identity"})
            for vendor in sorted(all_vendors):
                lib_info = VENDOR_LIBRARY_INFO.get(vendor)
                if lib_info is None and vendor not in known_vendor_findings:
                    known_vendor_findings.add(vendor)
                    findings.append({"rule": "DELEGATION_UNKNOWN_VENDOR", "severity": GAP, "artifact": artifact,
                                     "lane": vendor,
                                     "detail": f"vendor engine {vendor!r} is not in VENDOR_LIBRARY_INFO"})
                extra = {
                    "layer": LAYER,
                    "vendorLibrary": lib_info["library"] if lib_info else vendor,
                    "vendorVersion": vendor_library_versions.get(vendor),
                    "mappingKind": mapping_kind.get((vendor, row)),
                    "vendorEngineCode": vendor_code.get((vendor, row)),
                }
                if vendor not in vendors_seen:
                    _add_cell(cells, findings, artifact, vendor, target_identities, "NONE",
                              status="NOT_RUNNABLE", declared=False, admitted=False, cause="NOT_RUNNABLE",
                              reason=f"{vendor} has zero COVERAGE_DELEGATION_EAGER/_DTYPE/_DECLINE records in "
                                     f"the {artifact} artifact census (library not built into this artifact)",
                              extra=extra)
                    continue

                admitted = admitted_dtypes.get((vendor, row), set())
                if not admitted:
                    considered = row in eager_rows.get(vendor, set()) or row in decline_rows.get(vendor, set())
                    if considered:
                        reason = decline_reason.get((vendor, row)) or f"{vendor} maps row {row!r} but admitted 0 dtypes"
                        _add_cell(cells, findings, artifact, vendor, target_identities, "NONE",
                                  status="DECLINED", declared=True, admitted=False, cause="DECLINED",
                                  reason=reason, extra=extra)
                    else:
                        _add_cell(cells, findings, artifact, vendor, target_identities, "NONE",
                                  status="UNMAPPED", declared=False, admitted=False, cause="UNMAPPED",
                                  reason=f"no delegation evidence names {vendor} for row {row!r} in the "
                                         f"{artifact} artifact census", extra=extra)
                    continue

                for dtype in sorted(admitted):
                    tally = case_tallies.get((artifact, vendor, row, dtype))
                    if tally and tally["fail"]:
                        status, cause = "EXECUTED_FAIL", "EXECUTED_FAIL"
                        reason = "; ".join(tally["failures"]) or "DelegationCatalogParityTest reported a mismatch"
                    elif tally and tally["pass"]:
                        status, cause, reason = "EXECUTED_PASS", "", ""
                    elif tally and tally["declined"]:
                        status, cause = "ADMISSION_CONTRADICTION", "ADMISSION_CONTRADICTION"
                        reason = (f"{vendor} census admits {row}/{dtype} but DelegationCatalogParityTest reports "
                                  f"the helper never actually ran (not exercised)")
                        findings.append({"rule": "DELEGATION_ADMISSION_CONTRADICTION", "severity": ERROR,
                                         "artifact": artifact, "lane": vendor,
                                         "identity": target_identities[0], "dtype": dtype, "detail": reason})
                    else:
                        status, cause, reason = "ADMITTED_UNTESTED", "", f"admitted dtype {dtype}, no case evidence yet"
                    execution = None
                    if tally:
                        execution = {"executed": tally["pass"] + tally["fail"], "failed": tally["fail"],
                                     "modes": ["NATIVE"], "passTestCount": tally["pass"], "failTestCount": tally["fail"],
                                     "passTests": [], "failTests": [], "failures": list(tally["failures"])}
                    _add_cell(cells, findings, artifact, vendor, target_identities, dtype, status=status,
                              declared=True, admitted=True, cause=cause, reason=reason, extra=extra,
                              execution=execution)

    return {"cells": cells, "findings": findings, "unattributedCases": unattributed,
            "extraFields": list(EAGER_CELL_EXTRA_FIELDS), "vendorLibraryInfo": VENDOR_LIBRARY_INFO,
            "artifactLanes": {artifact: sorted(lanes) for artifact, lanes in artifact_lanes.items()}}


def vendor_headline_counts(cells):
    """{vendorLibrary: {status: count}} across every Layer A cell -- the per-vendor headline
    table a report renders directly, without re-deriving anything from raw evidence.
    """
    counts = defaultdict(lambda: defaultdict(int))
    for cell in cells:
        if cell.get("layer") != LAYER:
            continue
        counts[cell["vendorLibrary"]][cell["status"]] += 1
    return {vendor: dict(by_status) for vendor, by_status in sorted(counts.items())}


def hand_written_helper_counts(cells):
    """{vendorLibrary: {"derived": n, "handWritten": n}} unique (artifact, row) pairs -- how many
    hand-written helpers remain per vendor, deduplicating the per-dtype cell fan-out.
    """
    seen = defaultdict(set)
    kinds = {}
    for cell in cells:
        if cell.get("layer") != LAYER or not cell.get("mappingKind"):
            continue
        key = (cell["artifact"], cell["identity"])
        vendor = cell["vendorLibrary"]
        if key not in seen[vendor]:
            seen[vendor].add(key)
            kinds[(vendor, key)] = cell["mappingKind"]
    out = defaultdict(lambda: {"derived": 0, "handWritten": 0})
    for (vendor, _key), kind in kinds.items():
        out[vendor]["derived" if kind == "DERIVED" else "handWritten"] += 1
    return {vendor: dict(counts) for vendor, counts in sorted(out.items())}

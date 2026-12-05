#!/usr/bin/env python3
"""Op/backend coverage reporting (ADR-0151).

Joins per-artifact native coverage censuses (written by OpBackendCoverageCensusTest,
one per loaded backend artifact) with optional execution ledgers (written by
OpCoverageLedgerExtension while any platform-tests batch runs) into one model,
then reports, queries, rule-checks and diffs it.

  report  INPUT... --out DIR          coverage.json, summary.md, cells.csv, primitives.csv, coverage.html
  query   MODEL [filters]             matching cells as a table, csv or json
  ops     MODEL [--op REGEX]          per-op lane x dtype grid
  primitives MODEL [filters]          per-(artifact, lane, primitive) ExprOp/TensorOp coverage
  causes  MODEL [filters]             work list: non-admitted cells by lane and cause
  check   MODEL [--baseline MODEL]    exit 1 on violations (or on regressions vs a baseline)
  diff    OLD NEW                     cell and finding changes between two models

INPUT is a census-*.json file, a ledger-*.jsonl file, or a directory holding them.
Admission is never execution evidence: a cell is EXECUTED only with a ledger receipt.
Every input is validated; malformed, duplicated or contradictory evidence fails.

Admission is CENTRAL_TYPED_ADMISSION alone (ADR-0184). A lane that serves a slot with the slot's own native op
reports verdict SUPPLY (route NATIVE_SUPPLY): the census exports that cell with admitted=false, and this tool gives it
its own status, NATIVE_SUPPLY (NATIVE_SUPPLY_FAIL once an execution failed), outside ADMITTED_STATUSES -- a supply is
reported beside admission and never counted as it. Delegation is the vendor operation list plus automatic translation:
a delegation lane's translated-op count is the COVERAGE_LANE_ROUTES translated + mapped_translate + delegated counts
(`translated_route_cells`), never `native`.

`report --test-results PATH...` additionally joins the per-lane primitive case outcomes
(TestResultRecorderExtension JSONL, normally ~/.dl4j/test-results/) into the `primitives` view:
see PRIMITIVES_SCHEMA_VERSION and build_primitive_model. That evidence is the SAME store
tools/agent-workflow/coverage_ledger.py's `primitives` tally scans, and this tool credits the
same class/method set (PRIMITIVE_LANE_TEST_METHODS_BY_CLASS == coverage_ledger.py's
PRIMITIVE_CLASSES' case methods), so the two views reconcile: every per-lane primitive
execution the ledger records as CONFIRMED/DEFECT/DECLINED/NOT_RUNNABLE is visible here as
LANE_VERIFIED/LANE_DEFECT/LANE_DECLINED/LANE_NOT_RUNNABLE for the same (artifact, lane,
family, primitive) cell -- provided the same result files are passed. Without
--test-results the view stays declaration-only (DECLARED_UNEXECUTED/REJECTED), which is a
narrower input, never a contradiction: each output names which evidence it joined.
"""
import argparse
import coverage_trend
import csv
import fnmatch
import html
import io
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import delegation_backends

CENSUS_SCHEMA = "dl4j.op-coverage.census"
LEDGER_SCHEMA = "dl4j.op-coverage.ledger"
MODEL_SCHEMA = "dl4j.op-coverage.model"
RUN_SCHEMA = "dl4j.op-coverage.run"
LAYER_SCHEMA = "dl4j.op-coverage.layers"
SCHEMA_VERSION = 1
LAYER_SCHEMA_VERSION = 1
NATIVE_LANE = "native"
LOWERING_STATUSES = {"EMIT", "EXPAND", "UNSUPPORTED"}
# A delegation mapping names the vendor operation that implements a native identity (DELEGATE) or that the identity is
# translated to (MAPPED_TRANSLATE). A lane running the slot's own native op is a native supply (census verdict SUPPLY),
# never a delegation mapping (ADR-0184).
DELEGATION_MODES = {"DELEGATE", "MAPPED_TRANSLATE"}
# Route classes that are translated work: a delegation lane's translated-cell count is their sum. NATIVE_SUPPLY (the
# COVERAGE_LANE_ROUTES `native` count) and NONE (`declined`) are counted apart and never join it.
TRANSLATED_ROUTES = ("TRANSLATED", "MAPPED_TRANSLATE", "DELEGATED")

# Engine names from libnd4j/include/graph/kernelspec/KernelExprEmitter.h (kEngine*)
# plus acl/nnapi, which register by literal name.
LANE_FAMILY = {
    "triton": "cuda", "nvrtc": "cuda", "ptx": "cuda",
    "vulkan": "vulkan",
    "cpu_mlir": "cpu", "onednn_graph": "cpu", "openvino": "cpu", "acl": "cpu", "nnapi": "cpu", "mlx": "cpu",
    "hexagon": "cpu",
    "stablehlo": "tpu",
    NATIVE_LANE: "native",
}
# AGENTS.md / ADR-0141: anything CUDA-like is at minimum CUDA lanes + Vulkan.
GPU_PARITY_FAMILIES = ("cuda", "vulkan")

# --------------------------------------------------------------------------- primitives (ADR-0151 addendum)
#
# Per-primitive coverage (the 79 ExprOp scalar primitives + 21 TensorOp tensor primitives,
# KernelExpr.h/KernelTemplates.h, plus ADR-0165's dtype-conversion cells), as distinct from the
# op-identity view above. See build_primitive_model.
PRIMITIVES_SCHEMA_VERSION = 1
PRIMITIVE_FAMILIES = ("EXPR", "TENSOR")
# EXPR/TENSOR declaration verdicts (primitiveTranslationName()): a lane either realizes a
# primitive natively or via a shared composition, runs native's own kernel as a region of its
# graph (SUPPLIED: RowDispatch.h PrimitiveTranslation::SUPPLIED), or declines it outright.
# SUPPLIED is neither a lane translation nor a rejection; it is counted on its own.
PRIMITIVE_REALIZED_VERDICTS = {"TRANSLATED", "COMPOSED"}
PRIMITIVE_SUPPLIED_VERDICTS = {"SUPPLIED"}
PRIMITIVE_REJECTED_VERDICTS = {"NOT_TRANSLATED"}
# KernelPrimitiveConformanceTest display names: "{javaDataType}" -> the native report's short
# dtype code (kernelDTypeBitNames()). Mirrors coverage_ledger.py's DTYPE_DISPLAY_ALIASES (kept
# independent on purpose -- see op_coverage.py's module docstring on cross-tool coupling).
PRIMITIVE_DTYPE_DISPLAY_ALIASES = {
    "FLOAT": "F32", "HALF": "F16", "BFLOAT16": "BF16", "DOUBLE": "F64",
    "BYTE": "I8", "INT8": "I8", "SHORT": "I16", "INT16": "I16", "INT": "I32", "INT32": "I32",
    "LONG": "I64", "INT64": "I64", "UBYTE": "U8", "UINT8": "U8", "UINT16": "U16",
    "UINT32": "U32", "UINT64": "U64", "BOOL": "BOOL",
    "FLOAT8": "F8", "FLOAT8_E5M2": "F8_E5M2",
}
# The per-lane primitive case classes/methods this tool attributes: the same set
# tools/agent-workflow/coverage_ledger.py's PRIMITIVE_CLASSES tallies (its `primitives` tally is
# the ledger-side authority for per-lane primitive execution evidence), so the two tools cannot
# drift apart on what counts as real execution evidence. A test-result record from any other
# class/method is never guessed at -- see build_primitive_model's unattributedCases.
# KernelPrimitiveValueTest#primitiveValue asserts each primitive's hand-written expected values
# directly; its display names share the witness shape "{lane}/{EXPR|TENSOR}/{primitive}/{dtype}/{op}",
# with lane "native" for the plain native kernel and a "<from>to<to>" dtype for a conversion.
PRIMITIVE_LANE_TEST_METHODS_BY_CLASS = {
    "KernelPrimitiveConformanceTest": {"namedLanePrimitiveConformance", "witnessPrimitiveConformance"},
    "KernelPrimitiveValueTest": {"primitiveValue"},
    # KernelPrimitiveAllLaneConformanceTest#allLanePrimitiveConformance runs the SAME
    # CoverageCell.label() shape as namedLanePrimitiveConformance ("{LANE}/{row}/{DataType}/
    # {verdict}") across every declared lane, so it attributes through the same row->primitive
    # probe-target map.
    "KernelPrimitiveAllLaneConformanceTest": {"allLanePrimitiveConformance"},
    # KernelPrimitiveTransientLaneProbeTest#transientPrimitiveProbe: every
    # declared ExprOp, at every dtype its own lane declares, through a
    # transient isolating KernelSpec on that lane's REAL production path
    # (KernelPrimitiveLaneProbe.h) -- not just an existing catalog row that
    # happens to reach the primitive. Same witness display-name shape as
    # witnessPrimitiveConformance below.
    "KernelPrimitiveTransientLaneProbeTest": {"transientPrimitiveProbe"},
}
PRIMITIVE_WITNESS_SHAPED_METHODS = {"witnessPrimitiveConformance", "primitiveValue", "transientPrimitiveProbe"}
# namedLanePrimitiveConformance's display name is CoverageCell.label(): "{LANE}/{row}/{DataType}/{verdict}".
# The trailing "/{verdict}" is captured but not required: older recorded evidence (pre-verdict-
# suffix harness versions) has only "{LANE}/{row}/{DataType}" and is still attributable by
# lane/row/dtype alone. A keyed row's cell (ADR-0196: cast, bitcast, ggml_dequantize) labels its dtype
# "{DataType}>{DataType}" (base, then the output type the call names); it is attributed at its base.
PRIMITIVE_NAMED_LANE_CASE_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)/([a-z][a-z0-9_]*)/([A-Za-z][A-Za-z0-9_]*(?:>[A-Za-z][A-Za-z0-9_]*)?)(?:/(.+))?$")
# witnessPrimitiveConformance's own relabeling: "{lane}/{EXPR|TENSOR}/{primitive}/{dtype}/{row}".
# `row` is CoverageCell.row (whatever the native catalog named it) and is NOT guaranteed to be a
# plain snake_case KernelSpec row -- real reports show mixed-case class-style names and names
# with embedded slashes (e.g. "broadcast/Atan2"), so it is captured as free text, never anchored
# to a shape. It is not needed for attribution (lane/family/primitive/dtype already are).
# KernelPrimitiveValueTest.primitiveValue shares this 5-token shape with an <op> tail;
# KernelPrimitiveTransientLaneProbeTest.transientPrimitiveProbe instead emits the 4-token
# "{engine}/{EXPR|TENSOR}/{primitive}/{dtypeLabel}" (no row/op field at all), handled separately.
PRIMITIVE_WITNESS_CASE_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)/(EXPR|TENSOR)/([A-Za-z][A-Za-z0-9_]*)/([A-Za-z][A-Za-z0-9]*)/(.+)$")
# KernelPrimitiveTransientLaneProbeTest.transientPrimitiveProbe's 4-token label
# "{engine}/{EXPR|TENSOR}/{primitive}/{dtypeLabel}": <engine> is already the ledger's short lane
# spelling (coverageEngineName) or a LaneUnderTest enum name; <dtypeLabel> is a kernelDTypeBitNames()
# short code, optionally "<from>to<to>" for a CONVERT/BITCAST cross-dtype cell (attributed at its
# source storage code, same rule as the witness shape above).
PRIMITIVE_TRANSIENT_CASE_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)/(EXPR|TENSOR)/([A-Za-z][A-Za-z0-9_]*)/([A-Za-z][A-Za-z0-9]*)$")
# A primitive with no registered row's body uses it at all (Tier 4 gap): always skipped, never a
# lane case.
PRIMITIVE_WITNESS_GAP_RE = re.compile(r"^WITNESS_GAP:(EXPR|TENSOR)/([A-Za-z][A-Za-z0-9_]*)$")
PRIMITIVE_CELL_STATES = {"LANE_VERIFIED", "LANE_DEFECT", "DECLARED_UNEXECUTED", "REJECTED", "NOT_RUN",
                         "UNAVAILABLE", "LANE_DECLINED", "LANE_NOT_RUNNABLE"}
# An ABORT case never proves a primitive ran: its error text is the only evidence separating a lane
# that was never built into this backend artifact at all (LANE_NOT_RUNNABLE), a lane that ran the
# case but left this specific primitive unwitnessed/unexercised (no evidence either way -- a proof
# gap, never a decline), from a real per-primitive decline (LANE_DECLINED). Both regexes are
# coverage_ledger.py's PRIMITIVE_ABORT_NOT_RUNNABLE_RE / PRIMITIVE_ABORT_UNWITNESSED_RE, mirrored
# here deliberately (the two tools must classify the same ABORT the same way; see the module
# docstring's reconciliation note).
PRIMITIVE_ABORT_NOT_RUNNABLE_RE = re.compile(
    r"Requires lane \S+ .*on backend artifact"
    r"|DECLINED:no-device-profile:"
    r"|DECLINED:lane-not-available-on-this-host")
PRIMITIVE_ABORT_UNWITNESSED_RE = re.compile(r"\b(?:UNWITNESSED|UNEXERCISED):")

LEDGER_STATUSES = {"PASS", "FAIL", "ABORT", "SKIP"}
# The execution mode a ledger record names for a lane cell it ran: the lane's own emitted kernel (EMIT), the slot's native
# op run inside the lane's plan (SUPPLY), or the native lane itself (NATIVE). A mode describes how a test executed a cell; it
# does not make the cell admitted -- admission is the census verdict alone.
LEDGER_MODES = {"EMIT", "SUPPLY", "NATIVE"}
TEST_LIST_CAP = 25
FAILURE_LIST_CAP = 10

ERROR = "error"
GAP = "gap"

# Census verdict for a lane that admits the slot but can only build it on its device (NNAPI on a
# host without the runtime). Nothing was verified, but the lane did not decline either.
DEVICE_BUILD_UNVERIFIED = "DEVICE_BUILD_UNVERIFIED"

# KernelLaneCoverage.cpp annotates a CENTRAL_TYPED_ADMISSION cell with this cause when the lane admits
# it (capability: "can compile") but the lane's DEFAULT compile scope does not run it unless asked
# (Triton compiles only elementwise/identity-like categories by default, ADR-0136 C.7 --
# graph/gpu/TritonCompileScope.h): "SCOPE_EXCLUDED:<KernelCategory>". It is an annotation on an
# admitted cell, never a decline: the verdict stays CENTRAL_TYPED_ADMISSION and the cell stays
# admitted, so a test that forces the lane (tritonCompileAll=true) still finds it executable.
SCOPE_EXCLUDED_PREFIX = "SCOPE_EXCLUDED:"

# ADR-0169. KernelLaneCoverage.cpp reports NATIVE_DEFERRED for a row the DSP plan executes itself rather than a
# lane lowering it: a CONTROL / LIST / HOST_EFFECT row (ADR-0152 list slots, ADR-0153 control slots, host effects)
# and an opaque-native op that no row can describe (OPAQUE_NATIVE exemption, e.g. NO_STRING_KERNEL_DTYPE). Its
# cause is "NATIVE_DEFERRED:<row-or-op>" and its status is NATIVE_DEFERRED: its own bucket, neither untested work
# nor a decline nor admitted.
NATIVE_DEFERRED = "NATIVE_DEFERRED"
NATIVE_DEFERRED_PREFIX = "NATIVE_DEFERRED:"
# A test fixture compiled into libnd4j, exempt from the coverage contract by name (CoverageExemptions.cpp). It is
# reported as a NATIVE_DEFERRED-verdict cell whose cause is "FIXTURE_NOT_PRODUCT_OP:<op>"; its status is its own
# so the exempt count stays visible and it is never counted as work.
FIXTURE_NOT_PRODUCT_OP = "FIXTURE_NOT_PRODUCT_OP"
FIXTURE_NOT_PRODUCT_OP_PREFIX = "FIXTURE_NOT_PRODUCT_OP:"
# The census identity export's `exemption` kinds (KernelLaneCoverage.cpp / CoverageExemptions.h).
EXEMPTION_KINDS = {FIXTURE_NOT_PRODUCT_OP, "OPAQUE_NATIVE"}
# ADR-0184. KernelLaneCoverage.cpp reports verdict SUPPLY (route NATIVE_SUPPLY, cause "NATIVE_SLOT:<row>") for a slot a lane
# serves with the slot's own native op. The cell is exported admitted=false: a supply is never an admission. Its status is
# NATIVE_SUPPLY -- not admitted, not a decline, not a gap -- or NATIVE_SUPPLY_FAIL once a test executed it and it failed,
# which is a defect that was never an admission.
SUPPLY_VERDICT = "SUPPLY"
NATIVE_SUPPLY = "NATIVE_SUPPLY"
NATIVE_SUPPLY_FAIL = "NATIVE_SUPPLY_FAIL"

# Cell statuses, best evidence first. REGISTERED* apply to the native lane only. SCOPE_EXCLUDED is
# admitted-capable and not executed by default policy: policy, not a gap -- no finding, and it is
# neither "untested" work nor a decline. Execution evidence (a forced-lane test) outranks it:
# cell_status returns EXECUTED_* first. NATIVE_DEFERRED and FIXTURE_NOT_PRODUCT_OP are declared non-gaps
# (the plan runs the op natively / the op is a test fixture): they outrank DEVICE_UNVERIFIED and DECLINED
# as the best evidence for an identity but are never ADMITTED. NATIVE_SUPPLY ranks beside them for the same
# reason and is never ADMITTED either; NATIVE_SUPPLY_FAIL sits with the other failures.
STATUS_ORDER = [
    "EXECUTED_PASS", "ADMITTED", "ADMITTED_UNTESTED", "REGISTERED", "REGISTERED_UNTESTED", "SCOPE_EXCLUDED",
    "EXECUTED_TEST_FAILED", NATIVE_SUPPLY, NATIVE_DEFERRED, FIXTURE_NOT_PRODUCT_OP, "DEVICE_UNVERIFIED", "DECLINED",
    "NO_ROW", "EXECUTED_FAIL", NATIVE_SUPPLY_FAIL, "EXECUTED_UNADMITTED", "UNLISTED",
]
STATUS_ORDER += delegation_backends.EXTRA_STATUS_ORDER
ADMITTED_STATUSES = {"EXECUTED_PASS", "ADMITTED", "ADMITTED_UNTESTED", "REGISTERED", "REGISTERED_UNTESTED",
                     "SCOPE_EXCLUDED", "EXECUTED_TEST_FAILED", "EXECUTED_FAIL"} | delegation_backends.EXTRA_ADMITTED_STATUSES
EXECUTED_STATUSES = {"EXECUTED_PASS", "EXECUTED_FAIL", "EXECUTED_TEST_FAILED", "EXECUTED_UNADMITTED", "UNLISTED",
                     NATIVE_SUPPLY_FAIL}
GRID_SYMBOL = {
    "EXECUTED_PASS": "E", "ADMITTED": "A", "ADMITTED_UNTESTED": "a", "REGISTERED": "R",
    "REGISTERED_UNTESTED": "r", "SCOPE_EXCLUDED": "s", "EXECUTED_TEST_FAILED": "?", "DEVICE_UNVERIFIED": "d",
    NATIVE_SUPPLY: "S", NATIVE_DEFERRED: "D", FIXTURE_NOT_PRODUCT_OP: "f",
    "DECLINED": "x", "NO_ROW": "-",
    "EXECUTED_FAIL": "!", NATIVE_SUPPLY_FAIL: "$", "EXECUTED_UNADMITTED": "#", "UNLISTED": "U",
    **delegation_backends.EXTRA_GRID_SYMBOL,
}


def translated_route_cells(counts):
    """A delegation lane's translated-cell count from its COVERAGE_LANE_ROUTES counts (parse_report_text's `counts` dict):
    translated + mapped_translate + delegated. `native` (NATIVE_SUPPLY) and `declined` are not translated work (ADR-0184)."""
    return sum(counts[route.lower()] for route in TRANSLATED_ROUTES)


def translated_cell_routes(route_counts):
    """The same sum over per-cell route counts keyed by route class (the census cells' `route` field), e.g.
    {"TRANSLATED": 3, "NATIVE_SUPPLY": 2} -> 3."""
    return sum(route_counts.get(route, 0) for route in TRANSLATED_ROUTES)


class CoverageError(Exception):
    pass


def op_matches(pattern, cell, model):
    """--op: the regex matches the identity key, the primary op name or the KernelSpec row."""
    ident = model["identities"].get(cell["identity"], {})
    return any(re.search(pattern, str(text)) for text in (cell["identity"], ident.get("primary") or "",
                                                         ident.get("row") or ""))


def _require(condition, message):
    if not condition:
        raise CoverageError(message)


def _str_field(obj, name, where, allow_empty=False):
    value = obj.get(name)
    _require(isinstance(value, str) and (allow_empty or value), f"{where}: field '{name}' must be a non-empty string")
    return value


def _bool_field(obj, name, where):
    value = obj.get(name)
    _require(isinstance(value, bool), f"{where}: field '{name}' must be a boolean")
    return value


def _count_field(obj, name, where):
    value = obj.get(name)
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
             f"{where}: field '{name}' must be a non-negative integer")
    return value


def _parse_totals_line(line, tag, where):
    """Parses "<tag> <verdict> <count>", where <verdict> is countVerdict()'s map key
    (KernelPrimitiveConformance.cpp): colon-truncated when the underlying verdict has a colon,
    but verbatim -- including embedded spaces/parens -- when it does not (e.g. a bare
    evaluateOnReferenceLane message like "row has no declarable op (a legacy identity)", or
    "SAMPLE_INVALID " + e.what()). <count> is always the trailing integer.
    """
    rest = line[len(tag) + 1:]
    verdict, sep, count = rest.rpartition(" ")
    _require(sep and verdict and re.fullmatch(r"[0-9]+", count),
             f"{where}: malformed {tag} line: {line}")
    return verdict, int(count)


# --------------------------------------------------------------------------- inputs

def parse_report_text(text, where):
    """Sections of kernelSpecCatalogReport() the native JSON export does not carry."""
    parsed = {"errors": [], "lanes": None, "laneKinds": {}, "laneRoutes": {},
              "backendOnly": [], "build": [], "delegationEager": [], "delegationEagerDtype": [],
              "delegationEagerRoutes": {}, "delegationDecline": []}
    for line in text.splitlines():
        if line.startswith("COVERAGE_ERROR"):
            parsed["errors"].append(line[len("COVERAGE_ERROR"):].strip())
        elif line.startswith("COVERAGE_LANES"):
            _require(parsed["lanes"] is None, f"{where}: more than one COVERAGE_LANES line")
            value = line[len("COVERAGE_LANES"):].strip()
            parsed["lanes"] = [lane for lane in value.split(",") if lane] if value else []
        elif line.startswith("COVERAGE_LANE_KIND "):
            parts = line.split()
            _require(len(parts) == 3, f"{where}: malformed COVERAGE_LANE_KIND line: {line}")
            lane, kind = parts[1:]
            _require(kind in ("LOWERING", "DELEGATION", "UNDECLARED"),
                     f"{where}: invalid lane kind {kind!r} for {lane}")
            _require(lane not in parsed["laneKinds"],
                     f"{where}: duplicate or conflicting COVERAGE_LANE_KIND for {lane}")
            parsed["laneKinds"][lane] = kind
        elif line.startswith("COVERAGE_LANE_ROUTES "):
            match = re.fullmatch(
                r"COVERAGE_LANE_ROUTES (\S+) (LOWERING|DELEGATION|UNDECLARED) "
                r"translated=([0-9]+) mapped_translate=([0-9]+) delegated=([0-9]+) "
                r"native=([0-9]+) declined=([0-9]+)", line)
            _require(match is not None, f"{where}: malformed COVERAGE_LANE_ROUTES line: {line}")
            lane, kind, *counts = match.groups()
            _require(lane not in parsed["laneRoutes"],
                     f"{where}: duplicate or conflicting COVERAGE_LANE_ROUTES for {lane}")
            parsed["laneRoutes"][lane] = {"kind": kind, "counts": dict(zip(
                ("translated", "mapped_translate", "delegated", "native", "declined"),
                (int(count) for count in counts)))}
        elif line.startswith("COVERAGE_BACKEND_ONLY "):
            parts = line.split(" ", 2)
            _require(len(parts) == 3, f"{where}: malformed COVERAGE_BACKEND_ONLY line: {line}")
            parsed["backendOnly"].append({"lane": parts[1], "op": parts[2]})
        elif line.startswith("COVERAGE_BUILD "):
            # COVERAGE_BUILD <row> <op> <identityKind> <category> <numInputs> <scalarCount>
            # <verdict> cell=<in|out>:<index> [<reason>] (KernelLaneCoverage.cpp) -- <reason> is
            # free text (NEEDS_BUILDER only) and runs to end of line verbatim.
            parts = line.split(" ", 9)
            _require(len(parts) in (9, 10), f"{where}: malformed COVERAGE_BUILD line: {line}")
            _require(re.fullmatch(r"cell=(?:in|out):[0-9]+", parts[8]),
                     f"{where}: malformed COVERAGE_BUILD cell field {parts[8]!r}: {line}")
            parsed["build"].append({
                "row": parts[1], "op": parts[2], "identityKind": parts[3], "category": parts[4],
                "numInputs": parts[5], "scalarCount": parts[6], "verdict": parts[7], "cell": parts[8],
                "reason": parts[9] if len(parts) > 9 else "",
            })
        elif line.startswith("COVERAGE_DELEGATION_EAGER_ROUTES "):
            match = re.fullmatch(r"COVERAGE_DELEGATION_EAGER_ROUTES (\S+) derived=([0-9]+) hand_written=([0-9]+)", line)
            _require(match is not None, f"{where}: malformed COVERAGE_DELEGATION_EAGER_ROUTES line: {line}")
            vendor, derived, hand_written = match.groups()
            parsed["delegationEagerRoutes"][vendor] = {"derived": int(derived), "handWritten": int(hand_written)}
        elif line.startswith("COVERAGE_DELEGATION_EAGER_DTYPE "):
            parts = line.split()
            _require(len(parts) == 5, f"{where}: malformed COVERAGE_DELEGATION_EAGER_DTYPE line: {line}")
            parsed["delegationEagerDtype"].append({"vendor": parts[1], "code": parts[2], "row": parts[3], "dtype": parts[4]})
        elif line.startswith("COVERAGE_DELEGATION_EAGER "):
            parts = line.split()
            _require(len(parts) == 5, f"{where}: malformed COVERAGE_DELEGATION_EAGER line: {line}")
            _require(parts[4] in delegation_backends.MAPPING_KINDS,
                     f"{where}: unknown delegation mapping kind {parts[4]!r}: {line}")
            parsed["delegationEager"].append({"vendor": parts[1], "code": parts[2], "row": parts[3], "mode": parts[4]})
        elif line.startswith("COVERAGE_DELEGATION_DECLINE "):
            parts = line.split(" ", 5)
            _require(len(parts) in (5, 6), f"{where}: malformed COVERAGE_DELEGATION_DECLINE line: {line}")
            _require(re.fullmatch(r"count=[0-9]+", parts[4]),
                     f"{where}: malformed COVERAGE_DELEGATION_DECLINE count field: {line}")
            parsed["delegationDecline"].append({"vendor": parts[1], "code": parts[2], "op": parts[3],
                                                "count": int(parts[4][len("count="):]),
                                                "reason": parts[5] if len(parts) > 5 else ""})
    _require(parsed["lanes"] is not None, f"{where}: report has no COVERAGE_LANES line")
    lane_set = set(parsed["lanes"])
    _require(set(parsed["laneKinds"]) <= lane_set,
             f"{where}: COVERAGE_LANE_KIND names a lane absent from COVERAGE_LANES")
    _require(set(parsed["laneRoutes"]) <= lane_set,
             f"{where}: COVERAGE_LANE_ROUTES names a lane absent from COVERAGE_LANES")
    for lane, route in parsed["laneRoutes"].items():
        _require(parsed["laneKinds"].get(lane) == route["kind"],
                 f"{where}: COVERAGE_LANE_ROUTES kind conflicts with COVERAGE_LANE_KIND for {lane}")
    return parsed


def parse_primitive_declaration_report(text, where):
    """Parse the exact PRIMITIVE_DECL ABI; registrations are not execution evidence.

    Also parses the lane-independent PRIMITIVE_ROW (Tier 3: the isolating row pick per
    primitive) and PRIMITIVE_WITNESS (Tier 4: the smallest row whose body USES a primitive,
    per dtype class) lines additive to this same report (KernelPrimitiveConformance.cpp).
    """
    declarations, domains, declared_totals, universes = {}, {}, {}, {}
    rows, witnesses = {}, {}
    op_names = defaultdict(lambda: defaultdict(set))  # op_names[lane][family] = {opName, ...}
    for line in text.splitlines():
        if line.startswith("PRIMITIVE_DECL ") and line.split(" ", 3)[2:3] in (["EXPR_DTYPE"], ["TENSOR_DTYPE"]):
            # A declared (primitive x dtype) domain cell:
            # PRIMITIVE_DECL <lane> EXPR_DTYPE|TENSOR_DTYPE <op> <dtype> <MODE>[:<promoteTo>]
            parts = line.split()
            _require(len(parts) == 6, f"{where}: malformed PRIMITIVE_DECL dtype-domain line: {line}")
            _, lane, family, operation, dtype, verdict = parts
            _require(re.fullmatch(r"[A-Z][A-Z0-9_]*", dtype), f"{where}: invalid dtype label {dtype!r}")
            mode, _, promote = verdict.partition(":")
            _require(mode in ("NATIVE", "PROMOTE", "STORAGE_ONLY", "REJECT"),
                     f"{where}: invalid dtype-domain mode {verdict!r}")
            _require((mode == "PROMOTE") == bool(promote),
                     f"{where}: only PROMOTE names a promoted type: {verdict!r}")
            key = (lane, family, operation, dtype)
            _require(key not in domains, f"{where}: duplicate primitive dtype-domain declaration {key}")
            domains[key] = verdict
        elif line.startswith("PRIMITIVE_DECL "):
            parts = line.split(" ", 4)
            _require(len(parts) in (4, 5), f"{where}: malformed PRIMITIVE_DECL line: {line}")
            _, lane, family = parts[:3]
            if len(parts) == 4:
                operation, verdict = "NOT_RUN", parts[3]
            else:
                operation, verdict = parts[3:]
            _require(family in ("EXPR", "TENSOR", "DTYPE"),
                     f"{where}: invalid primitive declaration family {family!r}")
            if family == "DTYPE":
                _require(operation == "NOT_RUN" or re.fullmatch(r"[A-Z][A-Z0-9_]*", operation),
                         f"{where}: invalid dtype label {operation!r}")
                _require(verdict in ("SUPPLIED", "DECLINED") or verdict.startswith("NOT_RUN:"),
                         f"{where}: invalid dtype declaration verdict {verdict!r}")
            else:
                _require(verdict in ("TRANSLATED", "COMPOSED", "SUPPLIED", "NOT_TRANSLATED") or
                         (operation == "NOT_RUN" and verdict.startswith("NOT_RUN:")),
                         f"{where}: invalid {family} declaration verdict {verdict!r}")
                if operation != "NOT_RUN":
                    op_names[lane][family].add(operation)
            key = (lane, family, operation)
            _require(key not in declarations, f"{where}: duplicate primitive declaration {key}")
            declarations[key] = verdict
        elif line.startswith("PRIMITIVE_DECL_UNIVERSE "):
            parts = line.split()
            _require(len(parts) == 4, f"{where}: malformed PRIMITIVE_DECL_UNIVERSE line: {line}")
            _, lane, family, raw_count = parts
            _require(family in ("EXPR", "TENSOR"),
                     f"{where}: invalid primitive universe family {family!r}")
            _require(re.fullmatch(r"[0-9]+", raw_count) and int(raw_count) > 0,
                     f"{where}: primitive universe count must be a positive integer: {line}")
            key = (lane, family)
            _require(key not in universes, f"{where}: duplicate primitive universe marker {key}")
            universes[key] = int(raw_count)
        elif line.startswith("PRIMITIVE_DECL_TOTALS "):
            verdict, count = _parse_totals_line(line, "PRIMITIVE_DECL_TOTALS", where)
            _require(verdict not in declared_totals, f"{where}: duplicate primitive declaration total: {line}")
            declared_totals[verdict] = count
        elif line.startswith("PRIMITIVE_ROW "):
            # PRIMITIVE_ROW <EXPR|TENSOR> <primitive> <row>, or
            # PRIMITIVE_ROW <EXPR|TENSOR> <primitive> NONE:<reason> -- lane-independent. <reason> is
            # free text (pickExprRowFor/pickTensorRowFor's noneReason, may contain spaces/parens)
            # and runs to end of line verbatim; a plain <row> is always one token.
            parts = line.split(" ", 3)
            _require(len(parts) == 4, f"{where}: malformed PRIMITIVE_ROW line: {line}")
            _, family, primitive, row = parts
            _require(family in ("EXPR", "TENSOR"), f"{where}: invalid PRIMITIVE_ROW family {family!r}: {line}")
            key = (family, primitive)
            _require(key not in rows, f"{where}: duplicate PRIMITIVE_ROW {key}")
            if row.startswith("NONE:"):
                rows[key] = {"row": None, "reason": row[len("NONE:"):]}
            else:
                _require(re.fullmatch(r"\S+", row), f"{where}: invalid PRIMITIVE_ROW row name {row!r}: {line}")
                rows[key] = {"row": row, "reason": None}
        elif line.startswith("PRIMITIVE_WITNESS "):
            # PRIMITIVE_WITNESS <EXPR|TENSOR> <primitive> <dtypeLabel> <row>, or - NONE.
            parts = line.split()
            _require(len(parts) == 5, f"{where}: malformed PRIMITIVE_WITNESS line: {line}")
            _, family, primitive, dtype_label, row = parts
            _require(family in ("EXPR", "TENSOR"), f"{where}: invalid PRIMITIVE_WITNESS family {family!r}: {line}")
            key = (family, primitive)
            if dtype_label == "-":
                _require(row == "NONE", f"{where}: malformed PRIMITIVE_WITNESS no-witness line: {line}")
                witnesses.setdefault(key, [])
            else:
                _require(row != "NONE", f"{where}: PRIMITIVE_WITNESS names a dtype with no row: {line}")
                witnesses.setdefault(key, []).append({"dtype": dtype_label, "row": row})
        elif line.startswith("PRIMITIVE_DECL"):
            raise CoverageError(f"{where}: malformed primitive declaration line: {line}")
    _require(declared_totals, f"{where}: primitive declaration report has no totals")
    observed = Counter(verdict.split(":", 1)[0]
                       for verdict in list(declarations.values()) + list(domains.values()))
    _require(dict(observed) == declared_totals,
             f"{where}: primitive declaration totals disagree with declaration rows")
    for (lane, family), count in universes.items():
        names = op_names[lane][family]
        _require(len(names) == count,
                 f"{where}: {lane} {family} universe says {count} but {len(names)} distinct primitives "
                 f"were declared")
    return {"declarations": declarations, "domains": domains, "universes": universes,
            "rows": rows, "witnesses": witnesses}


def _verdict_family(verdict):
    """countVerdict()'s own key: the colon prefix, then (if it still has a space) the first word.

    Matches KernelPrimitiveConformance.cpp's countVerdict exactly: most verdicts are
    "TOKEN:detail" (colon-truncated), but the three-argument SAMPLE_INVALID call sites pass the
    bare literal "SAMPLE_INVALID" to countVerdict while printing "SAMPLE_INVALID <message>" (a
    space, never a colon) to the report line -- so a verdict with no colon is truncated at its
    first space instead.
    """
    return verdict.split(":", 1)[0].split(" ", 1)[0]


def parse_primitive_conformance_report(text, where):
    """Parse the exact ABI of formatPrimitiveConformanceReport() (KernelPrimitiveConformance.cpp):
    PRIMITIVE_CELL / PRIMITIVE_CELL_TOTALS / PRIMITIVE_PROBE_TARGET, GEOMETRY_CELL /
    GEOMETRY_CELL_TOTALS, and CONVERSION_CELL / CONVERSION_CELL_TOTALS (ADR-0165).

    Every PRIMITIVE_CELL/CONVERSION_CELL/GEOMETRY_CELL cell is native-vs-reference ("both" mode):
    it proves the shared semantics/native realization of a primitive, never a per-lane
    realization. Callers must report these as NATIVE_REFERENCE_* cells, never as lane execution
    evidence -- see build_primitive_model.
    """
    cells, cell_totals, probe_targets = {}, {}, {}
    geometry_cells, geometry_totals = {}, {}
    conversion_cells, conversion_totals = {}, {}
    harness_selfchecks = {}
    reinterpret_cells, reinterpret_totals = {}, {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("PRIMITIVE_CELL_TOTALS "):
            verdict, count = _parse_totals_line(line, "PRIMITIVE_CELL_TOTALS", where)
            _require(verdict not in cell_totals, f"{where}: duplicate PRIMITIVE_CELL total: {line}")
            cell_totals[verdict] = count
        elif line.startswith("PRIMITIVE_CELL "):
            parts = line.split(" ", 4)
            _require(len(parts) == 5, f"{where}: malformed PRIMITIVE_CELL line: {line}")
            _, probe, dtype_label, mode, verdict = parts
            _require(mode == "both", f"{where}: unexpected PRIMITIVE_CELL mode {mode!r}: {line}")
            key = (probe, dtype_label)
            _require(key not in cells, f"{where}: duplicate PRIMITIVE_CELL {key}")
            cells[key] = verdict
        elif line.startswith("PRIMITIVE_PROBE_TARGET "):
            parts = line.split()
            _require(len(parts) == 4, f"{where}: malformed PRIMITIVE_PROBE_TARGET line: {line}")
            _, probe, family, primitive = parts
            _require(family in ("EXPR", "TENSOR", "STRUCTURAL"),
                     f"{where}: invalid PRIMITIVE_PROBE_TARGET family {family!r}: {line}")
            _require(probe not in probe_targets or probe_targets[probe] == (family, primitive),
                     f"{where}: conflicting PRIMITIVE_PROBE_TARGET for {probe!r}: {line}")
            probe_targets[probe] = (family, primitive)
        elif line.startswith("HARNESS_TRUTH_SELFCHECK "):
            # KernelPrimitiveConformance.cpp: the reference harness's fp64-truth verdict
            # (ReferenceTruthVerdict.h) on CONSTRUCTED inputs, "HARNESS_TRUTH_SELFCHECK <case> <text>".
            # A witness of the verdict function itself, not any op's accuracy and not lane evidence.
            parts = line.split(" ", 2)
            _require(len(parts) == 3 and re.fullmatch(r"[a-z][a-z0-9_]*", parts[1]),
                     f"{where}: malformed HARNESS_TRUTH_SELFCHECK line: {line}")
            _require(parts[1] not in harness_selfchecks,
                     f"{where}: duplicate HARNESS_TRUTH_SELFCHECK case {parts[1]!r}")
            harness_selfchecks[parts[1]] = parts[2]
        elif line.startswith("GEOMETRY_CELL_TOTALS "):
            verdict, count = _parse_totals_line(line, "GEOMETRY_CELL_TOTALS", where)
            _require(verdict not in geometry_totals, f"{where}: duplicate GEOMETRY_CELL total: {line}")
            geometry_totals[verdict] = count
        elif line.startswith("GEOMETRY_CELL "):
            parts = line.split(" ", 3)
            _require(len(parts) == 4, f"{where}: malformed GEOMETRY_CELL line: {line}")
            _, probe, dtype_label, verdict = parts
            key = (probe, dtype_label)
            _require(key not in geometry_cells, f"{where}: duplicate GEOMETRY_CELL {key}")
            geometry_cells[key] = verdict
        elif line.startswith("CONVERSION_CELL_TOTALS "):
            verdict, count = _parse_totals_line(line, "CONVERSION_CELL_TOTALS", where)
            _require(verdict not in conversion_totals, f"{where}: duplicate CONVERSION_CELL total: {line}")
            conversion_totals[verdict] = count
        elif line.startswith("CONVERSION_CELL "):
            parts = line.split(" ", 4)
            _require(len(parts) == 5, f"{where}: malformed CONVERSION_CELL line: {line}")
            _, from_label, to_label, mode, verdict = parts
            _require(mode == "both", f"{where}: unexpected CONVERSION_CELL mode {mode!r}: {line}")
            key = (from_label, to_label)
            _require(key not in conversion_cells, f"{where}: duplicate CONVERSION_CELL {key}")
            conversion_cells[key] = verdict
        elif line.startswith("REINTERPRET_CELL_TOTALS "):
            verdict, count = _parse_totals_line(line, "REINTERPRET_CELL_TOTALS", where)
            _require(verdict not in reinterpret_totals, f"{where}: duplicate REINTERPRET_CELL total: {line}")
            reinterpret_totals[verdict] = count
        elif line.startswith("REINTERPRET_CELL "):
            # KernelPrimitiveConformance.cpp: the bitcast row at each (from, to) pair,
            # "REINTERPRET_CELL <from> <to> <mode> <verdict>"; <mode> is both | native | none.
            parts = line.split(" ", 4)
            _require(len(parts) == 5, f"{where}: malformed REINTERPRET_CELL line: {line}")
            _, from_label, to_label, mode, verdict = parts
            _require(mode in ("both", "native", "none"),
                     f"{where}: unexpected REINTERPRET_CELL mode {mode!r}: {line}")
            key = (from_label, to_label)
            _require(key not in reinterpret_cells, f"{where}: duplicate REINTERPRET_CELL {key}")
            reinterpret_cells[key] = {"mode": mode, "verdict": verdict}
        else:
            raise CoverageError(f"{where}: unrecognized primitive conformance line: {line}")
    _require(cell_totals, f"{where}: primitive conformance report has no PRIMITIVE_CELL_TOTALS")
    observed = Counter(_verdict_family(v) for v in cells.values())
    _require(dict(observed) == cell_totals, f"{where}: PRIMITIVE_CELL totals disagree with cell rows")
    if geometry_cells or geometry_totals:
        observed_geo = Counter(_verdict_family(v) for v in geometry_cells.values())
        _require(dict(observed_geo) == geometry_totals, f"{where}: GEOMETRY_CELL totals disagree with cell rows")
    if conversion_cells or conversion_totals:
        observed_conv = Counter(_verdict_family(v) for v in conversion_cells.values())
        _require(dict(observed_conv) == conversion_totals,
                 f"{where}: CONVERSION_CELL totals disagree with cell rows")
    if reinterpret_cells or reinterpret_totals:
        observed_reint = Counter(_verdict_family(c["verdict"]) for c in reinterpret_cells.values())
        _require(dict(observed_reint) == reinterpret_totals,
                 f"{where}: REINTERPRET_CELL totals disagree with cell rows")
    return {"cells": cells, "cellTotals": cell_totals, "probeTargets": probe_targets,
            "geometryCells": geometry_cells, "geometryTotals": geometry_totals,
            "conversionCells": conversion_cells, "conversionTotals": conversion_totals,
            "harnessSelfChecks": harness_selfchecks,
            "reinterpretCells": reinterpret_cells, "reinterpretTotals": reinterpret_totals}


def load_census(path):
    where = str(path)
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(f"{where}: cannot read census: {exc}")
    _require(isinstance(doc, dict) and doc.get("schema") == CENSUS_SCHEMA,
             f"{where}: not a {CENSUS_SCHEMA} document")
    _require(doc.get("schemaVersion") == SCHEMA_VERSION, f"{where}: unsupported schemaVersion {doc.get('schemaVersion')!r}")
    artifact = _str_field(doc, "artifact", where)
    native = doc.get("native")
    _require(isinstance(native, dict), f"{where}: missing native export")
    _require(isinstance(native.get("identities"), list) and native["identities"],
             f"{where}: native export has no identities")
    _require(isinstance(native.get("cells"), list), f"{where}: native export has no cells array")
    _require(native.get("denominator") == len(native["identities"]),
             f"{where}: native denominator {native.get('denominator')} != {len(native['identities'])} identities")
    report = doc.get("report")
    _require(isinstance(report, str) and report, f"{where}: missing report text")
    issues = doc.get("catalogIssueCount")
    _require(isinstance(issues, int) and not isinstance(issues, bool), f"{where}: catalogIssueCount must be an integer")
    result = {
        "path": where,
        "artifact": artifact,
        "meta": {key: doc.get(key) for key in
                 ("nativeOpsClass", "backendClass", "buildFingerprint", "createdAt", "gitCommit", "gitDirty")},
        "catalogIssueCount": issues,
        "native": native,
        "report": parse_report_text(report, where),
        "primitiveDeclarations": None,
        "primitiveConformance": None,
    }
    if "primitiveDeclarationReport" in doc:
        primitive_report = doc["primitiveDeclarationReport"]
        _require(isinstance(primitive_report, str),
                 f"{where}: primitiveDeclarationReport must be a string")
        result["primitiveDeclarations"] = parse_primitive_declaration_report(
            primitive_report, f"{where}: primitiveDeclarationReport")
    if "primitiveConformanceReport" in doc:
        conformance_report = doc["primitiveConformanceReport"]
        _require(isinstance(conformance_report, str),
                 f"{where}: primitiveConformanceReport must be a string")
        result["primitiveConformance"] = parse_primitive_conformance_report(
            conformance_report, f"{where}: primitiveConformanceReport")
    return result


def load_ledger(path):
    where = str(path)
    records = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CoverageError(f"{where}: cannot read ledger: {exc}")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        at = f"{where}:{number}"
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CoverageError(f"{at}: malformed ledger line: {exc}")
        _require(isinstance(rec, dict) and rec.get("schema") == LEDGER_SCHEMA, f"{at}: not a {LEDGER_SCHEMA} record")
        _require(rec.get("schemaVersion") == SCHEMA_VERSION, f"{at}: unsupported schemaVersion {rec.get('schemaVersion')!r}")
        _str_field(rec, "artifact", at)
        _str_field(rec, "test", at)
        status = _str_field(rec, "status", at)
        _require(status in LEDGER_STATUSES, f"{at}: unknown test status {status!r}")
        cells = rec.get("cells")
        _require(isinstance(cells, list), f"{at}: cells must be an array")
        fingerprints = set()
        for cell in cells:
            _require(isinstance(cell, dict), f"{at}: ledger cell must be an object")
            for name in ("lane", "identity", "dtype"):
                _str_field(cell, name, at)
            mode = _str_field(cell, "mode", at)
            _require(mode in LEDGER_MODES, f"{at}: unknown execution mode {mode!r}")
            executed = _count_field(cell, "executed", at)
            failed = _count_field(cell, "failed", at)
            _require(executed + failed > 0, f"{at}: a ledger cell must record at least one execution")
            failure = cell.get("failure", "")
            _require(isinstance(failure, str), f"{at}: failure must be a string")
            _require(failed == 0 or failure, f"{at}: a failed execution must carry its failure reason")
            # ADR-0151 section 3: OpCoverageLedger.cpp stamps every drained cell with
            # buildInfoFingerprint() -- the same authority a census's "buildFingerprint" comes
            # from. A legacy (pre-fingerprint) ledger cell simply has no such field; a record
            # whose cells disagree among themselves on the fingerprint is a different, harder
            # error than either of those (malformed/contradictory evidence), so it fails loudly
            # rather than being guessed at.
            fingerprint = cell.get("buildFingerprint")
            if fingerprint is not None:
                _require(isinstance(fingerprint, str) and fingerprint,
                          f"{at}: cell buildFingerprint must be a non-empty string")
                fingerprints.add(fingerprint)
        _require(len(fingerprints) <= 1,
                  f"{at}: ledger record mixes multiple build fingerprints {sorted(fingerprints)}")
        # None means no cell carried a buildFingerprint at all (legacy/pre-fingerprint ledger,
        # or a record with no cells); build_model() treats that as UNSTAMPED_LEDGER.
        rec["buildFingerprint"] = next(iter(fingerprints), None)
        records.append(rec)
    _require(records, f"{where}: ledger has no records")
    return records


def load_run(path):
    """run.json written by collect.sh: the source tree the evidence was collected from."""
    where = str(path)
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(f"{where}: cannot read run metadata: {exc}")
    _require(isinstance(doc, dict) and doc.get("schema") == RUN_SCHEMA, f"{where}: not a {RUN_SCHEMA} document")
    _require(doc.get("schemaVersion") == SCHEMA_VERSION, f"{where}: unsupported schemaVersion {doc.get('schemaVersion')!r}")
    return {"path": where, "gitCommit": _str_field(doc, "gitCommit", where),
            "gitDirty": _bool_field(doc, "gitDirty", where), "collectedAt": _str_field(doc, "collectedAt", where)}


def load_layer_inventory(path):
    """Load optional source-audited evidence; ordinary census inputs remain sufficient."""
    where = str(path)
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(f"{where}: cannot read layer inventory: {exc}")
    _require(isinstance(doc, dict) and doc.get("schema") == LAYER_SCHEMA,
             f"{where}: not a {LAYER_SCHEMA} document")
    _require(doc.get("schemaVersion") == LAYER_SCHEMA_VERSION,
             f"{where}: unsupported layer schemaVersion {doc.get('schemaVersion')!r}")
    return doc


TEST_RESULT_STATUSES = {"PASS", "FAIL", "ABORT", "SKIP"}
# Java Instant.toString(): "2026-11-09T02:30:00.123456789Z" (fractional seconds 0-9 digits, "Z").
_TEST_RESULT_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?Z$")


def _parse_test_result_ts(ts):
    """Parse a TestResultStore "ts" field into a float epoch usable for `<`/`>` ordering.

    Returns None if ts is missing or does not match the expected Instant.toString() shape --
    such a record can never be treated as "the latest" relative to one with a real timestamp
    (see build_primitive_model).
    """
    if not isinstance(ts, str):
        return None
    m = _TEST_RESULT_TS_RE.match(ts)
    if not m:
        return None
    year, month, day, hour, minute, second, frac = m.groups()
    dt = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second), tzinfo=timezone.utc)
    epoch = dt.timestamp()
    if frac:
        epoch += float(f"0.{frac}")
    return epoch


def load_test_results(path):
    """Parse one TestResultRecorderExtension JSONL file (~/.dl4j/test-results/*.jsonl).

    Each line is an independent, self-contained JSON object (TestResultStore.appendResult).
    A line whose "type" is not "test" (e.g. a milestone record from appendMilestone) is a
    different, valid record kind and is skipped -- never treated as malformed. A line that IS
    a test record but fails to parse, or lacks a required field, fails closed.

    "ts" (write timestamp) and "commit" (build identity) are read opportunistically, not
    required: TestResultStore has always written both, but a record missing either is still a
    valid test outcome -- it just cannot be ordered against other evidence for the same case, or
    grouped by build. See build_primitive_model's latest-evidence-per-case join.
    """
    where = str(path)
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CoverageError(f"{where}: cannot read test results: {exc}")
    records = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        at = f"{where}:{number}"
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CoverageError(f"{at}: malformed test-result line: {exc}")
        _require(isinstance(rec, dict), f"{at}: test-result line is not a JSON object")
        if rec.get("type") != "test":
            continue
        test_class = _str_field(rec, "testClass", at)
        status = _str_field(rec, "status", at)
        _require(status in TEST_RESULT_STATUSES, f"{at}: unknown test status {status!r}")
        error = rec.get("error")
        _require(error is None or isinstance(error, str), f"{at}: error must be a string when present")
        records.append({
            "path": where, "line": number, "testClass": test_class,
            "testMethod": rec.get("testMethod"), "displayName": rec.get("displayName"),
            "status": status, "backend": rec.get("backend"),
            "error": error,
            "ts": rec.get("ts"), "tsSort": _parse_test_result_ts(rec.get("ts")),
            "commit": rec.get("commit"),
        })
    return records


def collect_test_results(paths):
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found = sorted(path.glob("*.jsonl"))
            _require(found, f"{path}: no .jsonl test-result files")
            files.extend(found)
        elif path.suffix == ".jsonl":
            files.append(path)
        else:
            raise CoverageError(f"{path}: expected a test-results .jsonl file or a directory")
    records = []
    for f in files:
        records.extend(load_test_results(f))
    return records


def test_results_scope(test_results):
    """Explicit scope of the test-result evidence this run actually joined: which files, how many
    records, and the ts range. A report run's --test-results is already an explicit file/directory
    list (never an implicit "all of ~/.dl4j/test-results history" default), so this exists only to
    make that scope visible in summary.md rather than implicit -- the per-case "latest wins" rule
    (build_primitive_model, delegation_backends.scan_parity_case_results) resolves within exactly
    this scope, so knowing the scope is part of knowing what the numbers mean.
    """
    if not test_results:
        return None
    files = sorted({rec["path"] for rec in test_results})
    timestamped = sorted((rec["ts"] for rec in test_results if rec.get("tsSort") is not None),
                         key=_parse_test_result_ts)
    return {
        "fileCount": len(files), "files": files, "recordCount": len(test_results),
        "earliestTs": timestamped[0] if timestamped else None,
        "latestTs": timestamped[-1] if timestamped else None,
    }


# --------------------------------------------------------------------------- native dtype sweep worklist
#
# NativeDeclarableDtypeSweepTest starts every failing cell's message with
# "<CLASS>: declarable/<op> dtype=<d>" so the failures aggregate mechanically. The CLASS token says
# WHO owns the fix (a missing KernelSpec row, a missing catalog builder, a native op that ignores
# its requested output dtype, a graph-path/ladder/determinism mismatch ...), which is the question
# "how much is left" has to answer -- a flat failing-cell count hides that 4000+ cells can be one
# worklist line per op. Grammar mirrored (not imported) by tools/agent-workflow/coverage_ledger.py.
NATIVE_SWEEP_TEST_CLASS = "NativeDeclarableDtypeSweepTest"
NATIVE_SWEEP_FAILURE_CLASSES = (
    "NO_KERNELSPEC_ROW", "NEEDS_BUILDER", "CATALOG_DRIFT", "UNKNOWN_NATIVE_DTYPE_CODE", "NO_OUTPUTS",
    "OUTPUT_DTYPE_IGNORED", "REFERENCE_PATH_MISMATCH", "LADDER_MISMATCH", "NONDETERMINISTIC")
# A sweep failure whose message carries no "<CLASS>: declarable/<op> dtype=<d>" prefix (a crash, a
# native exception, a harness bug). Counted and shown, never dropped: it is a failing cell too.
NATIVE_SWEEP_UNCLASSIFIED = "UNCLASSIFIED"
NATIVE_SWEEP_FAILURE_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*): declarable/([A-Za-z0-9_.\-]+) dtype=([A-Za-z0-9_]+)")


def parse_native_sweep_failure(text):
    """(class, op, dtype) from a sweep failure message, or None if it has no class prefix.

    The first match wins, so a message that merely quotes another failure later on is attributed to
    its own leading class. Any UPPER_SNAKE token is accepted (not only NATIVE_SWEEP_FAILURE_CLASSES)
    so a class the test adds tomorrow groups correctly before this tool is taught its name.
    """
    if not isinstance(text, str):
        return None
    m = NATIVE_SWEEP_FAILURE_RE.search(text)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def _native_sweep_class_order(name):
    known = NATIVE_SWEEP_FAILURE_CLASSES
    return (0, known.index(name)) if name in known else (1, 0)


def build_native_sweep(test_results, artifact_names=()):
    """Group the sweep's latest failing cells by leading class token, per op, per backend.

    Latest result per concrete case wins (same rule as the primitive join: a rerun supersedes, never
    adds), so a cell fixed and rerun stops being counted. A "cell" is a distinct (op, dtype); one
    case maps to one cell. Returns None when no record of the sweep class was loaded -- the view is
    UNAVAILABLE, never zero.

    Per backend: status counts of the sweep's cases, the number of distinct failing cells, the
    number of failures with no class prefix, and `classes` -- each {class, cells, ops, perOp} with
    perOp = [{op, cells, dtypes}] largest first.
    """
    latest = {}
    for rec in test_results:
        if rec["testClass"].rsplit(".", 1)[-1] != NATIVE_SWEEP_TEST_CLASS:
            continue
        key = (rec.get("backend"), rec.get("testMethod"), rec.get("displayName"))
        incumbent = latest.get(key)
        if incumbent is None or _later_test_result(rec, incumbent):
            latest[key] = rec
    if not latest:
        return None
    by_backend = defaultdict(lambda: {"status": Counter(), "cells": set(), "unclassified": 0,
                                       "classes": defaultdict(lambda: defaultdict(set))})
    for rec in latest.values():
        entry = by_backend[rec.get("backend") or "(unknown)"]
        entry["status"][rec["status"]] += 1
        if rec["status"] != "FAIL":
            continue
        parsed = parse_native_sweep_failure(rec.get("error"))
        if parsed is None:
            entry["unclassified"] += 1
            continue
        cls, op, dtype = parsed
        entry["classes"][cls][op].add(dtype)
        entry["cells"].add((op, dtype))
    result = {}
    for backend, entry in sorted(by_backend.items()):
        classes = []
        for cls, ops in entry["classes"].items():
            per_op = sorted(({"op": op, "cells": len(dtypes), "dtypes": sorted(dtypes)} for op, dtypes in ops.items()),
                            key=lambda item: (-item["cells"], item["op"]))
            classes.append({"class": cls, "cells": sum(item["cells"] for item in per_op),
                            "ops": len(per_op), "perOp": per_op})
        classes.sort(key=lambda c: (_native_sweep_class_order(c["class"]), -c["cells"], c["class"]))
        result[backend] = {
            "backend": backend, "artifact": _backend_artifact(backend, artifact_names),
            "cases": dict(sorted(entry["status"].items())),
            "failingCells": len(entry["cells"]) + entry["unclassified"],
            "unclassified": entry["unclassified"], "classes": classes,
        }
    return result


def native_sweep_for_artifact(model, artifact):
    """The sweep summaries whose backend maps to `artifact`, or [] (also for pre-sweep models)."""
    sweep = model.get("nativeSweep") or {}
    return [entry for entry in sweep.values() if entry["artifact"] == artifact]


def render_native_sweep_lines(w, entry, top, indent=""):
    """One backend's sweep worklist as markdown bullets: a headline, then class -> ops -> cells."""
    cases = ", ".join(f"{status}={n}" for status, n in entry["cases"].items()) or "none"
    w(f"{indent}- native dtype sweep `{md_escape(entry['backend'])}`: **{entry['failingCells']} failing cell(s)** "
      f"(cases: {cases})\n")
    for cls in entry["classes"]:
        shown = ", ".join(f"`{md_escape(item['op'])}` ({item['cells']})" for item in cls["perOp"][:top])
        more = f" ... {len(cls['perOp']) - top} more ops" if len(cls["perOp"]) > top else ""
        w(f"{indent}  - `{md_escape(cls['class'])}`: {cls['cells']} cell(s) over {cls['ops']} op(s): {shown}{more}\n")
    if entry["unclassified"]:
        w(f"{indent}  - `{NATIVE_SWEEP_UNCLASSIFIED}`: {entry['unclassified']} failing case(s) with no "
          "`<CLASS>: declarable/<op> dtype=<d>` prefix (crash or harness failure; read the test log)\n")


def render_native_sweep_section(w, sweep, top):
    w("\n## Native dtype sweep: what is left (failing cells by class)\n\n")
    if not sweep:
        w(f"No `{NATIVE_SWEEP_TEST_CLASS}` results were loaded; this view is UNAVAILABLE, not zero.\n")
        return
    w("A cell is a distinct (op, dtype). The class token is the first word of the failure message and names who "
      "owns the fix; classes are listed in the test's own order, unknown ones last.\n\n")
    for entry in sweep.values():
        render_native_sweep_lines(w, entry, top)


def collect_inputs(paths):
    censuses, ledgers, runs = [], [], []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            census_files = sorted(path.glob("census-*.json"))
            ledger_files = sorted(path.glob("ledger-*.jsonl"))
            _require(census_files or ledger_files, f"{path}: no census-*.json or ledger-*.jsonl files")
            censuses.extend(census_files)
            ledgers.extend(ledger_files)
            if (path / "run.json").is_file():
                runs.append(load_run(path / "run.json"))
        elif path.suffix == ".jsonl":
            ledgers.append(path)
        elif path.suffix == ".json":
            censuses.append(path)
        else:
            raise CoverageError(f"{path}: expected a census .json, a ledger .jsonl or a directory")
    _require(censuses, "at least one census is required; a ledger alone has no denominator")
    return [load_census(p) for p in censuses], [(str(p), load_ledger(p)) for p in ledgers], runs


# --------------------------------------------------------------------------- model

def _cell_key(artifact, lane, identity, dtype):
    return f"{artifact}|{lane}|{identity}|{dtype}"


def _split_mask(mask):
    return [d for d in mask.split(",") if d] if mask else []


def honesty_problems(native, artifact):
    """Port of KernelLaneCoverageTest#nativeCoverageHonestyProblems, applied to every census."""
    problems = []
    seen = set()
    observed = {}
    listed = {(c.get("lane"), c.get("identity"), c.get("dtype")) for c in native["cells"]}
    for evidence in native.get("observations", []):
        key = (evidence.get("lane"), evidence.get("identity"), evidence.get("dtype"))
        if key not in listed:
            problems.append(f"observed signature absent from native denominator matrix {key}")
        flags = observed.setdefault(key, set())
        for phase in ("generated", "compiled", "executed", "cached"):
            if evidence.get(phase) is True:
                flags.add(phase)
        if (evidence.get("compiled") or evidence.get("executed")) and not evidence.get("artifact"):
            problems.append(f"successful artifact evidence lacks identity {key}")
        # A keyed row's evidence (ADR-0196: cast, bitcast, ggml_dequantize) carries "<BASE>><TARGET>": the base is
        # the storage it read, the target the type it wrote output 0 at (nativeCoverageCellKey).
        base, keyed, target = str(evidence.get("dtype") or "").partition(">")
        storage = evidence.get("inputs") or evidence.get("outputs") or ""
        if not storage or storage.split(",")[0] != base:
            problems.append(f"observed dtype differs from actual native storage signature {key}")
        if keyed and (evidence.get("outputs") or "").split(",")[0] != target:
            problems.append(f"observed target differs from actual native output storage {key}")
    for cell in native["cells"]:
        key = f"{cell.get('lane')} {cell.get('identity')} {cell.get('dtype')}"
        if key in seen:
            problems.append(f"duplicate cell {key}")
        seen.add(key)
        if cell.get("admitted"):
            if not cell.get("declared"):
                problems.append(f"ADMITTED without DECLARED {key}")
            if not cell.get("productionAdmitted"):
                problems.append(f"ADMITTED despite production decline {key}")
            # A SUPPLY cell is the lane serving the slot with the slot's own native op (ADR-0184): it is reported
            # beside admission, so an export that flags one admitted counts a native supply as an admission.
            if cell.get("verdict") == SUPPLY_VERDICT:
                problems.append(f"SUPPLY counted as admitted {key}")
            elif cell.get("verdict") not in ("CENTRAL_TYPED_ADMISSION", "EMIT"):
                problems.append(f"ADMITTED without central typed admission {key}")
            if not cell.get("typedProbeVerified"):
                problems.append(f"ADMITTED without a verified typed admission walk {key}")
        flags = observed.get((cell.get("lane"), cell.get("identity"), cell.get("dtype")), set())
        # Old exports have no observation fields and cannot attest to these
        # phases. New exports must match the exact production identity/dtype,
        # never a row-wide witness or a successful synthetic admission.
        if "emitted" in cell and cell["emitted"] != bool(flags & {"generated", "compiled", "executed"}):
            problems.append(f"EMITTED without matching production signature {key}")
        if cell.get("buildVerified") != ("compiled" in flags) and "buildVerified" in cell:
            problems.append(f"BUILD receipt mismatch {key}")
        if cell.get("executed") != ("executed" in flags) and "observations" in native:
            problems.append(f"EXECUTION receipt mismatch {key}")
        if cell.get("executed") and cell.get("executionEvidence") == "NOT_OBSERVED":
            problems.append(f"EXECUTED without a receipt {key}")
        # A rowless cell is NO_ROW, or -- ADR-0169 -- a NATIVE_DEFERRED cell of an exempt identity that names its
        # exemption (fixture / opaque-native). Anything else rowless is a producer that lost the reason.
        exempt = cell.get("verdict") == NATIVE_DEFERRED and (cell.get("cause") or "").startswith(
            (FIXTURE_NOT_PRODUCT_OP_PREFIX, NATIVE_DEFERRED_PREFIX))
        if not cell.get("declared") and cell.get("cause") != "NO_ROW" and not exempt:
            problems.append(f"missing row was not reported as NO_ROW {key}")
    return [{"rule": "HONESTY", "severity": ERROR, "artifact": artifact, "detail": p} for p in problems]


def _canonical_native_ops(identities):
    """Collapse declarable aliases while retaining legacy family/op-number identities."""
    ops, identity_to_key = {}, {}
    for identity, entry in identities.items():
        kind = entry.get("kind") or "UNKNOWN"
        primary = entry.get("primary")
        name = primary if kind in ("DECLARABLE", "LOGIC") and primary else identity
        key = (kind, name)
        op = ops.setdefault(key, {"kind": kind, "name": name, "identities": [], "rows": set()})
        op["identities"].append(identity)
        row = entry.get("row")
        if row and row not in ("-", "?"):
            op["rows"].add(str(row))
        identity_to_key[identity] = key
    return ops, identity_to_key


def _layer_source(obj, name, where):
    return _str_field(obj, name, where)


CENTRAL_PROGRAM_SCHEMA_VERSION = 1
# ADR-0169 adds NATIVE_DEFERRED (a CONTROL/LIST/HOST_EFFECT row, or an OPAQUE_NATIVE exempt op: the plan runs it, no
# shared kernel program exists or is wanted) and FIXTURE_NOT_PRODUCT_OP (an exempt test fixture, no row). Both are
# conclusive: they are neither implemented nor not-implemented nor unresolved work.
CENTRAL_PROGRAM_STATUSES = {"SHARED_PROGRAM", "NO_ROW", "NO_SHARED_PROGRAM", "UNKNOWN",
                            NATIVE_DEFERRED, FIXTURE_NOT_PRODUCT_OP}
CENTRAL_PROGRAM_SOURCE = "KernelLaneCoverage.cpp::centralLaneCoverage dispatchSlot(sample).hasProgram before lane admission"


def _central_program_semantics(census):
    """Validate and summarize the native producer's per-identity/dtype dispatch evidence."""
    artifact, native = census["artifact"], census["native"]
    raw = native.get("centralProgramEvidence")
    if raw is None:
        return None
    where = f"{census['path']}: native.centralProgramEvidence"
    _require(isinstance(raw, dict), f"{where}: expected an object")
    _require(raw.get("schemaVersion") == CENTRAL_PROGRAM_SCHEMA_VERSION,
             f"{where}: unsupported schemaVersion {raw.get('schemaVersion')!r}")
    source = _str_field(raw, "source", where)
    _require(source == CENTRAL_PROGRAM_SOURCE, f"{where}: unexpected evidence source {source!r}")
    _require(_str_field(raw, "unit", where) == "native identity x native descriptor dtype",
             f"{where}: unexpected evidence unit")
    enumerated_complete = _bool_field(raw, "enumeratedComplete", where)
    fully_classified = _bool_field(raw, "fullyClassified", where)
    entry_count = _count_field(raw, "entryCount", where)
    unknown_count = _count_field(raw, "unknownCount", where)
    records = raw.get("entries")
    _require(isinstance(records, list), f"{where}: entries must be an array")

    identities = {}
    expected = set()
    for ident in native["identities"]:
        identity = _str_field(ident, "identity", where)
        _require(identity not in identities, f"{where}: duplicate census identity {identity!r}")
        kind = _str_field(ident, "kind", where)
        # LOGIC: a LogicOp subclass (registrar primary, no native body; SameDiff runs the control flow).
        _require(kind in ("DECLARABLE", "LEGACY", "LOGIC"), f"{where}: unsupported native identity kind {kind!r}")
        primary = _str_field(ident, "primary", where)
        mask = _str_field(ident, "nativeDtypeMask", where)
        dtypes = [dtype for dtype in mask.split(",") if dtype] if mask not in ("", "-") else ["NONE"]
        _require(len(dtypes) == len(set(dtypes)), f"{where}: duplicate native dtype in mask for {identity!r}")
        exemption = ident.get("exemption")
        _require(exemption is None or exemption in EXEMPTION_KINDS,
                 f"{where}: unsupported coverage exemption {exemption!r} for {identity!r}")
        identities[identity] = {"kind": kind, "primary": primary, "row": ident.get("row") or "-", "dtypes": dtypes,
                                "exemption": exemption}
        expected.update((identity, dtype) for dtype in dtypes)

    observed, unknown_observed = {}, 0
    for index, record in enumerate(records):
        at = f"{where}: entries[{index}]"
        _require(isinstance(record, dict), f"{at}: expected an object")
        identity = _str_field(record, "identity", at)
        _require(identity in identities, f"{at}: identity {identity!r} is not in the census")
        ident = identities[identity]
        _require(_str_field(record, "kind", at) == ident["kind"], f"{at}: kind conflicts with census identity")
        _require(_str_field(record, "primary", at) == ident["primary"], f"{at}: primary name conflicts with census identity")
        dtype = _str_field(record, "dtype", at)
        _require(dtype in ident["dtypes"], f"{at}: dtype {dtype!r} is outside the native descriptor mask")
        key = (identity, dtype)
        _require(key not in observed, f"{at}: duplicate identity/dtype evidence {key}")
        status = _str_field(record, "status", at)
        _require(status in CENTRAL_PROGRAM_STATUSES, f"{at}: invalid status {status!r}")
        profiles = _count_field(record, "dispatchProfiles", at)
        reason = record.get("reason")
        _require(isinstance(reason, str), f"{at}: reason must be a string")
        if status == "NO_ROW":
            _require(ident["row"] == "-", f"{at}: NO_ROW conflicts with registered census row {ident['row']!r}")
            _require(ident["exemption"] is None,
                     f"{at}: NO_ROW conflicts with the identity's {ident['exemption']} exemption")
        elif status in ("SHARED_PROGRAM", "NO_SHARED_PROGRAM"):
            _require(ident["row"] != "-", f"{at}: {status} requires a registered KernelSpec row")
        elif status == FIXTURE_NOT_PRODUCT_OP:
            _require(ident["row"] == "-" and ident["exemption"] == FIXTURE_NOT_PRODUCT_OP,
                     f"{at}: {status} requires a rowless identity exempted as {FIXTURE_NOT_PRODUCT_OP}")
        elif status == NATIVE_DEFERRED:
            # A body-less CONTROL/LIST/HOST_EFFECT row, or an OPAQUE_NATIVE exempt identity (no row).
            _require(ident["row"] != "-" or ident["exemption"] == "OPAQUE_NATIVE",
                     f"{at}: {status} requires a registered row or an OPAQUE_NATIVE exemption")
        _require(status != "UNKNOWN" or reason,
                 f"{at}: UNKNOWN status requires a reason")
        _require(status not in ("NO_ROW", "SHARED_PROGRAM", "NO_SHARED_PROGRAM", NATIVE_DEFERRED,
                                FIXTURE_NOT_PRODUCT_OP) or profiles > 0,
                 f"{at}: conclusive status requires a central dispatch profile")
        observed[key] = {"status": status, "reason": reason, "dispatchProfiles": profiles}
        unknown_observed += status == "UNKNOWN"

    _require(entry_count == len(records), f"{where}: entryCount does not match entries")
    _require(entry_count == len(expected) if enumerated_complete else entry_count <= len(expected),
             f"{where}: entry count conflicts with native descriptor dtype enumeration")
    _require(set(observed) <= expected, f"{where}: evidence includes an identity/dtype outside the census")
    if enumerated_complete:
        _require(set(observed) == expected, f"{where}: complete evidence must cover every census identity/dtype exactly once")
    _require(unknown_count == unknown_observed, f"{where}: unknownCount does not match UNKNOWN entries")
    _require(fully_classified == (enumerated_complete and set(observed) == expected and unknown_observed == 0),
             f"{where}: fullyClassified conflicts with the entry data")

    ops = {}
    identity_to_op = {}
    for identity, ident in identities.items():
        name = ident["primary"] if ident["kind"] in ("DECLARABLE", "LOGIC") else identity
        op_key = (ident["kind"], name)
        op = ops.setdefault(op_key, {"kind": ident["kind"], "name": name, "identities": [], "rows": set(), "entries": []})
        op["identities"].append(identity)
        if ident["row"] != "-":
            op["rows"].add(ident["row"])
        identity_to_op[identity] = op_key
        for dtype in ident["dtypes"]:
            evidence = observed.get((identity, dtype))
            op["entries"].append({"identity": identity, "dtype": dtype,
                                  "status": evidence["status"] if evidence else "UNREPORTED",
                                  "reason": evidence["reason"] if evidence else None})

    op_states, implemented, not_implemented, unresolved = {}, 0, 0, 0
    missing_row_ops, row_without_program_ops = 0, 0
    native_deferred_ops, fixture_ops = 0, 0
    op_details = []
    for key, op in sorted(ops.items()):
        statuses = [entry["status"] for entry in op["entries"]]
        if "SHARED_PROGRAM" in statuses:
            state = "SHARED_PROGRAM"
            implemented += 1
        elif statuses and all(status == NATIVE_DEFERRED for status in statuses):
            # ADR-0169: the plan executes the op; resolved, so neither not-implemented nor unresolved.
            state = NATIVE_DEFERRED
            native_deferred_ops += 1
        elif statuses and all(status == FIXTURE_NOT_PRODUCT_OP for status in statuses):
            state = FIXTURE_NOT_PRODUCT_OP
            fixture_ops += 1
        elif statuses and all(status == "NO_ROW" for status in statuses):
            state = "NO_ROW"
            not_implemented += 1
            missing_row_ops += 1
        elif statuses and all(status in ("NO_ROW", "NO_SHARED_PROGRAM") for status in statuses):
            state = "NO_SHARED_PROGRAM"
            not_implemented += 1
            row_without_program_ops += 1
        else:
            state = "UNKNOWN"
            unresolved += 1
            if "NO_SHARED_PROGRAM" in statuses:
                op["knownNoProgramDtypes"] = sum(s == "NO_SHARED_PROGRAM" for s in statuses)
        op_states[key] = state
        op_details.append({"kind": op["kind"], "name": op["name"], "identities": sorted(op["identities"]),
                           "rows": sorted(op["rows"]), "status": state,
                           "dtypes": op["entries"],
                           "knownNoProgramDtypes": op.get("knownNoProgramDtypes", 0)})

    alias_count = sum(max(0, len(op["identities"]) - 1) for op in ops.values())
    exact = enumerated_complete and fully_classified and set(observed) == expected and unresolved == 0
    return {
        "artifact": artifact, "status": "VERIFIED" if exact else "PARTIAL",
        "source": source, "unit": raw["unit"], "enumeratedComplete": enumerated_complete,
        "fullyClassified": fully_classified, "entryCount": entry_count,
        "unknownDtypeEntries": unknown_observed + len(expected - set(observed)),
        "registeredNativeOps": len(ops), "declarableAliasIdentitiesDeduplicated": alias_count,
        "implementedBySharedKernelSpecOps": implemented if exact else None,
        "knownImplementedOps": implemented, "knownWithoutSharedProgramOps": not_implemented,
        "rowWithoutSharedProgramOps": row_without_program_ops if exact else None,
        "knownRowWithoutSharedProgramOps": row_without_program_ops,
        "missingKernelSpecRowOps": missing_row_ops,
        # ADR-0169: ops the plan executes natively (CONTROL/LIST/HOST_EFFECT rows, OPAQUE_NATIVE exemptions) and
        # exempt test fixtures: counted here so the exempt population stays visible, in no other bucket.
        "nativeDeferredOps": native_deferred_ops,
        "fixtureNotProductOps": fixture_ops,
        "unresolvedUniqueNativeOps": unresolved,
        "unreportedUniqueNativeOps": sum(state == "UNKNOWN" for state in op_states.values()),
        "uniqueKernelSpecRows": len({row for op in ops.values() for row in op["rows"]}),
        "ops": op_details, "_opStates": op_states,
        "requiredEvidence": None if exact else "complete native identity/dtype centralProgramEvidence with conclusive dispatch results",
    }


def build_coverage_layers(censuses, identities, inventory=None):
    """Report semantic, lowering, and delegation evidence without conflating their units."""
    _require(inventory is None or isinstance(inventory, dict), "layer inventory must be an object")
    ops, identity_to_key = _canonical_native_ops(identities)
    total_ops = len(ops)
    known_programs = {}
    native_input = inventory.get("nativeOps") if inventory else None
    if native_input is not None:
        where = "layer inventory nativeOps"
        _require(isinstance(native_input, dict), f"{where}: expected an object")
        complete = _bool_field(native_input, "complete", where)
        source = _layer_source(native_input, "source", where)
        records = native_input.get("ops")
        _require(isinstance(records, list), f"{where}: ops must be an array")
        for record in records:
            _require(isinstance(record, dict), f"{where}: op entry must be an object")
            identity = _str_field(record, "identity", where)
            _require(identity in identity_to_key, f"{where}: unknown native identity {identity!r}")
            key = identity_to_key[identity]
            _require(key not in known_programs,
                     f"{where}: duplicate unique native op {ops[key]['name']!r} (aliases must be deduplicated)")
            known_programs[key] = _bool_field(record, "hasSharedKernelSpecProgram", where)
            _layer_source(record, "evidence", where)
        if complete:
            _require(set(known_programs) == set(ops),
                     f"{where}: complete inventory must identify every unique native op exactly once")
        known_yes = sum(value is True for value in known_programs.values())
        known_no = sum(value is False for value in known_programs.values())
        no_program_rows = sum(value is False and bool(ops[key]["rows"])
                              for key, value in known_programs.items())
        semantics = {
            "status": "VERIFIED" if complete else "PARTIAL",
            "source": source,
            "registeredNativeOps": total_ops,
            "declarableAliasIdentitiesDeduplicated": max(0, len(identities) - total_ops),
            "uniqueKernelSpecRows": len({row for op in ops.values() for row in op["rows"]}),
            "missingKernelSpecRowOps": sum(not op["rows"] for op in ops.values()),
            "implementedBySharedKernelSpecOps": known_yes if complete else None,
            "knownImplementedOps": known_yes,
            "knownWithoutSharedProgramOps": known_no,
            "rowWithoutSharedProgramOps": no_program_rows if complete else None,
            "knownRowWithoutSharedProgramOps": no_program_rows,
            "unreportedUniqueNativeOps": total_ops - len(known_programs),
            "requiredEvidence": None if complete else
                "complete per-identity hasSharedKernelSpecProgram booleans with source evidence",
        }
    else:
        semantics = {
            "status": "UNAVAILABLE", "source": None, "registeredNativeOps": total_ops,
            "declarableAliasIdentitiesDeduplicated": max(0, len(identities) - total_ops),
            "uniqueKernelSpecRows": len({row for op in ops.values() for row in op["rows"]}),
            "missingKernelSpecRowOps": sum(not op["rows"] for op in ops.values()),
            "implementedBySharedKernelSpecOps": None, "knownImplementedOps": None,
            "knownWithoutSharedProgramOps": None, "rowWithoutSharedProgramOps": None,
            "knownRowWithoutSharedProgramOps": None, "unreportedUniqueNativeOps": total_ops,
            "requiredEvidence": "native export hasSharedKernelSpecProgram per unique native op plus source provenance",
        }

    automatic_semantics = [_central_program_semantics(census) for census in censuses]
    automatic_semantics = [item for item in automatic_semantics if item is not None]
    if automatic_semantics:
        raw_by_artifact = {item["artifact"]: item for item in automatic_semantics}
        manual_native = inventory.get("nativeOps") if inventory else None
        if manual_native is not None:
            for census in censuses:
                automatic = raw_by_artifact.get(census["artifact"])
                if automatic is None:
                    continue
                raw_states = automatic["_opStates"]
                raw_identity_ops = {}
                for op in automatic["ops"]:
                    for identity in op["identities"]:
                        raw_identity_ops[identity] = (op["kind"], op["name"])
                for record in manual_native.get("ops", []):
                    identity = record.get("identity") if isinstance(record, dict) else None
                    if identity not in raw_identity_ops:
                        continue
                    state = raw_states[raw_identity_ops[identity]]
                    asserted = record.get("hasSharedKernelSpecProgram")
                    if asserted is True and state in ("NO_ROW", "NO_SHARED_PROGRAM"):
                        raise CoverageError(f"{census['path']}: manual semantic inventory contradicts centralProgramEvidence for {identity!r}")
                    if asserted is False and state == "SHARED_PROGRAM":
                        raise CoverageError(f"{census['path']}: manual semantic inventory contradicts centralProgramEvidence for {identity!r}")
        per_artifact = []
        for census in censuses:
            item = raw_by_artifact.get(census["artifact"])
            if item is None:
                per_artifact.append({
                    "artifact": census["artifact"], "status": "UNAVAILABLE", "source": None,
                    "registeredNativeOps": None, "implementedBySharedKernelSpecOps": None,
                    "knownImplementedOps": None, "knownWithoutSharedProgramOps": None,
                    "rowWithoutSharedProgramOps": None, "knownRowWithoutSharedProgramOps": None,
                    "missingKernelSpecRowOps": None, "unresolvedUniqueNativeOps": None,
                    "unknownDtypeEntries": None, "ops": [],
                    "requiredEvidence": "native.centralProgramEvidence is absent from this artifact census",
                })
            else:
                per_artifact.append({key: value for key, value in item.items() if not key.startswith("_")})
        comparable = (len(per_artifact) == len(censuses) and
                      all(item["status"] != "UNAVAILABLE" for item in per_artifact) and
                      all(item["registeredNativeOps"] == per_artifact[0]["registeredNativeOps"] and
                          item["ops"] and per_artifact[0]["ops"] and
                          {(op["kind"], op["name"], tuple(op["identities"]), tuple(op["rows"]), op["status"])
                           for op in item["ops"]} ==
                          {(op["kind"], op["name"], tuple(op["identities"]), tuple(op["rows"]), op["status"])
                           for op in per_artifact[0]["ops"]}
                          for item in per_artifact[1:]))
        if len(per_artifact) == 1:
            semantics = dict(per_artifact[0])
            semantics["perArtifact"] = per_artifact
        elif comparable:
            semantics = dict(per_artifact[0])
            semantics["artifact"] = None
            semantics["source"] = "consistent per-artifact centralProgramEvidence"
            all_exact = all(item["status"] == "VERIFIED" for item in per_artifact)
            semantics["status"] = "VERIFIED" if all_exact else "PARTIAL"
            semantics["fullyClassified"] = all(item.get("fullyClassified", False) for item in per_artifact)
            if not all_exact:
                semantics["implementedBySharedKernelSpecOps"] = None
            if any(item.get("unknownDtypeEntries") != per_artifact[0].get("unknownDtypeEntries")
                   for item in per_artifact[1:]):
                semantics["unknownDtypeEntries"] = None
            semantics["perArtifact"] = per_artifact
        else:
            semantics = {
                "status": "VARIES", "source": "per-artifact centralProgramEvidence",
                "registeredNativeOps": None, "declarableAliasIdentitiesDeduplicated": None,
                "uniqueKernelSpecRows": None, "missingKernelSpecRowOps": None,
                "implementedBySharedKernelSpecOps": None, "knownImplementedOps": None,
                "knownWithoutSharedProgramOps": None, "rowWithoutSharedProgramOps": None,
                "knownRowWithoutSharedProgramOps": None, "unreportedUniqueNativeOps": None,
                "unresolvedUniqueNativeOps": None, "unknownDtypeEntries": None,
                "perArtifact": per_artifact,
                "requiredEvidence": "comparable central program results across the same per-artifact unique identity sets",
            }

    lane_kinds = {(census["artifact"], lane): census["report"]["laneKinds"].get(lane, "UNKNOWN")
                  for census in censuses for lane in census["report"]["lanes"] if lane != NATIVE_LANE}
    lowering_pairs = sorted(pair for pair, kind in lane_kinds.items() if kind == "LOWERING")
    primitive_declarations = []
    for census in censuses:
        declarations = census.get("primitiveDeclarations")
        if declarations is None:
            for lane in census["report"]["lanes"]:
                if lane != NATIVE_LANE:
                    primitive_declarations.append({
                        "artifact": census["artifact"], "lane": lane,
                        "laneKind": lane_kinds[(census["artifact"], lane)],
                        "source": None, "status": "UNAVAILABLE",
                        "reason": "census has no primitiveDeclarationReport",
                        "frameworkDenominator": None, "declarations": {},
                        "dtypeSupply": {},
                    })
            continue
        lane_names = set(census["report"]["lanes"])
        raw_declarations = declarations["declarations"]
        universes = declarations["universes"]
        _require(all(lane in lane_names for lane, _, _ in raw_declarations),
                 f"{census['path']}: primitive declaration names an unknown lane")
        groups = defaultdict(dict)
        for (lane, family, operation), verdict in raw_declarations.items():
            groups[(lane, family)][operation] = verdict
        _require(all(lane in lane_names and lane != NATIVE_LANE for lane, _ in universes),
                 f"{census['path']}: primitive universe marker names an unknown or native lane")
        for lane in census["report"]["lanes"]:
            if lane == NATIVE_LANE:
                continue
            for family in ("EXPR", "TENSOR"):
                rows = groups.get((lane, family), {})
                not_run = sum(verdict.startswith("NOT_RUN:") for verdict in rows.values())
                translated = sum(verdict == "TRANSLATED" for verdict in rows.values())
                composed = sum(verdict == "COMPOSED" for verdict in rows.values())
                supplied = sum(verdict == "SUPPLIED" for verdict in rows.values())
                unsupported = sum(verdict == "NOT_TRANSLATED" for verdict in rows.values())
                universe_count = universes.get((lane, family))
                complete = (universe_count is not None and len(rows) == universe_count and not_run == 0)
                if universe_count is not None and len(rows) > universe_count:
                    raise CoverageError(f"{census['path']}: {lane} {family} rows exceed declared universe")
                primitive_declarations.append({
                    "artifact": census["artifact"], "lane": lane,
                    "laneKind": lane_kinds[(census["artifact"], lane)], "family": family,
                    "source": {"census": census["path"], "field": "primitiveDeclarationReport"},
                    "status": "UNAVAILABLE" if not rows else "PARTIAL" if not_run or
                        (universe_count is not None and not complete) else "DECLARATION_ONLY",
                    "observedDeclarationCount": len(rows),
                    "familyDenominator": universe_count if complete else None,
                    "frameworkDenominator": None,
                    "declarationCoverage": ((translated + composed) / universe_count)
                        if complete else None,
                    "completeFamilyUniverse": complete,
                    "familyUniverseStatus": "VERIFIED" if complete else
                        "UNAVAILABLE" if universe_count is None else "INCOMPLETE",
                    "familyUniverseReason": None if complete else
                        "no family universe marker" if universe_count is None else
                        "NOT_RUN callback/declaration" if not_run else
                        f"marker declares {universe_count} rows but observed {len(rows)} unique declarations",
                    "coverageUnit": "registered primitive declarations in this family; not all framework tokens",
                    "counts": {"TRANSLATED": translated, "COMPOSED": composed, "SUPPLIED": supplied,
                               "NOT_TRANSLATED": unsupported, "NOT_RUN": not_run},
                    "notTranslatedTokens": sorted(operation for operation, verdict in rows.items()
                                                   if verdict == "NOT_TRANSLATED"),
                    "notRunTokens": sorted(operation for operation, verdict in rows.items()
                                           if verdict.startswith("NOT_RUN:")),
                    "declarations": rows,
                    "interpretation": "registration translation declarations only; not typed capability, compilation, or execution",
                })
            dtype_rows = groups.get((lane, "DTYPE"), {})
            primitive_declarations.append({
                "artifact": census["artifact"], "lane": lane,
                "laneKind": lane_kinds[(census["artifact"], lane)], "family": "DTYPE",
                "source": {"census": census["path"], "field": "primitiveDeclarationReport"},
                "status": "UNAVAILABLE" if not dtype_rows else
                    "PARTIAL" if any(v.startswith("NOT_RUN:") for v in dtype_rows.values()) else "DECLARATION_ONLY",
                "observedDeclarationCount": len(dtype_rows), "frameworkDenominator": None,
                "counts": {"SUPPLIED": sum(v == "SUPPLIED" for v in dtype_rows.values()),
                           "DECLINED": sum(v == "DECLINED" for v in dtype_rows.values()),
                           "NOT_RUN": sum(v.startswith("NOT_RUN:") for v in dtype_rows.values())},
                "dtypeSupply": dtype_rows,
                "interpretation": "dtype supply declarations are separate from primitive translation",
            })
    lowering_input = inventory.get("lowering") if inventory else None
    token_universe = []
    universe_complete, universe_source = False, None
    target_inputs = {}
    if lowering_input is not None:
        where = "layer inventory lowering"
        _require(isinstance(lowering_input, dict), f"{where}: expected an object")
        universe = lowering_input.get("tokenUniverse")
        _require(isinstance(universe, dict), f"{where}: tokenUniverse must be an object")
        universe_complete = _bool_field(universe, "complete", where)
        universe_source = _layer_source(universe, "source", where)
        raw_tokens = universe.get("tokens")
        _require(isinstance(raw_tokens, list), f"{where}: tokenUniverse.tokens must be an array")
        token_names = set()
        for token in raw_tokens:
            _require(isinstance(token, dict), f"{where}: token entry must be an object")
            name = _str_field(token, "token", where)
            _require(name not in token_names, f"{where}: duplicate framework token {name!r}")
            token_names.add(name)
            token_universe.append({"token": name, "family": _str_field(token, "family", where),
                                   "evidence": _layer_source(token, "evidence", where)})
        for target in lowering_input.get("targets", []):
            _require(isinstance(target, dict), f"{where}: target entry must be an object")
            pair = (_str_field(target, "artifact", where), _str_field(target, "lane", where))
            _require(pair in lowering_pairs, f"{where}: target {pair} is not a declared LOWERING lane")
            _require(pair not in target_inputs, f"{where}: duplicate target {pair}")
            is_complete = _bool_field(target, "complete", where)
            _require(not is_complete or universe_complete,
                     f"{where}: a complete target requires a complete framework token universe")
            target_source = _layer_source(target, "source", where)
            statuses = {}
            raw_statuses = target.get("tokenStatuses")
            _require(isinstance(raw_statuses, list), f"{where}: tokenStatuses must be an array")
            for item in raw_statuses:
                _require(isinstance(item, dict), f"{where}: token status must be an object")
                token_name = _str_field(item, "token", where)
                _require(token_name in token_names, f"{where}: unknown framework token {token_name!r}")
                _require(token_name not in statuses, f"{where}: duplicate token status {token_name!r}")
                status = _str_field(item, "status", where)
                _require(status in LOWERING_STATUSES, f"{where}: unknown lowering status {status!r}")
                _layer_source(item, "evidence", where)
                affected = item.get("affectedOps")
                if affected is not None:
                    _require(isinstance(affected, list), f"{where}: affectedOps must be an array")
                    normalized = set()
                    for op_identity in affected:
                        _require(isinstance(op_identity, str) and op_identity in identity_to_key,
                                 f"{where}: unknown affected native identity {op_identity!r}")
                        normalized.add(ops[identity_to_key[op_identity]]["name"])
                    affected = sorted(normalized)
                statuses[token_name] = {"status": status, "evidence": item["evidence"],
                                        "affectedOps": affected}
            if is_complete:
                _require(set(statuses) == token_names,
                         f"{where}: complete target {pair} must classify every framework token")
            target_inputs[pair] = {"complete": is_complete, "source": target_source, "statuses": statuses}

    lowering_targets = []
    for artifact, lane in lowering_pairs:
        source_target = target_inputs.get((artifact, lane))
        statuses = source_target["statuses"] if source_target else {}
        counts = Counter(item["status"] for item in statuses.values())
        target_complete = bool(source_target and source_target["complete"] and universe_complete)
        target_status = ("VERIFIED" if target_complete else "PARTIAL" if source_target else "UNAVAILABLE")
        gaps = []
        token_statuses = []
        for token in token_universe:
            item = statuses.get(token["token"])
            token_statuses.append({"token": token["token"], "family": token["family"],
                                   "status": item["status"] if item else "UNKNOWN",
                                   "evidence": item["evidence"] if item else None,
                                   "affectedOps": item["affectedOps"] if item else None})
            if item and item["status"] == "UNSUPPORTED":
                affected = item["affectedOps"]
                gaps.append({"primitive": token["token"], "family": token["family"],
                             "affectedOps": affected, "affectedUniqueOpCount": len(affected) if affected is not None else None})
        lowering_targets.append({
            "artifact": artifact, "lane": lane, "status": target_status,
            "source": source_target["source"] if source_target else None,
            "tokenCounts": {name: counts.get(name, 0) if source_target else None
                            for name in ("EMIT", "EXPAND", "UNSUPPORTED")},
            "unknownTokenCount": len(token_universe) - len(statuses) if source_target and universe_complete else None,
            "tokenStatuses": token_statuses,
            "gapsByMissingPrimitive": gaps,
        })
    if lowering_input is None:
        lowering_status = "UNAVAILABLE"
    elif universe_complete and lowering_targets and all(t["status"] == "VERIFIED" for t in lowering_targets):
        lowering_status = "VERIFIED"
    elif token_universe or target_inputs:
        lowering_status = "PARTIAL"
    else:
        lowering_status = "UNAVAILABLE"
    lowering = {
        "status": lowering_status,
        "frameworkTokenCount": len(token_universe) if universe_complete else None,
        "knownFrameworkTokenCount": len(token_universe),
        "tokenUniverseSource": universe_source,
        "tokenUniverse": token_universe,
        "targets": lowering_targets,
        "requiredEvidence": None if lowering_status == "VERIFIED" else
            "complete framework token universe and per-artifact/lane EMIT, EXPAND, or UNSUPPORTED evidence",
    }

    census_modes = defaultdict(lambda: defaultdict(lambda: {"dtypeCells": 0, "ops": set()}))
    census_routes = {}
    census_cell_routes = defaultdict(Counter)
    for census in censuses:
        artifact = census["artifact"]
        for lane, route in census["report"]["laneRoutes"].items():
            census_routes[(artifact, lane)] = route["counts"]
        for cell in census["native"]["cells"]:
            lane = cell.get("lane")
            key = identity_to_key.get(cell.get("identity"))
            verdict = str(cell.get("verdict", "")).upper()
            group = census_modes[(artifact, lane)][verdict]
            group["dtypeCells"] += 1
            if key is not None:
                group["ops"].add(key)
            route = cell.get("route")
            if route is not None:
                _require(route in ("TRANSLATED", "MAPPED_TRANSLATE", "DELEGATED", "NATIVE_SUPPLY", "NONE"),
                         f"{census['path']}: invalid native cell route {route!r}")
                census_cell_routes[(artifact, lane)][route] += 1

    delegation_inputs = {}
    raw_delegations = inventory.get("delegation", []) if inventory else []
    _require(isinstance(raw_delegations, list), "layer inventory delegation must be an array")
    for entry in raw_delegations:
        where = "layer inventory delegation"
        _require(isinstance(entry, dict), f"{where}: backend entry must be an object")
        pair = (_str_field(entry, "artifact", where), _str_field(entry, "lane", where))
        _require(pair in lane_kinds and lane_kinds[pair] == "DELEGATION",
                 f"{where}: backend {pair} is not a declared DELEGATION lane")
        _require(pair not in delegation_inputs, f"{where}: duplicate backend {pair}")
        delegation_inputs[pair] = entry

    delegation = []
    all_delegation_pairs = {pair for pair, kind in lane_kinds.items() if kind == "DELEGATION"}
    all_delegation_pairs |= set(delegation_inputs)
    for artifact, lane in sorted(all_delegation_pairs):
        raw_modes = census_modes[(artifact, lane)]
        # Native census modes are integration declarations, not evidence that a
        # vendor library implements those operations.
        registered = {}
        for mode, group in raw_modes.items():
            registered[mode] = {"dtypeCells": group["dtypeCells"], "uniqueNativeOps": len(group["ops"])}
        entry = delegation_inputs.get((artifact, lane))
        vendor_inventory = {"status": "UNAVAILABLE", "library": None, "version": None,
                            "source": None, "operationCount": None, "knownOperationCount": None,
                            "reason": "no exact backend-library operation inventory was supplied; native-supply cells and mapping rows do not establish vendor inventory"}
        audited_mappings = None
        mapping_definition = None
        mapping_count_unit = None
        operation_implementation = {}
        if entry:
            library = _str_field(entry, "library", "layer inventory delegation")
            version = _str_field(entry, "version", "layer inventory delegation")
            vendor_inventory["library"] = library
            vendor_inventory["version"] = version
            inv = entry.get("inventory")
            if inv is not None:
                where = f"layer inventory delegation {artifact}:{lane} inventory"
                _require(isinstance(inv, dict), f"{where}: expected an object")
                inv_complete = _bool_field(inv, "complete", where)
                inv_source = _layer_source(inv, "source", where)
                operations = inv.get("operations")
                _require(isinstance(operations, list), f"{where}: operations must be an array")
                operation_ids = set()
                operation_implementation = {}
                for operation in operations:
                    _require(isinstance(operation, dict), f"{where}: operation entry must be an object")
                    op_id = _str_field(operation, "operation", where)
                    _require(op_id not in operation_implementation, f"{where}: duplicate vendor operation {op_id!r}")
                    implemented = _bool_field(operation, "implemented", where)
                    operation_implementation[op_id] = implemented
                    if implemented:
                        operation_ids.add(op_id)
                    _layer_source(operation, "evidence", where)
                vendor_inventory = {"status": "VERIFIED" if inv_complete else "PARTIAL", "library": library,
                                    "version": version, "source": inv_source,
                                    "operationCount": len(operation_ids) if inv_complete else None,
                                    "knownOperationCount": len(operation_ids),
                                    "enumeratedOperationCount": len(operation_implementation),
                                    "reason": None if inv_complete else "inventory is not declared complete"}
            mappings = entry.get("mappings", [])
            _require(isinstance(mappings, list), "layer inventory delegation mappings must be an array")
            mapping_definition = entry.get("mappingDefinition")
            mapping_count_unit = entry.get("mappingCountUnit")
            _require(not mappings or isinstance(mapping_definition, str) and mapping_definition,
                     "layer inventory delegation: mappings require mappingDefinition")
            _require(not mappings or isinstance(mapping_count_unit, str) and mapping_count_unit,
                     "layer inventory delegation: mappings require mappingCountUnit")
            map_keys, map_modes, mapped_native, mapped_vendor = set(), Counter(), set(), set()
            vendor_ids = set()
            if vendor_inventory["status"] == "VERIFIED":
                vendor_ids = {op["operation"] for op in entry["inventory"]["operations"]}
            for mapping in mappings:
                where = f"layer inventory delegation {artifact}:{lane} mapping"
                _require(isinstance(mapping, dict), f"{where}: expected an object")
                native_identity = _str_field(mapping, "nativeIdentity", where)
                _require(native_identity in identity_to_key, f"{where}: unknown native identity {native_identity!r}")
                native_key = identity_to_key[native_identity]
                mode = _str_field(mapping, "mode", where).upper()
                _require(mode != SUPPLY_VERDICT,
                         f"{where}: SUPPLY is a native supply, never a delegation mapping (ADR-0184); delegation is the "
                         f"vendor operation list plus automatic translation, modes {sorted(DELEGATION_MODES)}")
                _require(mode in DELEGATION_MODES, f"{where}: unknown mapping mode {mode!r}")
                vendor_op = mapping.get("vendorOperation")
                _require(isinstance(vendor_op, str) and vendor_op, f"{where}: {mode} mappings require vendorOperation")
                _require(operation_implementation.get(vendor_op) is not False,
                         f"{where}: vendor operation {vendor_op!r} is explicitly marked unimplemented")
                if vendor_inventory["status"] == "VERIFIED":
                    _require(vendor_op in vendor_ids, f"{where}: vendor operation {vendor_op!r} is absent from inventory")
                mapped_vendor.add(vendor_op)
                mapped_native.add(native_key)
                dtype = mapping.get("dtype") or ""
                _require(isinstance(dtype, str), f"{where}: dtype must be a string")
                map_key = (native_key, mode, vendor_op, dtype)
                _require(map_key not in map_keys, f"{where}: duplicate mapping {map_key}")
                map_keys.add(map_key)
                map_modes[mode] += 1
                _layer_source(mapping, "evidence", where)
            if mappings:
                audited_mappings = {
                    "mappingDefinition": mapping_definition, "countUnit": mapping_count_unit,
                    "mappingRecords": len(map_keys), "recordsByMode": dict(sorted(map_modes.items())),
                    "uniqueMappedNativeOps": len(mapped_native), "uniqueVendorOperations": len(mapped_vendor),
                    "vendorInventoryOperationsCovered": len(mapped_vendor & vendor_ids) if vendor_ids else None,
                }
        lane_route_counts = census_routes.get((artifact, lane))
        cell_route_counts = census_cell_routes[(artifact, lane)]
        delegation.append({"artifact": artifact, "lane": lane,
                           "laneKind": lane_kinds.get((artifact, lane), "UNKNOWN"),
                           "routeAggregate": {
                               "status": "AVAILABLE" if lane_route_counts is not None else "UNAVAILABLE",
                               "countUnit": "artifact × lane × dtype cell (aggregate only; not unique native-op counts)",
                               "counts": dict(lane_route_counts) if lane_route_counts is not None else None,
                               # translated + mapped_translate + delegated; native supply is stated apart (ADR-0184).
                               "translatedCells": (translated_route_cells(lane_route_counts)
                                                   if lane_route_counts is not None else None),
                               "nativeSupplyCells": lane_route_counts["native"] if lane_route_counts is not None else None,
                           },
                           "perIdentityRoutes": {
                               "status": "AVAILABLE" if cell_route_counts else "UNAVAILABLE",
                               "countUnit": "artifact × lane × native identity × dtype cell",
                               "counts": dict(sorted(cell_route_counts.items())) if cell_route_counts else None,
                               "translatedCells": translated_cell_routes(cell_route_counts) if cell_route_counts else None,
                               "nativeSupplyCells": cell_route_counts.get("NATIVE_SUPPLY", 0) if cell_route_counts else None,
                           },
                           "registeredCensusEvidence": {
                               "countUnit": "artifact × lane × native identity × dtype census cell; uniqueNativeOps deduplicates aliases",
                               "verdicts": registered,
                               "interpretation": "CENTRAL_TYPED_ADMISSION is the only admission verdict; a SUPPLY verdict is a native "
                                                 "supply reported beside it (ADR-0184). Verdicts are not route classification, "
                                                 "vendor implementation, or numerical qualification",
                           },
                           "vendorLibraryInventory": vendor_inventory,
                           "auditedMappings": audited_mappings,
                           "mappingDefinition": mapping_definition,
                           "mappingCountUnit": mapping_count_unit})

    return {
        "semantics": semantics,
        "lowering": lowering,
        "laneKinds": [{"artifact": artifact, "lane": lane, "kind": kind}
                      for (artifact, lane), kind in sorted(lane_kinds.items())],
        "primitiveDeclarations": primitive_declarations,
        "delegation": delegation,
        "qualification": "compiled and executed numerical receipts remain in the existing per-artifact cell/ledger model; registration is not qualification",
    }


def _later_test_result(candidate, incumbent):
    """True if `candidate` is strictly more recent than `incumbent` by their "ts" fields.

    A record with no parseable timestamp can never outrank one that has one; between two
    untimestamped records, the incumbent (first one seen) keeps its place. This is the single
    ordering rule used both to pick the latest outcome for one concrete case and to pick the
    latest build among the cases feeding one primitive cell -- see build_primitive_model.
    """
    cand_ts, inc_ts = candidate.get("tsSort"), incumbent.get("tsSort")
    if cand_ts is None:
        return False
    if inc_ts is None:
        return True
    return cand_ts > inc_ts


def _primitive_key(artifact, lane, family, primitive):
    return f"{artifact}|{lane}|{family}|{primitive}"


def _primitive_aliases():
    """{lowercase ExprOp enumerator: its exprOpName spelling} for every spelling that differs.

    The native declaration report (and thus this tool's universe) names EXPR primitives by
    exprOpName (KernelExpr.cpp: CMP_EQ is spelled "eq", CONST_F "const", SCALAR_PARAM "scalar"),
    while test display names may spell the enumerator ("cmp_eq"). coverage_ledger.py resolves the
    same two spellings through kernelspec_expr_name_aliases(); this maps the other direction so a
    case's primitive always lands on the declaration row it exercised instead of inventing a
    duplicate row. Read from the repo's KernelExpr.cpp when present; empty when it is not.
    """
    path = Path(__file__).resolve().parents[2] / "libnd4j" / "include" / "graph" / "kernelspec" / "impl" / "KernelExpr.cpp"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    return {enum.lower(): name for enum, name in
            re.findall(r"case\s+ExprOp::([A-Z][A-Z0-9_]*)\s*:\s*return\s+\"([^\"]+)\"\s*;", text)
            if name != enum.lower()}


def _canonical_primitive(family, primitive, universe_names, aliases):
    """Resolve a case-attributed primitive onto this model's own primitive spelling.

    Same rule as coverage_ledger.py's resolve_primitive, with two adjustments the ledger's
    enum-scan universe does not need: (1) matching is case-insensitive, because this model's
    universe comes from the native declaration report, which spells EXPR primitives by
    exprOpName (lower-case, e.g. "eq") and TENSOR primitives by enumerator (upper-case, e.g.
    "SELECT"), while a case display name may use either spelling for either; (2) 'select' exists
    as BOTH ExprOp SELECT and TensorOp SELECT, so the cross-family fallback only applies when the
    case's own family does not name the primitive at all (a MIXED/add case is still ExprOp add).
    Strip a '.variant'/~variant suffix, apply the enumerator->exprOpName alias, then accept the
    primitive under its own family first. A token that names no universe primitive keeps its own
    (family, primitive) row so its evidence is never dropped.
    """
    name = re.split(r"[.~]", primitive, maxsplit=1)[0].lower()
    name = aliases.get(name, name)
    family_spelling = {p.lower(): p for p in universe_names.get(family, ())}
    if name in family_spelling:
        return family, family_spelling[name]
    for candidate in PRIMITIVE_FAMILIES:
        if candidate == family:
            continue
        spelling = {p.lower(): p for p in universe_names.get(candidate, ())}
        if name in spelling:
            return candidate, spelling[name]
    return family, primitive


def _backend_artifact(backend, census_artifacts=()):
    """Normalize a TestResultRecorderExtension "backend" artifactId to the census artifact name.

    The store records the Maven artifactId ("nd4j-native", "nd4j-cuda-12.9"); a census names the
    same backend by its short artifact name ("cpu", "cuda-12.9"). Known spellings are mapped
    directly; anything else is returned unchanged so a genuinely unknown backend still shows up
    under its own name in PRIMITIVE_CASE_WITHOUT_CENSUS rather than silently vanishing.
    """
    if not backend:
        return backend
    known = {"nd4j-native": "cpu"}
    mapped = known.get(backend)
    if mapped is not None:
        return mapped
    if backend.startswith("nd4j-"):
        candidate = backend[len("nd4j-"):]
        # "nd4j-cuda-12.9" -> "cuda-12.9"; only collapse when that spelling is a census artifact or
        # a plain platform name, never for an unrelated nd4j-* module.
        if candidate in census_artifacts or candidate.startswith(("cuda", "tpu")):
            return candidate
    return backend


def build_primitive_model(censuses, test_results=()):
    """Per-(artifact, lane, family, primitive) coverage, joining:

      a) primitiveDeclarationReport -- PRIMITIVE_DECL/_UNIVERSE/_TOTALS, PRIMITIVE_ROW,
         PRIMITIVE_WITNESS (parse_primitive_declaration_report);
      b) primitiveConformanceReport -- PRIMITIVE_CELL/PRIMITIVE_PROBE_TARGET, CONVERSION_CELL
         (parse_primitive_conformance_report) -- native-vs-reference only, reported as
         NATIVE_REFERENCE_*, never as lane evidence;
      c) KernelPrimitiveConformanceTest's own per-lane case outcomes, from
         TestResultRecorderExtension JSONL records (load_test_results/collect_test_results).

    Declaration is never execution: a cell is LANE_VERIFIED only once a real per-lane case
    passed. Missing case evidence is DECLARED_UNEXECUTED, never counted as a pass or a fail.

    Test-result evidence spans many days and many builds, so (c) is never unioned blindly:
      1. Evidence is first deduplicated to the single latest-by-"ts" record per concrete case
         (artifact/backend, test method, display name -- which already encodes lane/family/
         primitive/dtype/row) -- a rerun of the exact same case on a later day always supersedes
         an earlier one.
      2. Those per-case-latest records are then grouped by the primitive cell they attribute to.
         A cell's evidence is restricted to whichever single build (the "commit" field) has the
         most recent contributing record for that cell -- evidence from any other, older build is
         excluded from the state (never mixed with the winning build's evidence) and reported as
         stale under `staleEvidence`/`staleEvidenceCount`.
      3. A record missing "ts" can never win step 1 or 2 against a timestamped one; if every
         record for a case (or every build for a cell) lacks a timestamp, the first one seen is
         used and `recordsWithoutTimestamp` counts how often this happened. A record missing
         "commit" (no build identity) is its own build bucket (`None`), so it is never silently
         merged with a build that does have a commit.
    """
    findings = []
    universe_names = {family: set() for family in PRIMITIVE_FAMILIES}
    rows_by_key = {}
    witnesses_by_key = {}
    artifacts_without_declarations = []
    artifacts_without_conformance = []
    probe_targets = {}
    native_cells = {}
    conversion_cells = {}
    declared = {}
    dtype_domain = {}
    not_run_markers = []
    census_artifacts = set()

    for census in censuses:
        artifact = census["artifact"]
        census_artifacts.add(artifact)
        pd = census.get("primitiveDeclarations")
        if pd is None:
            artifacts_without_declarations.append(artifact)
        else:
            for (lane, family, operation), verdict in pd["declarations"].items():
                if family not in PRIMITIVE_FAMILIES:
                    continue
                if operation == "NOT_RUN":
                    not_run_markers.append((artifact, lane, family, verdict))
                    continue
                universe_names[family].add(operation)
                key = _primitive_key(artifact, lane, family, operation)
                state = ("REALIZED" if verdict in PRIMITIVE_REALIZED_VERDICTS else
                         "SUPPLIED" if verdict in PRIMITIVE_SUPPLIED_VERDICTS else "REJECTED")
                declared[key] = {"state": state, "verdict": verdict}
            for (lane, family, operation, dtype), mode in pd["domains"].items():
                if family not in ("EXPR_DTYPE", "TENSOR_DTYPE"):
                    continue
                real_family = "EXPR" if family == "EXPR_DTYPE" else "TENSOR"
                key = _primitive_key(artifact, lane, real_family, operation)
                dtype_domain.setdefault(key, {})[dtype] = mode
            for prow_key, info in pd["rows"].items():
                if prow_key in rows_by_key and rows_by_key[prow_key] != info:
                    findings.append({"rule": "PRIMITIVE_ROW_MISMATCH", "severity": ERROR, "artifact": artifact,
                                     "detail": f"{prow_key}: {rows_by_key[prow_key]} != {info}"})
                else:
                    rows_by_key[prow_key] = info
            for wkey, info in pd["witnesses"].items():
                if wkey in witnesses_by_key and witnesses_by_key[wkey] != info:
                    findings.append({"rule": "PRIMITIVE_WITNESS_MISMATCH", "severity": ERROR, "artifact": artifact,
                                     "detail": f"{wkey}: already recorded with different witnesses"})
                else:
                    witnesses_by_key[wkey] = info

        pc = census.get("primitiveConformance")
        if pc is None:
            artifacts_without_conformance.append(artifact)
        else:
            for pkey, verdict in pc["cells"].items():
                if pkey in native_cells and native_cells[pkey] != verdict:
                    findings.append({"rule": "PRIMITIVE_CELL_MISMATCH", "severity": ERROR, "artifact": artifact,
                                     "detail": f"{pkey}: {native_cells[pkey]} != {verdict}"})
                else:
                    native_cells[pkey] = verdict
            for probe, target in pc["probeTargets"].items():
                if probe in probe_targets and probe_targets[probe] != target:
                    findings.append({"rule": "PRIMITIVE_PROBE_TARGET_MISMATCH", "severity": ERROR,
                                     "artifact": artifact, "detail": f"{probe}: {probe_targets[probe]} != {target}"})
                else:
                    probe_targets[probe] = target
            for ckey, verdict in pc["conversionCells"].items():
                if ckey in conversion_cells and conversion_cells[ckey] != verdict:
                    findings.append({"rule": "CONVERSION_CELL_MISMATCH", "severity": ERROR, "artifact": artifact,
                                     "detail": f"{ckey}: {conversion_cells[ckey]} != {verdict}"})
                else:
                    conversion_cells[ckey] = verdict

    # NOT_RUN markers are family-level (a lane with no hook at all); deferred until every
    # census has been scanned so the universe name set is complete before it is expanded.
    for artifact, lane, family, verdict in not_run_markers:
        for primitive in universe_names[family]:
            key = _primitive_key(artifact, lane, family, primitive)
            declared.setdefault(key, {"state": "NOT_RUN", "verdict": verdict})

    # row -> {(family, primitive), ...}: every "<probeClass>:<row>" PRIMITIVE_PROBE_TARGET that
    # resolves to a real EXPR/TENSOR primitive (never STRUCTURAL).
    row_to_primitives = defaultdict(set)
    for probe, (family, primitive) in probe_targets.items():
        if family not in PRIMITIVE_FAMILIES:
            continue
        _, _, row = probe.partition(":")
        if row:
            row_to_primitives[row].add((family, primitive))

    no_probe_row = {(family, primitive) for (family, primitive), witness_list in witnesses_by_key.items()
                    if not witness_list}

    # ---- (c) per-lane case evidence --------------------------------------------------------
    # A cell's evidence carries three tallies: pass (PASS), fail (FAIL and every ABORT that is not
    # a lane-availability artifact), and abort classes. An ABORT is only ever fail-shaped when its
    # error text names a real per-primitive decline; PRIMITIVE_ABORT_NOT_RUNNABLE_RE means the
    # probe infrastructure was never built for this lane here (LANE_NOT_RUNNABLE), and
    # PRIMITIVE_ABORT_UNWITNESSED_RE means the lane ran the case but left this specific primitive
    # unwitnessed (a proof gap that stays DECLARED_UNEXECUTED -- never a decline, never a pass).
    # Primitive names are canonicalized onto this model's own spelling first (see
    # _canonical_primitive) so an enumerator-spelled case ("cmp_eq") credits the declaration row
    # ("eq") it actually exercised -- the same resolution coverage_ledger.py applies.
    primitive_aliases = _primitive_aliases()
    case_evidence = defaultdict(lambda: {"pass": 0, "fail": 0, "skip": 0, "declined": 0, "not_runnable": 0,
                                         "unwitnessed": 0,
                                         "dtypes": defaultdict(lambda: {"pass": 0, "fail": 0, "skip": 0,
                                                                        "declined": 0, "not_runnable": 0,
                                                                        "unwitnessed": 0}),
                                         "sampleCases": []})
    unattributed_cases = []
    live_witness_gaps = set()
    stale_evidence = []
    evidence_commit_by_key = {}
    records_without_timestamp = 0
    records_without_build_identity = 0

    def record_case(key, dtype, status, label, error=""):
        entry = case_evidence[key]
        if status == "PASS":
            bucket = "pass"
        elif status == "FAIL":
            bucket = "fail"
        elif status == "SKIP":
            bucket = "skip"
        elif PRIMITIVE_ABORT_NOT_RUNNABLE_RE.search(error or ""):
            bucket = "not_runnable"
        elif PRIMITIVE_ABORT_UNWITNESSED_RE.search(error or ""):
            bucket = "unwitnessed"
        else:
            bucket = "declined"
        entry[bucket] += 1
        entry["dtypes"][dtype][bucket] += 1
        if len(entry["sampleCases"]) < 8:
            entry["sampleCases"].append(f"{status}:{label}")

    def stale(rec):
        stale_evidence.append({"path": rec["path"], "line": rec["line"], "testMethod": rec.get("testMethod"),
                               "displayName": rec.get("displayName"), "status": rec["status"],
                               "backend": rec.get("backend"), "ts": rec.get("ts"), "commit": rec.get("commit")})

    relevant = []
    for rec in test_results:
        simple_class = rec["testClass"].rsplit(".", 1)[-1]
        if rec.get("testMethod") not in PRIMITIVE_LANE_TEST_METHODS_BY_CLASS.get(simple_class, ()):
            continue
        relevant.append(rec)
        if rec.get("tsSort") is None:
            records_without_timestamp += 1
        if rec.get("commit") is None:
            records_without_build_identity += 1

    # Step 1: one case identity (backend, method, displayName) -> its single latest-"ts" record.
    # displayName alone already encodes lane/family/primitive/dtype/row, so this is precisely
    # "the same concrete case, observed again on a later day" -- see _later_test_result.
    latest_by_case = {}
    for rec in relevant:
        case_id = (rec.get("backend"), rec.get("testMethod"), rec.get("displayName"))
        winner = latest_by_case.get(case_id)
        if winner is None:
            latest_by_case[case_id] = rec
        elif _later_test_result(rec, winner):
            stale(winner)
            latest_by_case[case_id] = rec
        else:
            stale(rec)

    # Step 2: attribute each per-case winner to the cell(s) it targets, deferring the actual
    # pass/fail/skip tally until the cell's single winning build is known (step 3 below).
    pending = defaultdict(list)
    for rec in relevant:
        case_id = (rec.get("backend"), rec.get("testMethod"), rec.get("displayName"))
        if latest_by_case.get(case_id) is not rec:
            continue  # superseded by a later record for the same case -- already marked stale
        method = rec.get("testMethod")
        display_name = rec.get("displayName") or ""
        # TestResultRecorderExtension records the Maven backend artifactId ("nd4j-native",
        # "nd4j-cuda-12.9"); the census keys the same backend by its short artifact name ("cpu",
        # "cuda-12.9"). Both spellings of one backend must land on one primitive cell, exactly as
        # coverage_ledger.py treats backend only as a rerun dimension and never as a grid axis.
        artifact = _backend_artifact(rec.get("backend"), census_artifacts)
        gap = PRIMITIVE_WITNESS_GAP_RE.match(display_name)
        if gap:
            live_witness_gaps.add((gap.group(1), gap.group(2)))
            continue
        attributed = False
        if method == "transientPrimitiveProbe":
            # 4-token "{engine}/{EXPR|TENSOR}/{primitive}/{dtypeLabel}"; an enum-spelled lane
            # token (e.g. "CPU_MLIR") lower-cases to the ledger's own short lane spelling.
            m = PRIMITIVE_TRANSIENT_CASE_RE.match(display_name)
            if m and artifact:
                lane, family, primitive, dtype_token = m.groups()
                source_token = re.split(r"to(?=[A-Z])", dtype_token, maxsplit=1)[0]
                dtype = PRIMITIVE_DTYPE_DISPLAY_ALIASES.get(source_token.upper(), source_token.upper()
                                                            if source_token.upper() in PRIMITIVE_DTYPE_DISPLAY_ALIASES.values()
                                                            else None)
                if dtype:
                    family, primitive = _canonical_primitive(family, primitive, universe_names, primitive_aliases)
                    pending[_primitive_key(artifact, lane.lower(), family, primitive)].append((dtype, rec))
                    attributed = True
        elif method in PRIMITIVE_WITNESS_SHAPED_METHODS:
            m = PRIMITIVE_WITNESS_CASE_RE.match(display_name)
            if m and artifact:
                lane, family, primitive, dtype_token, _row = m.groups()
                # A conversion's "<from>to<to>" token is attributed at its source storage.
                source_token = re.split(r"to(?=[A-Z])", dtype_token, maxsplit=1)[0]
                dtype = PRIMITIVE_DTYPE_DISPLAY_ALIASES.get(source_token.upper(), source_token.upper()
                                                            if source_token.upper() in PRIMITIVE_DTYPE_DISPLAY_ALIASES.values()
                                                            else None)
                if dtype:
                    family, primitive = _canonical_primitive(family, primitive, universe_names, primitive_aliases)
                    pending[_primitive_key(artifact, lane.lower(), family, primitive)].append((dtype, rec))
                    attributed = True
        elif method in ("namedLanePrimitiveConformance", "allLanePrimitiveConformance"):
            m = PRIMITIVE_NAMED_LANE_CASE_RE.match(display_name)
            if m and artifact:
                lane_token, row, dtype_token, _verdict = m.groups()
                dtype = PRIMITIVE_DTYPE_DISPLAY_ALIASES.get(dtype_token.partition(">")[0].upper())
                targets = row_to_primitives.get(row)
                if dtype and targets:
                    for family, primitive in targets:
                        pending[_primitive_key(artifact, lane_token.lower(), family, primitive)].append((dtype, rec))
                    attributed = True
        if not attributed:
            unattributed_cases.append({"path": rec["path"], "line": rec["line"], "testMethod": method,
                                       "displayName": display_name, "status": rec["status"], "backend": artifact})
            if artifact and artifact not in census_artifacts:
                findings.append({"rule": "PRIMITIVE_CASE_WITHOUT_CENSUS", "severity": GAP, "artifact": artifact,
                                 "detail": f"{rec['path']}:{rec['line']}: {display_name}"})

    # Step 3: per cell, find the single most recent build (by "ts") among its contributing
    # records, then count only that build's evidence -- any other build's contribution to this
    # same cell is excluded from the state and reported as stale, never mixed in.
    for key, entries in pending.items():
        winning_rec = entries[0][1]
        for _, rec in entries[1:]:
            if _later_test_result(rec, winning_rec):
                winning_rec = rec
        winning_commit = winning_rec.get("commit")
        evidence_commit_by_key[key] = winning_commit
        for dtype, rec in entries:
            if rec.get("commit") != winning_commit:
                stale(rec)
                continue
            record_case(key, dtype, rec["status"], rec.get("displayName") or "", rec.get("error") or "")

    # A historical WITNESS_GAP case is stale once the loaded census's own declaration report
    # names a witness row for that primitive: the census reflects the current catalog, so it
    # always wins over older recorded test evidence (same latest-wins principle as above).
    live_witness_gaps = {g for g in live_witness_gaps if not witnesses_by_key.get(g)}

    # ---- assemble per-(artifact, lane, family, primitive) cells ----------------------------
    # A primitive can be probed even when no catalog row's body uses it: the transient lane probe
    # (KernelPrimitiveTransientLaneProbeTest) and the per-dtype value/witness cases run the
    # primitive through a transient isolating KernelSpec of its own. Probe existence is therefore
    # judged from case evidence, never from the PRIMITIVE_WITNESS catalog map alone; see
    # probedPrimitives / trulyUnprobed below.
    # "skip"-only case evidence never counts as a probe: a SKIP proves nothing was executed.
    probe_evidence_buckets = ("pass", "fail", "declined", "not_runnable", "unwitnessed")
    probed_primitives = {(cell_key.split("|")[2], cell_key.split("|")[3].lower())
                         for cell_key in case_evidence
                         if any(case_evidence[cell_key][bucket] for bucket in probe_evidence_buckets)}
    cells = []
    for key in sorted(set(declared) | set(case_evidence)):
        artifact, lane, family, primitive = key.split("|")
        info = declared.get(key)
        evidence = case_evidence.get(key)
        domain = dtype_domain.get(key, {})
        case_pass = evidence["pass"] if evidence else 0
        case_fail = evidence["fail"] if evidence else 0
        case_skip = evidence["skip"] if evidence else 0
        case_declined = evidence["declined"] if evidence else 0
        case_not_runnable = evidence["not_runnable"] if evidence else 0
        declared_state = info["state"] if info else None
        declared_verdict = info["verdict"] if info else None
        if case_fail:
            state = "LANE_DEFECT"
        elif case_pass:
            # A passing case on any dtype verifies the primitive on this lane (coverage_ledger's
            # CONFIRMED outranks DECLINED: mixed pass/declined across dtypes still means the lane
            # realizes the primitive for at least the passing dtypes).
            state = "LANE_VERIFIED"
        elif case_declined:
            # The probe ran on this lane and declined this primitive: not a defect, never verified.
            state = "LANE_DECLINED"
        elif case_not_runnable:
            # The probe infrastructure was never built for this lane on this backend artifact.
            state = "LANE_NOT_RUNNABLE"
        elif declared_state == "REALIZED":
            state = "DECLARED_UNEXECUTED"
        elif declared_state == "SUPPLIED":
            # The lane runs native's own kernel as a region of its graph: not a lane
            # translation (never counted as realized), not a rejection.
            state = "SUPPLIED_NATIVE"
        elif declared_state == "REJECTED":
            state = "REJECTED"
        elif declared_state == "NOT_RUN":
            state = "NOT_RUN"
        elif case_pass:
            # No declaration row at all (e.g. a transient-probe-only primitive this artifact's
            # declaration report never named): the passing case is still real execution evidence.
            state = "LANE_VERIFIED"
        else:
            state = "UNAVAILABLE"
        dtype_names = set(domain) | (set(evidence["dtypes"]) if evidence else set())
        dtype_cells = {}
        for dtype in dtype_names:
            entry = {"domainMode": domain.get(dtype)}
            counts = evidence["dtypes"].get(dtype) if evidence else None
            entry.update(counts if counts else {"pass": 0, "fail": 0, "skip": 0, "declined": 0,
                                                "not_runnable": 0, "unwitnessed": 0})
            dtype_cells[dtype] = entry
        cells.append({
            "key": key, "artifact": artifact, "lane": lane, "family": family, "primitive": primitive,
            "state": state, "declaredVerdict": declared_verdict,
            "casePass": case_pass, "caseFail": case_fail, "caseSkip": case_skip,
            "caseDeclined": case_declined, "caseNotRunnable": case_not_runnable,
            "dtypes": dtype_cells, "sampleCases": evidence["sampleCases"] if evidence else [],
            "evidenceCommit": evidence_commit_by_key.get(key),
        })

    # ---- native-vs-reference conformance, rolled up per (family, primitive) ---------------
    native_reference = defaultdict(lambda: {"byDtype": {}, "mismatches": []})
    for (probe, dtype_label), verdict in native_cells.items():
        target = probe_targets.get(probe)
        if target is None or target[0] not in PRIMITIVE_FAMILIES:
            continue
        family, primitive = target
        bucket = native_reference[f"{family}/{primitive}"]
        tag = "NATIVE_REFERENCE_MATCH" if verdict == "MATCH" else f"NATIVE_REFERENCE_{_verdict_family(verdict)}"
        bucket["byDtype"][dtype_label] = tag
        if verdict != "MATCH":
            bucket["mismatches"].append({"probe": probe, "dtype": dtype_label, "verdict": verdict})
    for bucket in native_reference.values():
        bucket["status"] = "NATIVE_REFERENCE_MISMATCH" if bucket["mismatches"] else "NATIVE_REFERENCE_MATCH"

    conversion_mismatches = [{"from": f, "to": t, "verdict": v} for (f, t), v in conversion_cells.items()
                             if v != "MATCH"]
    no_probe_row_all = sorted(no_probe_row | live_witness_gaps)
    # Split the "no catalog row uses this primitive" list in two: primitives that DO have real
    # per-lane execution evidence from a transient/direct probe (KernelPrimitiveTransientLaneProbeTest
    # or a value/witness case) versus primitives with no probe evidence anywhere -- the actual work
    # list. A primitive that only ever produced SKIP cases is unprobed: a skip proves nothing.
    # Matching is case-insensitive on the primitive name: the witness ABI writes the enumerator's
    # UPPER_CASE spelling while case display names may use the exprOpName spelling.
    no_probe_by_lower = {(family, primitive.lower()): (family, primitive) for family, primitive in no_probe_row_all}
    probed_no_row = sorted({no_probe_by_lower[p] for p in probed_primitives if p in no_probe_by_lower})
    truly_unprobed = sorted(p for p in no_probe_row_all
                            if (p[0], p[1].lower()) not in probed_primitives)

    return {
        "schemaVersion": PRIMITIVES_SCHEMA_VERSION,
        "testResultsJoined": bool(test_results),
        "universe": {family: {"count": len(universe_names[family]), "names": sorted(universe_names[family])}
                     for family in PRIMITIVE_FAMILIES},
        "cells": cells,
        "noProbeRow": [{"family": family, "primitive": primitive} for family, primitive in no_probe_row_all],
        "probeCoverage": {
            "noCatalogRow": [f"{family}/{primitive}" for family, primitive in no_probe_row_all],
            "probedByTransientOrDirectCase": [f"{family}/{primitive}" for family, primitive in probed_no_row],
            "trulyUnprobed": [f"{family}/{primitive}" for family, primitive in truly_unprobed],
            "note": "A primitive with no registered row's body using it may still be covered by "
                    "KernelPrimitiveTransientLaneProbeTest's transient isolating probe or a "
                    "KernelPrimitiveValueTest/ConformanceTest direct case; only trulyUnprobed names "
                    "primitives with no execution evidence at all.",
        },
        "nativeReferenceByPrimitive": {k: native_reference[k] for k in sorted(native_reference)},
        "conversions": {"cells": {f"{f}->{t}": v for (f, t), v in sorted(conversion_cells.items())},
                        "mismatches": conversion_mismatches},
        "unattributedCases": unattributed_cases,
        "artifactsWithoutDeclarations": sorted(artifacts_without_declarations),
        "artifactsWithoutConformance": sorted(artifacts_without_conformance),
        "staleEvidenceCount": len(stale_evidence),
        "staleEvidence": stale_evidence[:TEST_LIST_CAP],
        "recordsWithoutTimestamp": records_without_timestamp,
        "recordsWithoutBuildIdentity": records_without_build_identity,
        "findings": findings,
    }


def build_model(censuses, ledgers, runs=(), layer_inventory=None, test_results=(), vendor_library_versions=None):
    artifacts = {}
    identities = {}
    cells = {}
    findings = []

    for census in censuses:
        artifact = census["artifact"]
        _require(artifact not in artifacts,
                 f"two censuses for artifact '{artifact}' ({artifacts.get(artifact, {}).get('census')} and "
                 f"{census['path']}); do not merge snapshots of one artifact")
        native = census["native"]
        lanes = census["report"]["lanes"]
        artifacts[artifact] = dict(census["meta"], census=census["path"], lanes=lanes,
                                   catalogIssueCount=census["catalogIssueCount"],
                                   denominator=native["denominator"], ledgerTests=0, ledgerFiles=[],
                                   staleLedgerRecords=0, unstampedLedgerRecords=0)
        for err in census["report"]["errors"]:
            findings.append({"rule": "CENSUS_ERROR", "severity": ERROR, "artifact": artifact,
                             "detail": f"COVERAGE_ERROR {err}"})
        if census["catalogIssueCount"] != 0:
            findings.append({"rule": "CENSUS_ERROR", "severity": ERROR, "artifact": artifact,
                             "detail": f"kernelSpecCatalogIssueCount = {census['catalogIssueCount']}"})
        findings.extend(honesty_problems(native, artifact))
        for lane in lanes:
            if lane not in LANE_FAMILY or lane == NATIVE_LANE:
                findings.append({"rule": "UNKNOWN_LANE", "severity": ERROR, "artifact": artifact, "lane": lane,
                                 "detail": "registered lane has no LANE_FAMILY entry in op_coverage.py, so the "
                                           "GPU parity rule cannot place it"})
        for entry in census["report"]["backendOnly"]:
            findings.append({"rule": "BACKEND_ONLY", "severity": ERROR, "artifact": artifact, "lane": entry["lane"],
                             "detail": f"catalog entry outside KernelSpecOpTable: {entry['op']}"})
        for row in census["report"]["build"]:
            if row["verdict"] == "NEEDS_BUILDER":
                findings.append({"rule": "BUILD_GAP", "severity": GAP, "artifact": artifact,
                                 "identity": row["op"], "detail": f"row {row['row']}: {row['reason']}"})

        for ident in native["identities"]:
            where = f"{census['path']}: identity"
            key = _str_field(ident, "identity", where)
            row = ident.get("row") or "-"
            entry = identities.setdefault(key, {
                "identity": key, "kind": ident.get("kind"), "primary": ident.get("primary"), "row": row,
                "category": ident.get("category"), "artifacts": {},
                # ADR-0169 coverage-contract exemption (FIXTURE_NOT_PRODUCT_OP / OPAQUE_NATIVE) and its named
                # reason; None for every non-exempt identity and for a census older than the field.
                "exemption": ident.get("exemption"), "exemptionReason": ident.get("exemptionReason"),
            })
            if entry["row"] != row or entry["kind"] != ident.get("kind"):
                findings.append({"rule": "ROW_MISMATCH", "severity": ERROR, "artifact": artifact, "identity": key,
                                 "detail": f"row/kind {row}/{ident.get('kind')} differs from {entry['row']}/{entry['kind']}"})
            _require(artifact not in entry["artifacts"], f"{census['path']}: duplicate identity {key}")
            dtypes = _split_mask(ident.get("nativeDtypeMask", ""))
            entry["artifacts"][artifact] = {"dtypes": dtypes}
            for dtype in dtypes or ["NONE"]:
                cells[_cell_key(artifact, NATIVE_LANE, key, dtype)] = {
                    "artifact": artifact, "lane": NATIVE_LANE, "identity": key, "dtype": dtype,
                    "declared": True, "admitted": True, "verdict": "REGISTERED", "cause": "", "reason": "",
                    "execution": None,
                }

        for cell in native["cells"]:
            where = f"{census['path']}: cell"
            lane = _str_field(cell, "lane", where)
            key = _cell_key(artifact, lane, _str_field(cell, "identity", where), _str_field(cell, "dtype", where))
            if key in cells:
                continue  # reported by honesty_problems as a duplicate cell
            _require(lane in lanes, f"{where}: lane '{lane}' is not in COVERAGE_LANES {lanes}")
            cells[key] = {
                "artifact": artifact, "lane": lane, "identity": cell["identity"], "dtype": cell["dtype"],
                "declared": _bool_field(cell, "declared", where),
                "admitted": _bool_field(cell, "admitted", where),
                "typedProbeVerified": _bool_field(cell, "typedProbeVerified", where),
                "emitted": bool(cell.get("emitted", False)),
                "buildVerified": bool(cell.get("buildVerified", False)),
                "cached": bool(cell.get("cached", False)),
                "verdict": _str_field(cell, "verdict", where),
                "route": cell.get("route"),
                # ADR-0167 per-op routing policy: the nd4j.dsp.opLaneRoute rule (if any) the
                # active policy matched for this (identity, dtype, lane) cell, or "DEFAULT".
                # None (not "DEFAULT") only for a census export produced before this field
                # existed -- callers must not conflate "absent" with "no rule matched".
                "routePolicy": cell.get("routePolicy"),
                "cause": cell.get("cause") or "", "reason": cell.get("reason") or "",
                "execution": None,
            }

    for path, records in ledgers:
        for rec in records:
            artifact = rec["artifact"]
            if artifact not in artifacts:
                findings.append({"rule": "LEDGER_WITHOUT_CENSUS", "severity": ERROR, "artifact": artifact,
                                 "detail": f"{path}: test {rec['test']} has no census for its artifact"})
                continue
            info = artifacts[artifact]
            # A ledger whose build disagrees with its artifact's census is never merged as
            # evidence -- not silently dropped (it is still counted and reported) and not
            # silently joined (which is exactly how 27 stale onednn_graph cells produced false
            # EXECUTED_UNADMITTED/UNLISTED findings: a ledger from an older build merged with a
            # newer census). A record with zero cells carries no evidence either way, so it is
            # exempt from this check (nothing to merge, nothing to misattribute).
            census_fingerprint = info.get("buildFingerprint")
            if rec["cells"] and census_fingerprint:
                record_fingerprint = rec.get("buildFingerprint")
                if record_fingerprint is None:
                    info["unstampedLedgerRecords"] += 1
                    findings.append({"rule": "UNSTAMPED_LEDGER", "severity": GAP, "artifact": artifact,
                                     "detail": f"{path}: test {rec['test']} has no build fingerprint "
                                               "(pre-fingerprint/legacy ledger evidence); excluded from "
                                               "verification credit"})
                    continue
                if record_fingerprint != census_fingerprint:
                    info["staleLedgerRecords"] += 1
                    findings.append({"rule": "STALE_LEDGER", "severity": ERROR, "artifact": artifact,
                                     "detail": f"{path}: test {rec['test']} build fingerprint "
                                               f"'{record_fingerprint}' != census '{census_fingerprint}'; "
                                               "not merged as evidence"})
                    continue
            info["ledgerTests"] += 1
            if path not in info["ledgerFiles"]:
                info["ledgerFiles"].append(path)
            for lc in rec["cells"]:
                key = _cell_key(artifact, lc["lane"], lc["identity"], lc["dtype"])
                cell = cells.get(key)
                if cell is None:
                    cell = cells[key] = {
                        "artifact": artifact, "lane": lc["lane"], "identity": lc["identity"], "dtype": lc["dtype"],
                        "declared": False, "admitted": False, "verdict": "UNLISTED", "cause": "UNLISTED",
                        "reason": "executed but absent from the artifact census", "execution": None,
                    }
                ex = cell["execution"]
                if ex is None:
                    ex = cell["execution"] = {"executed": 0, "failed": 0, "modes": [], "passTests": [], "passTestCount": 0,
                                              "failTests": [], "failTestCount": 0, "failures": []}
                ex["executed"] += lc["executed"]
                ex["failed"] += lc["failed"]
                if lc["mode"] not in ex["modes"]:
                    ex["modes"].append(lc["mode"])
                if lc.get("failure") and len(ex["failures"]) < FAILURE_LIST_CAP:
                    ex["failures"].append(f"{rec['test']}: {lc['failure']}")
                if rec["status"] == "PASS":
                    ex["passTestCount"] += 1
                    if len(ex["passTests"]) < TEST_LIST_CAP:
                        ex["passTests"].append(rec["test"])
                elif rec["status"] in ("FAIL", "ABORT"):
                    ex["failTestCount"] += 1
                    if len(ex["failTests"]) < TEST_LIST_CAP:
                        ex["failTests"].append(rec["test"])

    for cell in cells.values():
        cell["status"] = cell_status(cell, artifacts[cell["artifact"]]["ledgerTests"] > 0)
    resolve_legacy_aliases(cells, findings)

    delegation = delegation_backends.build_delegation_cells(censuses, identities, test_results, vendor_library_versions)
    cells.update(delegation["cells"])
    findings.extend(delegation["findings"])
    for artifact, lanes_seen in delegation["artifactLanes"].items():
        artifacts[artifact]["lanes"] = sorted(set(artifacts[artifact]["lanes"]) | set(lanes_seen))

    findings.extend(evaluate_cell_rules(artifacts, identities, cells))
    not_evaluated = []
    findings.extend(evaluate_gpu_parity(artifacts, identities, cells, not_evaluated))
    findings.extend(evaluate_artifact_op_sets(artifacts, identities))
    primitives = build_primitive_model(censuses, test_results)
    findings.extend(primitives.pop("findings"))
    findings.sort(key=_finding_sort_key)
    return {
        "schema": MODEL_SCHEMA, "schemaVersion": SCHEMA_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifacts": artifacts,
        "identities": identities,
        "cells": [cells[k] for k in sorted(cells)],
        "findings": findings,
        "rulesNotEvaluated": not_evaluated,
        "runs": list(runs),
        "coverageLayers": build_coverage_layers(censuses, identities, layer_inventory),
        "primitives": primitives,
        "testResultsScope": test_results_scope(test_results),
        "nativeSweep": build_native_sweep(test_results, set(artifacts)),
    }


def cell_status(cell, ledger_present):
    ex = cell.get("execution")
    executed = ex is not None and (ex["executed"] > 0 or ex["failed"] > 0)
    native = cell["lane"] == NATIVE_LANE
    if cell["verdict"] == "UNLISTED":
        return "UNLISTED"
    # ADR-0184: a SUPPLY verdict is the lane serving the slot with the slot's own native op. Whatever the export's
    # admitted flag says (honesty_problems reports one that is set), it keeps its own status: never admitted, never a
    # decline. A test that executed it and failed, or ran it only inside failing tests, is a defect of that supply.
    if cell["verdict"] == SUPPLY_VERDICT:
        if executed and (ex["failed"] > 0 or ex["passTestCount"] == 0):
            return NATIVE_SUPPLY_FAIL
        return NATIVE_SUPPLY
    if executed:
        if not cell["admitted"]:
            return "EXECUTED_UNADMITTED"
        if ex["failed"] > 0:
            return "EXECUTED_FAIL"
        if ex["passTestCount"] > 0:
            return "EXECUTED_PASS"
        return "EXECUTED_TEST_FAILED"
    if native:
        return "REGISTERED_UNTESTED" if ledger_present else "REGISTERED"
    # ADR-0169: decided before `declared`, because an exempt identity (fixture / opaque-native) has no row yet is
    # not a missing row. The cause, not the verdict alone, separates a fixture from a plan-level deferral.
    if cell["verdict"] == NATIVE_DEFERRED:
        if (cell.get("cause") or "").startswith(FIXTURE_NOT_PRODUCT_OP_PREFIX):
            return FIXTURE_NOT_PRODUCT_OP
        return NATIVE_DEFERRED
    if not cell["declared"]:
        return "NO_ROW"
    if cell["verdict"] == DEVICE_BUILD_UNVERIFIED:
        return "DEVICE_UNVERIFIED"
    if not cell["admitted"]:
        return "DECLINED"
    if (cell.get("cause") or "").startswith(SCOPE_EXCLUDED_PREFIX):
        # Admitted, but outside the lane's default compile scope: not expected to be exercised by
        # default policy, so it is neither ADMITTED_UNTESTED work nor a decline. A forced-lane test
        # that executes it was already credited above (EXECUTED_*).
        return "SCOPE_EXCLUDED"
    return "ADMITTED_UNTESTED" if ledger_present else "ADMITTED"


# ADR-0151: a legacy SCALAR_INT/PAIRWISE_INT/BROADCAST_INT identity is never addressed by
# number from any Java path (no Op.Type, LegacyOpMapper resolver, NativeOps entry or
# DynamicShapeSlot wire code reaches it). Its kernel only runs through the bitwise declarable
# that names it via BroadcastIntOpsTuple::custom. KernelLaneCoverage.cpp marks such a cell's
# cause "LEGACY_ALIAS:<declarableIdentity>" instead of a real per-lane decline cause.
LEGACY_ALIAS_PREFIX = "LEGACY_ALIAS:"


def resolve_legacy_aliases(cells, findings):
    """Credit a LEGACY_ALIAS cell with its aliased declarable's own (artifact, lane, dtype)
    status -- never a bare admission, and never invented when the alias target is missing.

    The identity denominator is untouched: a legacy identity remains its own distinct entry
    in `identities`/the census denominator (ADR-0151); only this cell's `status` is replaced
    by the aliased cell's, and `aliasOf` records which cell it came from so reports can show
    the real evidence trail instead of a cause string.
    """
    for cell in cells.values():
        cause = cell.get("cause") or ""
        if not cause.startswith(LEGACY_ALIAS_PREFIX):
            continue
        alias_identity = cause[len(LEGACY_ALIAS_PREFIX):]
        target = cells.get(_cell_key(cell["artifact"], cell["lane"], alias_identity, cell["dtype"]))
        if target is None:
            findings.append({
                "rule": "LEGACY_ALIAS_MISSING", "severity": ERROR, "artifact": cell["artifact"],
                "lane": cell["lane"], "identity": cell["identity"], "dtype": cell["dtype"],
                "detail": f"legacy alias target '{alias_identity}' ({cell['artifact']}/{cell['lane']}/"
                          f"{cell['dtype']}) is absent from the census; '{cell['identity']}' cannot be credited",
            })
            continue
        cell["aliasOf"] = alias_identity
        cell["status"] = target["status"]


def evaluate_cell_rules(artifacts, identities, cells):
    findings = []
    # Coverage is by op (ADR-0168 section 8): a lane covers an op when it admits some call of it, the
    # native descriptor is the only dtype list, and a call the lane does not take runs on the native op.
    # A declined dtype cell is therefore a gap only when the lane admits no call of that op at all.
    covered = {(c["artifact"], c["lane"], c["identity"]) for c in cells.values()
               if c["status"] in ADMITTED_STATUSES}
    for cell in cells.values():
        status = cell["status"]
        base = {"artifact": cell["artifact"], "lane": cell["lane"], "identity": cell["identity"], "dtype": cell["dtype"]}
        ex = cell["execution"] or {}
        if status == "EXECUTED_FAIL":
            findings.append(dict(base, rule="EXEC_FAIL", severity=ERROR,
                                 detail="; ".join(ex.get("failures", [])) or "failed after admission"))
        elif status == NATIVE_SUPPLY_FAIL:
            # A supply is no admission, so the same failure is reported as the supply's own: the rule names are the
            # execution rules a failed admitted cell raises, the detail names what failed.
            if ex.get("failed", 0) > 0:
                findings.append(dict(base, rule="EXEC_FAIL", severity=ERROR,
                                     detail="native supply failed: " + ("; ".join(ex.get("failures", [])) or "failed during execution")))
            else:
                findings.append(dict(base, rule="EXEC_TEST_FAILED", severity=GAP,
                                     detail="native supply executed only inside failing tests: "
                                            + ", ".join(ex.get("failTests", []))))
        elif status == "EXECUTED_UNADMITTED":
            findings.append(dict(base, rule="EXEC_UNADMITTED", severity=ERROR,
                                 detail=f"executed although the census declines it ({cell['cause']}): {cell['reason']}"))
        elif status == "UNLISTED":
            findings.append(dict(base, rule="UNLISTED_EXECUTION", severity=ERROR,
                                 detail="executed cell is absent from the artifact census"))
        elif status == "EXECUTED_TEST_FAILED":
            findings.append(dict(base, rule="EXEC_TEST_FAILED", severity=GAP,
                                 detail="executed only inside failing tests: " + ", ".join(ex.get("failTests", []))))
        elif status == "ADMITTED_UNTESTED":
            findings.append(dict(base, rule="UNTESTED", severity=GAP, detail="admitted but no test executed it"))
        elif status == "DECLINED":
            if (cell["artifact"], cell["lane"], cell["identity"]) not in covered:
                findings.append(dict(base, rule="DECLINE", severity=GAP, cause=cell["cause"], detail=cell["reason"]))
        elif status == "DEVICE_UNVERIFIED":
            findings.append(dict(base, rule="DEVICE_UNVERIFIED", severity=GAP, cause=cell["cause"],
                                 detail="admitted, but the build needs the lane's device; unverified on this host: "
                                 + cell["reason"]))
    for identity, entry in sorted(identities.items()):
        # An exempt identity (ADR-0169: test fixture / opaque-native) is declared, with a named reason, in the
        # census itself; it is reported under its own cell status instead of as a missing row.
        if entry["row"] == "-" and not entry.get("exemption"):
            findings.append({"rule": "NO_ROW", "severity": GAP, "identity": identity,
                             "detail": "no KernelSpec row: no compiled lane can run this op"})
    return findings


def evaluate_gpu_parity(artifacts, identities, cells, not_evaluated):
    family_lanes = defaultdict(set)
    for artifact, info in artifacts.items():
        for lane in info["lanes"]:
            family = lane_family_for_artifact(artifact, lane)
            if family in GPU_PARITY_FAMILIES:
                family_lanes[family].add(lane)
    missing = [f for f in GPU_PARITY_FAMILIES if not family_lanes.get(f)]
    if missing:
        not_evaluated.append({"rule": "GPU_PARITY",
                              "reason": "no loaded census registers a " + " or ".join(missing)
                                        + " lane; collect both a CUDA and a Vulkan census"})
        return []
    side = {f: defaultdict(lambda: defaultdict(list)) for f in GPU_PARITY_FAMILIES}
    for cell in cells.values():
        family = lane_family_for_artifact(cell["artifact"], cell["lane"])
        if family in side:
            side[family][(cell["identity"], cell["dtype"])][
                "admitted" if cell["status"] in ADMITTED_STATUSES else "declined"].append(cell)
    findings = []
    keys = set(side["cuda"]) | set(side["vulkan"])
    for identity, dtype in sorted(keys):
        cuda = side["cuda"].get((identity, dtype), {})
        vulkan = side["vulkan"].get((identity, dtype), {})
        cuda_ok, vulkan_ok = bool(cuda.get("admitted")), bool(vulkan.get("admitted"))
        if cuda_ok == vulkan_ok:
            continue
        winner, loser = (cuda, vulkan) if cuda_ok else (vulkan, cuda)
        lanes = ",".join(sorted(c["lane"] for c in winner["admitted"]))
        why = "; ".join(f"{c['lane']}: {c['cause'] or c['status']}" for c in loser.get("declined", [])) or "no cell"
        findings.append({"rule": "GPU_PARITY", "severity": ERROR, "identity": identity, "dtype": dtype,
                         "lane": "vulkan" if cuda_ok else "cuda",
                         "detail": f"{'CUDA' if cuda_ok else 'Vulkan'} admits ({lanes}) but "
                                   f"{'Vulkan' if cuda_ok else 'no CUDA lane'} does ({why})"})
    return findings


def lane_family_for_artifact(artifact, lane):
    """Resolve lanes with artifact context; Triton is registered by CPU and GPU artifacts."""
    if lane == "triton":
        artifact_name = str(artifact).lower()
        if artifact_name in {"cuda", "nd4j-cuda"} or artifact_name.startswith("nd4j-cuda-"):
            return "cuda"
        # CPU, legacy, and unknown artifact labels do not establish a CUDA Triton lane.
        return None
    return LANE_FAMILY.get(lane)


def evaluate_artifact_op_sets(artifacts, identities):
    if len(artifacts) < 2:
        return []
    findings = []
    names = sorted(artifacts)
    for identity, entry in sorted(identities.items()):
        absent = [a for a in names if a not in entry["artifacts"]]
        if absent:
            findings.append({"rule": "ARTIFACT_OP_MISMATCH", "severity": GAP, "identity": identity,
                             "detail": "registered in " + ",".join(sorted(entry["artifacts"])) + " but not in "
                                       + ",".join(absent)})
    return findings


def _finding_sort_key(f):
    return (0 if f["severity"] == ERROR else 1, f["rule"], f.get("artifact", ""), f.get("lane", ""),
            f.get("identity", ""), f.get("dtype", ""), f.get("detail", ""))


def finding_key(f):
    return "|".join(str(f.get(k, "")) for k in ("rule", "artifact", "lane", "identity", "dtype"))


def load_model(path):
    try:
        model = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(f"{path}: cannot read model: {exc}")
    _require(isinstance(model, dict) and model.get("schema") == MODEL_SCHEMA, f"{path}: not a {MODEL_SCHEMA} document")
    _require(model.get("schemaVersion") == SCHEMA_VERSION, f"{path}: unsupported schemaVersion")
    return model


# --------------------------------------------------------------------------- summaries

def lane_column(cell):
    return f"{cell['artifact']}:{cell['lane']}"


def lane_totals(model):
    totals = defaultdict(Counter)
    for cell in model["cells"]:
        totals[lane_column(cell)][cell["status"]] += 1
    return totals


def rule_counts(model):
    counts = defaultdict(lambda: {"findings": 0, "identities": set(), "unattributedFindings": 0})
    for f in model["findings"]:
        item = counts[(f["severity"], f["rule"])]
        item["findings"] += 1
        identity = f.get("identity")
        if isinstance(identity, str) and identity:
            item["identities"].add(identity)
        else:
            item["unattributedFindings"] += 1
    for item in counts.values():
        item["knownUniqueNativeOps"] = len(item["identities"])
        item["uniqueNativeOps"] = len(item["identities"]) if not item["unattributedFindings"] else None
        del item["identities"]
    return counts


def decline_causes(model):
    """Per lane column, decline cause -> the ops that lane does not cover (it admits no call of them).
    A declined dtype call of a covered op runs on the native op and is not listed (ADR-0168 section 8)."""
    covered = {(lane_column(cell), cell["identity"]) for cell in model["cells"]
               if cell["status"] in ADMITTED_STATUSES}
    causes = defaultdict(lambda: defaultdict(set))
    for cell in model["cells"]:
        if cell["status"] == "DECLINED" and (lane_column(cell), cell["identity"]) not in covered:
            causes[lane_column(cell)][cell["cause"] or "UNSPECIFIED"].add(cell["identity"])
    return causes


def md_escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_summary(model, top):
    out = io.StringIO()
    w = out.write
    w("# Op/backend coverage\n\n")
    w(f"Generated {model['generatedAt']}. Admission is never execution evidence: only `EXECUTED_*` cells carry a "
      "test receipt.\n\n## Inputs\n\n| artifact | lanes | identities | ledger tests | stale ledgers | "
      "unstamped ledgers | build fingerprint |\n|---|---|---:|---:|---:|---:|---|\n")
    for name, info in sorted(model["artifacts"].items()):
        w(f"| {name} | {', '.join(info['lanes']) or '(none)'} | {info['denominator']} | {info['ledgerTests']} | "
          f"{info.get('staleLedgerRecords', 0)} | {info.get('unstampedLedgerRecords', 0)} | "
          f"`{md_escape((info.get('buildFingerprint') or '')[:80])}` |\n")
    if any(info.get("staleLedgerRecords") or info.get("unstampedLedgerRecords") for info in model["artifacts"].values()):
        w("\n`stale ledgers` were excluded from merge because their build fingerprint disagreed with their "
          "artifact's census (see the STALE_LEDGER findings below); `unstamped ledgers` are legacy "
          "(pre-fingerprint) evidence, also excluded -- **neither counts toward verification credit** "
          "(`ledger tests` above counts only merged records).\n")
    for run in model.get("runs", []):
        w(f"\nCollected {run['collectedAt']} from commit `{run['gitCommit']}`"
          f"{' with uncommitted changes' if run['gitDirty'] else ''} ({md_escape(run['path'])}).\n")
    scope = model.get("testResultsScope")
    if scope:
        ts_range = f" (ts {scope['earliestTs'] or '?'} .. {scope['latestTs'] or '?'})" if scope["earliestTs"] or scope["latestTs"] else ""
        w(f"\nTest-result evidence scope: {scope['recordCount']} record(s) from {scope['fileCount']} file(s)"
          f"{ts_range}: {', '.join(md_escape(f) for f in scope['files'])}. Per case identity, only the "
          "latest result in this scope is used; earlier reruns in this scope are superseded, never summed.\n")
    for item in model["rulesNotEvaluated"]:
        w(f"\n**Not evaluated: {item['rule']}** - {item['reason']}.\n")

    layers = model.get("coverageLayers", {})
    semantics = layers.get("semantics", {})
    show = lambda value: "UNAVAILABLE" if value is None else str(value)
    w("\n## Coverage layers\n\nRegistration, shared semantics, lowering, vendor delegation, and numerical qualification are distinct measures.\n")
    w("\n### Shared KernelSpec semantics (unique native ops)\n\n")
    w(f"Status: **{semantics.get('status', 'UNAVAILABLE')}**. Registered unique native ops: "
      f"{show(semantics.get('registeredNativeOps'))}; implemented by a shared KernelSpec program: "
      f"{show(semantics.get('implementedBySharedKernelSpecOps'))}. Known implemented lower bound: "
      f"{show(semantics.get('knownImplementedOps'))}; unresolved unique ops: "
      f"{show(semantics.get('unresolvedUniqueNativeOps'))}; unknown dtype entries: "
      f"{show(semantics.get('unknownDtypeEntries'))}.\n\n")
    w("| measure | unique ops |\n|---|---:|\n")
    for label, field in (("unique KernelSpec rows", "uniqueKernelSpecRows"),
                         ("ops missing a KernelSpec row", "missingKernelSpecRowOps"),
                         ("rows without a shared program", "rowWithoutSharedProgramOps"),
                         ("native-deferred ops (plan-executed / opaque-native, ADR-0169)", "nativeDeferredOps"),
                         ("exempt test fixtures (FIXTURE_NOT_PRODUCT_OP)", "fixtureNotProductOps"),
                         ("unreported unique native ops", "unreportedUniqueNativeOps")):
        w(f"| {label} | {show(semantics.get(field))} |\n")
    if semantics.get("requiredEvidence"):
        w(f"\nRequired evidence: `{md_escape(semantics['requiredEvidence'])}`.\n")
    if semantics.get("perArtifact"):
        w("\nPer-artifact semantic evidence (not merged unless identity sets and classifications agree):\n\n")
        w("| artifact | status | unique ops | implemented exact | known implemented lower bound | unresolved ops | unknown dtype entries |\n"
          "|---|---|---:|---:|---:|---:|---:|\n")
        for item in semantics["perArtifact"]:
            w(f"| {item['artifact']} | {item['status']} | {show(item.get('registeredNativeOps'))} | "
              f"{show(item.get('implementedBySharedKernelSpecOps'))} | {show(item.get('knownImplementedOps'))} | "
              f"{show(item.get('unresolvedUniqueNativeOps'))} | {show(item.get('unknownDtypeEntries'))} |\n")

    lowering = layers.get("lowering", {})
    w(f"\n### Lowering primitive inventory — {lowering.get('status', 'UNAVAILABLE')}\n\n")
    w(f"Framework token universe: {show(lowering.get('frameworkTokenCount'))} total tokens "
      f"({lowering.get('knownFrameworkTokenCount', 0)} enumerated). Counts describe translation primitives, "
      "not per-op implementations.\n\n")
    w("| artifact | lane | status | EMIT | EXPAND | UNSUPPORTED | unknown tokens |\n"
      "|---|---|---|---:|---:|---:|---:|\n")
    for target in lowering.get("targets", []):
        counts = target["tokenCounts"]
        w(f"| {target['artifact']} | {target['lane']} | {target['status']} | "
          f"{show(counts['EMIT'])} | {show(counts['EXPAND'])} | {show(counts['UNSUPPORTED'])} | "
          f"{show(target['unknownTokenCount'])} |\n")
        for gap in target["gapsByMissingPrimitive"]:
            affected = ", ".join(gap["affectedOps"]) if gap["affectedOps"] is not None else "UNAVAILABLE"
            w(f"|  |  | gap `{md_escape(gap['primitive'])}` ({md_escape(gap['family'])}) |  |  |  | "
              f"affected unique ops: {md_escape(affected)} |\n")
        for token in target["tokenStatuses"]:
            if token["status"] != "UNKNOWN":
                affected = ", ".join(token["affectedOps"]) if token["affectedOps"] is not None else "UNAVAILABLE"
                w(f"|  |  | `{md_escape(token['token'])}` ({md_escape(token['family'])}) = {token['status']} |  |  |  | "
                  f"evidence: {md_escape(token['evidence'])}; affected unique ops: {md_escape(affected)} |\n")
    if lowering.get("requiredEvidence"):
        w(f"\nRequired evidence: `{md_escape(lowering['requiredEvidence'])}`.\n")

    declarations = [item for item in layers.get("primitiveDeclarations", [])
                    if item.get("family") in ("EXPR", "TENSOR")]
    w("\n### Native translation primitive declarations\n\n")
    w("Observed per-artifact/lane primitive declaration rows from the native census. These are registration "
      "declarations, not numerical implementation, compilation, or execution. A complete family denominator is "
      "shown only when its optional producer marker matches the unique row set; it is not the broader framework-token denominator.\n\n")
    if declarations:
        w("| artifact | lane | family | status | observed declarations | family denominator | declaration coverage | TRANSLATED | COMPOSED | NOT_TRANSLATED | NOT_RUN |\n"
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for item in declarations:
            counts = item.get("counts", {})
            coverage = item.get("declarationCoverage")
            w(f"| {item['artifact']} | {item['lane']} | {item['family']} | {item['status']} | "
              f"{show(item.get('observedDeclarationCount'))} | {show(item.get('familyDenominator'))} | "
              f"{f'{coverage:.1%}' if coverage is not None else 'UNAVAILABLE'} | "
              f"{show(counts.get('TRANSLATED'))} | {show(counts.get('COMPOSED'))} | "
              f"{show(counts.get('NOT_TRANSLATED'))} | {show(counts.get('NOT_RUN'))} |\n")
        w("\nDeclaration-level translation worklist (not associated with specific ops):\n\n")
        w("| artifact | lane | family | declared NOT_TRANSLATED tokens | NOT_RUN tokens (unknown) |\n"
          "|---|---|---|---|---|\n")
        for item in declarations:
            missing = ", ".join(md_escape(token) for token in item.get("notTranslatedTokens", [])) or "—"
            unknown = ", ".join(md_escape(item.get("declarations", {}).get(token, token))
                                for token in item.get("notRunTokens", [])) or "—"
            w(f"| {item['artifact']} | {item['lane']} | {item['family']} | {missing} | {unknown} |\n")
        w("\nThese per-artifact/lane/family native declaration identifiers do not establish which ops use a token, "
          "an emitter implementation, or backend numerical support. `COMPOSED` remains a distinct status and "
          "is not listed as missing. `NOT_RUN` is unknown, not unsupported. The separate `DTYPE` declaration "
          "rows describe dtype supply and are not translation primitives.\n")
    else:
        w("No native EXPR/TENSOR declaration rows were included in these census exports; this inventory is UNAVAILABLE, not zero.\n")

    delegation = layers.get("delegation", [])
    w("\n### Backend-library delegation inventory\n\n")
    if delegation:
        w("| artifact | lane | library/version | exact vendor ops | vendor inventory | mapping unit |\n"
          "|---|---|---|---:|---|---|\n")
        for backend in delegation:
            vendor = backend["vendorLibraryInventory"]
            library = vendor.get("library") or "UNAVAILABLE"
            version = vendor.get("version") or "UNAVAILABLE"
            w(f"| {backend['artifact']} | {backend['lane']} | {md_escape(library)}/{md_escape(version)} | "
              f"{show(vendor.get('operationCount'))} | {vendor['status']} | "
              f"{md_escape(backend.get('mappingCountUnit') or 'UNAVAILABLE')} |\n")
            if vendor.get("reason"):
                w(f"|  |  |  |  | {md_escape(vendor['reason'])} |  |\n")
            route = backend["routeAggregate"]
            route_counts = route["counts"]
            route_summary = (", ".join(f"{name}={count}" for name, count in sorted(route_counts.items()))
                             + f"; translated cells (translated + mapped_translate + delegated)={route['translatedCells']}"
                             + f"; native supply cells={route['nativeSupplyCells']}"
                             if route_counts is not None else "UNAVAILABLE")
            evidence = backend["registeredCensusEvidence"]["verdicts"]
            verdict_summary = (", ".join(f"{name}={entry['dtypeCells']} cells"
                                           for name, entry in sorted(evidence.items()))
                               if evidence else "UNAVAILABLE")
            w(f"|  | route aggregate ({route['countUnit']}) |  | {md_escape(route_summary)} | "
              "route classifications, not vendor inventory |  |\n")
            w(f"|  | registered census verdicts ({backend['registeredCensusEvidence']['countUnit']}) |  | "
              f"{md_escape(verdict_summary)} | CENTRAL_TYPED_ADMISSION is the only admission; SUPPLY is native supply, "
              "not vendor inventory | unique native ops are separate |\n")
    else:
        w("No vendor-mapping rows were reported by the loaded census. This is not evidence that a backend "
          "library implements zero operations.\n")
    w("\nDelegation is the vendor operation list plus automatic translation (ADR-0184). `DELEGATE` and "
      "`MAPPED_TRANSLATE` are registered mappings, not proof of the backend library's complete operation inventory; "
      "a lane's translated cells are its translated + mapped_translate + delegated route counts. `SUPPLY` is a lane "
      "running the slot's own native op: it is reported beside admission, never counted as admitted, translated or a "
      "vendor operation. Missing exact inventories remain UNAVAILABLE (null), never zero. Compiled/executed "
      "qualification remains in the artifact-specific cells and ledger receipts below.\n")

    w("\n## Lane totals (cells = identity x dtype)\n\n")
    statuses = [s for s in STATUS_ORDER if any(t[s] for t in lane_totals(model).values())]
    w("| lane | " + " | ".join(statuses) + " | admitted % |\n|---|" + "---:|" * (len(statuses) + 1) + "\n")
    for column, counts in sorted(lane_totals(model).items()):
        total = sum(counts.values())
        admitted = sum(n for s, n in counts.items() if s in ADMITTED_STATUSES)
        w(f"| {column} | " + " | ".join(str(counts[s]) for s in statuses)
          + f" | {100.0 * admitted / total if total else 0:.1f} |\n")

    w("\n## Rules\n\n| severity | rule | typed findings | unique native ops | unattributed findings |\n"
      "|---|---|---:|---:|---:|\n")
    for (severity, rule), counts in sorted(rule_counts(model).items()):
        ops = "UNAVAILABLE" if counts["uniqueNativeOps"] is None else str(counts["uniqueNativeOps"])
        w(f"| {severity} | {rule} | {counts['findings']} | {ops} "
          f"(known lower bound: {counts['knownUniqueNativeOps']}) | {counts['unattributedFindings']} |\n")
    by_rule = defaultdict(list)
    for f in model["findings"]:
        by_rule[(f["severity"], f["rule"])].append(f)
    for (severity, rule), items in sorted(by_rule.items()):
        if rule in ("DECLINE", "UNTESTED"):
            continue  # grouped below by cause / lane
        w(f"\n### {rule} ({severity}, {len(items)})\n\n")
        for f in items[:top]:
            where = " ".join(x for x in (f.get("artifact"), f.get("lane"), f.get("identity"), f.get("dtype")) if x)
            w(f"- `{md_escape(where)}` {md_escape(f.get('detail', ''))}\n")
        if len(items) > top:
            w(f"- ... {len(items) - top} more (`op_coverage.py query` / coverage.json)\n")

    w("\n## Ops a lane does not cover, by decline cause (distinct ops)\n\n"
      "A lane covers an op when it admits some call of it; a call it does not take runs on the native op "
      "(ADR-0168 section 8). Only ops with no admitted call are listed.\n\n")
    for column, causes in sorted(decline_causes(model).items()):
        ranked = sorted(causes.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        w(f"- **{column}**: " + ", ".join(f"`{md_escape(c)}` ({len(ids)})" for c, ids in ranked[:top]) + "\n")

    untested = Counter(lane_column(c) for c in model["cells"] if c["status"] in ("ADMITTED_UNTESTED", "REGISTERED_UNTESTED"))
    if untested:
        w("\n## Admitted or registered but never executed by a test\n\n")
        for column, n in sorted(untested.items()):
            w(f"- {column}: {n} cells\n")

    if model.get("nativeSweep"):
        render_native_sweep_section(w, model["nativeSweep"], top)

    render_primitives_summary(w, model.get("primitives", {}), top)
    return out.getvalue()


def render_primitives_summary(w, primitives, top):
    w("\n## Primitives\n\n")
    if not primitives:
        w("No primitiveDeclarationReport was included in any loaded census; this view is UNAVAILABLE, not "
          "zero.\n")
        return
    universe = primitives.get("universe", {})
    expr_count = universe.get("EXPR", {}).get("count", 0)
    tensor_count = universe.get("TENSOR", {}).get("count", 0)
    test_result_note = ""
    if not primitives.get("testResultsJoined"):
        test_result_note = (" **No per-lane test-result evidence was joined** (`--test-results` was not "
                            "supplied), so no cell can be `LANE_VERIFIED`/`LANE_DEFECT` here even when "
                            "coverage_ledger.py's `primitives` tally records CONFIRMED/DEFECT lanes "
                            "for the same universe.")
    w(f"Primitive universe: EXPR = {expr_count or 'UNAVAILABLE'}, "
      f"TENSOR = {tensor_count or 'UNAVAILABLE'} (KernelExpr.h/KernelTemplates.h; a real universe is "
      "never 0, so a 0 count here means no loaded census carried a primitiveDeclarationReport). "
      "Declaration is never execution: a cell is `LANE_VERIFIED` only once a real per-lane "
      "primitive case (KernelPrimitiveConformanceTest / KernelPrimitiveValueTest / "
      "KernelPrimitiveAllLaneConformanceTest / KernelPrimitiveTransientLaneProbeTest) passed -- the "
      "same class set tools/agent-workflow/coverage_ledger.py's `primitives` tally credits, so the "
      "two views classify identical evidence identically."
      f"{test_result_note}\n\n")
    if primitives.get("artifactsWithoutDeclarations"):
        w(f"No primitiveDeclarationReport: {', '.join(primitives['artifactsWithoutDeclarations'])} (UNAVAILABLE, "
          "not zero).\n\n")
    if primitives.get("artifactsWithoutConformance"):
        w(f"No primitiveConformanceReport: {', '.join(primitives['artifactsWithoutConformance'])} (UNAVAILABLE, "
          "not zero).\n\n")
    w("Evidence-source note: this view credits BOTH primitive-shaped cases (KernelPrimitiveValueTest /\n"
      "KernelPrimitiveConformanceTest witness cases, which name the primitive directly) AND row-shaped\n"
      "namedLanePrimitiveConformance / allLanePrimitiveConformance cases (attributed to every primitive that\n"
      "row's body uses, via PRIMITIVE_PROBE_TARGET). coverage_ledger.py's `primitives` tally reads only the\n"
      "primitive-shaped cases, so a cell verified here through a row-level case can read ADMITTED_UNTESTED or\n"
      "DECLINED there -- same store, deliberately broader attribution here, never a contradiction.\n\n")

    state_counts = defaultdict(Counter)
    for c in primitives.get("cells", []):
        state_counts[f"{c['artifact']}:{c['lane']}"][c["state"]] += 1
    states = sorted({c["state"] for c in primitives.get("cells", [])})
    if states:
        w("### Per artifact/lane primitive state counts\n\n")
        w("State names map 1:1 onto tools/agent-workflow/coverage_ledger.py's `primitives` tally "
          "(same test-result store, same case classes): LANE_VERIFIED=CONFIRMED, LANE_DEFECT=DEFECT, "
          "LANE_DECLINED=DECLINED, LANE_NOT_RUNNABLE=NOT_RUNNABLE, DECLARED_UNEXECUTED=ADMITTED_UNTESTED; "
          "REJECTED/NOT_RUN/UNAVAILABLE are this view's own declaration verdicts, for which the "
          "ledger's enum-scan universe has no separate row.\n\n")
        w("| artifact:lane | " + " | ".join(states) + " |\n|---|" + "---:|" * len(states) + "\n")
        for column, counts in sorted(state_counts.items()):
            w(f"| {column} | " + " | ".join(str(counts[s]) for s in states) + " |\n")
    else:
        w("No primitive cells were derived from the loaded census(es).\n")

    defects = [c for c in primitives.get("cells", []) if c["state"] == "LANE_DEFECT"]
    if defects:
        w("\n### LANE_DEFECT (a per-lane case failed)\n\n")
        for c in defects[:top]:
            w(f"- `{c['artifact']}:{c['lane']}` {c['family']}/{c['primitive']}: "
              f"{c['caseFail']} failing case(s) from build `{c.get('evidenceCommit') or 'unknown'}`; "
              f"declared `{md_escape(c['declaredVerdict'] or 'UNKNOWN')}`\n")
        if len(defects) > top:
            w(f"- ... {len(defects) - top} more (`op_coverage.py primitives --state LANE_DEFECT`)\n")

    stale_count = primitives.get("staleEvidenceCount", 0)
    if stale_count:
        no_ts = primitives.get("recordsWithoutTimestamp", 0)
        no_build = primitives.get("recordsWithoutBuildIdentity", 0)
        w(f"\n### Stale evidence excluded from state ({stale_count})\n\n"
          "Each cell's state counts only the single most recent build with evidence for that cell "
          "(by the test record's own `ts`); a superseded rerun of the same case, or a contribution "
          "from an older build than the one a cell's state is keyed to, is excluded here rather "
          "than unioned into the state -- so a primitive fixed by a later build reports "
          "`LANE_VERIFIED`, not a permanent `LANE_DEFECT` from an old failure.\n\n")
        if no_ts or no_build:
            w(f"{no_ts} record(s) had no parseable `ts` (timestamp-only ordering was used for them; they "
              f"can never outrank a timestamped record) and {no_build} record(s) had no `commit` (treated as "
              "their own, unmerged build bucket).\n\n")
        for item in primitives.get("staleEvidence", [])[:top]:
            w(f"- `{item['path']}:{item['line']}` {item['testMethod']} {item['status']} "
              f"(build `{item.get('commit') or 'unknown'}`, ts `{item.get('ts') or 'unknown'}`): "
              f"{md_escape(item['displayName'])}\n")
        if stale_count > len(primitives.get("staleEvidence", [])):
            w(f"- ... {stale_count - len(primitives.get('staleEvidence', []))} more\n")

    no_probe = primitives.get("noProbeRow", [])
    if no_probe:
        probe_coverage = primitives.get("probeCoverage", {})
        transient_covered = set(probe_coverage.get("probedByTransientOrDirectCase", []))
        w("\n### Primitives no registered row's body uses (probe split)\n\n"
          "A primitive can appear here and still be covered: KernelPrimitiveTransientLaneProbeTest "
          "probes every declared primitive through a transient isolating KernelSpec on the lane's "
          "real production path, and KernelPrimitiveValueTest/ConformanceTest cases exercise "
          "primitives directly. Only the *truly unprobed* list is a work list.\n\n")
        w(f"- covered by a transient/direct probe ({len(transient_covered)}): "
          + (", ".join(f"`{name}`" for name in sorted(transient_covered)) if transient_covered else "(none)")
          + "\n")
        truly = probe_coverage.get("trulyUnprobed", [])
        w(f"- truly unprobed, no execution evidence anywhere ({len(truly)}): "
          + (", ".join(f"`{name}`" for name in truly) if truly else "(none)") + "\n")

    native_ref = primitives.get("nativeReferenceByPrimitive", {})
    if native_ref:
        mismatches = {k: v for k, v in native_ref.items() if v["status"] != "NATIVE_REFERENCE_MATCH"}
        w(f"\n### Native-vs-reference primitive conformance\n\n{len(native_ref)} primitives probed, "
          f"{len(mismatches)} with a NATIVE_REFERENCE_MISMATCH-shaped verdict. These cells prove the shared "
          "native/reference semantics only; they are never lane execution evidence.\n\n")
        for key, info in sorted(mismatches.items())[:top]:
            w(f"- `{key}`: {md_escape(info['mismatches'])}\n")

    conversions = primitives.get("conversions", {})
    if conversions.get("mismatches"):
        w(f"\n### Dtype-conversion cell mismatches (ADR-0165, {len(conversions['mismatches'])})\n\n")
        for m in conversions["mismatches"][:top]:
            w(f"- `{m['from']} -> {m['to']}`: {md_escape(m['verdict'])}\n")

    unattributed = primitives.get("unattributedCases", [])
    if unattributed:
        w(f"\n### Unattributed KernelPrimitiveConformanceTest cases ({len(unattributed)})\n\n"
          "A case this tool could not map to a (lane, family, primitive, dtype) tuple; counted, never dropped.\n\n")
        for item in unattributed[:top]:
            w(f"- `{item['path']}:{item['line']}` {item['testMethod']} {item['status']}: "
              f"{md_escape(item['displayName'])}\n")
        if len(unattributed) > top:
            w(f"- ... {len(unattributed) - top} more\n")


def write_csv(model, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "lane", "identity", "kind", "row", "dtype", "verdict", "status", "cause",
                         "executed", "failed", "passTests", "failTests", "reason"])
        for cell in model["cells"]:
            ident = model["identities"].get(cell["identity"], {})
            ex = cell["execution"] or {}
            writer.writerow([cell["artifact"], cell["lane"], cell["identity"], ident.get("kind", ""), ident.get("row", ""),
                             cell["dtype"], cell["verdict"], cell["status"], cell["cause"], ex.get("executed", 0),
                             ex.get("failed", 0), ex.get("passTestCount", 0), ex.get("failTestCount", 0), cell["reason"]])


def write_primitives_csv(model, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "lane", "family", "primitive", "state", "declaredVerdict",
                         "casePass", "caseFail", "caseSkip", "caseDeclined", "caseNotRunnable",
                         "evidenceCommit", "dtype", "domainMode",
                         "dtypePass", "dtypeFail", "dtypeSkip", "dtypeDeclined", "dtypeNotRunnable"])
        for cell in model.get("primitives", {}).get("cells", []):
            if not cell["dtypes"]:
                writer.writerow([cell["artifact"], cell["lane"], cell["family"], cell["primitive"], cell["state"],
                                 cell["declaredVerdict"] or "", cell["casePass"], cell["caseFail"], cell["caseSkip"],
                                 cell.get("caseDeclined", 0), cell.get("caseNotRunnable", 0),
                                 cell.get("evidenceCommit") or "", "", "", 0, 0, 0, 0, 0])
                continue
            for dtype in sorted(cell["dtypes"]):
                d = cell["dtypes"][dtype]
                writer.writerow([cell["artifact"], cell["lane"], cell["family"], cell["primitive"], cell["state"],
                                 cell["declaredVerdict"] or "", cell["casePass"], cell["caseFail"], cell["caseSkip"],
                                 cell.get("caseDeclined", 0), cell.get("caseNotRunnable", 0),
                                 cell.get("evidenceCommit") or "", dtype, d.get("domainMode") or "",
                                 d.get("pass", 0), d.get("fail", 0), d.get("skip", 0),
                                 d.get("declined", 0), d.get("not_runnable", 0)])


HTML_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>DL4J op/backend coverage</title>
<style>
body{font:13px system-ui,sans-serif;margin:16px;color:#222}
#bar{position:sticky;top:0;background:#fff;padding:6px 0;border-bottom:1px solid #ccc;z-index:2}
#bar input,#bar select{margin-right:10px}
table{border-collapse:collapse;margin-top:8px}
th,td{border:1px solid #ddd;padding:2px 6px;white-space:nowrap}
th{background:#f4f4f4;position:sticky;top:42px}
td.c{text-align:center;cursor:default;font-variant-numeric:tabular-nums}
.proven{background:#2e7d32;color:#fff}.full{background:#a5d6a7}.partial{background:#fff59d}
.none{background:#ef9a9a}.norow{background:#e0e0e0;color:#666}.bad{background:#b71c1c;color:#fff}.na{background:#fff}
.unverified{background:#bbdefb}.deferred{background:#d1c4e9}.supply{background:#ffe0b2}
#legend span{display:inline-block;padding:1px 6px;margin-right:6px;border:1px solid #ccc}
#detail{white-space:pre-wrap;font-family:monospace;background:#fafafa;border:1px solid #ddd;padding:8px;margin-top:8px}
</style></head><body>
<h2>DL4J op/backend coverage</h2>
<div id="meta"></div>
<div id="bar">
 <input id="q" placeholder="op regex" size="28">
 <select id="dtype"><option value="">all dtypes</option></select>
 <select id="show"><option value="all">all ops</option><option value="gaps">ops with gaps</option>
  <option value="bad">ops with failures</option><option value="norow">ops without a row</option></select>
 <span id="count"></span>
</div>
<div id="legend"><span class="proven">executed</span><span class="full">all dtypes admitted</span>
<span class="partial">some dtypes</span><span class="unverified">device build unverified</span><span class="none">declined</span>
<span class="norow">no row</span><span class="deferred">plan-executed / fixture (not a gap)</span>
<span class="supply">native supply (not admission)</span><span class="bad">failure</span></div>
<table><thead id="head"></thead><tbody id="body"></tbody></table>
<div id="detail">Click a cell for per-dtype status, cause and test evidence.</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const okS = new Set(["EXECUTED_PASS","ADMITTED","ADMITTED_UNTESTED","REGISTERED","REGISTERED_UNTESTED","SCOPE_EXCLUDED","EXECUTED_TEST_FAILED"]);
const badS = new Set(["EXECUTED_FAIL","NATIVE_SUPPLY_FAIL","EXECUTED_UNADMITTED","UNLISTED"]);
const byId = new Map();
for (const c of D.cells) {
  const k = c[0];
  if (!byId.has(k)) byId.set(k, new Map());
  const m = byId.get(k);
  if (!m.has(c[1])) m.set(c[1], []);
  m.get(c[1]).push(c);
}
$("meta").textContent = D.meta;
for (const d of D.dtypes) { const o = document.createElement("option"); o.value = d; o.textContent = d; $("dtype").appendChild(o); }
function cls(list) {
  if (!list || !list.length) return "na";
  if (list.some(c => badS.has(D.statuses[c[3]]))) return "bad";
  const st = list.map(c => D.statuses[c[3]]);
  if (st.every(s => s === "NO_ROW")) return "norow";
  if (st.every(s => s === "NATIVE_DEFERRED" || s === "FIXTURE_NOT_PRODUCT_OP")) return "deferred";
  if (st.every(s => s === "NATIVE_SUPPLY")) return "supply";
  const ok = st.filter(s => okS.has(s)).length;
  if (ok === 0) return st.some(s => s === "DEVICE_UNVERIFIED") ? "unverified" : "none";
  if (ok < st.length) return "partial";
  return st.every(s => s === "EXECUTED_PASS") ? "proven" : "full";
}
function render() {
  let re = null;
  try { re = $("q").value ? new RegExp($("q").value, "i") : null; } catch (e) { re = null; }
  const dt = $("dtype").value, show = $("show").value;
  const head = $("head"); head.textContent = "";
  const hr = document.createElement("tr");
  for (const t of ["op", "kind", "row"].concat(D.lanes)) { const th = document.createElement("th"); th.textContent = t; hr.appendChild(th); }
  head.appendChild(hr);
  const body = $("body"); body.textContent = ""; let shown = 0;
  D.ids.forEach((meta, i) => {
    if (re && !re.test(meta[0]) && !re.test(meta[2])) return;
    const lanes = byId.get(i) || new Map();
    const classes = D.lanes.map((_, l) => {
      let list = lanes.get(l) || [];
      if (dt) list = list.filter(c => D.dtypes[c[2]] === dt);
      return [cls(list), list];
    });
    if (show === "gaps" && classes.every(([k]) => k === "proven" || k === "full" || k === "na" || k === "deferred")) return;
    if (show === "bad" && !classes.some(([k]) => k === "bad")) return;
    if (show === "norow" && meta[2] !== "-") return;
    const tr = document.createElement("tr");
    for (const v of meta) { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); }
    classes.forEach(([k, list], l) => {
      const td = document.createElement("td"); td.className = "c " + k;
      const ok = list.filter(c => okS.has(D.statuses[c[3]])).length;
      td.textContent = list.length ? ok + "/" + list.length : "";
      td.onclick = () => {
        const lines = [meta[0] + " on " + D.lanes[l]];
        for (const c of list) lines.push(D.dtypes[c[2]] + "  " + D.statuses[c[3]] + "  " + D.causes[c[4]] + "  " + D.reasons[c[5]] + (c[6] ? "  tests: " + c[6] : ""));
        $("detail").textContent = lines.join("\\n");
      };
      tr.appendChild(td);
    });
    body.appendChild(tr); shown++;
  });
  $("count").textContent = shown + " / " + D.ids.length + " ops";
}
for (const id of ["q", "dtype", "show"]) $(id).addEventListener("input", render);
render();
</script></body></html>
"""


def write_html(model, path):
    lanes = sorted({lane_column(c) for c in model["cells"]})
    # UNLISTED executions may name an identity no census lists; they must still get a row.
    ids = sorted(set(model["identities"]) | {c["identity"] for c in model["cells"]})
    lane_ix = {l: i for i, l in enumerate(lanes)}
    id_ix = {k: i for i, k in enumerate(ids)}
    tables = {"dtypes": {}, "statuses": {}, "causes": {}, "reasons": {}}

    def ix(table, value):
        t = tables[table]
        if value not in t:
            t[value] = len(t)
        return t[value]

    packed = []
    for cell in model["cells"]:
        ex = cell["execution"] or {}
        tests = ", ".join((ex.get("passTests") or [])[:3] + [f"FAIL {t}" for t in (ex.get("failTests") or [])[:3]])
        packed.append([id_ix[cell["identity"]], lane_ix[lane_column(cell)], ix("dtypes", cell["dtype"]),
                       ix("statuses", cell["status"]), ix("causes", cell["cause"]), ix("reasons", cell["reason"][:300]),
                       tests])
    meta = "; ".join(f"{a}: {', '.join(i['lanes'])} ({i['ledgerTests']} ledger tests)"
                     for a, i in sorted(model["artifacts"].items()))
    runs = "".join(f" Commit {r['gitCommit']}{' (dirty)' if r['gitDirty'] else ''}." for r in model.get("runs", []))
    known = model["identities"]
    data = {
        "meta": f"Generated {model['generatedAt']}.{runs} {meta}",
        "lanes": lanes,
        "ids": [[k, known[k].get("kind") or "", known[k].get("row") or "-"] if k in known else [k, "UNLISTED", "?"]
                for k in ids],
        "cells": packed,
    }
    for name, table in tables.items():
        data[name] = [v for v, _ in sorted(table.items(), key=lambda kv: kv[1])]
    # Embedded as a JS literal: neutralise "</" so no data string can close the script element.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    Path(path).write_text(HTML_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")


# --------------------------------------------------------------------------- commands

def cmd_report(args):
    censuses, ledgers, runs = collect_inputs(args.inputs)
    layer_inventory = load_layer_inventory(args.layer_inventory) if args.layer_inventory else None
    test_results = collect_test_results(args.test_results) if args.test_results else []
    vendor_library_versions = (json.loads(Path(args.vendor_library_versions).read_text(encoding="utf-8"))
                               if args.vendor_library_versions else None)
    model = build_model(censuses, ledgers, runs, layer_inventory, test_results, vendor_library_versions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(model, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    import backend_report
    # Opt-in: trend tracking appends to a persistent file outside --out, so `report` never
    # touches it unless the caller names a --history path (defaulting it would make every
    # ordinary/test invocation of `report` a silent write to a shared, cross-run file).
    # Appended once, then loaded once, so both the top-level Trend section and every
    # per-backend report's own trend render against the same (already-including-this-run)
    # history -- not two independent appends.
    history = None
    history_path = None
    if args.history:
        history_path = Path(args.history)
        coverage_trend.append_history(model, history_path)
        history = coverage_trend.load_history(history_path)
    backend_reports = backend_report.write_backend_reports(model, out, args.top, history=history)
    summary = render_summary(model, args.top) + backend_report.render_index_section(backend_reports)
    if history is not None:
        summary += coverage_trend.render_delta_section(model, history_path=history_path, history=history)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    write_csv(model, out / "cells.csv")
    write_primitives_csv(model, out / "primitives.csv")
    write_html(model, out / "coverage.html")
    errors = sum(1 for f in model["findings"] if f["severity"] == ERROR)
    gaps = len(model["findings"]) - errors
    print(f"artifacts={','.join(sorted(model['artifacts']))} identities={len(model['identities'])} "
          f"cells={len(model['cells'])} errors={errors} gaps={gaps} out={out}")
    for item in model["rulesNotEvaluated"]:
        print(f"NOT_EVALUATED {item['rule']}: {item['reason']}")
    return 0


def cmd_observations(args):
    """Print bounded, source-backed raw native census observations as JSON."""
    censuses, _, _ = collect_inputs(args.inputs)
    selected = []
    for census in censuses:
        observations = census["native"].get("observations", [])
        _require(isinstance(observations, list),
                 f"{census['path']}: native observations must be an array")
        for observation in observations:
            _require(isinstance(observation, dict),
                     f"{census['path']}: native observation must be an object")
            if args.identity is not None and observation.get("identity") != args.identity:
                continue
            if args.lane is not None and observation.get("lane") != args.lane:
                continue
            if args.dtype is not None and observation.get("dtype") != args.dtype:
                continue
            selected.append({"artifact": census["artifact"], "census": census["path"],
                             "observation": observation})
    selected.sort(key=lambda item: (item["artifact"], str(item["observation"].get("lane", "")),
                                    str(item["observation"].get("identity", "")),
                                    str(item["observation"].get("dtype", "")), item["census"]))
    records = selected[:args.limit]
    print(json.dumps({"filters": {"identity": args.identity, "lane": args.lane, "dtype": args.dtype},
                      "matchingObservationCount": len(selected), "returnedObservationCount": len(records),
                      "truncatedObservationCount": len(selected) - len(records),
                      "observations": records}, indent=2, sort_keys=True))
    return 0


def positive_limit(value):
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("limit must be a positive integer")
    return parsed


def _matches(cell, model, args):
    if args.artifact and cell["artifact"] not in args.artifact:
        return False
    if args.lane and cell["lane"] not in args.lane:
        return False
    if args.dtype and cell["dtype"] not in args.dtype:
        return False
    if args.status and cell["status"] not in args.status:
        return False
    if args.verdict and cell["verdict"] not in args.verdict:
        return False
    if args.cause and not any(fnmatch.fnmatchcase(cell["cause"], pattern) for pattern in args.cause):
        return False
    if args.op and not op_matches(args.op, cell, model):
        return False
    return True


def cmd_query(args):
    model = load_model(args.model)
    rows = [c for c in model["cells"] if _matches(c, model, args)]
    if args.limit:
        rows = rows[:args.limit]
    if args.format == "json":
        print(json.dumps(rows, indent=1))
    elif args.format == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(["artifact", "lane", "identity", "dtype", "status", "cause", "reason"])
        for c in rows:
            writer.writerow([c["artifact"], c["lane"], c["identity"], c["dtype"], c["status"], c["cause"], c["reason"]])
    else:
        for c in rows:
            ex = c["execution"] or {}
            evidence = f" exec={ex.get('executed', 0)} fail={ex.get('failed', 0)}" if ex else ""
            print(f"{c['artifact']:<8} {c['lane']:<13} {c['identity']:<44} {c['dtype']:<8} {c['status']:<20} "
                  f"{c['cause']}{evidence} {c['reason'][:160]}")
    print(f"{len(rows)} cells", file=sys.stderr)
    return 0


def cmd_causes(args):
    """Work list: non-admitted cells grouped by lane and cause, with distinct ops and examples."""
    model = load_model(args.model)
    groups = defaultdict(lambda: {"cells": 0, "ops": set(), "dtypes": Counter()})
    for c in model["cells"]:
        if c["status"] in ADMITTED_STATUSES or not _matches(c, model, args):
            continue
        g = groups[(lane_column(c), c["cause"] or c["status"])]
        g["cells"] += 1
        g["ops"].add(c["identity"])
        g["dtypes"][c["dtype"]] += 1
    ranked = sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]["ops"]), kv[0][1]))
    if args.format == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(["lane", "cause", "ops", "cells", "dtypes", "exampleOps"])
    for (column, cause), g in ranked:
        examples = sorted(g["ops"])[:args.examples]
        dtypes = ",".join(f"{d}x{n}" for d, n in g["dtypes"].most_common())
        if args.format == "csv":
            writer.writerow([column, cause, len(g["ops"]), g["cells"], dtypes, " ".join(examples)])
        else:
            print(f"{column:<20} {cause:<48} ops={len(g['ops']):<5} cells={g['cells']:<6} {' '.join(examples)}")
    print(f"{len(ranked)} lane/cause groups", file=sys.stderr)
    return 0


def cmd_ops(args):
    model = load_model(args.model)
    grid = defaultdict(lambda: defaultdict(dict))
    dtypes = set()
    for c in model["cells"]:
        if args.artifact and c["artifact"] not in args.artifact:
            continue
        if args.op and not op_matches(args.op, c, model):
            continue
        grid[c["identity"]][lane_column(c)][c["dtype"]] = GRID_SYMBOL.get(c["status"], "?")
        dtypes.add(c["dtype"])
    order = sorted(dtypes)
    print("legend: " + "  ".join(f"{v}={k}" for k, v in GRID_SYMBOL.items()))
    print("dtypes: " + " ".join(order))
    for identity in sorted(grid):
        print(f"\n{identity}  (row {model['identities'].get(identity, {}).get('row', '?')})")
        for column in sorted(grid[identity]):
            cells = grid[identity][column]
            print(f"  {column:<24} " + " ".join(cells.get(d, ".").rjust(len(d)) for d in order))
    return 0


def _primitive_matches(c, args):
    if args.lane and c["lane"] not in args.lane:
        return False
    if args.artifact and c["artifact"] not in args.artifact:
        return False
    if args.family and c["family"] not in args.family:
        return False
    if args.state and c["state"] not in args.state:
        return False
    if args.primitive and not re.search(args.primitive, c["primitive"]):
        return False
    return True


def cmd_primitives(args):
    model = load_model(args.model)
    rows = [c for c in model.get("primitives", {}).get("cells", []) if _primitive_matches(c, args)]
    if args.format == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(["artifact", "lane", "family", "primitive", "state", "declaredVerdict",
                         "casePass", "caseFail", "caseSkip", "caseDeclined", "caseNotRunnable",
                         "evidenceCommit", "dtypes"])
        for c in rows:
            dtypes = ";".join(sorted(c["dtypes"]))
            writer.writerow([c["artifact"], c["lane"], c["family"], c["primitive"], c["state"],
                             c["declaredVerdict"] or "", c["casePass"], c["caseFail"], c["caseSkip"],
                             c.get("caseDeclined", 0), c.get("caseNotRunnable", 0),
                             c.get("evidenceCommit") or "", dtypes])
    else:
        for c in rows:
            print(f"{c['artifact']:<10} {c['lane']:<13} {c['family']:<7} {c['primitive']:<20} {c['state']:<20} "
                  f"declared={c['declaredVerdict'] or '-':<14} pass={c['casePass']} fail={c['caseFail']} "
                  f"skip={c['caseSkip']} declined={c.get('caseDeclined', 0)} "
                  f"not_runnable={c.get('caseNotRunnable', 0)} build={c.get('evidenceCommit') or '-'}")
    print(f"{len(rows)} primitive cells", file=sys.stderr)
    return 0


def diff_models(old, new):
    old_cells = {_cell_key(c["artifact"], c["lane"], c["identity"], c["dtype"]): c for c in old["cells"]}
    new_cells = {_cell_key(c["artifact"], c["lane"], c["identity"], c["dtype"]): c for c in new["cells"]}
    both_ledger = {a for a in set(old["artifacts"]) & set(new["artifacts"])
                   if old["artifacts"][a]["ledgerTests"] and new["artifacts"][a]["ledgerTests"]}
    changes = []
    for key in sorted(set(old_cells) | set(new_cells)):
        before, after = old_cells.get(key), new_cells.get(key)
        if after is None:
            if before["artifact"] in new["artifacts"]:
                changes.append(("REGRESSION", "CELL_REMOVED", key, before["status"], "-"))
            continue
        if before is None:
            changes.append(("CHANGE", "CELL_ADDED", key, "-", after["status"]))
            continue
        was, now = before["status"] in ADMITTED_STATUSES, after["status"] in ADMITTED_STATUSES
        if was and not now:
            changes.append(("REGRESSION", "ADMISSION_LOST", key, before["status"], after["status"]))
        elif now and not was:
            changes.append(("IMPROVEMENT", "ADMISSION_GAINED", key, before["status"], after["status"]))
        elif after["artifact"] in both_ledger and before["status"] != after["status"]:
            rank = {s: i for i, s in enumerate(STATUS_ORDER)}
            kind = "REGRESSION" if rank[after["status"]] > rank[before["status"]] else "IMPROVEMENT"
            changes.append((kind, "EVIDENCE_CHANGED", key, before["status"], after["status"]))
    old_prims = {c["key"]: c for c in old.get("primitives", {}).get("cells", [])}
    new_prims = {c["key"]: c for c in new.get("primitives", {}).get("cells", [])}
    for key in sorted(set(old_prims) & set(new_prims)):
        before, after = old_prims[key], new_prims[key]
        if before["state"] == after["state"]:
            continue
        if before["state"] == "LANE_VERIFIED":
            changes.append(("REGRESSION", "PRIMITIVE_LANE_REGRESSED", key, before["state"], after["state"]))
        elif after["state"] == "LANE_DEFECT":
            changes.append(("REGRESSION", "PRIMITIVE_LANE_DEFECT_NEW", key, before["state"], after["state"]))
        elif after["state"] == "LANE_VERIFIED":
            changes.append(("IMPROVEMENT", "PRIMITIVE_LANE_VERIFIED", key, before["state"], after["state"]))
        else:
            changes.append(("CHANGE", "PRIMITIVE_STATE_CHANGED", key, before["state"], after["state"]))
    old_findings = {finding_key(f) for f in old["findings"]}
    new_findings = [f for f in new["findings"] if finding_key(f) not in old_findings]
    resolved = len(old_findings - {finding_key(f) for f in new["findings"]})
    return changes, new_findings, resolved


def cmd_diff(args):
    changes, new_findings, resolved = diff_models(load_model(args.old), load_model(args.new))
    counts = Counter((kind, what) for kind, what, *_ in changes)
    for (kind, what), n in sorted(counts.items()):
        print(f"{kind:<12} {what:<18} {n}")
    for kind, what, key, before, after in changes:
        if kind == "REGRESSION" or args.all:
            print(f"  {kind} {what} {key}: {before} -> {after}")
    print(f"new findings: {len(new_findings)}  resolved findings: {resolved}")
    for f in new_findings[:args.top]:
        print(f"  NEW {f['severity']} {f['rule']} {finding_key(f)} {f.get('detail', '')[:160]}")
    return 0


def cmd_check(args):
    model = load_model(args.model)
    rules = set(args.rule) if args.rule else None
    failing = []
    if args.baseline:
        changes, new_findings, _ = diff_models(load_model(args.baseline), model)
        regressions = [c for c in changes if c[0] == "REGRESSION"]
        for kind, what, key, before, after in regressions:
            print(f"REGRESSION {what} {key}: {before} -> {after}")
        failing = [f for f in new_findings if rules is None or f["rule"] in rules]
        for f in failing:
            print(f"NEW {f['severity']} {f['rule']} {finding_key(f)} {f.get('detail', '')[:200]}")
        failed = bool(regressions or failing)
    else:
        levels = {ERROR} if args.fail_on == ERROR else {ERROR, GAP}
        failing = [f for f in model["findings"] if f["severity"] in levels and (rules is None or f["rule"] in rules)]
        for (severity, rule), n in sorted(Counter((f["severity"], f["rule"]) for f in failing).items()):
            print(f"{severity:<6} {rule:<22} {n}")
        for f in failing[:args.top]:
            print(f"  {f['rule']} {finding_key(f)} {f.get('detail', '')[:200]}")
        failed = bool(failing)
    for item in model.get("rulesNotEvaluated", []):
        print(f"NOT_EVALUATED {item['rule']}: {item['reason']}")
        if rules and item["rule"] in rules:
            failed = True
    print("CHECK_FAILED" if failed else "CHECK_PASSED")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("report", help="merge censuses and ledgers into a model and render it")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=25, help="examples per rule in summary.md")
    p.add_argument("--layer-inventory", help=f"optional source-audited {LAYER_SCHEMA} JSON evidence")
    p.add_argument("--history", help="opt-in: append this run's headline counts to this "
                   "coverage_trend.py history.jsonl and add a Trend section to summary.md "
                   f"(suggested: {coverage_trend.DEFAULT_HISTORY_PATH}); omit for no trend "
                   "tracking (the default -- report never writes outside --out on its own)")
    p.add_argument("--test-results", nargs="*", default=[],
                   help="KernelPrimitiveConformanceTest evidence: ~/.dl4j/test-results *.jsonl file(s) or "
                        "directory/directories")
    p.add_argument("--vendor-library-versions",
                   help="optional JSON object {vendor-engine-token: version-string} overlay for "
                        "Layer A eager-delegation cells' vendorVersion field")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("observations", help="inspect bounded raw native census observations")
    p.add_argument("inputs", nargs="+", help="census JSON file(s) or directory containing census-*.json")
    p.add_argument("--identity", help="exact native census identity")
    p.add_argument("--lane", help="exact lane name")
    p.add_argument("--dtype", help="exact native storage dtype label")
    p.add_argument("--limit", type=positive_limit, default=100,
                   help="maximum observations returned (default: 100); truncation is reported")
    p.set_defaults(fn=cmd_observations)

    def filters(sp):
        sp.add_argument("--artifact", action="append")
        sp.add_argument("--lane", action="append")
        sp.add_argument("--dtype", action="append")
        sp.add_argument("--status", action="append", choices=STATUS_ORDER)
        sp.add_argument("--verdict", action="append")
        sp.add_argument("--cause", action="append", help="glob, e.g. 'TOKEN_MISSING:*'")
        sp.add_argument("--op", help="regex matched against the identity, primary op name or KernelSpec row")

    p = sub.add_parser("query", help="list matching cells")
    p.add_argument("model")
    filters(p)
    p.add_argument("--format", choices=("table", "csv", "json"), default="table")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_query)

    p = sub.add_parser("causes", help="work list: non-admitted cells grouped by lane and cause")
    p.add_argument("model")
    filters(p)
    p.add_argument("--format", choices=("table", "csv"), default="table")
    p.add_argument("--examples", type=int, default=8, help="example ops per group")
    p.set_defaults(fn=cmd_causes)

    p = sub.add_parser("ops", help="per-op lane x dtype grid")
    p.add_argument("model")
    p.add_argument("--op")
    p.add_argument("--artifact", action="append")
    p.set_defaults(fn=cmd_ops)

    p = sub.add_parser("check", help="rule gate; exit 1 on violations")
    p.add_argument("model")
    p.add_argument("--baseline", help="fail only on regressions and findings absent from this model")
    p.add_argument("--rule", action="append", help="restrict to these rules")
    p.add_argument("--fail-on", choices=(ERROR, GAP), default=ERROR,
                   help="without --baseline: fail on errors only (default) or on errors and gaps")
    p.add_argument("--top", type=int, default=40)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("diff", help="compare two models")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--all", action="store_true", help="print improvements and changes too")
    p.add_argument("--top", type=int, default=40)
    p.set_defaults(fn=cmd_diff)

    p = sub.add_parser("primitives", help="query the per-(artifact, lane, primitive) coverage view")
    p.add_argument("model")
    p.add_argument("--lane", action="append")
    p.add_argument("--artifact", action="append")
    p.add_argument("--primitive", help="regex matched against the primitive name")
    p.add_argument("--family", choices=PRIMITIVE_FAMILIES, action="append")
    p.add_argument("--state", action="append", choices=sorted(PRIMITIVE_CELL_STATES))
    p.add_argument("--format", choices=("table", "csv"), default="table")
    p.set_defaults(fn=cmd_primitives)

    import backend_report
    p = sub.add_parser("backend", help="render one (artifact, lane) backend's coverage report")
    p.add_argument("model")
    p.add_argument("--lane", required=True)
    p.add_argument("--artifact", action="append")
    p.add_argument("--format", choices=("md", "json"), default="md")
    p.add_argument("--top", type=int, default=15, help="examples per worklist/matrix row")
    p.set_defaults(fn=backend_report.cmd_backend)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except CoverageError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

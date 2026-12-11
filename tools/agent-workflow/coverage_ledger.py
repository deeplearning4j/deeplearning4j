#!/usr/bin/env python3
"""Versioned KernelSpec catalog, row, delegation, gradient and test-result history.

The recorder ingests reports and source censuses, retains their evidence identity and
recording-tree lineage, and renders deltas without re-deriving old results from logs.
Historical imports preserve the supplied commit attribution separately from the import tree.

kernelspec_gate.sh calls `record` after every gate run (pass or fail, via the report file
KernelSpecCatalogConsistencyTest writes through -Dnd4j.kernelspec.reportFile). run_test_batch.sh
calls `tests` after every correctness/benchmark stage. Both append one JSON line to
<ledger-dir>/ledger.jsonl and (re)write a latest-*.md table with the delta against the previous
entry of the same kind (and backend, where applicable).

`ops` is the one cross-backend entry kind: it tallies every (KernelSpec row, lane) pair the
merged catalogs report into exactly one of seven states. A lane admits a row when some dtype
cell carries a verdict in coverage_tables.ADMIT; a SUPPLY or NATIVE_DEFERRED cell is never
admission (ADR-0184 section 6) and has its own state --
  - CONFIRMED: the lane admits the row and a per-case parity result (see below) passed for it,
    with no failure seen for it;
  - ADMITTED_UNTESTED: the lane admits the row but no per-case parity result was found for it;
  - DEFECT: the lane admits the row but a per-case parity result failed for it, or the catalog's
    own cross-check lists an issue (EMISSION_DEFECT etc.) against one of its dtypes;
  - DECLINED: the lane admits no dtype of the row and hands none of it to native code, for a
    real, row-specific reason;
  - NATIVE_REGION: the lane admits no dtype of the row and runs the row's native op as a native
    region (a SUPPLY cell): the lane has no translation of the row of its own;
  - NATIVE_DEFERRED: the lane admits no dtype and every dtype is NATIVE_DEFERRED: a plan
    mechanism or an opaque-native op runs the row, so the lane has no kernel to prove. A case
    result recorded for a pair in either native state stays in its pass/fail counts and never
    changes the state; latest-ops.md names every such pair with a failing case;
  - NOT_RUNNABLE: the lane declines every dtype of the row and the catalog's own cause for every
    one of them is PROBE_MISSING:DEVICE_PROFILE (KernelLaneCoverage.cpp: no coverage device
    profile is registered for the lane at all, e.g. levelzero/metal on a host with neither) --
    the lane was never actually probed here, so a DECLINED-looking cell would overstate what was
    tested. Distinct from DECLINED, which means the lane WAS probed and chose not to admit.
Per-case parity evidence (pass AND fail, keyed by row/lane/dtype) comes primarily from
~/.dl4j/test-results/*.jsonl, which TestResultRecorderExtension (nd4j-common-tests) appends to
for every platform-tests outcome, not just failures; surefire tee logs (via --log and the latest
`tests` entry's log per backend) only ever contribute additional FAIL evidence, since a tee log's
own <<< FAILURE!/<<< ERROR! lines are the only per-case lines it prints.

Subcommands:
  record --backend B --report FILE [--gate-log FILE] [--tag T] [--ledger-dir DIR]
  show [--backend B] [--last N] [--ledger-dir DIR]
  diff --backend B --from N --to M [--ledger-dir DIR]
  grad [--tag T] [--ledger-dir DIR]
  tests --log FILE --backend B [--tag T] [--ledger-dir DIR]
  delegation-src [--backend B] [--tag T] [--ledger-dir DIR]
  ops [--backend B ...] [--log FILE ...] [--results-dir DIR] [--results-file FILE ...]
      [--results-days N] [--tag T] [--ledger-dir DIR]
  delegation-grid [--backend B ...] [--results-dir DIR] [--results-file FILE ...]
      [--results-days N] [--tag T] [--ledger-dir DIR]
  primitives [--results-dir DIR] [--results-file FILE ...] [--results-days N]
      [--tag T] [--ledger-dir DIR]
  native-sweep [--backend B ...] [--log FILE ... --log-backend B] [--results-dir DIR]
      [--results-file FILE ...] [--results-days N] [--tag T] [--ledger-dir DIR]
  backfill --tsv FILE [--ledger-dir DIR]

`native-sweep` groups NativeDeclarableDtypeSweepTest's failing cells by the leading class token of
their message (`<CLASS>: declarable/<op> dtype=<d>`: NO_KERNELSPEC_ROW, NEEDS_BUILDER, CATALOG_DRIFT,
UNKNOWN_NATIVE_DTYPE_CODE, NO_OUTPUTS, OUTPUT_DTYPE_IGNORED, REFERENCE_PATH_MISMATCH, LADDER_MISMATCH,
NONDETERMINISTIC), per class, per op, with distinct (op, dtype) cell counts, and renders
`latest-native-sweep.md`. Evidence is the newest per-case result from the JSONL store plus, optionally,
tee logs (classified failure lines and the report test's `NATIVE_SWEEP_<CLASS> declarable/<op>
cells=<n>` roll-up lines, kept as the planned worklist). Failures with no class prefix are counted as
UNCLASSIFIED, never dropped.

`delegation-grid` is the eager-PlatformHelper-vendor counterpart of `ops`: it tallies every
(KernelSpec row, vendor) pair the merged catalogs' COVERAGE_DELEGATION_EAGER_DTYPE admissions,
the latest `delegation-src` source census, and per-case result evidence together admit into
exactly one of six states (CONFIRMED / ADMITTED_UNTESTED / DEFECT / DECLINED / UNMAPPED /
NOT_RUNNABLE -- see the comment above compute_delegation_grid_states for the full grammar) and
renders `<ledger-dir>/latest-delegation.md`. Distinct from the pre-existing `delegation`
show/diff kind, which renders one backend's raw COVERAGE_DELEGATION_EAGER/_DECLINE census
(`latest-delegation-<backend>.md`, coverage_tables.delegation_markdown) with no cross-backend
merge and no case-evidence correlation at all.

`primitives` tallies every (lane, family:primitive) pair KernelPrimitiveValueTest /
KernelPrimitiveConformanceTest / KernelPrimitiveAllLaneConformanceTest case evidence names into
the five admission-evidence states of `ops` (CONFIRMED / ADMITTED_UNTESTED / DEFECT / DECLINED / NOT_RUNNABLE).
Unlike `ops`, there is no recorded catalog admission to read: the row universe comes straight
from the `enum class ExprOp` / `enum class TensorOp` definitions under
libnd4j/include/graph/kernelspec (see enumerate_kernelspec_primitives), scanned fresh on every
run, so a primitive the catalog declares but no case ever exercised on a lane still shows as
ADMITTED_UNTESTED rather than being silently absent. DECLINED/NOT_RUNNABLE are therefore sourced
from ABORT evidence itself rather than a catalog cause token: an ABORT whose error names the
lane as missing from this backend artifact (PRIMITIVE_ABORT_NOT_RUNNABLE_RE) is NOT_RUNNABLE;
any other abort reason is a real per-primitive decline (DECLINED). Renders `latest-primitives.md`
(per-lane summary, a primitive x lane grid, and top FAIL reasons per (lane, primitive)).

Usage: python3 tools/agent-workflow/coverage_ledger.py <subcommand> [options]
Exit: 0 recorded/shown, 2 usage or input error.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage_summary  # reuse VERDICT_RE below instead of duplicating the COVERAGE line grammar
import coverage_matrix
import coverage_tables
import delegation_source

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER_DIR = REPO / ".kompile" / "coverage"
# The one local Maven repository the builds install into; there is no override.
DEFAULT_M2_REPO = Path.home() / ".m2" / "repository"
# Version 4 counts a lane's admitted cells by coverage_tables.ADMIT alone: SUPPLY and NATIVE_DEFERRED cells
# have their own cells_supply / cells_native_deferred tallies and their own `ops` states. An entry recorded
# as version 3 counted both of them as admitted.
RECORDER_VERSION = "4"
# The first recorder version that keeps a SUPPLY or NATIVE_DEFERRED cell out of the admitted count.
HANDOFF_SPLIT_RECORDER_VERSION = 4

# The exact cause KernelLaneCoverage.cpp's cachedEngineLaneCoverage/centralLaneCoverage write on
# EVERY dtype of EVERY row for a lane whose coverageDeviceProfiles(engine) came back empty --
# "no registered lane/device profile performed central dispatch" -- i.e. the lane was never
# actually probed, as opposed to a real per-row decline. A (row, lane) cell is NOT_RUNNABLE
# instead of DECLINED exactly when every one of its dtype causes is this token.
NOT_RUNNABLE_CAUSE = "PROBE_MISSING:DEVICE_PROFILE"

# Single canonical COVERAGE-line grammar, owned by coverage_summary (which also
# uses it for its own CLI aggregation). No per-consumer copy and no
# patch-by-string-replace of the pattern text.
VERDICT_RE = coverage_summary.VERDICT_RE

CROSS_CHECK_HEADER_RE = re.compile(r"KernelSpec catalog cross-check: (\d+) issue\(s\), (\d+) spec\(s\) checked")
# "  [<kind>] <specName>[ (as '<lookupName>')]: <detail>" (KernelSpecConsistency.cpp). specName
# is not always a single token (e.g. a vendor-delegation row name like "oneDNN batch_to_space"),
# so it is captured non-greedily up to the first " (as '" or ": " marker rather than as \S+.
ISSUE_LINE_RE = re.compile(r"^  \[([A-Za-z_]+)\] (.+?)(?: \(as '([^']*)'\))?: (.*)$")
COVERAGE_ERROR_RE = re.compile(r"^COVERAGE_ERROR (.*)$")
REFERENCE_ERROR_RE = re.compile(r"^REFERENCE_ERROR (.*)$")

# Surefire per-class summary: "[ERROR] Tests run: 1, Failures: 1, ... <<< FAILURE! -- in <class>"
# (failing) or "[INFO] Tests run: 1, Failures: 0, ... - in <class>" (passing).
CLASS_SUMMARY_RE = re.compile(
    r"^(?:\[(?:INFO|ERROR|WARNING)\]\s+)?Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+), "
    r"Time elapsed: [\d.]+\s*s(?:\s*<<<\s*(?:FAILURE|ERROR)!)?\s*-+\s*in\s+(\S+)\s*$")
# "[ERROR] <qualified.Class.method(...)>[N] -- Time elapsed: 0.031 s <<< ERROR!". The test id can
# contain ", " from a parameterized display name's argument list, so it is captured non-greedily
# up to the " -- Time elapsed:" marker rather than as a single \S+ run.
FAILING_TEST_RE = re.compile(r"^\[ERROR\]\s+(.+?)\s+--\s+Time elapsed: [\d.]+\s*s\s+<<<\s*(?:FAILURE|ERROR)!")

# ---- per-op x lane case-identity extraction (ops) ----
#
# LaneUnderTest.java's enum constant name (what Case.toString()/@ParameterizedTest(name="{0}")
# put in a JUnit display name, e.g. "NVRTC", "CPU_MLIR") -> the lowercase coverageEngineName the
# ledger/catalog COVERAGE lines use for the same lane. Deliberately includes ARM_ACL/ANDROID_NNAPI/
# TPU even though they are outside the ledger's canonical lane list: a display name can still name
# them and silently mis-mapping would be worse than mapping them to their real engine name.
LANE_DISPLAY_ALIASES = {
    "ARM_ACL": "acl", "ANDROID_NNAPI": "nnapi", "NVRTC": "nvrtc", "PTX": "ptx", "TRITON": "triton",
    "MLX": "mlx", "ONEDNN_GRAPH": "onednn_graph", "CPU_MLIR": "cpu_mlir", "OPENVINO": "openvino",
    "VULKAN": "vulkan", "TPU": "stablehlo",
}
# DataType enum spelling (both the real org.nd4j.linalg.api.buffer.DataType names -- BYTE, SHORT,
# INT, LONG, UBYTE -- and the INT8/INT16/INT32/INT64/UINT8 spelling KernelSpecLaneRowParityTest's
# own dtypeFromCode() constructs cases with) -> the catalog's COVERAGE dtype code. Both spellings
# are kept as aliases to the same code so neither naming convention has to be resolved first.
DTYPE_DISPLAY_ALIASES = {
    "FLOAT": "F32", "HALF": "F16", "BFLOAT16": "BF16", "DOUBLE": "F64",
    "BYTE": "I8", "INT8": "I8", "SHORT": "I16", "INT16": "I16", "INT": "I32", "INT32": "I32",
    "LONG": "I64", "INT64": "I64", "UBYTE": "U8", "UINT8": "U8", "UINT16": "U16",
    "UINT32": "U32", "UINT64": "U64", "BOOL": "BOOL",
    # Storage types with no KDT mask bit that a cast/bitcast writes: a keyed cell's target (nativeCoverageCellKey).
    "FLOAT8": "F8", "FLOAT8_E5M2": "F8_E5M2",
}
# Classes whose @ParameterizedTest(name=...) puts "{lane}/{row}/{dtype}" as the first three
# slash-separated tokens of the display name (KernelSpecLaneRowParityTest.laneRowParity and its
# sibling @MethodSource cases; AttentionValueDimLaneParityTest; ImageColorKernelSpecLaneParityTest
# -- confirmed by reading each class's @MethodSource argument order, all (LaneUnderTest, String
# row, DataType) first). KernelPrimitiveConformanceTest.namedLaneProbeCases returns
# KernelSpecLaneRowParityTest.primitiveConformanceCases(...) directly, i.e. the exact same
# CoverageCell.label() shape ("<lane-or-engine>/<row>/<DTYPE_ENUM>/<verdict>"); its
# witnessLaneProbeCases falls back to this same shape for any case its own tag lookup misses (see
# CASE_TIER4_CLASSES below for the cases it reshapes instead).
CASE_TIER1_CLASSES = {"KernelSpecLaneRowParityTest", "AttentionValueDimLaneParityTest",
                       "ImageColorKernelSpecLaneParityTest", "KernelPrimitiveAllLaneConformanceTest",
                       "KernelPrimitiveLaneTierTest", "KernelPrimitiveConformanceTest",
                       # KernelSpecLegacyIdentityParityTest.LegacyCase#toString(): "<lane>/
                       # legacy_<family>_<opNum>/<DTYPE_ENUM>/<verdict>" -- the same leading
                       # "<lane>/<row>/<dtype>" shape CASE_TIER1_RE already matches; the row token's
                       # character class ([a-z][a-z0-9_]*) is why a negative opNum is spelled
                       # "m<magnitude>" there instead of "-<magnitude>".
                       "KernelSpecLegacyIdentityParityTest"}
# The dtype token is a DataType name or, for a row whose output type is a call argument (cast, bitcast, ggml_dequantize),
# the keyed census cell "<DTYPE>><TARGET>" (nativeCoverageCellKey); it ends at the first character that is neither a word
# character nor the pair's '>'.
CASE_TIER1_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)/([a-z][a-z0-9_]*(?:@(?:alt[0-9]+|form[A-Za-z0-9_]+|graph[A-Za-z0-9_]*))?)/"
    r"([A-Za-z][A-Za-z0-9_]*(?:>[A-Za-z][A-Za-z0-9_]*)?)(?![A-Za-z0-9_>])")
# ConvGemmLaneParityTest/ConvPoolBackpropLaneParityTest: the row name is the display name's own
# leading free-text token (its @ParameterizedTest(name=...) literal always starts with the row,
# e.g. "conv3dnew NDHWC GEMM VALID/no-bias lane={0} dtype={1}"); lane/dtype are either an explicit
# "lane=X dtype=Y" pair or bare tokens elsewhere in older-style names (e.g. "sconv2d Triton
# DOUBLE"). This is a heuristic, not a parsed grammar -- see the ops report's class-attribution
# counts for how often it actually resolves an identity. PeftMatmulLaneParityTest's own
# @ParameterizedTest(name=...) literals are confirmed by its catalogCells javadoc to use the
# exact same convention ("opLabel.split(' ')[0]" is its row, e.g. "lora_matmul scaling={2} {1}
# {0}" resolving to display names like "lora_matmul scaling=0.5 TRITON FLOAT"): same heuristic,
# same tier.
CASE_TIER2_CLASSES = {"ConvGemmLaneParityTest", "ConvPoolBackpropLaneParityTest",
                       "PeftMatmulLaneParityTest"}
CASE_TIER2_ROW_RE = re.compile(r"^([a-z][a-z0-9_]*)")
CASE_TIER2_LANE_DTYPE_RE = re.compile(r"\blane=([A-Za-z_]+)\b.*?\bdtype=([A-Za-z0-9_]+(?:>[A-Za-z0-9_]+)?)(?![A-Za-z0-9_>])")
# KernelPrimitiveValueTest.Case.label(lane): "<lane>/<family>/<primitive>/<dtypeLabel>/<op>" --
# exactly 5 slash-separated tokens (family in {EXPR, TENSOR, SIZE, PROMOTE, EDGE, WIDE, CONVERT,
# LAYOUT, SHAPE, MIXED, FUSED, ...}; primitive and op never contain '/'). <lane> is either the
# literal "native" (the reference-execution variant of every case, not a ledger lane -- never
# attributed) or LaneUnderTest.coverageEngineName, which is already the ledger's own short lane
# token (triton, nvrtc, cpu_mlir, stablehlo, ...) with no LANE_DISPLAY_ALIASES translation needed.
# dtypeLabel() is coverageDtypeCode(dtype) (already a short code, e.g. F32/BF16 -- not a
# DataType enum name) optionally followed by ".native"/"to<CODE>" and a layout suffix
# (".forder"/".stepped"/".offset"); only the leading short code is the cell's own dtype. <op> is
# the SameDiff op name, used verbatim as the row -- there is no op-name-to-row-name alias table
# anywhere in this codebase (a KernelSpec row is named for the op it exists for), so none is
# invented here; an op string that does not exactly match a live catalog row simply confirms
# nothing downstream, same as any other tier.
CASE_TIER3_CLASSES = {"KernelPrimitiveValueTest"}
CASE_TIER3_DTYPE_RE = re.compile(r"^([A-Z][A-Z0-9_]*?)(?:to([A-Z][A-Z0-9_]*?))?(?=\.|$)")
SHORT_LANE_NAMES = set(LANE_DISPLAY_ALIASES.values())
SHORT_DTYPE_CODES = set(DTYPE_DISPLAY_ALIASES.values())
# KernelPrimitiveConformanceTest.witnessLaneProbeCases reshapes a primitiveConformanceCases()
# label ("<lane>/<row>/<DTYPE_ENUM>/<verdict>", CASE_TIER1's own shape) into
# "<lane>/<EXPR|TENSOR>/<primitive>/<DTYPE_ENUM>/<row>" for every (row, dtype) that has a
# PRIMITIVE_WITNESS owner -- the row moves from the 2nd token to the 5th, sourced from the
# original CoverageCell.row (never hand-typed, so no casing risk), with the EXPR/TENSOR kind and
# the witnessed primitive name spliced in between. Cases its tag lookup misses keep the original
# CASE_TIER1 shape instead (see CASE_TIER1_CLASSES above) -- both shapes occur in this one class.
CASE_TIER4_CLASSES = {"KernelPrimitiveConformanceTest"}
CASE_TIER4_KINDS = {"EXPR", "TENSOR"}
# Classes whose cases carry no row/lane/dtype identity at all by design, so a 0/N attribution
# count would misrepresent a correct heuristic as a failed one. KernelSpecCatalogConsistencyTest
# is entirely plain @Test whole-report assertions (no @ParameterizedTest at all). Same for
# OpBackendCoverageCensusTest's single writesTheLoadedArtifactCensus() @Test (confirmed from
# ~/.dl4j/test-results evidence: displayName is literally "writesTheLoadedArtifactCensus()",
# every recorded case the same method).
#
# KernelPrimitiveTransientLaneProbeTest is deliberately NOT here any more: it stays outside the
# `ops` case-identity tiers (no row token exists in its 4-token label, so _case_tier1..5 all
# miss and case_identity_from_display_name returns None for it -- correct for `ops`), but the
# `primitives` ledger attributes it through primitive_identity_from_display_name's own 4-token
# branch, so its MATCH/DECLINED verdicts now count as real per-(lane, primitive) evidence.
CASE_NOT_CELL_SCOPED_CLASSES = {"KernelSpecCatalogConsistencyTest", "OpBackendCoverageCensusTest"}
# DelegationCatalogParityTest.delegationMatchesNative's @ParameterizedTest(name = "{0}/{3}/{4}")
# (DelegationCatalogParityTest.java's own VENDOR_ENGINES / cases()): "<device>/<row>/<dtype>".
# <device> is DeviceProfile::engine verbatim -- the exact same string COVERAGE_DELEGATION_EAGER_DTYPE's
# own device column already carries (KernelLaneCoverage.cpp's coverageToken(entry.device), no
# whitespace-only normalization) -- so unlike CASE_TIER1's lane token, no alias table translates it;
# a vendor token is captured and used as-is. <dtype> is the DataType enum name dtypeFromCode()
# reconstructed the case parameter from, so DTYPE_DISPLAY_ALIASES round-trips it back to the
# catalog's own short code exactly like CASE_TIER1. <row> is the KernelSpec row name verbatim --
# NOT always CASE_TIER1's snake_case shape: real evidence (~/.dl4j/test-results) has camelCase rows
# ("lstmLayer") and legacy-transform-family compound rows with an embedded "/" of their own
# ("transform_strict/Erf" -- one single COVERAGE_DELEGATION_EAGER_DTYPE row token, whitespace-split
# same as every other row name, never space-containing). A character-class regex like CASE_TIER1_RE
# cannot admit both without also risking swallowing the dtype token, so this tier splits from both
# ends instead: <device> is everything before the first "/", <dtype> is everything after the last
# "/", and <row> is whatever is left in between, however many "/" it itself contains.
CASE_TIER5_CLASSES = {"DelegationCatalogParityTest"}
# "  [EMISSION_DEFECT] crop_and_resize: lane 'cpu_mlir' row 'crop_and_resize' dtype F32: <message>"
# -- ISSUE_LINE_RE above already split off kind/spec_name/detail; this further splits detail's
# "lane '<lane>' row '<row>' dtype <code>:" prefix, which is already the catalog's own dtype code
# (no DTYPE_DISPLAY_ALIASES translation needed).
ISSUE_CELL_RE = re.compile(r"^lane '([^']+)' row '([^']+)' dtype (\S+):")


def resolve_cell_dtype(token, lookup=DTYPE_DISPLAY_ALIASES.get):
    """The catalog's cell token for a display-name dtype token: `lookup` of the token (a DataType name -> its short code by
    default), or -- for a keyed census cell "<A>><B>" (a row whose output type is a call argument) -- both halves resolved
    and joined by '>', the census's own spelling of the pair.  None when any half resolves to nothing."""
    halves = token.split(">")
    if len(halves) > 2:
        return None
    codes = [lookup(half.upper()) for half in halves]
    return ">".join(codes) if all(codes) else None


def _short_code(token):
    return token if token in SHORT_DTYPE_CODES else None


def _case_tier1(display_name):
    m = CASE_TIER1_RE.match(display_name)
    if not m:
        return None
    lane = LANE_DISPLAY_ALIASES.get(m.group(1).upper())
    dtype = resolve_cell_dtype(m.group(3))
    return (lane, m.group(2), dtype) if lane and dtype else None


def _case_tier2(display_name):
    row_m = CASE_TIER2_ROW_RE.match(display_name)
    if not row_m:
        return None
    lane = dtype = None
    ld = CASE_TIER2_LANE_DTYPE_RE.search(display_name)
    if ld:
        lane = LANE_DISPLAY_ALIASES.get(ld.group(1).upper())
        dtype = resolve_cell_dtype(ld.group(2))
    if lane is None or dtype is None:
        # A keyed "<A>><B>" token stays one token: split at '>' its target would be credited as the cell.
        for token in re.findall(r"[A-Za-z0-9_]+(?:>[A-Za-z0-9_]+)?", display_name):
            lane = lane or LANE_DISPLAY_ALIASES.get(token.upper())
            dtype = resolve_cell_dtype(token) or dtype
    return (lane, row_m.group(1), dtype) if lane and dtype else None


def _case_tier3(display_name):
    tokens = display_name.split("/")
    if len(tokens) != 5 or tokens[0] == "native" or tokens[0] not in SHORT_LANE_NAMES:
        return None
    dtype_m = CASE_TIER3_DTYPE_RE.match(tokens[3])
    if not dtype_m:
        return None
    # "<A>to<B>" (KernelPrimitiveValueTest.Case.dtypeLabel) is a call reading A and writing output 0 at B: the census's keyed
    # cell "<A>><B>" for a row whose output type is a call argument (cast), and a true statement of the call for any other row.
    target = dtype_m.group(2)
    dtype = resolve_cell_dtype(dtype_m.group(1) if target is None else dtype_m.group(1) + ">" + target, _short_code)
    return (tokens[0], tokens[4], dtype) if dtype else None


def _case_tier4(display_name):
    tokens = display_name.split("/")
    if len(tokens) != 5 or tokens[1] not in CASE_TIER4_KINDS:
        return None
    lane = LANE_DISPLAY_ALIASES.get(tokens[0].upper())
    dtype = resolve_cell_dtype(tokens[3])
    return (lane, tokens[4], dtype) if lane and dtype else None


def _case_tier5(display_name):
    device, sep, rest = display_name.partition("/")
    if not sep:
        return None
    row, sep2, dtype_token = rest.rpartition("/")
    if not sep2 or not row:
        return None
    dtype = resolve_cell_dtype(dtype_token)
    return (device, row, dtype) if dtype else None


def case_identity_from_display_name(simple_class, display_name):
    """(lane, row, dtype-code) the ledger uses, or None if display_name can't be attributed.

    Tries every tier `simple_class` is registered for, in order, falling through to the next on
    a miss (KernelPrimitiveConformanceTest's two @MethodSource methods produce two different
    shapes, needing both CASE_TIER4 and CASE_TIER1 for the one class); never guesses a tier the
    class is not registered for. A class not in any CASE_TIERn_CLASSES/CASE_NOT_CELL_SCOPED_CLASSES
    set (e.g. VulkanConvPoolResizeTest, whose display names carry no row/lane/dtype identity at
    all, or KernelSpecLaneRowParityTest's own non-cell-driven @Test methods) always returns None,
    same as a class whose matcher(s) all miss for a given case.
    """
    if simple_class in CASE_TIER4_CLASSES:
        identity = _case_tier4(display_name)
        if identity is not None:
            return identity
    if simple_class in CASE_TIER1_CLASSES:
        identity = _case_tier1(display_name)
        if identity is not None:
            return identity
    if simple_class in CASE_TIER2_CLASSES:
        return _case_tier2(display_name)
    if simple_class in CASE_TIER3_CLASSES:
        return _case_tier3(display_name)
    if simple_class in CASE_TIER5_CLASSES:
        return _case_tier5(display_name)
    return None


def parse_issue_cell(detail):
    m = ISSUE_CELL_RE.match(detail)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def new_case_tally():
    return {"pass": 0, "fail": 0, "dtypes_pass": set(), "dtypes_fail": set()}


def scan_case_results_store(paths):
    """Per-(lane, row) pass/fail tallies from ~/.dl4j/test-results/*.jsonl.

    TestResultRecorderExtension (nd4j-common-tests) auto-registers via JUnit 5's ServiceLoader
    and appends one JSON line per test *outcome* (PASS included, not just failures) to this
    store for every platform-tests run -- the only existing, already-recorded evidence of a
    passing parity case; surefire's own console/report output never prints one (see
    FAILING_TEST_RE: it only ever matches a <<< FAILURE!/<<< ERROR! line). Reads JSON Lines
    directly rather than through parse_tests_log, which is shaped around surefire's per-class
    text grammar and has no notion of this store's schema.
    """
    tallies = collections.defaultdict(new_case_tally)
    seen_classes, attributed_classes = collections.Counter(), collections.Counter()
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "test" or record.get("status") not in ("PASS", "FAIL"):
                    continue
                simple_class = (record.get("testClass") or "").rsplit(".", 1)[-1]
                if not simple_class:
                    continue
                seen_classes[simple_class] += 1
                identity = case_identity_from_display_name(simple_class, record.get("displayName") or "")
                if identity is None:
                    continue
                attributed_classes[simple_class] += 1
                lane, row, dtype = identity
                key = "pass" if record["status"] == "PASS" else "fail"
                for tally_lane in tally_lane_keys(lane, record.get("backend")):
                    tally = tallies[(tally_lane, row)]
                    tally[key] += 1
                    tally["dtypes_" + key].add(dtype)
    return tallies, seen_classes, attributed_classes


def tally_lane_keys(lane, backend):
    """A case outcome is tallied under its bare lane and, when the run's backend artifact is
    known, under `lane[backend]` too -- the key merge_catalog_rows gives a lane that more than
    one backend's catalog registers, so a CUDA Triton pass never confirms the CPU Triton lane."""
    return (lane, f"{lane}[{backend}]") if backend else (lane,)


def scan_tee_log_failures(paths):
    """Best-effort, FAIL-only (lane, row) tallies from surefire tee logs.

    Unverified against a real failing lane-parity case (none exists in any log found under
    /tmp at the time this was written): surefire's plain-text <<< FAILURE!/<<< ERROR! line
    prints the legacy "method(ParamType)[N]" JUnit identifier, never a custom
    @ParameterizedTest(name=...) display name (confirmed against this exact grammar: e.g.
    "DelegationCatalogParityTest.delegationMatchesNative(String, String, String, String,
    DataType)[27]" -- no "/" at all, so a CASE_TIER1_RE match against it can never succeed,
    and LANE_DISPLAY_ALIASES only maps compiled-lane spellings anyway). The owning class is not
    in `m[1]` either; it is only ever named on the preceding "[INFO] Running <class>" line, the
    same one classes_from_tee_log/parse_tests_log already track. Tracking it here too and
    calling case_identity_from_display_name(simple_class, m[1]) -- the SAME identity function
    scan_case_results_store uses -- replaces the inline TIER1-only regex so this path attributes
    identically to every other scanner instead of silently under-counting every class whose
    display name is not what Surefire's plain-text summary line happens to print. A log that
    never matches here says nothing about correctness; it only ever adds to "fail" counts, never
    "pass" -- a tee log cannot prove a case executed successfully, only that a specific one did
    not.
    """
    tallies = collections.defaultdict(new_case_tally)
    unattributed = 0
    running_class_re = re.compile(r"\[INFO\]\s+Running ([\w.$]+)$")
    for path, backend in paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        simple_class = None
        for raw in text.splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
            running = running_class_re.match(line)
            if running:
                simple_class = running[1].rsplit(".", 1)[-1]
                continue
            m = FAILING_TEST_RE.match(line)
            if not m:
                continue
            identity = case_identity_from_display_name(simple_class, m[1]) if simple_class else None
            if identity is None:
                unattributed += 1
                continue
            lane, row, dtype = identity
            for tally_lane in tally_lane_keys(lane, backend):
                tally = tallies[(tally_lane, row)]
                tally["fail"] += 1
                tally["dtypes_fail"].add(dtype)
    return tallies, unattributed


# ---- per-op x vendor delegation grid (delegation-grid) ----
#
# Measures eager PlatformHelper vendor delegation (ADR-0163) the same way `ops` measures compiled
# KernelSpec emitter lanes, but the admission evidence shape differs in two ways `ops` does not
# have to handle: (1) a vendor's eager mapping table is a source-code census as well as a runtime
# one (delegation_source.py's lexical scan vs KernelLaneCoverage.cpp's COVERAGE_DELEGATION_EAGER*
# runtime census), so a vendor can be UNMAPPED (no evidence anywhere it ever considered a row) as
# distinct from DECLINED (it considered the row -- census, an eager/decline record, or a
# runtime-declined case -- but never admitted any dtype); (2) there is no per-dtype decline CAUSE
# column (unlike the KernelSpec CELL grammar's NOT_RUNNABLE_CAUSE), so a vendor whose eager library
# was never compiled into any backend recorded so far cannot be told apart from a real per-row
# decline by inspecting one row's evidence -- it can only be told from the vendor's COMPLETE
# evidence footprint being empty. NOT_RUNNABLE is therefore vendor-wide here, not per-row.
#
# Six states per (row, vendor):
#   - CONFIRMED: a case passed for this vendor/row (any dtype), no case failed for it.
#   - DEFECT: a case failed for this vendor/row (output mismatch, or the disable mechanism itself
#     ran the helper while disabled -- DelegationCatalogParityTest.java's own assertTrue).
#   - ADMITTED_UNTESTED: a COVERAGE_DELEGATION_EAGER_DTYPE admission exists for this vendor/row
#     (any dtype), but no case passed or failed for it.
#   - DECLINED: the vendor considered this row -- a COVERAGE_DELEGATION_EAGER or
#     COVERAGE_DELEGATION_DECLINE runtime record names it, or delegation_source.py's census maps
#     it -- yet zero dtypes were ever admitted for it.
#   - UNMAPPED: no evidence at all (census or runtime) that this vendor's mapping table ever
#     considered this row; the row is in the grid only because some OTHER vendor maps it.
#   - NOT_RUNNABLE: this vendor has zero COVERAGE_DELEGATION_EAGER / _DTYPE / _DECLINE records in
#     ANY recorded catalog -- its eager library was never observed compiled into any run recorded
#     here, so every row is NOT_RUNNABLE for it regardless of what source census claims.

# libnd4j/include/ops/declarable/platform/<directory>'s registerDelegationBackendProvider(...,
# &deviceFn, ...) sets deviceFn().engine to this exact string (grep-verified, one assignment per
# vendor: armcompute/aclOps.cpp "acl", mkldnn/onednnOps.cpp "oneDNN", accelerate/accelerateOps.cpp
# "Accelerate", mps/mps_blas.mm "MPS", cudnn/cudnnOps.cu "cudnn_delegation_eager",
# cusolver/cusolverOps.cu "cusolver_delegation_eager", miopen/miopenOps.cpp
# "miopen_delegation_eager") -- the same 7, in the same order, DelegationCatalogParityTest.java's
# own VENDOR_ENGINES comment names as "verified by reading
# ops/declarable/platform/{mkldnn,armcompute,accelerate,mps,cudnn,cusolver,miopen}/*". pjrt/ and
# mlir/ are compiled-graph-backend directories (StableHLO/MLIR lowering), not samediff::Engine
# eager PlatformHelper vendors: they register no DeviceProfile and emit no COVERAGE_DELEGATION_*
# record at all, so they are deliberately absent from this table rather than mapped to themselves.
VENDOR_DIRECTORY_ALIASES = {
    "mkldnn": "oneDNN", "armcompute": "acl", "accelerate": "Accelerate", "mps": "MPS",
    "cudnn": "cudnn_delegation_eager", "cusolver": "cusolver_delegation_eager",
    "miopen": "miopen_delegation_eager",
}
# DelegationCatalogParityTest.delegationMatchesNative's own assumeTrue(helperRan, row + "/" + dtype
# + ": " + disableName + " helper did not actually run with the engine enabled (not exercised)") --
# the ONLY abort reason among that method's several assumeTrue calls that is a vendor-specific
# decline (the others -- "no COVERAGE_BUILD entry", "NEEDS_BUILDER", "no tensor inputs" -- mean the
# shared eager-construction harness could not build ANY case for the row, independent of vendor,
# and are therefore evidence of nothing about this vendor's own admission).
DELEGATION_ABORT_DECLINED_RE = re.compile(r"helper did not actually run with the engine enabled \(not exercised\)")


def new_delegation_case_tally():
    return {"pass": 0, "fail": 0, "declined": 0, "aborted_other": 0,
            "dtypes_pass": set(), "dtypes_fail": set(), "dtypes_declined": set(), "dtypes_aborted_other": set()}


def scan_delegation_case_results(paths):
    """Per-(vendor, row) pass/fail/declined-abort tallies from ~/.dl4j/test-results/*.jsonl, scoped
    to CASE_TIER5_CLASSES (DelegationCatalogParityTest) only -- case_identity_from_display_name is
    shared with every other tier, so this filters by class BEFORE calling it: a KernelSpecLaneRowParityTest
    "triton" case would otherwise be misread as a vendor named "triton".

    Unlike scan_case_results_store, ABORT is not discarded: an ABORT's `error` text is the only
    evidence distinguishing a real per-case vendor decline (DECLINED) from a harness-side
    can't-build-this-case abort, which carries no vendor-specific signal at all (see
    DELEGATION_ABORT_DECLINED_RE). SKIP (and anything else) carries no delegation evidence either
    way and is never tallied, matching scan_case_results_store's own PASS/FAIL-only contract for
    what counts as "seen"/"attributed".
    """
    tallies = collections.defaultdict(new_delegation_case_tally)
    seen_classes, attributed_classes = collections.Counter(), collections.Counter()
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "test" or record.get("status") not in ("PASS", "FAIL", "ABORT"):
                    continue
                simple_class = (record.get("testClass") or "").rsplit(".", 1)[-1]
                if simple_class not in CASE_TIER5_CLASSES:
                    continue
                seen_classes[simple_class] += 1
                identity = case_identity_from_display_name(simple_class, record.get("displayName") or "")
                if identity is None:
                    continue
                attributed_classes[simple_class] += 1
                vendor, row, dtype = identity
                tally = tallies[(vendor, row)]
                status = record["status"]
                if status == "PASS":
                    tally["pass"] += 1
                    tally["dtypes_pass"].add(dtype)
                elif status == "FAIL":
                    tally["fail"] += 1
                    tally["dtypes_fail"].add(dtype)
                elif DELEGATION_ABORT_DECLINED_RE.search(record.get("error") or ""):
                    tally["declined"] += 1
                    tally["dtypes_declined"].add(dtype)
                else:
                    tally["aborted_other"] += 1
                    tally["dtypes_aborted_other"].add(dtype)
    return tallies, seen_classes, attributed_classes


def merge_delegation_catalogs(catalog_by_backend):
    """Union COVERAGE_DELEGATION_EAGER_DTYPE / _EAGER / _DECLINE records across every backend's
    latest catalog entry. A vendor's eager library is backend-specific (oneDNN/ACL/Accelerate/MPS
    on CPU-family backends, cuDNN/cuSOLVER on CUDA, MIOpen on ZLUDA/ROCm) -- merging mirrors
    merge_catalog_rows's cross-backend union for the same reason: no single backend's catalog
    alone can prove a vendor NOT_RUNNABLE.

    Returns (admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen):
      - admitted_rows: vendor -> {row with >=1 COVERAGE_DELEGATION_EAGER_DTYPE admission, ...}
      - admitted_dtypes: vendor -> row -> {admitted dtype code, ...}
      - eager_rows: vendor -> {row with a COVERAGE_DELEGATION_EAGER census record, ...}
      - decline_rows: vendor -> {row with a COVERAGE_DELEGATION_DECLINE record, ...}
      - decline_reason: (vendor, row) -> latest COVERAGE_DELEGATION_DECLINE reason text
      - vendors_seen: every vendor token appearing in ANY of the three record kinds above, in ANY
        backend -- the sole NOT_RUNNABLE evidence surface (never a hardcoded vendor list).
    """
    admitted_rows = collections.defaultdict(set)
    admitted_dtypes = collections.defaultdict(lambda: collections.defaultdict(set))
    eager_rows = collections.defaultdict(set)
    decline_rows = collections.defaultdict(set)
    decline_reason = {}
    vendors_seen = set()
    for catalog_entry in catalog_by_backend.values():
        for device, _engine, row, dtype in coverage_tables.records(catalog_entry, "DELEGATION_EAGER_DTYPE"):
            admitted_rows[device].add(row)
            admitted_dtypes[device][row].add(dtype)
            vendors_seen.add(device)
        for device, _engine, row, _state in coverage_tables.records(catalog_entry, "DELEGATION_EAGER"):
            eager_rows[device].add(row)
            vendors_seen.add(device)
        for device, _engine, op, _count, reason in coverage_tables.records(catalog_entry, "DELEGATION_DECLINE"):
            decline_rows[device].add(op)
            decline_reason[(device, op)] = reason
            vendors_seen.add(device)
    return admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen


def census_delegation_rows(census_entry):
    """vendor -> {row, ...} delegation_source.py's latest `delegation-src` scan found ANY helper
    mapping to, restricted to VENDOR_DIRECTORY_ALIASES's known eager-delegation platform
    directories. `census_entry` may be None (no delegation-src entry recorded yet): every vendor
    then gets an empty set, degrading to runtime-only evidence rather than raising.
    """
    rows = collections.defaultdict(set)
    platforms = (census_entry or {}).get("platforms", {})
    for directory, vendor in VENDOR_DIRECTORY_ALIASES.items():
        for helper in platforms.get(directory, {}).get("helpers", {}).values():
            rows[vendor].update(helper.get("rows") or [])
    return rows


def compute_delegation_grid_states(admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason,
                                    vendors_seen, census_rows, case_tallies):
    """Per (row, vendor) state (see the module-level delegation-grid comment above). Mirrors
    compute_ops_states's own if/elif shape: the "not admitted" branch resolves to NOT_RUNNABLE,
    DECLINED or UNMAPPED before case evidence is ever consulted (a stale PASS/FAIL for a row this
    vendor no longer admits proves nothing about the vendor's CURRENT mapping, exactly like
    compute_ops_states ignores case evidence once `admitted` is empty); case evidence only
    resolves CONFIRMED/DEFECT/ADMITTED_UNTESTED once the row is confirmed currently admitted.
    """
    vendors = sorted(vendors_seen | set(VENDOR_DIRECTORY_ALIASES.values()))
    rows = sorted(set().union(*census_rows.values(), *admitted_rows.values(),
                              *eager_rows.values(), *decline_rows.values()))
    grid, vendor_summary = {}, collections.defaultdict(collections.Counter)
    for row in rows:
        grid[row] = {}
        for vendor in vendors:
            tally = case_tallies.get((vendor, row))
            if vendor not in vendors_seen:
                state = "NOT_RUNNABLE"
                note = "vendor has zero COVERAGE_DELEGATION_EAGER/_DTYPE/_DECLINE records in any recorded catalog"
            elif row not in admitted_rows.get(vendor, ()):
                considered = (row in eager_rows.get(vendor, ()) or row in decline_rows.get(vendor, ())
                              or row in census_rows.get(vendor, ()))
                if considered:
                    state = "DECLINED"
                    note = decline_reason.get((vendor, row)) or "census/catalog names this row; 0 dtypes admitted"
                else:
                    state = "UNMAPPED"
                    note = "no census mapping and no catalog record for this vendor/row"
            elif tally and tally["fail"]:
                state = "DEFECT"
                note = f"FAIL dtypes: {','.join(sorted(tally['dtypes_fail']))}"
            elif tally and tally["pass"]:
                state = "CONFIRMED"
                note = f"PASS dtypes: {','.join(sorted(tally['dtypes_pass']))}"
            else:
                state = "ADMITTED_UNTESTED"
                admitted_d = sorted(admitted_dtypes.get(vendor, {}).get(row, ()))
                note = f"admitted dtypes: {','.join(admitted_d)}"
                if tally and tally["declined"]:
                    note += f"; declined at runtime for: {','.join(sorted(tally['dtypes_declined']))}"
            cell = {"state": state, "note": note,
                    "admitted_dtypes": sorted(admitted_dtypes.get(vendor, {}).get(row, ())),
                    "case_pass": tally["pass"] if tally else 0, "case_fail": tally["fail"] if tally else 0}
            grid[row][vendor] = cell
            vendor_summary[vendor][state] += 1
    return grid, {vendor: dict(counter) for vendor, counter in vendor_summary.items()}, vendors, rows


def _table_lanes(catalog_entry):
    """Every lane catalog_entry's own COVERAGE_TABLE_LANES record names as registered -- the
    authoritative registration manifest (KernelLaneCoverage.cpp's formatKernelLaneCoverageReport),
    independent of whether any row ever produced a CELL for it under this backend."""
    rows = coverage_tables.records(catalog_entry, "TABLE_LANES")
    return rows[0][0].split(",") if rows and rows[0] and rows[0][0] else []


def _catalog_lane_keys(catalog_by_backend):
    """(views, lane_backends, lane_key) of merge_catalog_rows: every backend's row_view, the backends registering each
    lane, and the key a lane's cells are merged under (its bare name, or `lane[backend]` when more than one backend
    registers it). merge_extent_cells keys an extent set's cells the same way."""
    views = {backend: coverage_tables.row_view(entry) for backend, entry in catalog_by_backend.items()}
    lane_backends = collections.defaultdict(set)
    for backend, view in views.items():
        for row in view.values():
            for lane, _dtype in row["cells"]:
                lane_backends[lane].add(backend)
        for lane in _table_lanes(catalog_by_backend[backend]):
            lane_backends[lane].add(backend)

    def lane_key(lane, backend):
        return lane if len(lane_backends[lane]) == 1 else f"{lane}[{backend}]"

    return views, lane_backends, lane_key


def merge_catalog_rows(catalog_by_backend):
    """Merge row_view() cells and parsed issue cells across every backend's latest catalog entry.

    A lane name is not unique across backends: triton and cpu_mlir are registered by the CPU
    catalog and by other chips' catalogs too (Triton's CPU and CUDA targets are different
    lanes in fact), and those catalogs are recorded at different times. A lane registered by
    more than one backend is therefore keyed per backend as `lane[backend]`, so one backend's
    (possibly older) verdict never overwrites another's; a lane only one backend registers
    keeps its bare name.

    Also returns every registered (TABLE_LANES) lane that contributed zero CELL rows to the
    merge -- a lane the table below would otherwise drop silently rather than ever showing it,
    even as DECLINED or NOT_RUNNABLE.
    """
    views, lane_backends, lane_key = _catalog_lane_keys(catalog_by_backend)
    merged, issue_cells, registered_lanes = {}, {}, set()
    for backend, view in views.items():
        for name, row in view.items():
            dest = merged.setdefault(name, {})
            for (lane, dtype), (verdict, cause, _reason) in row["cells"].items():
                dest[(lane_key(lane, backend), dtype)] = (verdict, cause, backend)
        for issue in catalog_by_backend[backend].get("catalog", {}).get("issues", []):
            parsed = parse_issue_cell(issue.get("detail") or "")
            if parsed:
                lane, row_name, dtype = parsed
                issue_cells[(lane_key(lane, backend) if lane in lane_backends else lane, row_name, dtype)] = issue["kind"]
        for lane in _table_lanes(catalog_by_backend[backend]):
            registered_lanes.add(lane_key(lane, backend))
    lanes = sorted({lane for cells in merged.values() for lane, _dtype in cells})
    return merged, issue_cells, lanes, sorted(registered_lanes - set(lanes))


# A census row token of a swept alternative: "<row>@alt<i>", an alternative extent set (ADR-0194);
# "<row>@form<name>", a row-derived call form (the row's op at other iArgs, its own sample's shapes); or
# "<row>@graph...", one RowGraph of a row that declares several, at the graph's declared call (ADR-0141).
EXTENT_SET_RE = re.compile(r"^(.+)@(alt[0-9]+|form[A-Za-z0-9_]+|graph[A-Za-z0-9_]*)$")


def extent_set_of(row_token):
    """(row, set) of a census row token: ("add", "alt0") for "add@alt0", ("token_sample", "formSEED") for
    "token_sample@formSEED", else (row_token, None)."""
    m = EXTENT_SET_RE.match(row_token)
    return (m.group(1), m.group(2)) if m else (row_token, None)


def merge_extent_cells(catalog_by_backend):
    """Every backend's latest catalog's alternative-extent-set cells (COVERAGE_EXTENT_CELL), keyed as
    merge_catalog_rows keys a row's cells: {row: {(lane, set, dtype): (verdict, cause, reason)}}; and whether each set
    changes an operand's rank from its row's own sample: {(row, set): bool}, from BUILD_SAMPLE_SHAPE beside
    EXTENT_SAMPLE_SHAPE. An operand the row's own sample does not hold (a RowGraph alternative's extra input) has no
    rank to change: that call differs in arity, which fold_extent_sets classifies by the set's kind, not by rank."""
    _views, _lane_backends, lane_key = _catalog_lane_keys(catalog_by_backend)
    cells, rank_changed = {}, {}
    for backend, entry in catalog_by_backend.items():
        for lane, token, dtype, verdict, cause, reason in coverage_tables.records(entry, "EXTENT_CELL"):
            row, extent_set = extent_set_of(token)
            if extent_set is None:
                continue
            cells.setdefault(row, {})[(lane_key(lane, backend), extent_set, dtype)] = (verdict, cause, reason)
        own_ranks = {(r[0], r[1]): r[2] for r in coverage_tables.records(entry, "BUILD_SAMPLE_SHAPE") if len(r) >= 3}
        for r in coverage_tables.records(entry, "EXTENT_SAMPLE_SHAPE"):
            if len(r) < 3:
                continue
            row, extent_set = extent_set_of(r[0])
            if extent_set is None:
                continue
            rank_changed.setdefault((row, extent_set), False)
            own_rank = own_ranks.get((row, r[1]))
            if own_rank is None:
                continue
            rank_changed[(row, extent_set)] = rank_changed[(row, extent_set)] or own_rank != r[2]
    return cells, rank_changed


def merge_form_groups(catalog_by_backend):
    """Each row's call forms that differ only in a runtime-state value, by group: {row: {selector: group}}, from
    COVERAGE_IARG_FORM <row> form<name> <group|-> <iArgIndex>=<value>... (a form outside any group writes "-")."""
    groups = {}
    for entry in catalog_by_backend.values():
        for r in coverage_tables.records(entry, "IARG_FORM"):
            if len(r) >= 3 and r[2] != "-":
                groups.setdefault(r[0], {})[r[1]] = r[2]
    return groups


def fold_extent_sets(rows_result, lane_summary, extent_cells, rank_changed, issue_cells, case_tallies,
                     form_groups=None):
    """Fold each row's alternative extent sets (ADR-0194) into its (row, lane) state; a set is never a row of its own.

    Per (row, lane, set): the lane admits the set when it admits some dtype of it (coverage_tables.ADMIT). An admitted
    set is DEFECT when a case of it failed or a catalog issue names it (an issue's row token is the set's
    "<row>@alt<i>"), CONFIRMED when a case of it passed, else UNTESTED. A set the lane admits no dtype of is a decline:
    native runs that call. It never blocks CONFIRMED and is listed in `declined_sets` with the lane's cause and reason,
    classed CALL_FORM for a call form ("form<name>", same shapes, other iArgs), GRAPH for a RowGraph alternative
    ("graph...", a declared call of the row the lane does not take: a coverage gap, counted per lane), else RANK_GAP
    when the extent set changes an operand's rank from the row's own sample (a coverage gap, counted per lane) and
    EXTENT otherwise (an extent-range proof declining the call).

    Call forms that differ only in a runtime-state value (`form_groups`, merge_form_groups: the seed forms of a
    sampler) must get one verdict on a lane, since a runtime value never decides admission. A uniform decline of a
    group is a decline like any other; a lane that admits some forms of a group and declines others makes the pair
    DEFECT, naming the group's admitted and declined forms (`mixed_form_groups`).

    The pair then folds: any DEFECT set makes it DEFECT (`defect_sets`); a pair admitted only through its sets takes
    their state; a CONFIRMED pair with an UNTESTED set is ADMITTED_UNTESTED (`untested_sets`), since a row is confirmed
    only when every extent set the lane admits is. lane_summary is updated in place; the per-lane set counts are
    returned apart ({lane: {sets, defect_sets, untested_sets, declined_rank_gap, declined_extent,
    declined_call_form, declined_graph, mixed_form_groups}}) so lane_summary's state columns still sum to the row
    count."""
    extent_summary = collections.defaultdict(collections.Counter)
    for row_name, cells in sorted(extent_cells.items()):
        by_pair = collections.defaultdict(lambda: collections.defaultdict(dict))
        for (lane, extent_set, dtype), value in cells.items():
            by_pair[lane][extent_set][dtype] = value
        for lane, sets in sorted(by_pair.items()):
            pair = rows_result.get(row_name, {}).get(lane)
            if pair is None:
                extent_summary[lane]["unpaired_sets"] += len(sets)
                continue
            summary = extent_summary[lane]
            set_states, declined_names = {}, set()
            for extent_set, dtype_cells in sorted(sets.items()):
                label = f"{row_name}@{extent_set}"
                summary["sets"] += 1
                admitted = sorted(d for d, (v, _c, _r) in dtype_cells.items() if v in coverage_tables.ADMIT)
                if not admitted:
                    cause, reason = collections.Counter((c or "UNSPECIFIED", r) for _v, c, r in dtype_cells.values()) \
                        .most_common(1)[0][0]
                    if extent_set.startswith("form"):
                        gap = "CALL_FORM"
                    elif extent_set.startswith("graph"):
                        gap = "GRAPH"
                    else:
                        gap = "RANK_GAP" if rank_changed.get((row_name, extent_set)) else "EXTENT"
                    pair.setdefault("declined_sets", []).append(
                        {"set": extent_set, "gap": gap, "cause": cause, "reason": reason})
                    summary["declined_" + gap.lower()] += 1
                    declined_names.add(extent_set)
                    continue
                tally = case_tallies.get((lane, label))
                issue_dtypes = sorted(d for d in dtype_cells if (lane, label, d) in issue_cells)
                if issue_dtypes or (tally and tally["fail"]):
                    state = "DEFECT"
                    pair.setdefault("defect_sets", []).append(extent_set)
                    summary["defect_sets"] += 1
                elif tally and tally["pass"]:
                    state = "CONFIRMED"
                else:
                    state = "UNTESTED"
                    pair.setdefault("untested_sets", []).append(extent_set)
                    summary["untested_sets"] += 1
                set_states[extent_set] = state
                pair.setdefault("extent_sets", {})[extent_set] = {
                    "state": state, "admitted_dtypes": admitted, "issue_dtypes": issue_dtypes,
                    "case_pass": tally["pass"] if tally else 0, "case_fail": tally["fail"] if tally else 0}
            groups = collections.defaultdict(list)
            for selector, group in (form_groups or {}).get(row_name, {}).items():
                groups[group].append(selector)
            mixed = []
            for group, members in sorted(groups.items()):
                admitted_forms = sorted(m for m in members if m in set_states)
                declined_forms = sorted(m for m in members if m in declined_names)
                if admitted_forms and declined_forms:
                    mixed.append({"group": group, "admitted": admitted_forms, "declined": declined_forms})
            if mixed:
                pair["mixed_form_groups"] = mixed
                summary["mixed_form_groups"] += len(mixed)
            if not set_states:
                continue
            old = pair["state"]
            if mixed or "DEFECT" in set_states.values():
                new = "DEFECT"
            elif not pair["admitted_dtypes"]:
                new = "CONFIRMED" if all(s == "CONFIRMED" for s in set_states.values()) else "ADMITTED_UNTESTED"
            elif old == "CONFIRMED" and "UNTESTED" in set_states.values():
                new = "ADMITTED_UNTESTED"
            else:
                new = old
            if new != old:
                pair["state"] = new
                counts = lane_summary.setdefault(lane, {})
                counts[old] = counts.get(old, 0) - 1
                if counts[old] <= 0:
                    del counts[old]
                counts[new] = counts.get(new, 0) + 1
    return {lane: dict(counter) for lane, counter in extent_summary.items()}


# ADR-0194 phase-4 EXTENT_IN_IDENTITY witness lines (platform-tests ExtentIdentityWitness, one per swept alternative's
# artifact-cache lookup site; a row sample's own COLLISION carries set "-").
EXTENT_IDENTITY_RE = re.compile(
    r"^EXTENT_IDENTITY (\S+) (\S+) (\S+) (\S+) (memory|disk) scope=(segment|shared) engine=(\S+) "
    r"seg\[(-?\d+)-(-?\d+)\] primary=(\S+) alt=(\S+) shapeTable=(0|1|-) hit=([01]) gate=(FAILING|-) "
    r"verdict=(CLOSED|OPEN|SHARED_MISS|COLLISION|UNMEASURABLE|UNMEASURED)$")
EXTENT_IDENTITY_VERDICTS = ("CLOSED", "OPEN", "SHARED_MISS", "COLLISION", "UNMEASURABLE", "UNMEASURED")


def scan_extent_identity(paths):
    """EXTENT_IDENTITY verdicts from tee logs, counted per (lane, family, alt set, tier) (coordinator ruling 5f7c7d8f).

    Returns {"cells": [{lane, family, set, tier, closed, open, shared_miss, collision, unmeasurable, unmeasured,
    gate}], "gated": ["<LANE>:<family>"...], "gate_candidates": [...], "findings": {shared_miss, collision}}.
    "gated" holds the families the test's EXTENT_IDENTITY_FAILING set holds (the lines say gate=FAILING).
    "gate_candidates" holds the ungated families whose every measured site is CLOSED, with no OPEN, SHARED_MISS or
    COLLISION: each could join the set."""
    counts = collections.defaultdict(collections.Counter)
    gated = set()
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for raw in text.splitlines():
            line = re.sub(r"^\[(?:INFO|ERROR|WARNING)\] ?", "", ANSI_RE.sub("", raw).strip())
            m = EXTENT_IDENTITY_RE.match(line)
            if not m:
                continue
            lane, extent_set, family, tier = m[1], m[3], m[4], m[5]
            counts[(lane, family, extent_set, tier)][m[15]] += 1
            if m[14] == "FAILING":
                gated.add(f"{lane}:{family}")
    cells, by_family = [], collections.defaultdict(collections.Counter)
    for (lane, family, extent_set, tier), counter in sorted(counts.items()):
        cell = {"lane": lane, "family": family, "set": extent_set, "tier": tier}
        cell.update({verdict.lower(): counter.get(verdict, 0) for verdict in EXTENT_IDENTITY_VERDICTS})
        cell["gate"] = "FAILING" if f"{lane}:{family}" in gated else "-"
        cells.append(cell)
        by_family[f"{lane}:{family}"].update(counter)
    candidates = sorted(name for name, counter in by_family.items()
                        if name not in gated and counter["CLOSED"] > 0
                        and not (counter["OPEN"] or counter["SHARED_MISS"] or counter["COLLISION"]))
    findings = {"shared_miss": sum(c["shared_miss"] for c in cells), "collision": sum(c["collision"] for c in cells)}
    return {"cells": cells, "gated": sorted(gated), "gate_candidates": candidates, "findings": findings}


def extent_sets_note(cell):
    """A (row, lane) cell's extent-set summary for latest-ops.md: its DEFECT, UNTESTED and declined sets."""
    parts = []
    if cell.get("defect_sets"):
        parts.append("defect sets " + ",".join(cell["defect_sets"]))
    if cell.get("untested_sets"):
        parts.append("untested sets " + ",".join(cell["untested_sets"]))
    for declined in cell.get("declined_sets", []):
        parts.append(f"declined {declined['set']} {declined['gap']}:{declined['cause']}")
    for mixed in cell.get("mixed_form_groups", []):
        parts.append(f"mixed form group {mixed['group']} admits {','.join(mixed['admitted'])} "
                     f"declines {','.join(mixed['declined'])}")
    return "; ".join(parts)


# The two states of a pair the lane admits no dtype of but hands to native code, each keyed by the one cell
# verdict that makes it so. They are coverage_matrix's own row states, from its one row-state rule.
NATIVE_HANDOFF_VERDICTS = {coverage_matrix.NATIVE_REGION: "SUPPLY",
                           coverage_matrix.NATIVE_DEFERRED: "NATIVE_DEFERRED"}


def compute_ops_states(merged_rows, issue_cells, case_tallies):
    """Per (row, lane) state: CONFIRMED / ADMITTED_UNTESTED / DEFECT / DECLINED / NATIVE_REGION /
    NATIVE_DEFERRED / NOT_RUNNABLE (see module docstring's `ops` grammar). A (row, lane) pair the
    catalog never emitted a single COVERAGE cell for is omitted entirely rather than counted as
    DECLINED -- the lane never evaluated that row, which is a different, weaker claim than an
    explicit decline verdict. Only a verdict in coverage_tables.ADMIT admits a dtype: a SUPPLY or
    NATIVE_DEFERRED cell is the lane handing the row to native code, never admission and never a
    decline, so such a pair takes its own state and `decline_cause` holds the cause of the cells
    that make it so (NATIVE_SLOT:<row> or NATIVE_DEFERRED:<row>).
    """
    rows_result, lane_summary = {}, collections.defaultdict(collections.Counter)
    for row_name in sorted(merged_rows):
        cells = merged_rows[row_name]
        row_entry = {}
        for lane in sorted({lane for lane, _dtype in cells}):
            dtype_verdicts = {dtype: (verdict, cause) for (l, dtype), (verdict, cause, _b) in cells.items()
                              if l == lane}
            admitted = {d for d, (v, _c) in dtype_verdicts.items() if v in coverage_tables.ADMIT}
            issue_dtypes = {d for d in dtype_verdicts if (lane, row_name, d) in issue_cells}
            tally = case_tallies.get((lane, row_name))
            has_fail, has_pass = bool(tally and tally["fail"]), bool(tally and tally["pass"])
            cause = None
            if not admitted:
                handoff = coverage_matrix.derive_state(v for v, _c in dtype_verdicts.values())
                if handoff in NATIVE_HANDOFF_VERDICTS:
                    causes = collections.Counter(c or "UNSPECIFIED" for v, c in dtype_verdicts.values()
                                                 if v == NATIVE_HANDOFF_VERDICTS[handoff])
                    state = handoff
                else:
                    causes = collections.Counter(c or "UNSPECIFIED" for _v, c in dtype_verdicts.values())
                    # Every dtype declined for the identical "no coverage device profile" cause means
                    # the lane was never probed at all here, not that it was probed and chose to
                    # decline -- NOT_RUNNABLE, not DECLINED (see NOT_RUNNABLE_CAUSE).
                    state = "NOT_RUNNABLE" if causes and set(causes) == {NOT_RUNNABLE_CAUSE} else "DECLINED"
                cause = causes.most_common(1)[0][0] if causes else "NO_CELLS"
            elif issue_dtypes or has_fail:
                state = "DEFECT"
            elif has_pass:
                state = "CONFIRMED"
            else:
                state = "ADMITTED_UNTESTED"
            cell = {"state": state, "admitted_dtypes": sorted(admitted), "issue_dtypes": sorted(issue_dtypes),
                    "dtypes": {d: {"verdict": v, "cause": c} for d, (v, c) in sorted(dtype_verdicts.items())},
                    "case_pass": tally["pass"] if tally else 0, "case_fail": tally["fail"] if tally else 0,
                    "case_pass_dtypes": sorted(tally["dtypes_pass"]) if tally else [],
                    "case_fail_dtypes": sorted(tally["dtypes_fail"]) if tally else []}
            if cause is not None:
                cell["decline_cause"] = cause
            row_entry[lane] = cell
            lane_summary[lane][state] += 1
        rows_result[row_name] = row_entry
    return rows_result, {lane: dict(counter) for lane, counter in lane_summary.items()}


# ---- per-primitive x lane grid (primitives) ----
#
# Measures KernelExpr/KernelTemplates primitive conformance the same way `ops` measures
# KernelSpec rows, but there is no recorded catalog admission to read at all: a raw ExprOp/
# TensorOp primitive is never admitted or declined by a KernelLaneCoverage.cpp COVERAGE cell --
# only a KernelSpec row is. The only evidence is case-level (PASS/FAIL/ABORT), and the only
# static "catalog" is the enum definition itself (enumerate_kernelspec_primitives), so
# DECLINED/NOT_RUNNABLE are read out of an ABORT's error text rather than a cause token.
#
# Five states per (lane, family:primitive), matching `ops`:
#   - CONFIRMED: a case passed for this lane/primitive (any dtype), no case failed for it.
#   - DEFECT: a case failed for this lane/primitive (any dtype) -- always takes precedence over
#     any abort evidence also seen for the same cell, since (unlike `ops`) there is no separate
#     catalog verdict a stale pass/fail could be stale against.
#   - DECLINED: no pass or fail, but at least one ABORT's error is a real per-primitive reason
#     (anything not matching PRIMITIVE_ABORT_NOT_RUNNABLE_RE or PRIMITIVE_ABORT_UNWITNESSED_RE) --
#     the probe ran and chose not to admit this lane/primitive/dtype.
#   - NOT_RUNNABLE: no pass, fail or DECLINED-reason abort, but at least one ABORT's error names
#     the lane as missing from this backend artifact entirely (PRIMITIVE_ABORT_NOT_RUNNABLE_RE) --
#     the probe infrastructure itself was never built for this lane here, not a real decline.
#   - ADMITTED_UNTESTED: zero case evidence of any kind for this lane/primitive. Reachable three
#     ways: a KernelSpec-catalog primitive (enumerate_kernelspec_primitives) no case ever named
#     on this lane; (defensively) a row seen only via other lanes' evidence; or every ABORT's
#     error says the lane admitted and executed the case but left the specific primitive
#     UNWITNESSED/UNEXERCISED (PRIMITIVE_ABORT_UNWITNESSED_RE) -- that is a gap in proof the
#     kernel reached the primitive, never a decline, so it must not read as DECLINED.
PRIMITIVE_CLASSES = {"KernelPrimitiveValueTest", "KernelPrimitiveConformanceTest",
                      "KernelPrimitiveAllLaneConformanceTest", "KernelPrimitiveTransientLaneProbeTest"}
# The fail-closed assumeTrue/assumeFalse message every KernelLaneCoverage-gated primitive probe
# skip uses when the lane's probe infrastructure was never built into this backend artifact at
# all (confirmed against KernelPrimitiveValueTest/KernelPrimitiveConformanceTest's own skip
# plumbing) -- distinct from a real, primitive-specific decline, which carries a different
# reason and falls through to DECLINED below instead.
#
# KernelPrimitiveTransientLaneProbeTest never builds that "Requires lane ... on backend
# artifact" text at all -- it surfaces KernelPrimitiveLaneProbe.cpp's probeOnEngine() verdict
# strings verbatim through assumeTrue(false, label + ": " + verdict) instead
# (transientPrimitiveProbe, KernelPrimitiveTransientLaneProbeTest.java). Two of those verdicts
# are the exact same "no device/coverage profile for this lane on this artifact at all" fact
# the first alternative names, just spelled differently by the native probe: "no-device-profile"
# (findDeviceProfile found no registered DeviceProfile for the engine) and
# "lane-not-available-on-this-host" (the engine's GraphBackend singleton exists in this build
# but GraphBackend::isAvailable() is false at runtime). Both must resolve to NOT_RUNNABLE, same
# as NOT_RUNNABLE_CAUSE's "PROBE_MISSING:DEVICE_PROFILE" does for the CELL/ops grammar -- never
# DECLINED, which would overstate that the lane was actually probed against this row/dtype and
# chose not to admit it. Every other probeOnEngine() DECLINED: reason (sample:/reference-oracle:/
# a real segmentRejection text) is a genuine per-row decline and is deliberately left to fall
# through to DECLINED below unchanged.
PRIMITIVE_ABORT_NOT_RUNNABLE_RE = re.compile(
    r"Requires lane \S+ .*on backend artifact"
    r"|DECLINED:no-device-profile:"
    r"|DECLINED:lane-not-available-on-this-host")
# KernelPrimitiveValueTest.primitiveNotEmitted's own assumeTrue message (UNWITNESSED: the lane
# published no emitted-primitives line at all; UNEXERCISED: it published one, but never for this
# case's primitive). Either way the lane admitted the segment and ran it -- laneDidNotEmit already
# passed -- so this is a proof gap, not a decline: ADMITTED_UNTESTED below, never DECLINED.
PRIMITIVE_ABORT_UNWITNESSED_RE = re.compile(r"\b(?:UNWITNESSED|UNEXERCISED):")
# A FAIL's error text carries "reason=<short text>" when the comparison harness has one; falling
# back to the first 90 characters of the raw error otherwise. Digits are collapsed to "N" so
# e.g. two failures that differ only by element index or iteration count group as one reason.
PRIMITIVE_FAIL_REASON_RE = re.compile(r"reason=(.{0,90})")
KERNELSPEC_PRIMITIVE_DIR = REPO / "libnd4j" / "include" / "graph" / "kernelspec"
# Non-greedy: both `enum class ExprOp`/`enum class TensorOp` bodies are flat (no nested braces),
# so `.*?` always stops at that enum's own closing brace, never spilling into later code.
KERNELSPEC_ENUM_BLOCK_RE = re.compile(r"enum\s+class\s+(ExprOp|TensorOp)\s*:\s*\w+\s*\{(.*?)\}", re.DOTALL)
KERNELSPEC_ENUMERATOR_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# exprOpName (impl/KernelExpr.cpp) spells some ExprOps differently from their enumerator
# (CMP_EQ -> "eq", CONST_F -> "const", SCALAR_PARAM -> "scalar"); cases and lane diagnostics use
# either spelling, so both resolve to the enumerator.
KERNELSPEC_EXPR_NAME_FILE = KERNELSPEC_PRIMITIVE_DIR / "impl" / "KernelExpr.cpp"
KERNELSPEC_EXPR_NAME_RE = re.compile(r"case\s+ExprOp::([A-Z][A-Z0-9_]*)\s*:\s*return\s+\"([^\"]+)\"\s*;")


def kernelspec_expr_name_aliases(path=KERNELSPEC_EXPR_NAME_FILE):
    """{exprOpName spelling: lowercase ExprOp enumerator} for every spelling that differs."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    return {spelling: enumerator.lower() for enumerator, spelling in KERNELSPEC_EXPR_NAME_RE.findall(text)
            if spelling != enumerator.lower()}
KERNELSPEC_ENUM_FAMILIES = {"ExprOp": "EXPR", "TensorOp": "TENSOR"}


def primitive_identity_from_display_name(simple_class, display_name):
    """(lane, family, primitive, dtype, op) the primitives ledger uses, or None if display_name
    can't be attributed for simple_class.

    KernelPrimitiveValueTest.Case.label(lane): "<lane>/<family>/<primitive>/<dtypeLabel>/<op>" --
    CASE_TIER3's own shape (see case_identity_from_display_name), reused here instead of
    duplicated: family and primitive are taken verbatim, same as CASE_TIER3's own op, since no
    family/primitive alias table exists any more than an op-name-to-row-name one does; only
    dtypeLabel's leading short code is the cell's own dtype (CASE_TIER3_DTYPE_RE strips any
    trailing .native/to<CODE>/layout suffix, same as CASE_TIER3). <lane> excludes the literal
    "native" reference-execution variant, same as CASE_TIER3.

    KernelPrimitiveConformanceTest / KernelPrimitiveAllLaneConformanceTest's witnessed cases use
    CASE_TIER4's own shape "<lane>/<EXPR|TENSOR>/<primitive>/<DTYPE_ENUM>/<row>"; unlike
    _case_tier4 (which only `ops` needs lane/row/dtype from), this also keeps the family and
    primitive tokens CASE_TIER4 itself discards. A case that falls back to CASE_TIER1's shape
    (no witness tag; see CASE_TIER4_CLASSES's module comment) carries no primitive identity at
    all and is intentionally not matched here -- only CASE_TIER4's 5-token witnessed shape is.

    KernelPrimitiveTransientLaneProbeTest.transientProbeCases builds the 4-token
    "<engine>/<family>/<primitive>/<dtypeLabel>" instead: a true primitive-level bit-check one
    level below any KernelSpec row, with no op/row field in the name at all. <engine> is a
    kernelSpecPrimitiveProbeEngines() engine name, which is the lane table's own
    coverageEngineName token (cpu_mlir, triton, stablehlo, ...) -- already the ledger's short
    lane spelling, so no LANE_DISPLAY_ALIASES translation is applied (matching KernelPrimitive-
    ValueTest's CASE_TIER3 treatment of coverageEngineName). <family> is EXPR|TENSOR.
    <dtypeLabel> is a kernelDTypeBitNames() short code ("F32") or, for the CONVERT/BITCAST
    cross-dtype matrix, a "<from>to<to>" compound whose leading short code is the cell's own
    storage dtype -- the same leading-code rule CASE_TIER3_DTYPE_RE applies to
    KernelPrimitiveValueTest's dtypeLabel.
    """
    tokens = display_name.split("/")
    if simple_class == "KernelPrimitiveTransientLaneProbeTest":
        if len(tokens) != 4 or tokens[1] not in CASE_TIER4_KINDS:
            return None
        # engine tokens are already the ledger's own short lane spelling; a bare upper-cased
        # alias is tolerated the same way CASE_TIER4 tolerates it, so a lane that ever names
        # itself by enum spelling still attributes instead of vanishing.
        lane = tokens[0] if tokens[0] in SHORT_LANE_NAMES else LANE_DISPLAY_ALIASES.get(tokens[0].upper())
        family, primitive = tokens[1], tokens[2]
        dtype_m = CASE_TIER3_DTYPE_RE.match(tokens[3])
        dtype = dtype_m.group(1) if dtype_m and dtype_m.group(1) in SHORT_DTYPE_CODES else None
        return (lane, family, primitive, dtype, "__transient_primitive") if lane and dtype else None
    if len(tokens) != 5:
        return None
    if simple_class == "KernelPrimitiveValueTest":
        # "native" is the reference execution every lane is compared against: the baseline's own
        # primitive evidence is a grid column like any lane's.
        if tokens[0] != "native" and tokens[0] not in SHORT_LANE_NAMES:
            return None
        lane, family, primitive, op = tokens[0], tokens[1], tokens[2], tokens[4]
        dtype_m = CASE_TIER3_DTYPE_RE.match(tokens[3])
        dtype = dtype_m.group(1) if dtype_m and dtype_m.group(1) in SHORT_DTYPE_CODES else None
    elif simple_class in ("KernelPrimitiveConformanceTest", "KernelPrimitiveAllLaneConformanceTest"):
        if tokens[1] not in CASE_TIER4_KINDS:
            return None
        lane = LANE_DISPLAY_ALIASES.get(tokens[0].upper())
        family, primitive, op = tokens[1], tokens[2], tokens[4]
        dtype = DTYPE_DISPLAY_ALIASES.get(tokens[3].upper())
    else:
        return None
    return (lane, family, primitive, dtype, op) if lane and dtype else None


def new_primitive_case_tally():
    return {"pass": 0, "fail": 0, "declined": 0, "not_runnable": 0,
            "dtypes_pass": set(), "dtypes_fail": set(), "dtypes_declined": set(), "dtypes_not_runnable": set()}


def scan_primitive_case_results(paths):
    """Per-(lane, family, primitive) pass/fail/declined/not_runnable tallies from
    ~/.dl4j/test-results/*.jsonl, scoped to PRIMITIVE_CLASSES. Unlike scan_case_results_store,
    ABORT is not discarded (mirrors scan_delegation_case_results): its `error` text is the only
    evidence distinguishing a lane that was never built for this backend artifact at all
    (NOT_RUNNABLE), a lane that ran the case but left the specific primitive unwitnessed or
    unexercised (ADMITTED_UNTESTED -- a proof gap, not a refusal), from a real, primitive-specific
    decline (DECLINED). SKIP (and anything else)
    carries no primitive evidence either way and is never tallied, matching scan_case_results_store's
    own PASS/FAIL-only contract for what counts as "seen"/"attributed".

    Also returns fail_reasons: (lane, family, primitive) -> Counter of normalized FAIL reason
    text -> count, for the ledger's top-defect-reasons report.
    """
    tallies = collections.defaultdict(new_primitive_case_tally)
    fail_reasons = collections.defaultdict(collections.Counter)
    seen_classes, attributed_classes = collections.Counter(), collections.Counter()
    # A case's state is its newest outcome: the store is append-only across runs, so a FAIL
    # recorded before a fix would otherwise outlive every later re-run of the same case and pin
    # its cell at DEFECT forever. Keyed per (class, case, backend artifact); `ts` is ISO-8601
    # UTC, so string order is time order, and ties keep store order (files are date-sorted).
    newest = {}
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "test" or record.get("status") not in ("PASS", "FAIL", "ABORT"):
                    continue
                simple_class = (record.get("testClass") or "").rsplit(".", 1)[-1]
                if simple_class not in PRIMITIVE_CLASSES:
                    continue
                case_key = (simple_class, record.get("displayName") or "", record.get("backend") or "")
                previous = newest.get(case_key)
                if previous is None or (record.get("ts") or "") >= (previous.get("ts") or ""):
                    newest[case_key] = record
    for (simple_class, display_name, _backend), record in newest.items():
        seen_classes[simple_class] += 1
        identity = primitive_identity_from_display_name(simple_class, display_name)
        if identity is None:
            continue
        attributed_classes[simple_class] += 1
        lane, family, primitive, dtype, _op = identity
        key = (lane, family, primitive)
        tally = tallies[key]
        status, error = record["status"], record.get("error") or ""
        if status == "PASS":
            tally["pass"] += 1
            tally["dtypes_pass"].add(dtype)
        elif status == "FAIL":
            tally["fail"] += 1
            tally["dtypes_fail"].add(dtype)
            m = PRIMITIVE_FAIL_REASON_RE.search(error)
            short = m.group(1) if m else error[:90]
            if short:
                fail_reasons[key][re.sub(r"\d+", "N", short)] += 1
        elif PRIMITIVE_ABORT_NOT_RUNNABLE_RE.search(error):
            tally["not_runnable"] += 1
            tally["dtypes_not_runnable"].add(dtype)
        elif PRIMITIVE_ABORT_UNWITNESSED_RE.search(error):
            # The lane admitted and ran this case; it only lacks proof the primitive was
            # reached. Leave every tally counter untouched so the cell falls through to
            # ADMITTED_UNTESTED (compute_primitive_states' own "else" below) instead of
            # DECLINED -- recording it as a decline would claim the lane refused this
            # primitive, which is false.
            pass
        else:
            tally["declined"] += 1
            tally["dtypes_declined"].add(dtype)
    return tallies, fail_reasons, seen_classes, attributed_classes


def enumerate_kernelspec_primitives(kernelspec_dir=KERNELSPEC_PRIMITIVE_DIR):
    """{"EXPR": {lowercase ExprOp enumerator, ...}, "TENSOR": {lowercase TensorOp enumerator}}
    straight from the `enum class ExprOp` / `enum class TensorOp` definitions under
    libnd4j/include/graph/kernelspec -- the static universe a (lane, primitive) cell can be
    ADMITTED_UNTESTED for even with zero test evidence anywhere, rather than silently absent.

    Comments are stripped (reusing strip_java_comments -- C++ and Java share // and /* */
    syntax) before splitting the enum body on ',', so a comma inside a doc comment (e.g. SHL's
    own "2^n, 0 once...") never manufactures a spurious enumerator; the last enumerator before
    the closing brace needs no trailing comma to be found (e.g. ExprOp's own CONVERT).
    """
    primitives = {family: set() for family in KERNELSPEC_ENUM_FAMILIES.values()}
    for path in sorted(kernelspec_dir.glob("*.h")):
        text = strip_java_comments(path.read_text(encoding="utf-8", errors="replace"))
        for cpp_name, body in KERNELSPEC_ENUM_BLOCK_RE.findall(text):
            family = KERNELSPEC_ENUM_FAMILIES[cpp_name]
            for token in body.split(","):
                name = token.split("=", 1)[0].strip()
                if KERNELSPEC_ENUMERATOR_RE.match(name):
                    primitives[family].add(name.lower())
    return primitives


def resolve_primitive(universe, family, primitive, aliases=None):
    """The catalog (EXPR|TENSOR, lowercase enumerator) a test case's (family, primitive) exercises.

    KernelPrimitiveValueTest names every case <family>/<primitive>: EXPR/TENSOR cases name the
    primitive directly, and every other family is a test DIMENSION applied to a primitive
    (LAYOUT/CONTRACT = TensorOp CONTRACT across operand layouts, MIXED/add.withF16 = ExprOp ADD
    over mixed operand types, PROMOTE/tanh, CONVERT/convert, EDGE/...). The case tokens are the
    enumerator's spelling in either case, with an optional '.variant' / '~variant' suffix. A token
    that names no catalog primitive keeps its own (family, primitive) row so its evidence is never
    dropped."""
    name = re.split(r"[.~]", primitive, maxsplit=1)[0].lower()
    name = (aliases or {}).get(name, name)
    if family in universe and name in universe[family]:
        return family, name
    for candidate in ("EXPR", "TENSOR"):
        if name in universe.get(candidate, ()):
            return candidate, name
    return family, primitive


def canonicalize_primitive_tallies(universe, case_tallies, fail_reasons, aliases=None):
    """Merge per-case tallies (and their FAIL reasons) onto the catalog primitive each case
    exercises (resolve_primitive), so one primitive is one grid row however many test families
    and spellings witnessed it."""
    merged = collections.defaultdict(new_primitive_case_tally)
    for (lane, family, primitive), tally in case_tallies.items():
        target = merged[(lane,) + resolve_primitive(universe, family, primitive, aliases)]
        for field, value in tally.items():
            if isinstance(value, set):
                target[field] |= value
            else:
                target[field] += value
    reasons = collections.defaultdict(collections.Counter)
    for (lane, family, primitive), counter in fail_reasons.items():
        reasons[(lane,) + resolve_primitive(universe, family, primitive, aliases)].update(counter)
    return merged, reasons


def compute_primitive_states(universe, case_tallies):
    """Per (lane, "family:primitive") state (see module-level primitives comment above).
    Returns (grid, lane_summary, lanes, rows) -- mirrors compute_delegation_grid_states's own
    4-tuple shape, since (like delegation-grid, unlike ops) the lane list isn't known from any
    separate catalog-merge step and must be derived here, from case evidence alone."""
    rows = sorted({(family, primitive) for family, names in universe.items() for primitive in names} |
                  {(family, primitive) for _lane, family, primitive in case_tallies})
    lanes = sorted({lane for lane, _family, _primitive in case_tallies})
    grid, lane_summary = {}, collections.defaultdict(collections.Counter)
    for family, primitive in rows:
        row_key = f"{family}:{primitive}"
        grid[row_key] = {}
        for lane in lanes:
            tally = case_tallies.get((lane, family, primitive))
            in_universe = primitive in universe.get(family, ())
            if tally and tally["fail"]:
                state = "DEFECT"
                note = f"FAIL dtypes: {','.join(sorted(tally['dtypes_fail']))}"
            elif tally and tally["pass"]:
                state = "CONFIRMED"
                note = f"PASS dtypes: {','.join(sorted(tally['dtypes_pass']))}"
            elif tally and tally["declined"]:
                state = "DECLINED"
                note = f"declined dtypes: {','.join(sorted(tally['dtypes_declined']))}"
            elif tally and tally["not_runnable"]:
                state = "NOT_RUNNABLE"
                note = f"not on this backend artifact, dtypes: {','.join(sorted(tally['dtypes_not_runnable']))}"
            else:
                state = "ADMITTED_UNTESTED"
                note = ("in KernelSpec catalog; no case evidence" if in_universe else
                        "evidence-only row; not in the ExprOp/TensorOp enum")
            cell = {"state": state, "note": note, "in_universe": in_universe,
                    "case_pass": tally["pass"] if tally else 0, "case_fail": tally["fail"] if tally else 0,
                    "case_fail_dtypes": sorted(tally["dtypes_fail"]) if tally else []}
            grid[row_key][lane] = cell
            # The summary counts catalog primitives only; evidence-only rows (the suite's
            # cross-cutting EDGE/SIZE/SHAPE/FUSED/LAYOUT checks) stay in the grid, uncounted.
            if in_universe:
                lane_summary[lane][state] += 1
    return grid, {lane: dict(counter) for lane, counter in lane_summary.items()}, lanes, rows


GRAD_OPS_ROOT = REPO / "nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/linalg/api/ops"
CLASS_DECL_RE = re.compile(r"(?:public|abstract|final|\s)*class\s+(\w+)(?:\s*<[^{]*?>)?\s+extends\s+(\w+)")
DODIFF_DECL_RE = re.compile(r"public\s+List<SDVariable>\s+doDiff\s*\([^)]*\)\s*\{")
THROW_HINT_RE = re.compile(
    r"throw\s+new\s+\w*(?:Unsupported|IllegalState)\w*Exception\b|not\s+supported|not\s+implemented",
    re.IGNORECASE)


# ---- native declarable dtype sweep worklist (native-sweep) ----
#
# NativeDeclarableDtypeSweepTest starts every failing cell's message with
# "<CLASS>: declarable/<op> dtype=<d>", and its report test prints one roll-up line per op before any
# case runs: "NATIVE_SWEEP_<CLASS> declarable/<op> cells=<n>". The CLASS token says who owns the fix, so
# `native-sweep` groups the failing cells by it -- per class, per op, with cell counts -- instead of
# leaving 4000+ cells as one flat failure number. A cell is a distinct (op, dtype). Grammar mirrored
# (not imported) by tools/coverage/op_coverage.py's build_native_sweep.
NATIVE_SWEEP_CLASS = "NativeDeclarableDtypeSweepTest"
NATIVE_SWEEP_FAILURE_CLASSES = (
    "NO_KERNELSPEC_ROW", "NEEDS_BUILDER", "CATALOG_DRIFT", "UNKNOWN_NATIVE_DTYPE_CODE", "NO_OUTPUTS",
    "OUTPUT_DTYPE_IGNORED", "REFERENCE_PATH_MISMATCH", "LADDER_MISMATCH", "NONDETERMINISTIC")
# Roll-up classes that report what the sweep DID exercise, not a failure (a worklist of zero cells).
NATIVE_SWEEP_INFO_CLASSES = ("OUTPUT_DTYPE_DRIVEN",)
NATIVE_SWEEP_UNCLASSIFIED = "UNCLASSIFIED"
NATIVE_SWEEP_FAILURE_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*): declarable/([A-Za-z0-9_.\-]+) dtype=([A-Za-z0-9_]+)")
NATIVE_SWEEP_ROLLUP_RE = re.compile(
    r"(?<![A-Za-z0-9_])NATIVE_SWEEP_([A-Z][A-Z0-9_]*) declarable/([A-Za-z0-9_.\-]+) cells=(\d+)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_native_sweep_failure(text):
    """(class, op, dtype) from a sweep failure message, or None when it has no class prefix.

    First match wins, so a message that merely quotes another failure later is attributed to its own
    leading class. Any UPPER_SNAKE token is accepted so a class the test adds tomorrow groups
    correctly before this tool is taught its name.
    """
    if not isinstance(text, str):
        return None
    m = NATIVE_SWEEP_FAILURE_RE.search(text)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def native_sweep_class_order(name):
    known = NATIVE_SWEEP_FAILURE_CLASSES
    return (0, known.index(name)) if name in known else (1, 0)


def new_native_sweep_backend():
    return {"cases": collections.Counter(), "cells": set(), "unclassified": 0,
            "classes": collections.defaultdict(lambda: collections.defaultdict(set)),
            "planned": collections.defaultdict(dict), "informational": collections.defaultdict(dict)}


def scan_native_sweep_results(paths, accumulators=None):
    """Fold the sweep's newest result per case from ~/.dl4j/test-results/*.jsonl into per-backend accumulators.

    A case's state is its newest outcome (keyed per backend, method and display name): the store is
    append-only across runs, so a FAIL recorded before a fix must not outlive the rerun that fixed it.
    `ts` is ISO-8601 UTC so string order is time order, and ties keep store order -- the same rule as
    scan_primitive_case_results. Every status is tallied under `cases`; only FAIL contributes cells.
    """
    accumulators = collections.defaultdict(new_native_sweep_backend) if accumulators is None else accumulators
    newest = {}
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "test" or (record.get("testClass") or "").rsplit(".", 1)[-1] != NATIVE_SWEEP_CLASS:
                    continue
                case_key = (record.get("backend") or "", record.get("testMethod") or "", record.get("displayName") or "")
                previous = newest.get(case_key)
                if previous is None or (record.get("ts") or "") >= (previous.get("ts") or ""):
                    newest[case_key] = record
    for (backend, _method, _display), record in newest.items():
        acc = accumulators[backend or "(unknown)"]
        status = record.get("status") or "UNKNOWN"
        acc["cases"][status] += 1
        if status != "FAIL":
            continue
        parsed = parse_native_sweep_failure(record.get("error"))
        if parsed is None:
            acc["unclassified"] += 1
            continue
        cls, op, dtype = parsed
        acc["classes"][cls][op].add(dtype)
        acc["cells"].add((op, dtype))
    return accumulators


def scan_native_sweep_logs(paths, backend, accumulators=None):
    """Fold surefire tee logs into the per-backend accumulator for `backend`.

    A tee log contributes (a) every classified failure message it prints -- deduplicated by
    (class, op, dtype), since surefire echoes a failure in more than one place -- and (b) the report
    test's NATIVE_SWEEP_<CLASS> roll-up lines, kept apart as `planned` (failure classes) or
    `informational` (NATIVE_SWEEP_INFO_CLASSES). It cannot supply case counts or unclassified
    failures: a console log has no per-case status. The result is the UNION with whatever other
    input was folded in, so pass only logs from the run being recorded.
    """
    accumulators = collections.defaultdict(new_native_sweep_backend) if accumulators is None else accumulators
    acc = accumulators[backend or "(unknown)"]
    for path in paths:
        for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            line = ANSI_RE.sub("", raw)
            rollup = NATIVE_SWEEP_ROLLUP_RE.search(line)
            if rollup:
                cls, op, cells = rollup.group(1), rollup.group(2), int(rollup.group(3))
                target = acc["informational"] if cls in NATIVE_SWEEP_INFO_CLASSES else acc["planned"]
                target[cls][op] = cells
                continue
            parsed = parse_native_sweep_failure(line)
            if parsed is not None:
                cls, op, dtype = parsed
                acc["classes"][cls][op].add(dtype)
                acc["cells"].add((op, dtype))
    return accumulators


def native_sweep_counts_list(by_class):
    """{class: {op: cells}} -> [{class, cells, ops, per_op:[{op, cells}]}], classes in the test's order."""
    out = []
    for cls, ops in by_class.items():
        per_op = sorted(({"op": op, "cells": n} for op, n in ops.items()), key=lambda i: (-i["cells"], i["op"]))
        out.append({"class": cls, "cells": sum(i["cells"] for i in per_op), "ops": len(per_op), "per_op": per_op})
    out.sort(key=lambda c: (native_sweep_class_order(c["class"]), -c["cells"], c["class"]))
    return out


def finalize_native_sweep(accumulators):
    """JSON-ready per-backend worklist: failing cells by class, then op, with dtype lists."""
    result = {}
    for backend, acc in sorted(accumulators.items()):
        classes = []
        for cls, ops in acc["classes"].items():
            per_op = sorted(({"op": op, "cells": len(dtypes), "dtypes": sorted(dtypes)} for op, dtypes in ops.items()),
                            key=lambda i: (-i["cells"], i["op"]))
            classes.append({"class": cls, "cells": sum(i["cells"] for i in per_op), "ops": len(per_op), "per_op": per_op})
        classes.sort(key=lambda c: (native_sweep_class_order(c["class"]), -c["cells"], c["class"]))
        result[backend] = {
            "cases": dict(sorted(acc["cases"].items())),
            "failing_cells": len(acc["cells"]) + acc["unclassified"],
            "unclassified": acc["unclassified"], "classes": classes,
            "planned": native_sweep_counts_list(acc["planned"]),
            "informational": native_sweep_counts_list(acc["informational"]),
        }
    return result


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def observation_time(entry):
    value = entry["timestamp"]
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float(value)


def fmt_opt(value):
    return "?" if value is None else str(value)


def short_sha(sha):
    return "unknown" if not sha else sha[:12]


def git_run(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info(roots):
    # HEAD includes staged and unstaged edits in one diff. Untracked source files are
    # framed by path and content hash too: git diff alone cannot identify those edits.
    sha = git_run("rev-parse", "HEAD").decode().strip()
    status = git_run("status", "--porcelain")
    diff = hashlib.sha256(git_run("diff", "--binary", "--no-ext-diff", "HEAD", "--", *roots))
    for name in sorted(git_run("ls-files", "--others", "--exclude-standard", "-z", "--", *roots).split(b"\0")):
        if name:
            diff.update(b"\0untracked\0" + name + b"\0")
            diff.update(sha256_file(REPO / os.fsdecode(name)).encode())
    status_hash, diff_hash = hashlib.sha256(status).hexdigest(), diff.hexdigest()
    return {"sha": sha, "dirty": bool(status.strip()), "dirty_files": len(status.splitlines()),
            "status_sha256": status_hash, "status_hash": status_hash[:12],
            "source_roots": roots, "source_diff_sha256": diff_hash, "source_diff_hash": diff_hash[:12]}


def stamp_entry(entry, entries, ledger_dir, evidence=None, commit=None):
    kind = entry["kind"]
    roots = ([str(GRAD_OPS_ROOT.relative_to(REPO))] if kind == "grad" else
             ["platform-tests"] if kind == "tests" else
             ["libnd4j/include", "platform-tests"] if kind in ("ops", "delegation-grid", "native-sweep") else
             ["libnd4j/include/graph/kernelspec"] if kind == "primitives" else
             ["libnd4j/include"])
    entry["id"] = uuid.uuid4().hex
    previous = previous_entry(entries, kind, entry.get("backend"))
    entry["parent_id"] = previous.get("id") if previous else None
    entry["recorder_version"] = RECORDER_VERSION
    entry["recorder_sha256"] = hashlib.sha256(b"".join(
        (Path(__file__).parent / name).read_bytes() for name in
        ("coverage_ledger.py", "coverage_tables.py", "delegation_source.py", "coverage_summary.py"))).hexdigest()
    entry["recorded_at"] = utc_now()
    entry["git"] = git_info(roots)
    if commit:
        entry["recording_git"] = entry["git"]
        entry["git"] = {"sha": commit, "dirty": None, "dirty_files": None,
                        "status_hash": None, "source_diff_hash": None, "source_roots": roots,
                        "status_sha256": None, "source_diff_sha256": None,
                        "state": "historical working tree not captured; see recording_git for import tree"}
    entry["artifact"] = resolve_artifact(entry.get("backend") or "nd4j-native")
    entry["artifact_scope"] = "recording-time"
    if evidence is None:
        evidence = Path(ledger_dir) / "reports" / (entry["id"] + ".json")
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(entry, sort_keys=True) + "\n", encoding="utf-8")
    entry["report"] = str(Path(evidence).resolve())
    entry["report_sha256"] = sha256_file(evidence)
    if entry.get("gate_log"):
        entry["gate_log_sha256"] = sha256_file(entry["gate_log"])
    if entry.get("log"):
        entry["log_sha256"] = sha256_file(entry["log"])
    return previous


def resolve_artifact(backend, m2_repo=DEFAULT_M2_REPO):
    # No build runs here: the newest matching jar under ~/.m2 is exactly the one platform-tests'
    # <classifier>${platform.classifier}</classifier> dependency on backend.artifactId resolves
    # for the next `mvn test` in ordinary single-version local development.
    if not m2_repo.is_dir():
        return None
    candidates = [p for p in m2_repo.rglob(f"{backend}-*.jar")
                  if not p.name.endswith(("-sources.jar", "-javadoc.jar"))]
    if not candidates:
        return None
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    before = newest.stat()
    digest = hashlib.sha256()
    with open(newest, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    after = newest.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"backend artifact changed while hashing: {newest}")
    mtime = datetime.datetime.fromtimestamp(after.st_mtime, tz=datetime.timezone.utc)
    return {"path": str(newest), "mtime": mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mtime_ns": after.st_mtime_ns, "size_bytes": after.st_size, "sha256": digest.hexdigest()}


# ---- catalog report parsing (record) ----

def catalog_lane_stats(cells, rows):
    """({lane: tallies}, rows admitted on no lane) of {(lane, row, dtype): (verdict, cause)} over `rows`.

    A cell lands in exactly one bucket, so a lane's buckets sum to its cell total and no cell can
    disappear from the denominator: admitted (a verdict in coverage_tables.ADMIT), SUPPLY (the lane
    runs the row's native op as a native region), NATIVE_DEFERRED, DEVICE_BUILD_UNVERIFIED (an
    unverified device build is evidence of nothing) or declined. Only an admitted cell makes a row
    `rows_any` on its lane: a row whose cells are all SUPPLY or NATIVE_DEFERRED is admitted on no
    lane (ADR-0184 section 6). `decline_causes` tallies the causes of the declined and unverified
    cells, never of a native handoff.
    """
    def topic(cause):
        return cause.split(":")[0] + ":" + (cause.split(":")[1] if ":" in cause else "")

    lane_stats = {}
    row_admits_any_lane = collections.defaultdict(set)
    for lane in sorted({key[0] for key in cells}):
        admit = supply = native_deferred = decline = unverified = 0
        decline_causes = collections.Counter()
        row_admitted = collections.defaultdict(set)
        for (l, row, dtype), (verdict, cause) in cells.items():
            if l != lane:
                continue
            ok = verdict in coverage_tables.ADMIT
            row_admitted[row].add(ok)
            if ok:
                admit += 1
                row_admits_any_lane[row].add(lane)
            elif verdict == "SUPPLY":
                supply += 1
            elif verdict == "NATIVE_DEFERRED":
                native_deferred += 1
            elif verdict == coverage_summary.UNVERIFIED_VERDICT:
                unverified += 1
                decline_causes[topic(cause)] += 1
            else:
                decline += 1
                decline_causes[topic(cause)] += 1
        rows_any_names = sorted(r for r, flags in row_admitted.items() if True in flags)
        rows_none = sum(1 for flags in row_admitted.values() if True not in flags)
        lane_stats[lane] = {
            "rows_any": len(rows_any_names),
            "rows_any_names": rows_any_names,
            "rows_none": rows_none,
            "cells_admit": admit,
            "cells_supply": supply,
            "cells_native_deferred": native_deferred,
            "cells_decline": decline,
            "cells_unverified": unverified,
            "decline_causes": dict(sorted(decline_causes.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
    return lane_stats, sorted(r for r in rows if not row_admits_any_lane[r])


def parse_catalog_report(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = [re.sub(r"^\[(?:INFO|ERROR|WARNING)\] ?", "", line) for line in text.splitlines()]
    text = "\n".join(lines)
    issue_count = specs_checked = None
    issues = []
    for i, line in enumerate(lines):
        m = CROSS_CHECK_HEADER_RE.search(line)
        if not m:
            continue
        issue_count, specs_checked = int(m.group(1)), int(m.group(2))
        for later in lines[i + 1:]:
            im = ISSUE_LINE_RE.match(later)
            if not im:
                break
            issues.append({"kind": im.group(1), "spec_name": im.group(2),
                            "lookup_name": im.group(3), "detail": im.group(4)})
        break

    coverage_errors, reference_errors = [], []
    for line in lines:
        m = COVERAGE_ERROR_RE.match(line)
        if m and m.group(1) not in coverage_errors:
            coverage_errors.append(m.group(1))
        m = REFERENCE_ERROR_RE.match(line)
        if m and m.group(1) not in reference_errors:
            reference_errors.append(m.group(1))

    cells = {}
    conflicts = 0
    for line in lines:
        if not line.startswith("COVERAGE "):
            continue
        m = VERDICT_RE.fullmatch(line)
        if not m:
            raise ValueError(f"malformed COVERAGE line: {line}")
        lane, row, dtype, verdict, cause = m.group(1, 2, 3, 4, 5)
        key = (lane, row, dtype)
        value = (verdict, cause or "")
        if key in cells and cells[key] != value:
            conflicts += 1
        cells[key] = value

    tables = coverage_tables.parse_tables(text)
    if not coverage_tables.unpack_tables(tables)["records"] and issue_count is None and not (coverage_errors or reference_errors):
        raise ValueError("report contains no catalog or coverage records")
    rows = sorted(coverage_tables.row_view({"coverage_tables": tables}))
    lane_stats, no_lane_rows = catalog_lane_stats(cells, rows)

    return {
        "catalog": {"issue_count": issue_count, "specs_checked": specs_checked, "issues": issues},
        "errors": {"coverage_error": coverage_errors, "reference_error": reference_errors},
        "lanes": lane_stats,
        "no_lane_rows": no_lane_rows,
        "conflicting_cells": conflicts,
        "coverage_tables": tables,
        "coverage_scope": "rows" if rows else "catalog-only (lane measurement absent)",
    }


def issue_key(issue):
    return f"[{issue['kind']}] {issue['spec_name']}"


# ---- surefire log parsing (tests, and record's optional --gate-log) ----

# platform-tests' test sources: where a class run_test_batch.sh names by its simple name is found.
TEST_SOURCES = REPO / "platform-tests/src/test/java"


def qualified_test_class(name, source_root=TEST_SOURCES):
    """The fully qualified name of a test class named simply or qualified. A simple name must name exactly one
    source below source_root (SharedCatalogReportBypassGuardTest holds every shared-fork class to that)."""
    if "." in name:
        return name
    matches = sorted(Path(source_root).rglob(name + ".java"))
    if len(matches) != 1:
        raise ValueError(f"shared-fork class {name} names {len(matches)} sources below {source_root}, not one")
    return ".".join(matches[0].relative_to(source_root).with_suffix("").parts)


def parse_tests_log(text, shared_fork_classes=(), source_root=TEST_SOURCES):
    """shared_fork_classes: the classes of a stage run_test_batch.sh ran in one JVM. When that JVM ended before its
    last class, each one it never started is recorded NOT_RUN, a failing class."""
    classes, cases, last_cases, crashed = {}, {}, {}, {}
    pending_case = None
    crash_block = False
    fork_ended = False
    exit_code = None
    crash_reason = "fork terminated without a class summary"
    for raw in text.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
        start = re.search(r"BaseND4JTest - ([\w.$]+)\.([\w$]+)(?:\([^:]*\))?$", line)
        if start:
            last_cases[start[1].rsplit(".", 1)[-1]] = start[1] + "." + start[2]
        running = re.match(r"\[INFO\]\s+Running ([\w.$]+)$", line)
        if running:
            classes.setdefault(running[1], {"tests": None, "failures": None, "errors": None,
                                           "skipped": None, "status": "INCOMPLETE"})
        m = CLASS_SUMMARY_RE.match(line)
        if m:
            tests, failures, errors, skipped, cls = m.groups()
            classes[cls] = {"tests": int(tests), "failures": int(failures),
                            "errors": int(errors), "skipped": int(skipped),
                            "status": "FAILED" if int(failures) + int(errors) else "PASSED"}
            pending_case = None
        m = FAILING_TEST_RE.match(line)
        if m:
            pending_case = m[1]
            owner = pending_case.split("(", 1)[0].rsplit(".", 1)[0]
            cases[pending_case] = {"class": owner, "cause": "", "causes": []}
            continue
        if pending_case:
            cause = re.sub(r"^\[ERROR\]\s*", "", line)
            if cause and not cause.startswith(("at ", "...")):
                detail = cases[pending_case]
                if not detail["cause"]:
                    detail["cause"] = cause
                elif detail["cause"].endswith(":") and not cause.startswith(("Caused by:", "Suppressed:")):
                    detail["cause"] += " " + cause
                    if detail["causes"]:
                        detail["causes"][0] = detail["cause"]
                if not detail["causes"] or cause.startswith(("Caused by:", "Suppressed:")):
                    detail["causes"].append(cause)
            if not line or line.startswith(("[INFO]", "[ERROR] Tests run:")):
                pending_case = None
        code = re.search(r"Process Exit Code:\s*(-?\d+)", line)
        if code:
            exit_code = int(code[1])
        if "The forked VM terminated without properly saying goodbye" in line or "There was a timeout" in line:
            crash_reason = re.sub(r"^\[ERROR\]\s*", "", line)
            fork_ended = True
        if "Crashed tests:" in line:
            crash_block = True
            fork_ended = True
            continue
        if crash_block:
            cls = re.fullmatch(r"(?:\[ERROR\]\s*)?([\w$]+(?:\.[\w$]+)+)", line)
            if cls:
                crashed[cls[1]] = (exit_code, crash_reason)
            else:
                crash_block = False
    for cls, (code, cause) in crashed.items():
        c = classes.setdefault(cls, {"tests": None, "failures": None, "errors": None, "skipped": None})
        signum = (-code if code is not None and code < 0 else code - 128 if code and code > 128 else None)
        try:
            signame = signal.Signals(signum).name if signum else None
        except ValueError:
            signame = None
        c.update(status="CRASHED", exit_code=code, signal=signame, signal_number=signum,
                 last_test_case=last_cases.get(cls.rsplit(".", 1)[-1]), cause=cause)
    # A shared fork's classes that never started leave no line at all: never silently absent.
    if shared_fork_classes and fork_ended:
        started = {cls.rsplit(".", 1)[-1] for cls in classes}
        crashed_in = ", ".join(sorted(crashed)) or "an unnamed class"
        for name in shared_fork_classes:
            if name.rsplit(".", 1)[-1] in started:
                continue
            classes[qualified_test_class(name, source_root)] = {
                "tests": None, "failures": None, "errors": None, "skipped": None, "status": "NOT_RUN",
                "cause": f"not run: the shared fork crashed in {crashed_in} before this class started ({crash_reason})"}
    for cls, c in classes.items():
        c["failing_cases"] = {key: value for key, value in cases.items() if value["class"] == cls}
        if c["status"] in ("CRASHED", "INCOMPLETE", "NOT_RUN"):
            cases[cls + "#" + c["status"]] = {"class": cls, "cause": c.get("cause", "class summary absent")}
    failing = sorted(cases)
    totals = {key: sum(c[key] or 0 for c in classes.values()) for key in ("tests", "failures", "errors", "skipped")}
    totals.update(classes=len(classes), passing_classes=sum(c["status"] == "PASSED" for c in classes.values()),
                  failing_classes=sum(c["status"] != "PASSED" for c in classes.values()),
                  crashed_classes=len(crashed), failing_cases=len(failing),
                  not_run_classes=sum(c["status"] == "NOT_RUN" for c in classes.values()))
    return {"classes": classes, "failing_tests": failing, "case_failures": cases, "totals": totals}


# ---- gradient-coverage static census (grad) ----

def strip_java_comments(text):
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def extract_method_body(text, sig_re):
    m = sig_re.search(text)
    if not m:
        return None
    brace = text.find("{", m.end() - 1)
    if brace < 0:
        return None
    depth, i = 0, brace
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i]
        i += 1
    return None


def throws_only(body):
    stripped = strip_java_comments(body)
    if "return " in stripped or "return(" in stripped:
        return False
    return bool(THROW_HINT_RE.search(stripped))


def census_grad(root=GRAD_OPS_ROOT):
    class_extends, class_file, class_abstract, class_dodiff_body = {}, {}, set(), {}
    for path in sorted(root.rglob("*.java")):
        text = path.read_text(encoding="utf-8", errors="replace")
        m = CLASS_DECL_RE.search(strip_java_comments(text))
        if not m:
            continue
        name, parent = m.group(1), m.group(2)
        class_file[name] = str(path.relative_to(REPO))
        class_extends[name] = parent
        if "abstract" in m.group(0):
            class_abstract.add(name)
        body = extract_method_body(text, DODIFF_DECL_RE)
        if body is not None:
            class_dodiff_body[name] = body
    # The two real roots terminate the extends-chain walk below; they are themselves declared
    # as "extends DifferentialFunction" in their own files, so this is normally redundant --
    # kept as the explicit, documented termination in case either file is ever not scanned.
    class_extends.setdefault("BaseOp", "DifferentialFunction")
    class_extends.setdefault("DynamicCustomOp", "DifferentialFunction")

    def is_differential_function(name, seen=None):
        if name == "DifferentialFunction":
            return True
        seen = seen or set()
        if name in seen or name not in class_extends:
            return False
        seen.add(name)
        return is_differential_function(class_extends[name], seen)

    def nearest_dodiff(name, seen=None):
        seen = seen or set()
        if name is None or name in seen:
            return None
        seen.add(name)
        if name in class_dodiff_body:
            return name, class_dodiff_body[name]
        return nearest_dodiff(class_extends.get(name), seen)

    missing, throwing, total, class_status = [], [], 0, {}
    for name in sorted(class_extends):
        if name in class_abstract or not is_differential_function(name):
            continue
        total += 1
        class_status[name] = "IMPLEMENTED"
        own = class_dodiff_body.get(name)
        if own is None:
            found = nearest_dodiff(class_extends.get(name))
            if found and throws_only(found[1]):
                missing.append(f"{name} ({class_file[name]}) inherits {found[0]}.doDiff")
                class_status[name] = "MISSING"
        elif throws_only(own):
            throwing.append(f"{name} ({class_file[name]})")
            class_status[name] = "THROWING"

    missing.sort()
    throwing.sort()
    return {
        "total_classes": total,
        "class_status": class_status,
        "missing_dodiff": missing,
        "throwing_dodiff": throwing,
        "counts": {"missing": len(missing), "throwing": len(throwing), "total_gap": len(missing) + len(throwing)},
    }


# ---- ledger storage ----

# source-summary: source_census.py's backend x lane implementation census (written by native_build.sh and
# kernelspec_gate.sh after a successful verdict; read back by source_census.py for its delta and carried artifacts)
LEDGER_KINDS = ("catalog", "grad", "tests", "delegation-src", "ops", "delegation-grid", "primitives",
                "native-sweep", "source-summary")


def read_entries(ledger_path):
    if not ledger_path.exists():
        return []
    entries = []
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for line in fh:
            # Every entry is appended with its newline in one write (append_entry): a last line
            # without one is an append still in progress, not an entry yet.
            if not line.endswith("\n"):
                break
            line = line.strip()
            if line:
                entry = json.loads(line)
                if not isinstance(entry, dict) or entry.get("kind") not in LEDGER_KINDS:
                    raise ValueError(f"invalid ledger entry at {ledger_path}:{len(entries) + 1}")
                entry.setdefault("id", "legacy-" + hashlib.sha256(line.encode()).hexdigest())
                entries.append(entry)
    return entries


def append_entry(ledger_path, entry):
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    # The whole line (body and newline) goes out in ONE write() on an O_APPEND descriptor, so
    # another appender can never land between the body and its newline. Only a short write (a
    # full disk, a signal) needs another call, hence the loop.
    data = (json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(ledger_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def grad_history(entry, entries):
    history = {}
    series = sorted([e for e in entries if e is not entry and e.get("kind") == "grad" and
                     observation_time(e) <= observation_time(entry)] + [entry], key=observation_time)
    for snapshot in series:
        states = dict(snapshot.get("class_status", {}))
        for key, state in (("missing_dodiff", "MISSING"), ("throwing_dodiff", "THROWING")):
            states.update({c.split(" ", 1)[0]: state for c in snapshot.get(key, [])})
        observation = {"timestamp": snapshot["timestamp"], "id": snapshot.get("id"),
                       "sha": snapshot.get("git", {}).get("sha")}
        for name, state in states.items():
            seen = {**observation, "status": state}
            item = history.setdefault(name, {"first_seen": seen})
            item["last_seen"] = seen
            prefix = "implemented" if state == "IMPLEMENTED" else "gap"
            item.setdefault("first_" + prefix + "_seen", seen)
            item["last_" + prefix + "_seen"] = seen
    entry["class_history"] = history
    return entry


def previous_entry(entries, kind, backend=None, log_dir=None):
    """Newest entry of `kind` (and `backend`); with log_dir, only an entry whose `log` lies below
    that directory (the entries of one batch run)."""
    if isinstance(entries, LedgerView):
        return entries.latest(kind, backend, log_dir)
    for entry in reversed(entries):
        if entry.get("kind") != kind:
            continue
        if backend is not None and entry.get("backend") != backend:
            continue
        if log_dir is not None and not str(entry.get("log", "")).startswith(run_dir_prefix(log_dir)):
            continue
        return entry
    return None


def catalog_backends(entries):
    if isinstance(entries, LedgerView):
        return entries.backends("catalog")
    return sorted({e["backend"] for e in entries if e.get("kind") == "catalog"})


_KIND_TOKEN_RE = re.compile(rb'"kind"\s*:\s*"(' + b"|".join(re.escape(k.encode()) for k in LEDGER_KINDS) + rb')"')
_BACKEND_STRING_RE = re.compile(rb'"backend"\s*:\s*("(?:[^"\\]|\\.)*")')
_ENTRY_START_RE = re.compile(rb"\s*\{")


class LedgerView:
    """Lazy, exact replacement for read_entries() where a recorder only asks "newest entry of this
    kind (and backend)": the ledger is hundreds of MB, one ops entry alone is ~9 MB, and parsing
    every line (20 s, 5.6 GB RSS) to answer a handful of previous_entry() lookups dominated every
    recorder run.

    One raw pass over the bytes records (offset, length, kind tokens present) per line without
    decoding or parsing anything. latest()/backends()/of_kinds() then parse only candidate lines,
    newest first, and keep a candidate only if the PARSED top-level entry matches. The raw token test
    is a superset test (json.dumps writes `"kind": "<k>"` for every entry of kind <k>, so a matching
    entry always contains the token), and the parsed check is the exact one, so the result equals
    previous_entry(read_entries(path), kind, backend) whatever the key order or the nesting of the
    entry (nested "kind"/"backend" keys inside rows/lanes are rejected by the parse).

    Validation differs from read_entries only in depth: a non-blank line must look like a JSON
    object that carries a known kind token (catches truncated and interleaved appends, reporting the
    same "invalid ledger entry at <path>:<n>" error); a line that is selected is parsed and fully
    validated. A syntactically broken line that no query selects is not parsed. Lines are never
    cached across processes: nothing is persisted, so there is nothing to invalidate."""

    def __init__(self, ledger_path):
        self.path = Path(ledger_path)
        self._lines = []      # (offset, length, frozenset(kind tokens)) per non-blank line, file order
        self._loaded = {}     # line index -> parsed entry; the same object on every request, like a list
        if self.path.exists():
            self._scan()

    def _scan(self):
        with open(self.path, "rb") as fh:
            offset = 0
            for raw in fh:
                if not raw.endswith(b"\n"):
                    break  # an append still in progress (see read_entries)
                length = len(raw)
                if not raw.isspace():
                    kinds = frozenset(m.group(1).decode() for m in _KIND_TOKEN_RE.finditer(raw))
                    if not (kinds and _ENTRY_START_RE.match(raw) and raw[-64:].rstrip().endswith(b"}")):
                        raise ValueError(f"invalid ledger entry at {self.path}:{len(self._lines) + 1}")
                    self._lines.append((offset, length, kinds))
                offset += length

    def _read(self, index):
        offset, length, _kinds = self._lines[index]
        with open(self.path, "rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    def _entry(self, index):
        entry = self._loaded.get(index)
        if entry is None:
            line = self._read(index).decode("utf-8").strip()
            entry = json.loads(line)
            if not isinstance(entry, dict) or entry.get("kind") not in LEDGER_KINDS:
                raise ValueError(f"invalid ledger entry at {self.path}:{index + 1}")
            entry.setdefault("id", "legacy-" + hashlib.sha256(line.encode()).hexdigest())
            self._loaded[index] = entry
        return entry

    def latest(self, kind, backend=None, log_dir=None):
        token = None if backend is None else re.compile(
            rb'"backend"\s*:\s*' + re.escape(json.dumps(backend).encode()))
        log_token = None if log_dir is None else re.compile(
            rb'"log"\s*:\s*' + re.escape(json.dumps(run_dir_prefix(log_dir)).encode()[:-1]))
        for index in range(len(self._lines) - 1, -1, -1):
            if kind not in self._lines[index][2]:
                continue
            raw = None
            if token is not None or log_token is not None:
                raw = self._read(index)
                if token is not None and not token.search(raw):
                    continue
                if log_token is not None and not log_token.search(raw):
                    continue
            entry = self._entry(index)
            if entry.get("kind") == kind and (backend is None or entry.get("backend") == backend) and (
                    log_dir is None or str(entry.get("log", "")).startswith(run_dir_prefix(log_dir))):
                return entry
        return None

    def backends(self, kind):
        """sorted({e["backend"] for e in read_entries(path) if e.get("kind") == kind})"""
        seen = set()
        for index, (_offset, _length, kinds) in enumerate(self._lines):
            if kind in kinds:
                seen.update(json.loads(m.group(1)) for m in _BACKEND_STRING_RE.finditer(self._read(index)))
        return sorted(b for b in seen if self.latest(kind, b) is not None)

    def of_kinds(self, *kinds):
        """[e for e in read_entries(path) if e.get("kind") in kinds], parsing only candidate lines."""
        wanted = set(kinds)
        entries = (self._entry(i) for i, line in enumerate(self._lines) if wanted & line[2])
        return [e for e in entries if e.get("kind") in wanted]


# ---- markdown rendering + deltas ----

def catalog_lane_view(entry):
    """({lane: tallies}, rows admitted on no lane) of a catalog entry under the one admitted definition.

    Derived from the cells the entry recorded, so an entry tallied under an older definition (recorder
    version 3 counted a SUPPLY or NATIVE_DEFERRED cell as admitted) reads the same way as a new one in
    every view and delta. An entry that kept no cell table has only the tallies it stored, used as they are."""
    cells = {(lane, row, dtype): (verdict, cause)
             for lane, row, dtype, verdict, cause, _reason in coverage_tables.records(entry, "CELL")}
    if not cells:
        return entry["lanes"], entry["no_lane_rows"]
    return catalog_lane_stats(cells, sorted(coverage_tables.row_view(entry)))


def catalog_admission_view(entry):
    """({lane: rows the lane admits}, rows admitted on no lane) of a catalog entry, from catalog_lane_view."""
    lane_stats, no_lane_rows = catalog_lane_view(entry)
    return {lane: set(stats.get("rows_any_names", [])) for lane, stats in lane_stats.items()}, set(no_lane_rows)


def catalog_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous catalog entry for this backend."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    lines.append(f"- issue_count: {fmt_opt(previous['catalog']['issue_count'])} -> "
                 f"{fmt_opt(entry['catalog']['issue_count'])}")

    prev_issues = {issue_key(i) for i in previous["catalog"]["issues"]}
    cur_issues = {issue_key(i) for i in entry["catalog"]["issues"]}
    fixed, new = sorted(prev_issues - cur_issues), sorted(cur_issues - prev_issues)
    if fixed:
        lines.append(f"- issues fixed ({len(fixed)}): {', '.join(fixed)}")
    if new:
        lines.append(f"- issues new ({len(new)}): {', '.join(new)}")

    for kind in ("coverage_error", "reference_error"):
        prev_msgs, cur_msgs = set(previous["errors"][kind]), set(entry["errors"][kind])
        if not prev_msgs and cur_msgs:
            lines.append(f"- {kind.upper()} appeared: {', '.join(sorted(cur_msgs))}")
        elif prev_msgs and not cur_msgs:
            lines.append(f"- {kind.upper()} cleared (was: {', '.join(sorted(prev_msgs))})")
        elif prev_msgs != cur_msgs:
            lines.append(f"- {kind.upper()} changed: {', '.join(sorted(cur_msgs))}")

    previous_admits, prev_no_lane = catalog_admission_view(previous)
    current_admits, cur_no_lane = catalog_admission_view(entry)
    added, removed = sorted(cur_no_lane - prev_no_lane), sorted(prev_no_lane - cur_no_lane)
    if added:
        lines.append(f"- no-lane rows added ({len(added)}): {', '.join(added)}")
    if removed:
        lines.append(f"- no-lane rows removed ({len(removed)}): {', '.join(removed)}")

    for lane in sorted(set(previous_admits) | set(current_admits)):
        prev_names = previous_admits.get(lane, set())
        cur_names = current_admits.get(lane, set())
        gained, lost = sorted(cur_names - prev_names), sorted(prev_names - cur_names)
        if gained:
            lines.append(f"- {lane} rows gained ({len(gained)}): {', '.join(gained)}")
        if lost:
            lines.append(f"- {lane} rows lost ({len(lost)}): {', '.join(lost)}")
    if len(lines) == 3:
        lines.append("No change.")
    return lines


def render_catalog_markdown(ledger_dir, backend, entry, previous):
    git = entry["git"]
    lines = coverage_tables.lineage_header(entry) + [f"# KernelSpec coverage -- {backend}", "",
             f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).",
             f"Git: {short_sha(git['sha'])}" + (f" +{git['dirty_files']} dirty" if git["dirty_files"] else "")]
    artifact = entry["artifact"]
    if artifact:
        lines.append(f"Artifact: `{artifact['path']}` sha256={artifact['sha256'][:12]} mtime={artifact['mtime']}")
    else:
        lines.append("Artifact: not resolved (no matching jar found under the configured Maven repo)")
    cat = entry["catalog"]
    lines.append("")
    lines.append(f"Catalog: {fmt_opt(cat['issue_count'])} issue(s) over {fmt_opt(cat['specs_checked'])} "
                 f"spec(s) checked.")
    errs = entry["errors"]
    if errs["coverage_error"] or errs["reference_error"]:
        lines.append("")
        lines.append("**ERROR STATE**")
        for msg in errs["coverage_error"]:
            lines.append(f"- COVERAGE_ERROR: {msg}")
        for msg in errs["reference_error"]:
            lines.append(f"- REFERENCE_ERROR: {msg}")
    row_states = coverage_matrix.row_states(entry)
    lines.append("")
    lines.append("## Row coverage (ADR-0168 section 8)")
    lines.append("")
    lines.append("Counts of ROWS per lane (a row counts once, not once per dtype); states from "
                 + ("the census COVERAGE_ROW records." if coverage_matrix.has_row_records(entry)
                    else "the dtype cells (this census carries no COVERAGE_ROW records)."))
    lines.append("")
    for lane in sorted(row_states):
        counts = collections.Counter(row_states[lane].values())
        lines.append(f"- {lane}: rows={len(row_states[lane])} implemented={counts[coverage_matrix.IMPLEMENTED]} "
                     f"native region={counts[coverage_matrix.NATIVE_REGION]} native={counts[coverage_matrix.NATIVE]} "
                     f"native-deferred={counts[coverage_matrix.NATIVE_DEFERRED]} "
                     f"device-unverified={counts[coverage_matrix.DEVICE_UNVERIFIED]}")
    if not row_states:
        lines.append("No lane measurement in this entry.")
    lines.append("")
    lines.append("Per-dtype table below: `rows_any` and `cells_admit` count admitted cells only "
                 "(coverage_tables.ADMIT, ADR-0184 section 6); a native SUPPLY or NATIVE_DEFERRED cell is never "
                 "admitted and has its own column.")
    lines.append("")
    lane_stats, no_lane_rows = catalog_lane_view(entry)
    lines.append("| lane | rows_any | rows_none | cells_admit | cells_supply | cells_native_deferred | "
                 "cells_decline | cells_unverified | top decline causes |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for lane in sorted(lane_stats):
        s = lane_stats[lane]
        causes = ", ".join(f"{c}({n})" for c, n in list(s["decline_causes"].items())[:6])
        # An entry that kept no cell table keeps only the tallies it stored: a tally it never stored is unknown.
        late = {key: s.get(key, "n/a") for key in ("cells_supply", "cells_native_deferred", "cells_unverified")}
        lines.append(f"| {lane} | {s['rows_any']} | {s['rows_none']} | {s['cells_admit']} | "
                     f"{late['cells_supply']} | {late['cells_native_deferred']} | "
                     f"{s['cells_decline']} | {late['cells_unverified']} | {causes} |")
    lines.append("")
    lines.append(f"Rows admitted on no lane: {len(no_lane_rows)}")
    unverified_total = sum(s.get("cells_unverified", 0) for s in lane_stats.values())
    if unverified_total:
        lines.append("")
        lines.append(f"Device-build-unverified cells (own verdict; not admitted, not declined): {unverified_total}")
    if entry["conflicting_cells"]:
        lines.append(f"Conflicting cell lines seen while parsing: {entry['conflicting_cells']}")
    lines.extend(catalog_delta_section(entry, previous))
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / f"latest-{backend}.md", "\n".join(lines) + "\n")


def grad_delta_section(entry, previous):
    if previous is None:
        lines = ["", "## Delta", "", "No previous grad entry; implemented at first sight is not a measured fix."]
    else:
        lines = grad_gap_delta(entry, previous)
    lines += ["", "## Per-class observation lineage", "",
              "First/last seen describe observations, not the time a fix was authored.", ""]
    def seen(value):
        if not value:
            return "none"
        return f"{value['timestamp']} {value.get('status')} [{value.get('id') or 'legacy'}]"
    lines += coverage_tables.table(["class", "first seen", "last seen", "first gap", "last gap", "first implemented"],
        [(name, seen(h['first_seen']), seen(h['last_seen']), seen(h.get('first_gap_seen')),
          seen(h.get('last_gap_seen')), seen(h.get('first_implemented_seen')))
         for name, h in sorted(entry.get("class_history", {}).items())])
    return lines


def grad_gap_delta(entry, previous):
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    for label, prev_list, cur_list in (("missing", previous["missing_dodiff"], entry["missing_dodiff"]),
                                        ("throwing", previous["throwing_dodiff"], entry["throwing_dodiff"])):
        prev_set, cur_set = set(prev_list), set(cur_list)
        fixed, new = sorted(prev_set - cur_set), sorted(cur_set - prev_set)
        if fixed:
            lines.append(f"- {label} fixed ({len(fixed)}): {', '.join(fixed)}")
        if new:
            lines.append(f"- {label} newly found ({len(new)}): {', '.join(new)}")
    if len(lines) == 3:
        lines.append("No change.")
    return lines


def render_grad_markdown(ledger_dir, entry, previous):
    lines = coverage_tables.lineage_header(entry) + ["# Gradient coverage census", "",
             f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).", "",
             f"Classes extending DifferentialFunction scanned: {entry['total_classes']}",
             f"Missing doDiff (inherits a throwing default): {entry['counts']['missing']}",
             f"doDiff present but throws: {entry['counts']['throwing']}",
             f"Total gap: {entry['counts']['total_gap']}", "",
             "## Missing doDiff"]
    lines.extend(f"- {c}" for c in entry["missing_dodiff"]) if entry["missing_dodiff"] else lines.append("(none)")
    lines.append("")
    lines.append("## Throwing doDiff")
    lines.extend(f"- {c}" for c in entry["throwing_dodiff"]) if entry["throwing_dodiff"] else lines.append("(none)")
    lines.extend(grad_delta_section(entry, previous))
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / "latest-grad.md", "\n".join(lines) + "\n")


def tests_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous tests entry for this backend."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    prev_failing, cur_failing = set(previous["failing_tests"]), set(entry["failing_tests"])
    newly_failing = sorted(cur_failing - prev_failing)
    # Absence from a subset run is not evidence of a passing test.
    newly_passing = sorted(t for t in prev_failing - cur_failing if
                           previous.get("case_failures", {}).get(t, {}).get("class") in entry["classes"] and
                           entry["classes"][previous["case_failures"][t]["class"]].get("status") == "PASSED")
    if newly_failing:
        lines.append(f"- newly failing ({len(newly_failing)}): {', '.join(newly_failing)}")
    if newly_passing:
        lines.append(f"- newly passing ({len(newly_passing)}): {', '.join(newly_passing)}")
    prev_classes, cur_classes = set(previous["classes"]), set(entry["classes"])
    for cls in sorted(cur_classes - prev_classes):
        lines.append(f"- new class: {cls}")
    for cls in sorted(prev_classes - cur_classes):
        lines.append(f"- class no longer present: {cls}")
    for cls in sorted(cur_classes & prev_classes):
        before = previous["classes"][cls].get("status", "FAILED" if
                 (previous["classes"][cls].get("failures") or 0) + (previous["classes"][cls].get("errors") or 0) else "PASSED")
        after = entry["classes"][cls].get("status")
        if before != after:
            lines.append(f"- class status: {cls}: {before} -> {after}")
    lines.append(f"- failing classes (crashes included): {previous.get('totals', {}).get('failing_classes', '?')} -> "
                 f"{entry.get('totals', {}).get('failing_classes', '?')}")
    if len(lines) == 3:
        lines.append("No change.")
    return lines


def render_tests_markdown(ledger_dir, backend, entry, previous):
    lines = coverage_tables.lineage_header(entry) + [f"# Test results -- {backend}", "",
             f"Recorded {entry['timestamp']} (tag `{entry['tag']}`, log `{entry['log']}`).", "",
             "| class | status | tests | failures | errors | skipped |", "|---|---|---|---|---|---|"]
    crash_lines = []
    for cls in sorted(entry["classes"]):
        c = entry["classes"][cls]
        lines.append(f"| {cls} | {c.get('status', 'legacy')} | {fmt_opt(c['tests'])} | {fmt_opt(c['failures'])} | "
                     f"{fmt_opt(c['errors'])} | {fmt_opt(c['skipped'])} |")
        if c.get("status") == "CRASHED":
            crash_lines.append(f"Crash: `{cls}` exit={c['exit_code']} signal={c['signal']} "
                               f"last started=`{c['last_test_case']}`; {c['cause']}")
    lines.extend(["", *crash_lines])
    lines.append("")
    lines.append(f"Failing tests: {len(entry['failing_tests'])}")
    lines.extend(f"- {t}: {entry.get('case_failures', {}).get(t, {}).get('cause') or 'cause absent in log'}"
                 for t in entry["failing_tests"])
    lines.append(f"Totals: {entry.get('totals', {})}")
    lines.extend(tests_delta_section(entry, previous))
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / f"latest-tests-{backend}.md", "\n".join(lines) + "\n")


def ops_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous ops entry; this entry establishes the baseline."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    version = str(previous.get("recorder_version", ""))
    if not version.isdigit() or int(version) < HANDOFF_SPLIT_RECORDER_VERSION:
        lines += [f"The previous entry was recorded by recorder version {version or 'legacy'}, which counted a SUPPLY or "
                  "NATIVE_DEFERRED cell as admitted: a pair that moved to NATIVE_REGION or NATIVE_DEFERRED below is a "
                  "change of the admitted set, not of the catalogs.", ""]
    old_rows, new_rows = previous.get("rows", {}), entry.get("rows", {})
    changed = []
    for row in sorted(set(old_rows) | set(new_rows)):
        old_lanes, new_lanes = old_rows.get(row, {}), new_rows.get(row, {})
        for lane in sorted(set(old_lanes) | set(new_lanes)):
            before = old_lanes.get(lane, {}).get("state", "ABSENT")
            after = new_lanes.get(lane, {}).get("state", "ABSENT")
            if before != after:
                changed.append(f"- {row}/{lane}: {before} -> {after}")
    lines.extend(changed if changed else ["No row/lane state changes."])
    return lines


def render_ops_markdown(ledger_dir, entry, previous):
    lines = coverage_tables.lineage_header(entry) + ["# KernelSpec op x lane confirmed-working tally", "",
             f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).",
             f"Catalog sources: " + ", ".join(f"{b}={cid}" for b, cid in sorted(entry["catalog_sources"].items())),
             f"Tests-entry log sources: " + (", ".join(f"{b}={tid}" for b, tid in sorted(entry["tests_sources"].items())) or "none"),
             f"Tee logs scanned: {len(entry['log_files'])} (unattributed failures: {entry['tee_log_unattributed_failures']})",
             f"Per-case result files scanned: {len(entry['results_files'])}", "",
             "Case-evidence attribution by test class (attributed/seen); a class at 0/N has no row/lane/dtype "
             "identity extractable from its display name with the current heuristics; a class marked "
             "'not cell-scoped' carries no row/lane/dtype identity by design (a whole-report assertion, "
             "never a per-cell parity case) and is not a heuristic failure:", ""]
    for cls in sorted(entry["case_evidence_classes_seen"]):
        seen = entry["case_evidence_classes_seen"][cls]
        if cls in CASE_NOT_CELL_SCOPED_CLASSES:
            lines.append(f"- {cls}: not cell-scoped ({seen} whole-report assertions)")
            continue
        attributed = entry["case_evidence_classes_attributed"].get(cls, 0)
        lines.append(f"- {cls}: {attributed}/{seen}")
        if cls == "KernelPrimitiveTransientLaneProbeTest" and not attributed:
            # Deliberately NOT 'not cell-scoped': this class carries no row token, so the ops tiers
            # can never attribute it (the 0/N above), while the `primitives` tally attributes it
            # through primitive_identity_from_display_name's own 4-token branch. Naming that here
            # keeps the 0/N from reading as a heuristic failure.
            lines.append(f"  - {cls} is cell-scoped for the `primitives` tally only: its "
                         "engine/family/primitive/dtype labels carry no KernelSpec row, so the ops "
                         "row/lane/dtype tiers correctly attribute none of its cases.")
    if not entry["case_evidence_classes_seen"]:
        lines.append("(no per-case result records scanned)")
    lines += ["", "A lane admits a row only through a verdict in coverage_tables.ADMIT. NATIVE_REGION and "
                  "NATIVE_DEFERRED are pairs the lane admits no dtype of and hands to native code (SUPPLY and "
                  "NATIVE_DEFERRED cells): never admitted, never declined (ADR-0184 section 6).", "",
              "| lane | CONFIRMED | ADMITTED_UNTESTED | DEFECT | DECLINED | NOT_RUNNABLE | NATIVE_REGION | "
              "NATIVE_DEFERRED | total rows |",
              "|---|---|---|---|---|---|---|---|---|"]
    for lane in sorted(entry["lanes"]):
        s = entry["lane_summary"].get(lane, {})
        lines.append(f"| {lane} | {s.get('CONFIRMED', 0)} | {s.get('ADMITTED_UNTESTED', 0)} | "
                     f"{s.get('DEFECT', 0)} | {s.get('DECLINED', 0)} | {s.get('NOT_RUNNABLE', 0)} | "
                     f"{s.get('NATIVE_REGION', 0)} | {s.get('NATIVE_DEFERRED', 0)} | {sum(s.values())} |")
    # A failing case on a pair the lane hands to native code is a failure of the native op, not of an admitted
    # row: it is never counted DEFECT, so it is named here instead of leaving the tally.
    failing_handoff = sorted(f"{row}/{lane}" for row, by_lane in entry["rows"].items()
                             for lane, cell in by_lane.items()
                             if cell["state"] in NATIVE_HANDOFF_VERDICTS and cell["case_fail"])
    shown = ", ".join(failing_handoff[:40]) + (f" ... (+{len(failing_handoff) - 40})" if len(failing_handoff) > 40 else "")
    lines += ["", "Pairs a lane hands to native code that have a failing case (counted under NATIVE_REGION or "
                  "NATIVE_DEFERRED, never DEFECT): " + (shown or "none") + "."]
    lines += ["", "Lanes a backend's own COVERAGE_TABLE_LANES registers but that contributed zero coverage "
                   "cells anywhere above (absent from the table, not merely DECLINED/NOT_RUNNABLE): " +
                   (", ".join(entry.get("lanes_with_no_cells") or []) or "none") + "."]
    extent_summary = entry.get("extent_summary") or {}
    lines += ["", "Swept alternatives (alternative extent sets, ADR-0194, and row-derived call forms), folded into "
                  "their rows' states above and never rows of their own. A declined alternative never blocks "
                  "CONFIRMED: RANK_GAP is an extent set that changes an operand's rank from the row's own sample (a "
                  "coverage gap), EXTENT an extent-range proof declining the call, CALL_FORM a call form the lane "
                  "declines. A mixed form group (forms differing only in a runtime-state value that the lane does "
                  "not admit uniformly) is a DEFECT."]
    if extent_summary:
        lines += ["", "| lane | sets | defect | untested | declined RANK_GAP | declined EXTENT | declined CALL_FORM | "
                      "mixed form groups |",
                  "|---|---|---|---|---|---|---|---|"]
        for lane in sorted(extent_summary):
            s = extent_summary[lane]
            lines.append(f"| {lane} | {s.get('sets', 0)} | {s.get('defect_sets', 0)} | {s.get('untested_sets', 0)} | "
                         f"{s.get('declined_rank_gap', 0)} | {s.get('declined_extent', 0)} | "
                         f"{s.get('declined_call_form', 0)} | {s.get('mixed_form_groups', 0)} |")
    else:
        lines.append("No row declares a swept alternative.")
    extent_identity = entry.get("extent_identity") or {}
    identity_cells = extent_identity.get("cells") or []
    lines += ["", "EXTENT_IN_IDENTITY witness (ADR-0194 phase 4): each swept alternative's artifact-cache lookup against "
                  "its row sample's, per (lane, family, set, tier). CLOSED: one artifact serves both extents. OPEN: "
                  "the lane builds one per extent. SHARED_MISS: an equal artifact missed a shared cache (finding). "
                  "COLLISION: a hit under a key that carried other content (fails the case). An OPEN verdict fails the "
                  "case only for a gated family (gate FAILING)."]
    if identity_cells:
        lines += ["", "| lane | family | set | tier | closed | open | shared miss | collision | unmeasurable | "
                      "unmeasured | gate |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in identity_cells:
            lines.append(f"| {c['lane']} | {c['family']} | {c['set']} | {c['tier']} | {c['closed']} | {c['open']} | "
                         f"{c['shared_miss']} | {c['collision']} | {c['unmeasurable']} | {c['unmeasured']} | "
                         f"{c['gate']} |")
        lines.append("")
        lines.append("Gated families: " + (", ".join(extent_identity.get("gated") or []) or "none") +
                     ". Gate candidates (CLOSED only, no finding): " +
                     (", ".join(extent_identity.get("gate_candidates") or []) or "none") + ".")
    else:
        lines.append("No EXTENT_IDENTITY line in the recorded logs.")
    lines += ops_delta_section(entry, previous)
    lines += ["", "## Per-row states", "",
              "| row | lane | state | admitted dtypes | case pass/fail | decline cause / issue |", "|---|---|---|---|---|---|"]
    for row in sorted(entry["rows"]):
        for lane in sorted(entry["rows"][row]):
            cell = entry["rows"][row][lane]
            note = cell.get("decline_cause") or (f"issue:{','.join(cell['issue_dtypes'])}" if cell["issue_dtypes"] else "")
            extent_note = extent_sets_note(cell)
            if extent_note:
                note = f"{note}; {extent_note}" if note else extent_note
            lines.append(f"| {coverage_tables.md(row)} | {lane} | {cell['state']} | "
                         f"{','.join(cell['admitted_dtypes']) or '-'} | {cell['case_pass']}/{cell['case_fail']} | "
                         f"{coverage_tables.md(note)} |")
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / "latest-ops.md", "\n".join(lines) + "\n")


def describe_ops(e):
    totals = collections.Counter()
    for s in e.get("lane_summary", {}).values():
        totals.update(s)
    return (f"[{e['timestamp']}] tag={e['tag']} rows={len(e.get('rows', {}))} lanes={len(e.get('lanes', []))} "
            f"confirmed={totals.get('CONFIRMED', 0)} untested={totals.get('ADMITTED_UNTESTED', 0)} "
            f"defect={totals.get('DEFECT', 0)} declined={totals.get('DECLINED', 0)} "
            f"not_runnable={totals.get('NOT_RUNNABLE', 0)} native_region={totals.get('NATIVE_REGION', 0)} "
            f"native_deferred={totals.get('NATIVE_DEFERRED', 0)}")


def delegation_grid_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous delegation-grid entry; this entry establishes the baseline."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    old_rows, new_rows = previous.get("rows", {}), entry.get("rows", {})
    changed = []
    for row in sorted(set(old_rows) | set(new_rows)):
        old_vendors, new_vendors = old_rows.get(row, {}), new_rows.get(row, {})
        for vendor in sorted(set(old_vendors) | set(new_vendors)):
            before = old_vendors.get(vendor, {}).get("state", "ABSENT")
            after = new_vendors.get(vendor, {}).get("state", "ABSENT")
            if before != after:
                changed.append(f"- {row}/{vendor}: {before} -> {after}")
    lines.extend(changed if changed else ["No row/vendor state changes."])
    return lines


def render_delegation_grid_markdown(ledger_dir, entry, previous):
    lines = coverage_tables.lineage_header(entry) + ["# Vendor delegation op x vendor confirmed-working tally", "",
             f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).",
             "Catalog sources: " + (", ".join(f"{b}={cid}" for b, cid in sorted(entry["catalog_sources"].items())) or "none"),
             f"Census source (delegation-src entry id): {entry.get('census_source') or 'none recorded'}",
             f"Per-case result files scanned: {len(entry['results_files'])}", "",
             "Case-evidence attribution by test class (attributed/seen):", ""]
    for cls in sorted(entry["case_evidence_classes_seen"]):
        seen = entry["case_evidence_classes_seen"][cls]
        attributed = entry["case_evidence_classes_attributed"].get(cls, 0)
        lines.append(f"- {cls}: {attributed}/{seen}")
    if not entry["case_evidence_classes_seen"]:
        lines.append("(no per-case result records scanned)")
    lines += ["", "| vendor | CONFIRMED | ADMITTED_UNTESTED | DEFECT | DECLINED | UNMAPPED | NOT_RUNNABLE | total rows |",
              "|---|---|---|---|---|---|---|---|"]
    for vendor in sorted(entry["vendors"]):
        s = entry["vendor_summary"].get(vendor, {})
        lines.append(f"| {vendor} | {s.get('CONFIRMED', 0)} | {s.get('ADMITTED_UNTESTED', 0)} | "
                     f"{s.get('DEFECT', 0)} | {s.get('DECLINED', 0)} | {s.get('UNMAPPED', 0)} | "
                     f"{s.get('NOT_RUNNABLE', 0)} | {sum(s.values())} |")
    lines += delegation_grid_delta_section(entry, previous)
    lines += ["", "## Per-row states", "",
              "| row | vendor | state | admitted dtypes | case pass/fail | note |", "|---|---|---|---|---|---|"]
    for row in sorted(entry["rows"]):
        for vendor in sorted(entry["rows"][row]):
            cell = entry["rows"][row][vendor]
            lines.append(f"| {coverage_tables.md(row)} | {vendor} | {cell['state']} | "
                         f"{','.join(cell['admitted_dtypes']) or '-'} | {cell['case_pass']}/{cell['case_fail']} | "
                         f"{coverage_tables.md(cell['note'])} |")
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / "latest-delegation.md", "\n".join(lines) + "\n")


def describe_delegation_grid(e):
    totals = collections.Counter()
    for s in e.get("vendor_summary", {}).values():
        totals.update(s)
    return (f"[{e['timestamp']}] tag={e['tag']} rows={len(e.get('rows', {}))} vendors={len(e.get('vendors', []))} "
            f"confirmed={totals.get('CONFIRMED', 0)} untested={totals.get('ADMITTED_UNTESTED', 0)} "
            f"defect={totals.get('DEFECT', 0)} declined={totals.get('DECLINED', 0)} "
            f"unmapped={totals.get('UNMAPPED', 0)} not_runnable={totals.get('NOT_RUNNABLE', 0)}")


def primitives_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous primitives entry; this entry establishes the baseline."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    old_rows, new_rows = previous.get("rows", {}), entry.get("rows", {})
    changed = []
    for row in sorted(set(old_rows) | set(new_rows)):
        old_lanes, new_lanes = old_rows.get(row, {}), new_rows.get(row, {})
        for lane in sorted(set(old_lanes) | set(new_lanes)):
            before = old_lanes.get(lane, {}).get("state", "ABSENT")
            after = new_lanes.get(lane, {}).get("state", "ABSENT")
            if before != after:
                changed.append(f"- {row}/{lane}: {before} -> {after}")
    lines.extend(changed if changed else ["No primitive/lane state changes."])
    return lines


def primitive_cell_label(cell):
    """Compact per-cell grid text: bare state name, or "DEFECT <dtype,dtype>" for a defect --
    the dtype breakdown the primitives grid (unlike ops/delegation-grid's long-format tables)
    needs inline since it has no separate per-row dtype column."""
    if cell is None:
        return "-"
    if cell["state"] == "DEFECT" and cell["case_fail_dtypes"]:
        return f"DEFECT {','.join(cell['case_fail_dtypes'])}"
    return cell["state"]


def render_primitives_markdown(ledger_dir, entry, previous):
    universe = entry["universe"]
    catalog_total = sum(len(names) for names in universe.values())
    lines = coverage_tables.lineage_header(entry) + [
        "# KernelSpec primitive x lane confirmed-working tally", "",
        f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).",
        f"KernelSpec catalog universe (libnd4j/include/graph/kernelspec): {len(universe.get('EXPR', []))} "
        f"ExprOp + {len(universe.get('TENSOR', []))} TensorOp = {catalog_total} primitives.",
        f"Grid rows (catalog primitives plus any evidence-only family outside ExprOp/TensorOp): "
        f"{len(entry['rows'])}.",
        f"Per-case result files scanned: {len(entry['results_files'])}", "",
        "Case-evidence attribution by test class (attributed/seen):", ""]
    for cls in sorted(entry["case_evidence_classes_seen"]):
        seen = entry["case_evidence_classes_seen"][cls]
        attributed = entry["case_evidence_classes_attributed"].get(cls, 0)
        lines.append(f"- {cls}: {attributed}/{seen}")
    if not entry["case_evidence_classes_seen"]:
        lines.append("(no per-case result records scanned)")
    lines += [
        "",
        "State names map 1:1 onto tools/coverage/op_coverage.py's primitive view (same "
        "~/.dl4j/test-results store, same case classes): CONFIRMED=LANE_VERIFIED, "
        "DEFECT=LANE_DEFECT, DECLINED=LANE_DECLINED, NOT_RUNNABLE=LANE_NOT_RUNNABLE, "
        "ADMITTED_UNTESTED=DECLARED_UNEXECUTED; op_coverage.py additionally reports the census's "
        "own per-lane declaration verdicts (REJECTED / NOT_RUN / UNAVAILABLE), which this enum-scan "
        "universe has no row for, and credits row-shaped namedLanePrimitiveConformance / "
        "allLanePrimitiveConformance cases to every primitive that row's body uses -- this tally "
        "reads only the primitive-shaped cases, so a cell can be LANE_VERIFIED there while it "
        "reads ADMITTED_UNTESTED or DECLINED here. Same evidence, named difference.",
        ""]
    lines += ["", "| lane | CONFIRMED | ADMITTED_UNTESTED | DEFECT | DECLINED | NOT_RUNNABLE | total primitives |",
              "|---|---|---|---|---|---|---|"]
    for lane in sorted(entry["lanes"]):
        s = entry["lane_summary"].get(lane, {})
        lines.append(f"| {lane} | {s.get('CONFIRMED', 0)} | {s.get('ADMITTED_UNTESTED', 0)} | "
                     f"{s.get('DEFECT', 0)} | {s.get('DECLINED', 0)} | {s.get('NOT_RUNNABLE', 0)} | "
                     f"{sum(s.values())} |")
    lines += primitives_delta_section(entry, previous)
    lanes = sorted(entry["lanes"])
    lines += ["", "## Primitive x lane grid", "",
              "| primitive | " + " | ".join(lanes) + " |", "|" + "---|" * (len(lanes) + 1)]
    for row in sorted(entry["rows"]):
        cells = entry["rows"][row]
        lines.append(f"| {coverage_tables.md(row)} | " +
                     " | ".join(coverage_tables.md(primitive_cell_label(cells.get(lane))) for lane in lanes) + " |")
    lines += ["", "## Top defect reasons per (lane, primitive)", ""]
    defect_reasons = entry.get("defect_reasons") or {}
    if defect_reasons:
        for row in sorted(defect_reasons):
            for lane in sorted(defect_reasons[row]):
                for reason, count in defect_reasons[row][lane].items():
                    lines.append(f"- {row} / {lane}: {count}x {coverage_tables.md(reason)}")
    else:
        lines.append("(no FAIL evidence)")
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / "latest-primitives.md", "\n".join(lines) + "\n")


def native_sweep_delta_section(entry, previous):
    if previous is None:
        return ["", "## Delta", "", "No previous native-sweep entry; this entry establishes the baseline."]
    lines = ["", f"## Delta vs {previous['tag']} @ {previous['timestamp']}", ""]
    changed = []
    old_backends, new_backends = previous.get("backends", {}), entry.get("backends", {})
    for backend in sorted(set(old_backends) | set(new_backends)):
        old, new = old_backends.get(backend, {}), new_backends.get(backend, {})
        before = {c["class"]: c["cells"] for c in old.get("classes", [])}
        after = {c["class"]: c["cells"] for c in new.get("classes", [])}
        for cls in sorted(set(before) | set(after), key=lambda c: (native_sweep_class_order(c), c)):
            if before.get(cls, 0) != after.get(cls, 0):
                changed.append(f"- {backend} / {cls}: {before.get(cls, 0)} -> {after.get(cls, 0)} failing cells")
        if old.get("unclassified", 0) != new.get("unclassified", 0):
            changed.append(f"- {backend} / {NATIVE_SWEEP_UNCLASSIFIED}: {old.get('unclassified', 0)} -> "
                           f"{new.get('unclassified', 0)} failing cases")
    lines.extend(changed if changed else ["No per-class failing-cell changes."])
    return lines


def describe_native_sweep(e):
    cells = sum(b["failing_cells"] for b in e["backends"].values())
    return f"[{e['timestamp']}] tag={e['tag']} backends={len(e['backends'])} failing_cells={cells}"


def render_native_sweep_markdown(ledger_dir, entry, previous):
    lines = coverage_tables.lineage_header(entry) + [
        "# Native declarable dtype sweep: failing cells by class", "",
        f"Recorded {entry['timestamp']} (tag `{entry['tag']}`).",
        f"Per-case result files scanned: {len(entry['results_files'])}; tee logs scanned: {len(entry['log_files'])}.",
        "", "A cell is a distinct (op, dtype). The class is the first word of the failure message "
        "(`<CLASS>: declarable/<op> dtype=<d>`) and names who owns the fix. Failures with no such prefix are "
        f"`{NATIVE_SWEEP_UNCLASSIFIED}` (crash or harness failure) and are counted, never dropped.", ""]
    if not entry["backends"]:
        lines.append(f"(no `{NATIVE_SWEEP_CLASS}` evidence in the given inputs)")
    for backend in sorted(entry["backends"]):
        b = entry["backends"][backend]
        cases = ", ".join(f"{status}={n}" for status, n in b["cases"].items()) or "no per-case records"
        lines += ["", f"## {coverage_tables.md(backend)}", "",
                  f"Failing cells: **{b['failing_cells']}** (cases: {cases}).", ""]
        if b["classes"] or b["unclassified"]:
            lines += ["| class | ops | failing cells |", "|---|---:|---:|"]
            for c in b["classes"]:
                lines.append(f"| {c['class']} | {c['ops']} | {c['cells']} |")
            if b["unclassified"]:
                lines.append(f"| {NATIVE_SWEEP_UNCLASSIFIED} | - | {b['unclassified']} |")
            for c in b["classes"]:
                lines += ["", f"### {c['class']} ({c['cells']} cells over {c['ops']} ops)", ""]
                for item in c["per_op"]:
                    lines.append(f"- `{item['op']}` cells={item['cells']} dtypes={','.join(item['dtypes'])}")
        else:
            lines.append("(no failing cells)")
        for title, key in (("Planned worklist (report-test roll-up, before any case ran)", "planned"),
                           ("Exercised output-dtype drive (informational, not failures)", "informational")):
            if b[key]:
                lines += ["", f"### {title}", ""]
                for c in b[key]:
                    shown = ", ".join(f"`{i['op']}` ({i['cells']})" for i in c["per_op"])
                    lines.append(f"- {c['class']}: {c['cells']} cells over {c['ops']} ops: {shown}")
    lines += native_sweep_delta_section(entry, previous)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coverage_tables.write_text_atomic(ledger_dir / "latest-native-sweep.md", "\n".join(lines) + "\n")


# ---- subcommands ----

def cmd_record(args):
    ledger_dir = Path(args.ledger_dir)
    report_path = Path(args.report)
    try:
        text = report_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"FAIL: cannot read report file {report_path}: {exc}", file=sys.stderr)
        return 2
    entry = {
        "kind": "catalog",
        "timestamp": utc_now(),
        "tag": args.tag,
        "backend": args.backend,
        "report": str(report_path.resolve()),
        "gate_log": args.gate_log,
        "gate_tests": None,
        **parse_catalog_report(text),
    }
    if args.gate_log:
        gate_log_path = Path(args.gate_log)
        if gate_log_path.is_file():
            gate_classes = parse_tests_log(gate_log_path.read_text(encoding="utf-8", errors="replace"))["classes"]
            if gate_classes:
                totals = collections.Counter()
                for counts in gate_classes.values():
                    totals.update({k: counts[k] or 0 for k in ("tests", "failures", "errors", "skipped")})
                entry["gate_tests"] = dict(totals)
        else:
            raise ValueError(f"gate log does not exist: {gate_log_path}")

    ledger_path = ledger_dir / "ledger.jsonl"
    previous = stamp_entry(entry, LedgerView(ledger_path), ledger_dir, report_path)
    render_catalog_markdown(ledger_dir, args.backend, entry, previous)
    coverage_tables.render_views(ledger_dir, args.backend, entry, previous)
    append_entry(ledger_path, entry)
    matrix_path = coverage_matrix.write(ledger_dir)
    error_count = len(entry["errors"]["coverage_error"]) + len(entry["errors"]["reference_error"])
    print(f"RECORDED catalog backend={args.backend} tag={args.tag} "
          f"issues={fmt_opt(entry['catalog']['issue_count'])} errors={error_count} "
          f"lanes={len(entry['lanes'])} no_lane_rows={len(entry['no_lane_rows'])} "
          f"matrix={matrix_path} "
          f"-> {ledger_dir / ('latest-' + args.backend + '.md')}")
    return 0


def cmd_delegation_src(args):
    ledger_dir = Path(args.ledger_dir)
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path)
    catalog = previous_entry(entries, "catalog", args.backend)
    source_before = git_info(["libnd4j/include"])
    entry = {"kind": "delegation-src", "timestamp": utc_now(), "tag": args.tag,
             "backend": args.backend or (catalog or {}).get("backend", "nd4j-native"),
             "catalog_id": (catalog or {}).get("id"),
             **delegation_source.scan_source(REPO, catalog)}
    previous = stamp_entry(entry, entries, ledger_dir)
    if entry["git"]["source_diff_sha256"] != source_before["source_diff_sha256"]:
        raise ValueError("delegation source changed during census; no entry appended")
    output = ledger_dir / "latest-delegation-src.md"
    coverage_tables.write_text_atomic(output, "\n".join(delegation_source.source_markdown(entry, previous)) + "\n")
    append_entry(ledger_path, entry)
    # KERNELSPEC_COVERAGE.md renders the newest delegation-src entry ("Source census"), so the matrix
    # is rewritten here exactly as cmd_record does.
    matrix_path = coverage_matrix.write(ledger_dir)
    print(f"RECORDED delegation-src platforms={len(entry['platforms'])} catalog={entry['catalog_tag']} "
          f"matrix={matrix_path} -> {output}")
    return 0


def cmd_grad(args):
    ledger_dir = Path(args.ledger_dir)
    source_before = git_info([str(GRAD_OPS_ROOT.relative_to(REPO))])
    result = census_grad()
    entry = {"kind": "grad", "timestamp": utc_now(), "tag": args.tag, **result}
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path).of_kinds("grad")
    previous = stamp_entry(entry, entries, ledger_dir)
    if entry["git"]["source_diff_sha256"] != source_before["source_diff_sha256"]:
        raise ValueError("gradient source changed during census; no entry appended")
    grad_history(entry, entries)
    render_grad_markdown(ledger_dir, entry, previous)
    append_entry(ledger_path, entry)
    print(f"RECORDED grad total={entry['total_classes']} missing={entry['counts']['missing']} "
          f"throwing={entry['counts']['throwing']} -> {ledger_dir / 'latest-grad.md'}")
    return 0


def cmd_tests(args):
    ledger_dir = Path(args.ledger_dir)
    log_path = Path(args.log)
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"FAIL: cannot read test log {log_path}: {exc}", file=sys.stderr)
        return 2
    try:
        parsed = parse_tests_log(text, [name for name in args.shared_fork_classes.split(",") if name])
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    if not parsed["classes"]:
        print(f"FAIL: no test classes or crash records found in {log_path}", file=sys.stderr)
        return 2
    entry = {"kind": "tests", "timestamp": utc_now(), "tag": args.tag, "backend": args.backend,
              "log": str(log_path), **parsed}
    ledger_path = ledger_dir / "ledger.jsonl"
    previous = stamp_entry(entry, LedgerView(ledger_path), ledger_dir, log_path)
    render_tests_markdown(ledger_dir, args.backend, entry, previous)
    append_entry(ledger_path, entry)
    print(f"RECORDED tests backend={args.backend} tag={args.tag} classes={len(entry['classes'])} "
          f"passing={entry['totals']['passing_classes']} failing_classes={entry['totals']['failing_classes']} "
          f"crashed={entry['totals']['crashed_classes']} failing={len(entry['failing_tests'])} "
          f"-> {ledger_dir / ('latest-tests-' + args.backend + '.md')}")
    return 0


# A batch that shares the workflow lane with other batches (README, "Lane sharing") keeps its own
# test-result store: run_test_batch.sh and kernelspec_gate.sh start its test JVMs with
# -Ddl4j.test.results.dir=<run dir>/test-results and pass the same <run dir> to the tallies as
# --run-dir. The batch's log directory is the run identity: its tests entries (their `log` lies
# below it) and its result files (the store below it) are its evidence, nothing else. The shared
# ~/.dl4j/test-results store has no record of which batch wrote a line, so two concurrent batches
# cannot be told apart there.
RUN_RESULTS_SUBDIR = "test-results"


def run_dir_prefix(run_dir):
    return str(run_dir).rstrip("/") + "/"


def select_results_paths(args):
    """The result files a tally reads: --results-file (explicit) wins; then --run-dir (every
    results-*.jsonl of that run's own store, however many days it spans; a run that wrote none
    has no evidence, which is not an error); else the shared store (--results-dir/--results-glob,
    newest --results-days files)."""
    if args.results_file:
        return [Path(p) for p in args.results_file]
    if getattr(args, "run_dir", None):
        store = Path(args.run_dir) / RUN_RESULTS_SUBDIR
        return sorted(store.glob(args.results_glob)) if store.is_dir() else []
    results_dir = Path(args.results_dir)
    results_paths = sorted(results_dir.glob(args.results_glob)) if results_dir.is_dir() else []
    if args.results_days > 0:
        results_paths = results_paths[-args.results_days:]
    return results_paths


def without_catalog(args, tally):
    """Exit status of a catalog tally run on a ledger that holds no catalog entry.

    Only a gate run records a catalog (`record`). A test batch that ran no gate has nothing to join
    its case evidence to, which is a statement about the ledger and not a recorder failure, so
    run_test_batch.sh passes --allow-no-catalog: nothing is appended and the status is 0. Every
    other caller keeps the error."""
    if args.allow_no_catalog:
        print(f"NOT_RECORDED {tally}: the ledger holds no catalog entry, so there is nothing to tally "
              f"against; a gate run records one (run_test_batch.sh --gate)")
        return 0
    print("FAIL: no catalog entries in ledger; run `record` first", file=sys.stderr)
    return 2


def cmd_ops(args):
    ledger_dir = Path(args.ledger_dir)
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path)
    backends = args.backend or catalog_backends(entries)
    if not backends:
        return without_catalog(args, "ops")
    catalog_by_backend = {}
    for backend in backends:
        latest = previous_entry(entries, "catalog", backend)
        if latest is None:
            print(f"FAIL: no catalog entry for backend {backend}", file=sys.stderr)
            return 2
        catalog_by_backend[backend] = latest

    log_backends, tests_sources = {path: None for path in args.log}, {}
    for backend in backends:
        tests_entry = previous_entry(entries, "tests", backend, log_dir=args.run_dir)
        if tests_entry and tests_entry.get("log") and Path(tests_entry["log"]).is_file():
            log_backends[tests_entry["log"]] = backend
            tests_sources[backend] = tests_entry["id"]
    log_paths = sorted(log_backends)

    results_paths = select_results_paths(args)
    missing_results = [str(p) for p in results_paths if not p.is_file()]
    if missing_results:
        raise ValueError(f"results file(s) do not exist: {missing_results}")

    case_tallies, seen_classes, attributed_classes = scan_case_results_store(results_paths)
    tee_tallies, tee_unattributed = scan_tee_log_failures([(p, log_backends[p]) for p in log_paths])
    for key, tally in tee_tallies.items():
        merged_tally = case_tallies[key]
        merged_tally["fail"] += tally["fail"]
        merged_tally["dtypes_fail"] |= tally["dtypes_fail"]

    merged_rows, issue_cells, lanes, lanes_with_no_cells = merge_catalog_rows(catalog_by_backend)
    rows_result, lane_summary = compute_ops_states(merged_rows, issue_cells, case_tallies)
    extent_cells, rank_changed = merge_extent_cells(catalog_by_backend)
    extent_summary = fold_extent_sets(rows_result, lane_summary, extent_cells, rank_changed, issue_cells, case_tallies,
                                      merge_form_groups(catalog_by_backend))
    extent_identity = scan_extent_identity(log_paths)

    entry = {
        "kind": "ops", "timestamp": utc_now(), "tag": args.tag,
        "catalog_sources": {b: e["id"] for b, e in catalog_by_backend.items()},
        "tests_sources": tests_sources,
        "log_files": log_paths,
        "results_files": [str(p) for p in results_paths],
        "case_evidence_classes_seen": dict(seen_classes),
        "case_evidence_classes_attributed": dict(attributed_classes),
        "tee_log_unattributed_failures": tee_unattributed,
        "lanes": lanes,
        "lanes_with_no_cells": lanes_with_no_cells,
        "rows": rows_result,
        "lane_summary": lane_summary,
        "extent_summary": extent_summary,
        "extent_identity": extent_identity,
    }
    previous = stamp_entry(entry, entries, ledger_dir)
    render_ops_markdown(ledger_dir, entry, previous)
    append_entry(ledger_path, entry)
    totals = collections.Counter()
    for state_counts in lane_summary.values():
        totals.update(state_counts)
    print(f"RECORDED ops backends={','.join(backends)} rows={len(rows_result)} lanes={len(lanes)} "
          f"confirmed={totals.get('CONFIRMED', 0)} admitted_untested={totals.get('ADMITTED_UNTESTED', 0)} "
          f"defect={totals.get('DEFECT', 0)} declined={totals.get('DECLINED', 0)} "
          f"not_runnable={totals.get('NOT_RUNNABLE', 0)} native_region={totals.get('NATIVE_REGION', 0)} "
          f"native_deferred={totals.get('NATIVE_DEFERRED', 0)} "
          f"-> {ledger_dir / 'latest-ops.md'}")
    return 0


def cmd_delegation_grid(args):
    """Vendor-delegation counterpart of `ops`: per (row, vendor) confirmed-working tally across
    every backend's latest catalog, the latest delegation-src census, and per-case result
    evidence. See the module-level comment above compute_delegation_grid_states for the six
    states. Reuses `ops`'s exact --results-* evidence selection (same store, same defaults)."""
    ledger_dir = Path(args.ledger_dir)
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path)
    backends = args.backend or catalog_backends(entries)
    if not backends:
        return without_catalog(args, "delegation-grid")
    catalog_by_backend = {}
    for backend in backends:
        latest = previous_entry(entries, "catalog", backend)
        if latest is None:
            print(f"FAIL: no catalog entry for backend {backend}", file=sys.stderr)
            return 2
        catalog_by_backend[backend] = latest
    census_entry = previous_entry(entries, "delegation-src")

    results_paths = select_results_paths(args)
    missing_results = [str(p) for p in results_paths if not p.is_file()]
    if missing_results:
        raise ValueError(f"results file(s) do not exist: {missing_results}")

    case_tallies, seen_classes, attributed_classes = scan_delegation_case_results(results_paths)
    admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen = \
        merge_delegation_catalogs(catalog_by_backend)
    census_rows = census_delegation_rows(census_entry)
    grid, vendor_summary, vendors, rows = compute_delegation_grid_states(
        admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen,
        census_rows, case_tallies)

    entry = {
        "kind": "delegation-grid", "timestamp": utc_now(), "tag": args.tag,
        "catalog_sources": {b: e["id"] for b, e in catalog_by_backend.items()},
        "census_source": (census_entry or {}).get("id"),
        "results_files": [str(p) for p in results_paths],
        "case_evidence_classes_seen": dict(seen_classes),
        "case_evidence_classes_attributed": dict(attributed_classes),
        "vendors": vendors,
        "rows": grid,
        "vendor_summary": vendor_summary,
    }
    previous = stamp_entry(entry, entries, ledger_dir)
    render_delegation_grid_markdown(ledger_dir, entry, previous)
    append_entry(ledger_path, entry)
    totals = collections.Counter()
    for state_counts in vendor_summary.values():
        totals.update(state_counts)
    print(f"RECORDED delegation-grid backends={','.join(backends)} rows={len(rows)} vendors={len(vendors)} "
          f"confirmed={totals.get('CONFIRMED', 0)} admitted_untested={totals.get('ADMITTED_UNTESTED', 0)} "
          f"defect={totals.get('DEFECT', 0)} declined={totals.get('DECLINED', 0)} "
          f"unmapped={totals.get('UNMAPPED', 0)} not_runnable={totals.get('NOT_RUNNABLE', 0)} "
          f"-> {ledger_dir / 'latest-delegation.md'}")
    return 0


def cmd_primitives(args):
    """KernelExpr/TensorOp primitive x lane confirmed-working tally (see the module-level
    primitives comment above compute_primitive_states for the five states). Unlike `ops` and
    `delegation-grid`, needs no recorded `catalog` entry: the primitive universe is read
    straight from the libnd4j/include/graph/kernelspec enum headers on every run, not from a
    stored catalog snapshot. Reuses `ops`'s exact --results-* evidence selection (same store,
    same defaults), minus --backend/--log: a primitive probe's lane identity is read from its
    own display name, not keyed by the run's backend the way a KernelSpec row lane can be."""
    ledger_dir = Path(args.ledger_dir)
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path)

    results_paths = select_results_paths(args)
    missing_results = [str(p) for p in results_paths if not p.is_file()]
    if missing_results:
        raise ValueError(f"results file(s) do not exist: {missing_results}")

    source_before = git_info(["libnd4j/include/graph/kernelspec"])
    universe = enumerate_kernelspec_primitives()
    case_tallies, fail_reasons, seen_classes, attributed_classes = scan_primitive_case_results(results_paths)
    case_tallies, fail_reasons = canonicalize_primitive_tallies(universe, case_tallies, fail_reasons,
                                                                kernelspec_expr_name_aliases())
    grid, lane_summary, lanes, rows = compute_primitive_states(universe, case_tallies)
    defect_reasons = {}
    for (lane, family, primitive), counter in fail_reasons.items():
        defect_reasons.setdefault(f"{family}:{primitive}", {})[lane] = dict(counter.most_common(3))

    entry = {
        "kind": "primitives", "timestamp": utc_now(), "tag": args.tag,
        "results_files": [str(p) for p in results_paths],
        "case_evidence_classes_seen": dict(seen_classes),
        "case_evidence_classes_attributed": dict(attributed_classes),
        "universe": {family: sorted(names) for family, names in universe.items()},
        "lanes": lanes,
        "rows": grid,
        "lane_summary": lane_summary,
        "defect_reasons": defect_reasons,
    }
    previous = stamp_entry(entry, entries, ledger_dir)
    if entry["git"]["source_diff_sha256"] != source_before["source_diff_sha256"]:
        raise ValueError("KernelSpec primitive source changed during census; no entry appended")
    render_primitives_markdown(ledger_dir, entry, previous)
    append_entry(ledger_path, entry)
    totals = collections.Counter()
    for state_counts in lane_summary.values():
        totals.update(state_counts)
    catalog_total = sum(len(names) for names in universe.values())
    print(f"RECORDED primitives universe={catalog_total} (expr={len(universe['EXPR'])} "
          f"tensor={len(universe['TENSOR'])}) rows={len(rows)} lanes={len(lanes)} "
          f"confirmed={totals.get('CONFIRMED', 0)} admitted_untested={totals.get('ADMITTED_UNTESTED', 0)} "
          f"defect={totals.get('DEFECT', 0)} declined={totals.get('DECLINED', 0)} "
          f"not_runnable={totals.get('NOT_RUNNABLE', 0)} "
          f"-> {ledger_dir / 'latest-primitives.md'}")
    return 0


def cmd_native_sweep(args):
    """Group NativeDeclarableDtypeSweepTest's failing cells by leading class token, per op, per backend.

    Evidence is the newest result per case from the --results-* JSONL selection (same store and
    defaults as `ops`/`primitives`), plus any --log tee logs (attributed to --log-backend). The
    entry is the UNION of what is passed, so pass only the run being recorded. Needs no catalog.
    """
    ledger_dir = Path(args.ledger_dir)
    ledger_path = ledger_dir / "ledger.jsonl"
    entries = LedgerView(ledger_path)

    results_paths = select_results_paths(args)
    log_paths = [Path(p) for p in args.log]
    missing = [str(p) for p in results_paths + log_paths if not p.is_file()]
    if missing:
        raise ValueError(f"input file(s) do not exist: {missing}")
    if log_paths and not args.log_backend:
        raise ValueError("--log-backend is required with --log (a tee log does not name its backend)")

    accumulators = collections.defaultdict(new_native_sweep_backend)
    scan_native_sweep_results(results_paths, accumulators)
    if log_paths:
        scan_native_sweep_logs(log_paths, args.log_backend, accumulators)
    backends = finalize_native_sweep(accumulators)
    if args.backend:
        backends = {b: v for b, v in backends.items() if b in args.backend}

    entry = {
        "kind": "native-sweep", "timestamp": utc_now(), "tag": args.tag,
        "results_files": [str(p) for p in results_paths], "log_files": [str(p) for p in log_paths],
        "backends": backends,
    }
    previous = stamp_entry(entry, entries, ledger_dir)
    render_native_sweep_markdown(ledger_dir, entry, previous)
    append_entry(ledger_path, entry)
    cells = sum(b["failing_cells"] for b in backends.values())
    by_class = collections.Counter()
    for b in backends.values():
        for c in b["classes"]:
            by_class[c["class"]] += c["cells"]
    breakdown = " ".join(f"{cls}={n}" for cls, n in sorted(
        by_class.items(), key=lambda kv: (native_sweep_class_order(kv[0]), kv[0])))
    print(f"RECORDED native-sweep backends={len(backends)} failing_cells={cells} {breakdown}".rstrip()
          + f" -> {ledger_dir / 'latest-native-sweep.md'}")
    return 0


def parse_report_time(value):
    try:
        seconds = float(value)
    except ValueError:
        instant = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if instant.tzinfo is None:
            raise ValueError("mtime must include a timezone")
    else:
        if not math.isfinite(seconds):
            raise ValueError("mtime must be finite")
        instant = datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc)
    return instant.astimezone(datetime.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def cmd_backfill(args):
    directory = Path(args.ledger_dir)
    ledger_path = directory / "ledger.jsonl"
    entries = read_entries(ledger_path)
    prepared = []
    # Validate the entire input before publishing anything. Paths are relative to the
    # repository; source-only snapshots use the grad recorder's JSON evidence schema.
    columns = ["path", "mtime", "backend", "commit"]
    with Path(args.tsv).open(encoding="utf-8", newline="") as fh:
        for number, fields in enumerate(csv.reader(fh, delimiter="\t"), 1):
            if number == 1 and fields[:3] == ["path", "mtime", "backend"] and fields[3:4] in (["commit"], ["best_guess_commit"]):
                columns = fields
                if len(set(columns)) != len(columns):
                    raise ValueError(f"{args.tsv}:1: duplicate column names")
                continue
            try:
                if len(fields) != len(columns) or not all(field.strip() for field in fields[:4]):
                    raise ValueError("expected path, mtime, backend, commit and any header-declared metadata columns")
                name, mtime, backend, commit = fields[:4]
                metadata = dict(zip(columns[4:], fields[4:]))
                if columns[3] == "best_guess_commit":
                    metadata["commit_attribution"] = "supplied estimate, not a verified producer commit"
                if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
                    raise ValueError("commit must be a Git SHA, not an inferred tag")
                path = Path(name)
                if not path.is_absolute():
                    path = REPO / path
                timestamp = parse_report_time(mtime)
                text = path.read_text(encoding="utf-8", errors="strict")
                digest = sha256_file(path)
                if text.lstrip().startswith("{"):
                    snapshot = json.loads(text)
                    if snapshot.get("kind") == "grad":
                        for key in ("total_classes", "missing_dodiff", "throwing_dodiff", "counts"):
                            if key not in snapshot:
                                raise ValueError("grad evidence lacks " + key)
                        result = {key: snapshot[key] for key in
                                  ("total_classes", "missing_dodiff", "throwing_dodiff", "counts", "class_status")
                                  if key in snapshot}
                        kind = "grad"
                    elif snapshot.get("schema") == "dl4j.op-coverage.census" and isinstance(snapshot.get("report"), str):
                        result = parse_catalog_report(snapshot["report"])
                        metadata["producer"] = {key: snapshot.get(key) for key in
                                                ("createdAt", "artifact", "buildFingerprint", "schema", "schemaVersion")}
                        kind = "catalog"
                    else:
                        raise ValueError("JSON evidence must be a grad or dl4j.op-coverage.census snapshot")
                else:
                    result = parse_catalog_report(text)
                    kind = "catalog"
                backend = {"cpu": "nd4j-native", "cuda": "nd4j-cuda-12.9", "vulkan": "nd4j-vulkan"}.get(backend, backend)
                if not re.fullmatch(r"(?:nd4j|mixed)-[A-Za-z0-9_.-]+", backend):
                    raise ValueError("backend must be cpu, cuda, vulkan, an nd4j artifact id or an explicit mixed-* series")
                prepared.append((timestamp, number, path, digest, backend, commit, kind, result, metadata))
            except (OSError, ValueError, OverflowError) as exc:
                raise ValueError(f"{args.tsv}:{number}: {exc}") from exc
    if not prepared:
        raise ValueError("backfill TSV contains no report rows")
    seen = {e.get("report_sha256") for e in entries}
    imported = skipped = 0
    for timestamp, number, path, digest, backend, commit, kind, result, metadata in sorted(prepared):
        if digest in seen:
            skipped += 1
            print(f"BACKFILL SKIP duplicate sha256={digest} path={path}")
            continue
        entry = {"kind": kind, "timestamp": timestamp, "tag": "backfill-" + path.stem,
                 "backfilled": True, "backfill_tsv": str(Path(args.tsv).resolve()), "backfill_row": number,
                 "backfill_metadata": metadata,
                 **result}
        if kind == "catalog":
            entry["backend"] = backend
        previous = stamp_entry(entry, entries, directory, path, commit)
        if entry["report_sha256"] != digest:
            raise ValueError(f"historical report changed during import: {path}")
        if kind == "catalog":
            render_catalog_markdown(directory, backend, entry, previous)
            coverage_tables.render_views(directory, backend, entry, previous)
        else:
            grad_history(entry, entries)
            render_grad_markdown(directory, entry, previous)
        append_entry(ledger_path, entry)
        entries.append(entry)
        seen.add(digest)
        imported += 1
        print(f"BACKFILL RECORDED kind={kind} time={timestamp} commit={commit} id={entry['id']} path={path}")
    # Backfilled reports may predate the live ledger. Latest means observation time,
    # not import time; grad history is recomputed across the complete chronology.
    chronological = sorted(entries, key=observation_time)
    for backend in sorted({e['backend'] for e in entries if e.get('kind') == 'catalog'}):
        series = [e for e in chronological if e.get('kind') == 'catalog' and e['backend'] == backend]
        latest, previous = series[-1], series[-2] if len(series) > 1 else None
        render_catalog_markdown(directory, backend, latest, previous)
        coverage_tables.render_views(directory, backend, latest, previous)
    grads = [e for e in chronological if e.get('kind') == 'grad']
    if grads:
        latest = grad_history(grads[-1], grads[:-1])
        render_grad_markdown(directory, latest, grads[-2] if len(grads) > 1 else None)
    print(f"BACKFILL RESULT: imported={imported} duplicates={skipped} ledger={ledger_path}")
    return 0


def describe_catalog(e):
    errs = len(e["errors"]["coverage_error"]) + len(e["errors"]["reference_error"])
    return (f"[{e['timestamp']}] tag={e['tag']} issues={fmt_opt(e['catalog']['issue_count'])} "
            f"lanes={len(e['lanes'])} no_lane_rows={len(catalog_lane_view(e)[1])} errors={errs}")


def describe_grad(e):
    return f"[{e['timestamp']}] tag={e['tag']} total={e['total_classes']} gap={e['counts']['total_gap']}"


def describe_tests(e):
    return f"[{e['timestamp']}] tag={e['tag']} classes={len(e['classes'])} failing={len(e['failing_tests'])}"


def print_series(chunk, delta_fn, describe_fn):
    if not chunk:
        return
    print("\n".join(coverage_tables.lineage_header(chunk[0])))
    print(describe_fn(chunk[0]))
    for i in range(1, len(chunk)):
        print("\n".join(coverage_tables.lineage_header(chunk[i])))
        print(describe_fn(chunk[i]))
        for line in delta_fn(chunk[i], chunk[i - 1]):
            if line:
                print(line)


def cmd_show(args):
    ledger_dir = Path(args.ledger_dir)
    entries = read_entries(ledger_dir / "ledger.jsonl")
    for entry in entries:
        if entry.get("kind") == "grad":
            grad_history(entry, entries)
    if not entries:
        print(f"no ledger entries at {ledger_dir / 'ledger.jsonl'}")
        return 0
    last_n = args.last or 1
    if args.kind in ("rows", "delegation", "delegation-src"):
        kind = "delegation-src" if args.kind == "delegation-src" else "catalog"
        selected = [e for e in entries if e.get("kind") == kind and
                    (not args.backend or e.get("backend") == args.backend)]
        backends = sorted({e.get("backend", "source") for e in selected})
        renderer = {"rows": coverage_tables.rows_markdown, "delegation": coverage_tables.delegation_markdown,
                    "delegation-src": delegation_source.source_markdown}[args.kind]
        for backend in backends:
            series_entries = sorted([e for e in selected if e.get("backend", "source") == backend], key=observation_time)
            for index in range(max(0, len(series_entries) - last_n), len(series_entries)):
                previous = series_entries[index - 1] if index else None
                print("\n".join(renderer(series_entries[index], previous)))
        return 0

    def series(kind, backend=None):
        return sorted([e for e in entries if e.get("kind") == kind and
                       (backend is None or e.get("backend") == backend)], key=observation_time)

    catalog_backends = [args.backend] if args.backend else sorted({e["backend"] for e in series("catalog")})
    for backend in catalog_backends if args.kind in ("all", "catalog") else []:
        chunk = series("catalog", backend)[-(last_n + 1):]
        if chunk:
            print(f"=== catalog: {backend} ===")
            print_series(chunk, catalog_delta_section, describe_catalog)

    if args.backend is None and args.kind in ("all", "grad"):
        chunk = series("grad")[-(last_n + 1):]
        if chunk:
            print("=== grad ===")
            print_series(chunk, grad_delta_section, describe_grad)

    if args.backend is None and args.kind in ("all", "ops"):
        chunk = series("ops")[-(last_n + 1):]
        if chunk:
            print("=== ops ===")
            print_series(chunk, ops_delta_section, describe_ops)

    if args.backend is None and args.kind in ("all", "delegation-grid"):
        chunk = series("delegation-grid")[-(last_n + 1):]
        if chunk:
            print("=== delegation-grid ===")
            print_series(chunk, delegation_grid_delta_section, describe_delegation_grid)

    if args.backend is None and args.kind in ("all", "native-sweep"):
        chunk = series("native-sweep")[-(last_n + 1):]
        if chunk:
            print("=== native-sweep ===")
            print_series(chunk, native_sweep_delta_section, describe_native_sweep)

    tests_backends = [args.backend] if args.backend else sorted({e["backend"] for e in series("tests")})
    for backend in tests_backends if args.kind in ("all", "tests") else []:
        chunk = series("tests", backend)[-(last_n + 1):]
        if chunk:
            print(f"=== tests: {backend} ===")
            print_series(chunk, tests_delta_section, describe_tests)
    return 0


def cmd_diff(args):
    ledger_dir = Path(args.ledger_dir)
    kind = "catalog" if args.kind in ("rows", "delegation") else args.kind
    if kind in ("catalog", "tests") and not args.backend:
        print("FAIL: --backend is required for catalog, rows, delegation and tests diffs", file=sys.stderr)
        return 2
    entries = sorted([e for e in read_entries(ledger_dir / "ledger.jsonl")
                      if e.get("kind") == kind and (not args.backend or e.get("backend") == args.backend)],
                     key=observation_time)
    if not entries:
        print(f"FAIL: no {kind} entries for backend {args.backend}", file=sys.stderr)
        return 2
    for idx in (args.from_index, args.to_index):
        if not 1 <= idx <= len(entries):
            print(f"FAIL: index {idx} out of range 1..{len(entries)}", file=sys.stderr)
            return 2
    frm, to = entries[args.from_index - 1], entries[args.to_index - 1]
    if kind == "grad":
        for e in (frm, to):
            grad_history(e, entries)
    print("FROM\n" + "\n".join(coverage_tables.lineage_header(frm)))
    print("TO\n" + "\n".join(coverage_tables.lineage_header(to)))
    print(f"{args.kind} {args.backend or 'source'}: #{args.from_index} [{frm['timestamp']}] tag={frm['tag']} -> "
          f"#{args.to_index} [{to['timestamp']}] tag={to['tag']}")
    delta = {"catalog": catalog_delta_section, "rows": coverage_tables.row_delta,
             "delegation": coverage_tables.delegation_delta, "delegation-src": delegation_source.source_delta,
             "grad": grad_delta_section, "tests": tests_delta_section, "ops": ops_delta_section,
             "delegation-grid": delegation_grid_delta_section,
             "native-sweep": native_sweep_delta_section}[args.kind]
    for line in delta(to, frm):
        if line:
            print(line)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record", help="record one KernelSpecCatalogConsistencyTest report")
    record.add_argument("--backend", required=True)
    record.add_argument("--report", required=True)
    record.add_argument("--gate-log")
    record.add_argument("--tag", default="adhoc")
    record.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    record.set_defaults(func=cmd_record)

    show = sub.add_parser("show", help="print the latest table(s) and delta")
    show.add_argument("--backend")
    show.add_argument("--kind", choices=("all", "catalog", "rows", "delegation", "delegation-src", "grad", "tests",
                                          "ops", "delegation-grid", "native-sweep"), default="all")
    show.add_argument("--last", type=int)
    show.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    show.set_defaults(func=cmd_show)

    diff = sub.add_parser("diff", help="compare two recorded catalog entries for one backend")
    diff.add_argument("--backend")
    diff.add_argument("--kind", choices=("catalog", "rows", "delegation", "delegation-src", "grad", "tests", "ops",
                                          "delegation-grid", "native-sweep"), default="catalog")
    diff.add_argument("--from", dest="from_index", type=int, required=True)
    diff.add_argument("--to", dest="to_index", type=int, required=True)
    diff.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    diff.set_defaults(func=cmd_diff)

    grad = sub.add_parser("grad", help="static gradient-coverage census of nd4j-api op classes")
    grad.add_argument("--tag", default="adhoc")
    grad.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    grad.set_defaults(func=cmd_grad)

    source = sub.add_parser("delegation-src", help="static platform helper and derived mapping census")
    source.add_argument("--backend", help="backend of the catalog used for row cross references")
    source.add_argument("--tag", default="adhoc")
    source.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    source.set_defaults(func=cmd_delegation_src)

    tests = sub.add_parser("tests", help="record one surefire tee log's per-class results")
    tests.add_argument("--log", required=True)
    tests.add_argument("--backend", required=True)
    tests.add_argument("--tag", default="adhoc")
    # run_test_batch.sh's shared-fork stage: its classes, comma-separated (parse_tests_log's NOT_RUN records).
    tests.add_argument("--shared-fork-classes", default="")
    tests.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    tests.set_defaults(func=cmd_tests)

    ops = sub.add_parser("ops", help="tally per (row, lane) confirmed-working state across every backend's catalog")
    ops.add_argument("--backend", action="append", help="repeatable; default: every backend with a catalog entry")
    ops.add_argument("--log", action="append", default=[], help="repeatable surefire tee log, in addition to the "
                      "latest `tests` entry's log for each selected backend")
    ops.add_argument("--results-dir", default=str(Path.home() / ".dl4j" / "test-results"),
                      help="TestResultRecorderExtension JSONL directory (ignored if --results-file is given)")
    ops.add_argument("--results-glob", default="results-*.jsonl")
    ops.add_argument("--results-days", type=int, default=1,
                      help="how many of the most recent --results-glob matches under --results-dir to scan "
                           "(sorted by name, which is the date-stamped filename); 0 = scan all of them")
    ops.add_argument("--run-dir", default=None,
                      help="this batch's own evidence: its result store <RUN_DIR>/test-results (every day's file; replaces "
                           "--results-dir scanning) and, for ops, only the tests entries whose log is below "
                           "<RUN_DIR>. Used by shared-lane batches; --results-file still wins")
    ops.add_argument("--results-file", action="append", default=[],
                      help="repeatable explicit JSONL file; given at least once, replaces --results-dir scanning")
    ops.add_argument("--tag", default="adhoc")
    ops.add_argument("--allow-no-catalog", action="store_true",
                      help="a ledger that holds no catalog entry is not an error: print NOT_RECORDED, append "
                           "nothing and exit 0 (a test batch that ran no gate; see without_catalog)")
    ops.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    ops.set_defaults(func=cmd_ops)

    delegation_grid = sub.add_parser("delegation-grid",
        help="tally per (row, vendor) confirmed-working state for eager PlatformHelper delegation")
    delegation_grid.add_argument("--backend", action="append",
                                  help="repeatable; default: every backend with a catalog entry")
    delegation_grid.add_argument("--results-dir", default=str(Path.home() / ".dl4j" / "test-results"),
                      help="TestResultRecorderExtension JSONL directory (ignored if --results-file is given)")
    delegation_grid.add_argument("--results-glob", default="results-*.jsonl")
    delegation_grid.add_argument("--results-days", type=int, default=1,
                      help="how many of the most recent --results-glob matches under --results-dir to scan "
                           "(sorted by name, which is the date-stamped filename); 0 = scan all of them")
    delegation_grid.add_argument("--run-dir", default=None,
                      help="this batch's own evidence: its result store <RUN_DIR>/test-results (every day's file; replaces "
                           "--results-dir scanning) and, for ops, only the tests entries whose log is below "
                           "<RUN_DIR>. Used by shared-lane batches; --results-file still wins")
    delegation_grid.add_argument("--results-file", action="append", default=[],
                      help="repeatable explicit JSONL file; given at least once, replaces --results-dir scanning")
    delegation_grid.add_argument("--tag", default="adhoc")
    delegation_grid.add_argument("--allow-no-catalog", action="store_true",
                                  help="a ledger that holds no catalog entry is not an error: print NOT_RECORDED, "
                                       "append nothing and exit 0 (see without_catalog)")
    delegation_grid.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    delegation_grid.set_defaults(func=cmd_delegation_grid)

    primitives = sub.add_parser("primitives",
        help="tally per (lane, primitive) confirmed-working state for KernelExpr/TensorOp primitives")
    primitives.add_argument("--results-dir", default=str(Path.home() / ".dl4j" / "test-results"),
                      help="TestResultRecorderExtension JSONL directory (ignored if --results-file is given)")
    primitives.add_argument("--results-glob", default="results-*.jsonl")
    primitives.add_argument("--results-days", type=int, default=1,
                      help="how many of the most recent --results-glob matches under --results-dir to scan "
                           "(sorted by name, which is the date-stamped filename); 0 = scan all of them")
    primitives.add_argument("--run-dir", default=None,
                      help="this batch's own evidence: its result store <RUN_DIR>/test-results (every day's file; replaces "
                           "--results-dir scanning) and, for ops, only the tests entries whose log is below "
                           "<RUN_DIR>. Used by shared-lane batches; --results-file still wins")
    primitives.add_argument("--results-file", action="append", default=[],
                      help="repeatable explicit JSONL file; given at least once, replaces --results-dir scanning")
    primitives.add_argument("--tag", default="adhoc")
    primitives.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    primitives.set_defaults(func=cmd_primitives)

    native_sweep = sub.add_parser("native-sweep",
        help="group NativeDeclarableDtypeSweepTest's failing cells by leading failure class, per op")
    native_sweep.add_argument("--backend", action="append",
                              help="repeatable; keep only these result backends (default: every backend seen)")
    native_sweep.add_argument("--log", action="append", default=[],
                              help="repeatable surefire tee log of the run; needs --log-backend")
    native_sweep.add_argument("--log-backend", help="backend (Maven artifactId) every --log belongs to")
    native_sweep.add_argument("--results-dir", default=str(Path.home() / ".dl4j" / "test-results"),
                      help="TestResultRecorderExtension JSONL directory (ignored if --results-file is given)")
    native_sweep.add_argument("--results-glob", default="results-*.jsonl")
    native_sweep.add_argument("--results-days", type=int, default=1,
                      help="how many of the most recent --results-glob matches under --results-dir to scan "
                           "(sorted by name, which is the date-stamped filename); 0 = scan all of them")
    native_sweep.add_argument("--run-dir", default=None,
                      help="this batch's own evidence: its result store <RUN_DIR>/test-results (every day's file; replaces "
                           "--results-dir scanning) and, for ops, only the tests entries whose log is below "
                           "<RUN_DIR>. Used by shared-lane batches; --results-file still wins")
    native_sweep.add_argument("--results-file", action="append", default=[],
                      help="repeatable explicit JSONL file; given at least once, replaces --results-dir scanning")
    native_sweep.add_argument("--tag", default="adhoc")
    native_sweep.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    native_sweep.set_defaults(func=cmd_native_sweep)

    backfill = sub.add_parser("backfill", help="import chronological historical coverage reports or grad JSON evidence")
    backfill.add_argument("--tsv", required=True)
    backfill.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    backfill.set_defaults(func=cmd_backfill)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

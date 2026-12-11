#!/usr/bin/env python3
"""The declared coverage join (ADR-0151 section 7), computed from source declarations with no artifact loaded.

A row is IMPLEMENTED on a lane when every primitive it needs is implemented there for at least one descriptor
dtype, DELEGATED on a backend when a delegation mapping translates it, and NATIVE otherwise.  Four inputs meet:

  row facts   libnd4j/KERNELSPEC_ROW_FACTS.<chip>.txt (ROWFACTS_FORMAT 1 or 2), one file per native artifact: the closed
              LANE vocabulary (ROWFACTS_LANE lines: NAME, TYPE|PER_CALL, exclusive group), then per row and dtype
              group the program kind, the TensorOp tokens each (presentation, lane-condition set) needs, the central
              region keys (ROWREGION, ROWREGION_PART), the expression ops (ROWEXPR, ROWEXPR_TEMPLATE: lists spelled
              with exprOpName, read as the ExprOp enumerators the lane tables are keyed by) and, as their
              own dtype partitions, the dispatch's compute / storage types (ROWTYPES, ROWTYPES_PART) and the
              reduce monoids x accumulators (ROWMONOID; `MONOID@ANY` is a question that names no accumulator);
              optionally one dtype-independent ROWSTATIC line per row
              (BODY, BODY_INPUTS, OUTPUTS: decides the ACL derived-helper conditions); a `ROWFACTS_LANE <FAMILY>:*`
              line declares a parameterised lane-fact family (MAPPED_CALL:<api>);
  lane facts  coverage_source.py: per engine the TENSOR / EXPR primitive verdicts, the monoid x accumulator
              verdicts, the REDUCE / CONTRACT token modes and, when it exposes read_all_lane_admission, the lane facts
              of the registered admission type; this module's own readers answer only what that leaves out;
  delegation  coverage_delegation.py JSON (coverage-delegation/1): per backend the ProgramApiMapping entries.  A
              platform helper is an eager backend's DELEGATED / CONDITIONAL verdict (registerDelegationBackend).

Facts of one chip are never applied to another chip: the join, the matrix and the crosscheck are keyed by chip.
What cannot be data is a named condition of the join (NAMED_CONDITIONS), never a per-row exception.  The
registry's census (COVERAGE_ROW / COVERAGE lines) is the cross-check; every disagreement per (lane, row) is
given exactly one class of CROSSCHECK_CLASSES.

Commands:
  join       [--row-facts PATH[:CHIP]]... [--delegation J] [--lanes J] [--out J] [--md M]
  crosscheck [--row-facts PATH[:CHIP]]... --census PATH[:CHIP]... [--declaration D] [--delegation J] [--lanes J]
             [--out J] [--md M]                                         (exit 1 on any DEFECT)
  render     [--row-facts PATH[:CHIP]]... [--delegation J] [--lanes J] --out M
  inputs     [--row-facts PATH[:CHIP]]...   every repo-relative file the commands above read
  experiment --row-facts PATH[:CHIP] --declaration D --out F [--monoid-empty] [--template-empty] [--no-rowexpr]
             a copy of a FORMAT 1 facts file with the ROWFACTS_LANE header and one ROWEXPR line per group taken from
             PRIMITIVE_CLOSURE ROW (--monoid-empty: final-shape ROWMONOID `-` lines)
  selftest   [--quiet] run coverage_join_fixture.py
"""
import sys

sys.dont_write_bytecode = True

import argparse
import bisect
import copy
import glob
import itertools
import json
import os
import re
import tempfile
from pathlib import Path

import coverage_source as cs

FORMAT = "coverage-join/3"
ROW_FACTS_HEADER = "ROWFACTS_FORMAT 1"
# v15 (FMT2): the two grammars this reader knows (KernelPrimitiveConformance.cpp:3353-3410; FORMAT 2 differs from 1 in exactly
# these points: ROWEXPR is a 6-field line per (presentation, laneSet) in its own dtype partition, ROWEXPR_TEMPLATE is the same
# shape, ROWEXPR_UNDECLARED states why a dtype's expression columns are UNDECLARED, and ROWUNDERIVED replaces every other line of
# a row whose central program is UNDERIVED).  Any other version is an error, never a best-effort read.
ROW_FACTS_FORMATS = {"ROWFACTS_FORMAT 1": 1, "ROWFACTS_FORMAT 2": 2}
FORMAT2_RECORDS = ("ROWEXPR_UNDECLARED", "ROWUNDERIVED", "ROWFACT_ERROR")
ARTIFACT_PREFIX = "ROWFACTS_ARTIFACT "
LANE_PREFIX = "ROWFACTS_LANE "
ROW_FACTS_GLOB = os.path.join("libnd4j", "KERNELSPEC_ROW_FACTS.*.txt")
DELEGATION_FORMAT = "coverage-delegation/1"
TOOL_FILES = ("tools/agent-workflow/coverage_join.py", "tools/agent-workflow/coverage_source.py",
              "tools/agent-workflow/coverage_delegation.py")

# The native artifacts: the exclusive chip chain of libnd4j/CMakeLists.txt.
CHIPS = ("cpu", "cuda", "tpu", "hexagon", "vulkan", "levelzero")

IMPLEMENTED = "IMPLEMENTED"
DELEGATED = "DELEGATED"
NATIVE = "NATIVE"
CONDITIONAL = "CONDITIONAL"
COLUMNS_UNDECLARED = "COLUMNS_UNDECLARED"
KIND_NOT_DECLARED = "KIND_NOT_DECLARED"
FACTS_MISSING = "FACTS_MISSING"
VERDICTS = (IMPLEMENTED, DELEGATED, CONDITIONAL, COLUMNS_UNDECLARED, KIND_NOT_DECLARED, FACTS_MISSING, NATIVE)
VERDICT_LETTER = {IMPLEMENTED: "I", DELEGATED: "D", CONDITIONAL: "C", COLUMNS_UNDECLARED: "U",
                  KIND_NOT_DECLARED: "K", FACTS_MISSING: "?", NATIVE: "N"}
# Precedence when a lane verdict and a delegation verdict meet (combine_backend).
VERDICT_RANK = dict((v, len(VERDICTS) - i) for i, v in enumerate(VERDICTS))

# The LANE conditions the fallback readers of this module can answer from lane source text.  They are readers'
# knowledge, NOT the vocabulary: the closed LANE vocabulary of a facts file is the file's own ROWFACTS_LANE lines
# (LaneVocabulary), and no evaluation step names a condition outside those lines.
REDUCE_EXPANDED = "REDUCE_EXPANDED"
# OFFSET_EXPANDED: the lane's TensorLaneTable mode(TensorOp::OFFSET) is EXPAND (an expanded OFFSET walks
# affineOffsetGraph); read from the same lane tensor table as REDUCE_EXPANDED (an `expand(TensorOp::OFFSET)`
# declaration or an EXPAND entry of the lane's tensor-translation macro).
OFFSET_EXPANDED = "OFFSET_EXPANDED"
# BELOW_EXPANDED (ProgramCondition, ProgramPrimitives.h): the lane's TensorLaneTable mode(TensorOp::BELOW) is EXPAND (an
# expanded BELOW walks belowLessGraph); the same reading as OFFSET_EXPANDED, from the BELOW cell of the lane tensor table
# (h-join-tooling W11: no reader answered it, so it was UNDECIDABLE for every lane and every row naming it was CONDITIONAL).
BELOW_EXPANDED = "BELOW_EXPANDED"
CONTRACT_EXPANDED_FOR_CALL = "CONTRACT_EXPANDED_FOR_CALL"
LANE_INDEX_BRIDGE = "LANE_INDEX_BRIDGE"
LANE_INPUT_WRITE = "LANE_INPUT_WRITE"
LANE_OUTPUT_READ = "LANE_OUTPUT_READ"
LANE_TENSORIZED_CARRIED_REGION = "LANE_TENSORIZED_CARRIED_REGION"
LANE_NATIVE_SCAN_REGION = "LANE_NATIVE_SCAN_REGION"
LANE_FOLD_ORDER_HOST_CHUNKS = "LANE_FOLD_ORDER_HOST_CHUNKS"
LANE_FOLD_ORDER_DEVICE_BLOCK = "LANE_FOLD_ORDER_DEVICE_BLOCK"
LANE_CHUNKED_FOLD = "LANE_CHUNKED_FOLD"
CAPABILITY_CONDITIONS = (LANE_INDEX_BRIDGE, LANE_INPUT_WRITE, LANE_OUTPUT_READ, LANE_TENSORIZED_CARRIED_REGION,
                         LANE_NATIVE_SCAN_REGION, LANE_FOLD_ORDER_HOST_CHUNKS, LANE_FOLD_ORDER_DEVICE_BLOCK,
                         LANE_CHUNKED_FOLD)
SPAN_ATOM = "EXPANDED_POSITION_SPAN"
# The expanded tokens whose positions the native span rule checks: kernel_templates::expandedPositionRejection runs only
# inside choosePositionType, which admitOffset / admitBelow (and Emitter::requirePositionSpan) call for OFFSET and BELOW
# (KernelTemplates.h).  An expanded READ builds from PERMUTE / PREFIX / RESHAPE / BROADCAST
# (TensorLaneTable::structuralPrimitives, KernelLaneTables.h): no IOTA, no computed position, no span rule.
SPAN_TOKENS = ("OFFSET", "BELOW")
# The lane's declared integer position region (LaneTableTraits indexRegionTypes, natively verified against the
# lane's own bindLaneTypes): choosePositionType runs an expanded position in the region's INT32, then INT64 type.
# offsetComputedSpans already refuses any span INT64 cannot hold, identically on every lane, so a lane that binds the
# INT64 region admits every span the dispatch can state: the span condition is decided (no atom). Only INT32 (span
# <= INT32) or no region (the in-place rule at the row's compute) leaves the per-call span condition.
INDEX_REGION_INT64 = "LANE_INDEX_REGION_INT64"


def span_needs_atom(lane):
    """Whether an expanded OFFSET / BELOW on `lane` is conditional on the per-call position span: False only when the
    lane's fact says it binds the INT64 index region; an undeclared, ABSENT or undecided fact keeps the condition."""
    return fact_value(lane.fact(INDEX_REGION_INT64), INDEX_REGION_INT64, lane.chip) is not True
PLATFORM_KINDS = ("WINDOW", "ATTENTION")
EAGER_FAMILY = "eager"
LANE_TYPES = ("TYPE", "PER_CALL", "DEVICE")
# The verdicts of one lane fact (coverage_source.read_lane_admission): the first six are its closed list (PER_DEVICE: a
# fact of the engine's admission device, decided per device at run time -- a named condition evaluated both ways);
# CONDITIONAL is the fallback readers' own verdict for a fact that depends on named conditions of the lane's world.
FACT_VERDICTS = ("HOLDS", "ABSENT", "PER_CALL", "PER_ARTIFACT", "PER_DEVICE", "UNDECIDABLE")
ANSWERED_BY_SOURCE = "coverage_source"
ANSWERED_BY_JOIN = "coverage_join"
PER_CALL_PREFIX = "PER_CALL:"
PER_DEVICE_PREFIX = "PER_DEVICE:"
# The device fact the FLUSH rules of the join read (activeDeviceComparisonsFlush, kernelspec/impl/DeviceProfile.cpp:230)
# and the monoids / composition they act on (KernelTemplates.h legality(op, monoid, accumulator); KernelExprEmitter.h
# composedBody: a flushing device expands a lane-mapped MIN / MAX through composeMinTernary / composeMaxTernary).
FLUSH = "DEVICE_COMPARISONS_FLUSH"
FLUSH_MONOIDS = ("MAX", "MIN", "ARGMAX", "ARGMIN")
FLUSH_MIN_MAX = ("MIN", "MAX")
FLOAT_ACCUMULATORS = frozenset(("FLOAT32", "HALF", "BFLOAT16", "DOUBLE", "FLOAT8", "FLOAT8_E5M2", "HALF2"))
KERNEL_EXPR_MATH = "libnd4j/include/graph/kernelspec/impl/KernelExprMath.cpp"
KERNEL_EXPR_ENUM = "libnd4j/include/graph/kernelspec/KernelExpr.h"
DEVICE_PROFILE_HEADER = "libnd4j/include/graph/kernelspec/DeviceProfile.h"
GRAPH_DIR = "libnd4j/include/graph"
# The central compositions a flushing device expands MIN / MAX to, read from KernelExprMath.cpp when a repo is given;
# these are the values of that source (composeMinTernary: select(a < b, a, b), composeMaxTernary: select(a > b, a, b)).
FLUSH_COMPOSITION = {"MIN": ("CMP_LT", "SELECT"), "MAX": ("CMP_GT", "SELECT")}
_COMPARISON_OPS = {"<": "CMP_LT", "<=": "CMP_LE", ">": "CMP_GT", ">=": "CMP_GE", "==": "CMP_EQ", "!=": "CMP_NE"}

# The closed list of named conditions (ADR-0151 section 7).
NAMED_CONDITIONS = ("DEVICE_PROFILE", "ROUTING_POLICY", "APPROX_TRANSCENDENTAL", "HOST_ISA", "FMA_CONTRACTION",
                    "FOLD_ELEMENT_COUNT", CONTRACT_EXPANDED_FOR_CALL, "PER_CALL", "PER_DEVICE", FLUSH, "TYPE_CONDITION",
                    "PLATFORM_HELPER", SPAN_ATOM, "LANE_CAPABILITY", "BUILD", "COMPUTE_TYPE",
                    # v12 (D1): a mapping constraint the region states per call, and a region attribute the central
                    # describer states only on some paths (or through code the reader cannot follow)
                    "CONSTRAINT", "ATTRIBUTE_NAMES",
                    # v16 (T1): a composite op the lane's table leaves unassigned gets its outcome derived by seal(): COMPOSE
                    # when every op of the composition's reach is implemented, else SUPPLY (a table that hosts native
                    # regions) or a legal REJECT (a vendor op list).  coverage_source resolves it from the verified seal()
                    # rules where they force COMPOSE; where the reach decides (laneReachOf runs the composition, which
                    # source text cannot evaluate) the cell is conditional on this name
                    "SEAL_DERIVATION")

# Every disagreement between the join and the census has exactly one of these classes.
C_AGREE = "AGREE"
C_AGREE_COND = "AGREE_UNDER_CONDITION"
C_COLUMNS = "COLUMNS_UNDECLARED"
C_KIND = "KIND_NOT_DECLARED"
C_NO_PROGRAM = "NO_PROGRAM"
C_NAMED = "NAMED_CONDITION"
C_PROBE = "PROBE_EMISSION"
C_SEAL = "SEAL_COMPOSITE"
C_DRIFT = "LANE_SOURCE_DRIFT"
C_REGION = "REGION_UNKNOWN"
C_DEFECT = "DEFECT"
# The profile set a census lists for a lane (COVERAGE_LANE_PROFILES ids, `profiles=<n>`) is not the set the declared
# sources produce: the canonical samples plus the registrations the chip's native artifact compiles.  Always a defect.
C_PROFILE_SET = "PROFILE_SET_DRIFT"
# A canonical sample holds a constant for a capability or a FloatEnvironment member that no registration of its engine
# can produce on any chip or path (a runtime-valued path produces any value): no real device of the engine can be that
# sample.  Profile-level and chip-independent; always a defect.
C_SAMPLE_CONTRADICTS = "SAMPLE_CONTRADICTS_REGISTERED"
# The delegation half: the census's per-cell route (cells.json: rowCells, else the identity cells) is the evidence of what a
# resolved mapping did.  ROUTE_SPLIT: the deciding identities of the row state a mapped route (DELEGATED, MAPPED_TRANSLATE) and an
# unmapped one (TRANSLATED, NATIVE_SUPPLY, NONE) for one (lane, row, dtype) cell, so the cell has no single answer;
# ROUTE_EVIDENCE_ABSENT: the census states no route for the cell (no cells.json and COVERAGE_LANE_ROUTES `delegated` is not 0,
# or no identity of cells.json names the row); CONDITION_UNDECIDABLE_FOR_SAMPLE: the only mappings that could resolve the slot
# carry condition atoms nothing decides (the slot-level producer states them per sample, or the build / host decides them) and the
# census route is unmapped, so the cell is neither borne out nor refuted.  None is a DEFECT and none is guessed.
C_ROUTE_SPLIT = "ROUTE_SPLIT"
C_ROUTE_ABSENT = "ROUTE_EVIDENCE_ABSENT"
C_CONDITION_UNDECIDABLE = "CONDITION_UNDECIDABLE_FOR_SAMPLE"
# v15 (F6): the closure marker `UNDERIVED:admission-declined-with-every-token-emitted:<reason>` (KernelPrimitiveConformance.cpp:3964:
# the row was probed and no (presentation, REDUCE, CONTRACT) path admits it) -- the row has no derivable central program.  The switch is
# a test double (the fixture flips it to prove the fix matters).
UNDERIVED_DECLINED = "admission-declined-with-every-token-emitted:"
F6_NO_PROGRAM_CLOSURE = True
CROSSCHECK_CLASSES = (C_AGREE, C_AGREE_COND, C_COLUMNS, C_KIND, C_NO_PROGRAM, C_NAMED, C_PROBE, C_SEAL, C_DRIFT,
                      C_REGION, C_DEFECT, C_PROFILE_SET, C_SAMPLE_CONTRADICTS, C_ROUTE_SPLIT, C_ROUTE_ABSENT,
                      C_CONDITION_UNDECIDABLE)


def check_class(cls):
    """A crosscheck class is one of CROSSCHECK_CLASSES or NAMED_CONDITION:<names>; anything else is an error."""
    if cls in CROSSCHECK_CLASSES or cls.startswith(C_NAMED + ":"):
        return cls
    raise JoinError("unknown crosscheck class %r" % cls)


# Census dtype code -> sd::DataType name: every code the census can print (nativeCoverageDtypes(), KernelLaneCoverage.cpp), in its
# order.  The first thirteen are the KDT_* mask bits of kernelDTypeBitNames() (the lane sweep, COVERAGE and COVERAGE_EXPECTED
# lines) with the DataType kernelDTypeBitToDataType() binds each to (BOOL among them); the last five are the storage types a native
# descriptor admits that have no mask bit (FP8 E4M3 / E5M2, UTF8 / 16 / 32), so no lane row is swept at them.  A mask bit that binds
# no DataType prints as BIT_<n>; a DataType that is no mask bit prints as DTYPE_<ordinal> (dtypeLabel(),
# KernelPrimitiveConformance.cpp), the ordinal being the enumerator's value in array/DataType.h (_OPAQUE_DTYPES).
# This table is the twin of coverage_source.read_coverage_dtypes(); check_dtype_vocabulary refuses a tree whose census differs.
DTYPE_LABELS = {
    "F32": "FLOAT32", "F16": "HALF", "BF16": "BFLOAT16", "F64": "DOUBLE", "I32": "INT32", "I64": "INT64",
    "I8": "INT8", "BOOL": "BOOL", "I16": "INT16", "U8": "UINT8", "U16": "UINT16", "U32": "UINT32", "U64": "UINT64",
    "F8": "FLOAT8", "F8_E5M2": "FLOAT8_E5M2", "UTF8": "UTF8", "UTF16": "UTF16", "UTF32": "UTF32",
}
_OPAQUE_LABEL = re.compile(r"^(?:DTYPE|BIT)_[0-9]+$")
_ORDINAL_LABEL = re.compile(r"^DTYPE_([0-9]+)$")
# A census cell token (nativeCoverageCellKey, KernelLaneCoverage.h): a dtype code, or -- for a row whose output type is a call
# argument (cast, bitcast, ggml_dequantize) -- "<DTYPE>><TARGET>", the swept dtype and the type output 0 is written at.  The
# COVERAGE / COVERAGE_EXPECTED lines, the row-facts group lists and the ledger all name a keyed cell by the pair.
_CELL_LABEL = re.compile(r"^[A-Z][A-Z0-9_]*(?:>[A-Z][A-Z0-9_]*)?$")


def split_cell_label(label):
    """(dtype, target) of a census cell token; target is None for a cell of a row that is not keyed."""
    base, sep, target = label.partition(">")
    return (base, target) if sep else (label, None)
# DTYPE_<ordinal> -> DataType name of the tree being joined (check_dtype_vocabulary binds it from array/DataType.h; empty until then)
_OPAQUE_DTYPES = {}
# what check_dtype_vocabulary found for the tree being joined: {"status": READ | MISMATCH | NOT_READ | NOT_CHECKED, ...}
DTYPE_VOCABULARY = {"status": "NOT_CHECKED", "reason": "check_dtype_vocabulary has not run"}

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# An ExprOp enumerator (KernelExpr.h): the spelling the lane expression tables and every ExprOp set of this module use.
# A renderer's ROWEXPR / ROWEXPR_TEMPLATE list is spelled with exprOpName (lower_snake_case: `gt`, `select`, `scalar`).
_ENUMERATOR = re.compile(r"^[A-Z][A-Z0-9_]*$")
# True: a ROWEXPR / ROWEXPR_TEMPLATE list is resolved to ExprOp enumerators (_expr_op_names).  False is a test double that reads the
# names as written, so a fixture can emulate a reader that matches the renderer's `gt` against a lane table keyed by `CMP_GT`.
EXPR_NAME_RESOLUTION = True
# The member part of a `<FAMILY>:<member>` lane condition (a region key / API / entry name: letters, digits, `_`, `.`,
# `/`, `:`, `-`; v7 widened it for `MAPPED_CALL:<regionKey>:<api>:<entry>`).
_MEMBER = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./:\-]*$")
# v7: a MAPPED_CALL member is a DEVICE predicate of one profile (DeviceProfile::hasApi && !lacks), one vocabulary line
# per member: `ROWFACTS_LANE MAPPED_CALL:<regionKey>:<api>:<entry> DEVICE api=<api>@<revision> caps=<names|-> numerics=<N>`.
MAPPED_CALL = "MAPPED_CALL"
MAPPED_NUMERICS = ("EXACT", "APPROX_TRANSCENDENTAL", "FLUSHES_SUBNORMALS")
# The DeviceCapability enumerators (kernelspec/DeviceProfile.h); read_device_capabilities(repo) reads the live list and
# the profile reader refuses a tree whose enum differs from this tuple.
DEVICE_CAPABILITIES = ("FP16", "BF16", "FP8", "FP64", "INT64", "INT8", "STORAGE16", "SUBGROUP", "ATOMICS", "MATRIX_UNIT",
                       "STORAGE8", "INT8_DOT")
# The per-profile verdicts of one MAPPED_CALL member (rank order: the census's engine cell takes the best profile).
PV_HOLDS = "HOLDS"
PV_CONDITIONAL = "CONDITIONAL"
PV_NUMERICS = "NUMERICS_PERMISSION"
PV_STRUCTURAL = "STRUCTURAL_ONLY"
PV_ABSENT = "ABSENT"
PROFILE_VERDICT_RANK = {PV_HOLDS: 4, PV_CONDITIONAL: 3, PV_NUMERICS: 2, PV_STRUCTURAL: 1, PV_ABSENT: 0}
NUMERICS_ATOM = "NUMERICS_PERMISSION:APPROX_TRANSCENDENTAL"
STRUCTURAL_ATOM = "STRUCTURAL_ONLY:FLUSHES_SUBNORMALS"
_API_REV = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.\-]*)@([0-9]+)$")
_ROWNAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./:\-]*$")
_SEMANTIC = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./:\-]*$")
_REASON = re.compile(r"^[^ ]+$")
_UNDECLARED_ANSWERS = ("UNDECLARED:KIND", "UNDECLARED:STAGED_PART")
_DECLINED_ANSWERS = ("DECLINED:DISPATCH", "DECLINED:PRESENTATION", "DECLINED:LANE_PREREQUISITE")
MAX_ATOMS = 12


class RowFactsError(Exception):
    """Malformed row-facts input; .errors holds one 'line N: ...' string per malformed line."""

    def __init__(self, errors):
        Exception.__init__(self, "; ".join(errors))
        self.errors = errors


class RowFactsFileError(RowFactsError):
    """load_facts: a row-facts FILE is malformed.  .path is the file, .errors its 'line N: ...' strings (the lines
    the CLI prints before it exits 2).  A library caller catches this instead of SystemExit."""

    def __init__(self, path, errors):
        RowFactsError.__init__(self, errors)
        self.path = path

    def report(self, stream):
        """Write the file and its malformed lines (at most 200) to `stream`, the text the CLI prints before it
        exits 2."""
        stream.write("row facts %s: %d malformed line(s)\n" % (self.path, len(self.errors)))
        for e in self.errors[:200]:
            stream.write("  %s\n" % e)


class JoinError(Exception):
    pass


def known_label(label):
    """A census dtype code or DTYPE_/BIT_ spelling; a keyed cell token (split_cell_label) when both halves are."""
    base, target = split_cell_label(label)
    return all(part in DTYPE_LABELS or bool(_OPAQUE_LABEL.match(part))
               for part in ((base,) if target is None else (base, target)))


def dtype_name(label):
    """The sd::DataType name of a census dtype code (DTYPE_LABELS) or of a DTYPE_<ordinal> spelling (_OPAQUE_DTYPES, bound by
    check_dtype_vocabulary); None for a label the join cannot resolve (BIT_<n>, or a DTYPE_<ordinal> of a tree whose
    array/DataType.h was not read).  A keyed cell token names its swept dtype's type: the operand and storage type of the
    cell's call (its target is the type output 0 is written at)."""
    base, _target = split_cell_label(label)
    name = DTYPE_LABELS.get(base)
    return name if name is not None else _OPAQUE_DTYPES.get(base)


def check_dtype_vocabulary(repo, payload=None):
    """Read the dtype vocabulary of the tree's census (coverage_source.read_coverage_dtypes), compare it with DTYPE_LABELS and bind
    the DTYPE_<ordinal> spellings of every DataType that is no mask bit.  Sets and returns DTYPE_VOCABULARY:
      READ         the tree's census codes and DataTypes are exactly DTYPE_LABELS;
      MISMATCH     they differ ("onlyInSource" / "onlyInJoin" / "differ" name the codes): the join keeps its own table and says so;
      NOT_READ     the census source could not be read ("reason");
      NOT_CHECKED  a lanes payload (the fixture form) that carries no `dtypeVocabulary`.
    A lanes payload may carry its own `dtypeVocabulary` (the shape coverage_source.read_coverage_dtypes returns)."""
    global DTYPE_VOCABULARY
    _OPAQUE_DTYPES.clear()
    if payload is not None:
        got = payload.get("dtypeVocabulary")
        if got is None:
            DTYPE_VOCABULARY = {"status": "NOT_CHECKED", "reason": "the lanes payload carries no dtypeVocabulary"}
            return DTYPE_VOCABULARY
    else:
        fn = getattr(cs, "read_coverage_dtypes", None)
        if fn is None:
            DTYPE_VOCABULARY = {"status": "NOT_READ", "reason": "coverage_source has no read_coverage_dtypes"}
            return DTYPE_VOCABULARY
        try:
            got = fn(repo)
        except (cs.LocatorError, IOError, OSError) as exc:
            DTYPE_VOCABULARY = {"status": "NOT_READ", "reason": str(exc)}
            return DTYPE_VOCABULARY
    labels = got["labels"]
    mask_types = set(t for _k, _c, t in got["maskBits"] if t)
    for ordinal, name in got["ordinals"].items():
        if name not in mask_types:       # dtypeLabel() prints DTYPE_<ordinal> for a DataType that is no mask bit
            _OPAQUE_DTYPES["DTYPE_%d" % int(ordinal)] = name
    problems = {"onlyInSource": sorted(set(labels) - set(DTYPE_LABELS)), "onlyInJoin": sorted(set(DTYPE_LABELS) - set(labels)),
                "differ": sorted(k for k in set(labels) & set(DTYPE_LABELS) if labels[k] != DTYPE_LABELS[k])}
    DTYPE_VOCABULARY = {"status": "MISMATCH" if any(problems.values()) else "READ", "file": got.get("file"),
                        "labels": dict(labels), "nativeOnly": list(got["nativeOnly"]), "unboundBits": list(got["unboundBits"]),
                        "opaque": dict(_OPAQUE_DTYPES)}
    if any(problems.values()):
        DTYPE_VOCABULARY["problems"] = dict((k, v) for k, v in problems.items() if v)
    return DTYPE_VOCABULARY


# ---------------------------------------------------------------------------
# row facts
# ---------------------------------------------------------------------------
class LaneVocabulary(object):
    """The closed LANE vocabulary of one facts file: its `ROWFACTS_LANE <NAME> <TYPE|PER_CALL> <group|->` lines in
    file (canonical, enum) order.  TYPE: a fact of the registered admission lane type; PER_CALL: decided per call,
    always evaluated both ways.  A group is an exclusive set: exactly one member holds."""

    def __init__(self):
        self.names = []
        self.mode = {}
        self.group = {}
        self.line = {}
        self.order = {}
        # Parameterised families (`ROWFACTS_LANE <FAMILY>:* TYPE|PER_CALL|DEVICE -`): {family: {"mode", "group",
        # "line", "seq"}}.  A family line is not a condition; its members `<FAMILY>:<member>` are registered on first
        # sight in a laneSet (add_member) and sort by (the family line's position, member text).
        self.families = {}
        # v7 MAPPED_CALL members (one DEVICE vocabulary line each): {name: {"regionKey", "api", "entry", "revision",
        # "caps": (names), "numerics", "line"}}.  A member used in a laneSet without such a line is a violation.
        self.members = {}
        self.problems = []   # [(line, message)]: structural findings of the vocabulary (the parser makes violations)
        self.seq = 0

    def add(self, name, mode, group, line):
        self.order[name] = (self.seq, "")
        self.seq += 1
        self.names.append(name)
        self.mode[name] = mode
        self.group[name] = group
        self.line[name] = line

    def add_family(self, family, mode, group, line):
        self.families[family] = {"mode": mode, "group": group, "line": line, "seq": self.seq}
        self.seq += 1

    @staticmethod
    def family_of(name):
        """The family prefix of a `<FAMILY>:<member>` name, else None."""
        head, sep, tail = name.partition(":")
        return head if sep and tail and _NAME.match(head) else None

    def add_member(self, name, line):
        """Register one `<FAMILY>:<member>` name met in a laneSet.  False: not a well-formed member name.  A member of
        an undeclared family is registered as TYPE and recorded as a problem (the file lacks the family line)."""
        family = self.family_of(name)
        if family is None or not _MEMBER.match(name[len(family) + 1:]):
            return False
        if family == MAPPED_CALL:
            # v7: the member is its own vocabulary line (a DEVICE predicate); one met only in a laneSet declares nothing
            if mapped_member_parts(name) is None:
                return False
            self.problems.append((line, "MAPPED_CALL member %s is used in a laneSet but the file has no `ROWFACTS_LANE "
                                        "%s DEVICE api=<api>@<revision> caps=<names|-> numerics=<%s>` member line" % (
                                            name, name, "|".join(MAPPED_NUMERICS))))
            self.order[name] = (10 ** 9, name)
            self.names.append(name)
            self.mode[name] = "DEVICE"
            self.group[name] = None
            self.line[name] = line
            return True
        decl = self.families.get(family)
        if decl is None:
            self.problems.append((line, "family member %s is used in a laneSet but the file has no `ROWFACTS_LANE "
                                        "%s:* <TYPE|PER_CALL|DEVICE> -` vocabulary line" % (name, family)))
            key, mode, group = (10 ** 9, name), "TYPE", None
        else:
            key, mode, group = (decl["seq"], name), decl["mode"], decl["group"]
        self.order[name] = key
        self.names.append(name)
        self.mode[name] = mode
        self.group[name] = group
        self.line[name] = line
        return True

    def groups(self):
        out = {}
        for n in self.names:
            if self.group[n]:
                out.setdefault(self.group[n], []).append(n)
        return out

    def describe(self):
        out = []
        for n in self.names:
            entry = {"name": n, "type": self.mode[n], "group": self.group[n], "line": self.line[n]}
            if n in self.members:
                entry["member"] = dict(self.members[n], caps=list(self.members[n]["caps"]))
            out.append(entry)
        for fam, d in sorted(self.families.items(), key=lambda kv: kv[1]["seq"]):
            out.append({"name": "%s:*" % fam, "type": d["mode"], "group": d["group"], "line": d["line"]})
        return out


class RowRec(object):
    def __init__(self, name, line, vocab=None):
        self.name = name
        self.line = line
        self.vocab = vocab if vocab is not None else LaneVocabulary()
        self.facts = []
        self.tokens = []
        self.regions = []
        self.region_parts = []
        self.types = []
        self.type_parts = []
        self.exprs = []          # the per-group 4-field ROWEXPR lines (the form the 6-field form replaces)
        self.expr_sets = []      # the 6-field ROWEXPR lines: (dtypes, presentation, laneSet, exprOps)
        self.expr_six = False    # the file has the 6-field form: it replaces the 4-field form for every row
        self.monoids = []
        self.templates = []
        self.expr_undeclared = []  # v15 (FMT2): ROWEXPR_UNDECLARED lines ({"dtypes", "reason", "line"}): why a dtype's expression
        #                            columns are UNDECLARED (dispatch-declined, expr-sources-undeclared:<KIND>, expr-sources-threw:..)
        self.static = None       # the ROWSTATIC record of the row ({"body", "bodyInputs", "outputs", "line"}) or None
        self._fact_of = None
        self._index = {}

    def lines_for(self, records, d, presentation):
        """{laneSet: record} of the records (ROWTOKENS / ROWMONOID / ROWEXPR / ROWEXPR_TEMPLATE lines) naming dtype d
        at one presentation."""
        key = id(records)
        if key not in self._index:
            idx = {}
            for t in records:
                for x in t["dtypes"]:
                    idx.setdefault((x, t["presentation"]), {}).setdefault(t["laneSet"], t)
            self._index[key] = (records, idx)
        return self._index[key][1].get((d, presentation), {})

    @staticmethod
    def universe_of(line_map):
        out = set()
        for lane_set in line_map:
            out |= lane_set
        return frozenset(out)

    def dtypes(self):
        out = []
        for f in self.facts:
            for d in f["dtypes"]:
                if d not in out:
                    out.append(d)
        return out

    def fact_of(self, d):
        if self._fact_of is None:
            self._fact_of = {}
            for f in self.facts:
                for x in f["dtypes"]:
                    self._fact_of.setdefault(x, f)
        return self._fact_of.get(d)

    def token_map(self, d, presentation):
        """{laneSet: record} of the ROWTOKENS lines naming dtype d at one presentation."""
        return self.lines_for(self.tokens, d, presentation)

    def group_universe(self, d, presentation):
        """The LANE conditions that appear in the ROWTOKENS lines of dtype d's group at one presentation."""
        return self.universe_of(self.token_map(d, presentation))

    def monoid_map(self, d, presentation):
        """{laneSet: record} of the ROWMONOID lines of dtype d's monoid class at one presentation (its own dtype
        partition: the class can cut across ROWFACT groups)."""
        return self.lines_for(self.monoids, d, presentation)

    def monoid_universe(self, d, presentation):
        return self.universe_of(self.monoid_map(d, presentation))

    def expr_map(self, d, presentation):
        """{laneSet: record} of the 6-field ROWEXPR lines of dtype d's expression class at one presentation (its own
        dtype partition, like ROWMONOID); empty for a file in the 4-field form."""
        return self.lines_for(self.expr_sets, d, presentation) if self.expr_six else {}

    def expr_universe(self, d, presentation):
        return self.universe_of(self.expr_map(d, presentation))

    def expr_ops(self):
        """Every expression op any ROWEXPR line of the row names (either form)."""
        return set(e for r in (self.expr_sets if self.expr_six else self.exprs) for e in r["items"])

    def template_map(self, d, presentation):
        return self.lines_for(self.templates, d, presentation)

    def template_universe(self, d, presentation):
        return self.universe_of(self.template_map(d, presentation))

    def region_of(self, d):
        for r in self.regions:
            if d in r["dtypes"]:
                return r
        return None

    def parts_of(self, d):
        return sorted((r for r in self.region_parts if d in r["dtypes"]), key=lambda r: r["part"])

    def type_of(self, d):
        for r in self.types:
            if d in r["dtypes"]:
                return r["compute"], r["storage"]
        return None

    def part_type_of(self, d, part):
        for r in self.type_parts:
            if r["part"] == part and d in r["dtypes"]:
                return r["compute"], r["storage"]
        return None

    def column_of(self, records, d):
        """The list a ROWEXPR line gives dtype d, or None when no line names it."""
        for r in records:
            if d in r["dtypes"]:
                return r["items"]
        return None


class RowFacts(object):
    def __init__(self):
        self.vocab = LaneVocabulary()
        self.rows = {}
        self.order = []
        self.violations = []
        self.chip = None
        self.artifact_declared = False
        self.has_regions = False
        self.expr_six = False    # some ROWEXPR line has the 6 fields: the form that replaces the 4-field form
        self.expr_four = False
        self.format = 1          # v15 (FMT2): the file's ROWFACTS_FORMAT (1 or 2)
        self.underived = {}      # v15 (FMT2): {row: {"reason", "line"}} of the ROWUNDERIVED lines: rows with no derivable central
        #                          program (the row has no other line; it is not in .rows)
        self.fact_errors = []    # v15 (FMT2): the ROWFACT_ERROR lines ({"row", "dtype", "reason", "line"}): facts that could not be computed
        self.rowstatic = {}          # {row: record} of the valid ROWSTATIC lines
        self.rowstatic_lines = {}    # {row: first line} of every ROWSTATIC line, valid or not
        self.has_rowstatic = False   # the file carries a ROWSTATIC line: every row with a ROWFACT group needs one

    @property
    def expr_form(self):
        """'ROWEXPR6' (the lookup form), 'ROWEXPR4' (per group) or None (no ROWEXPR line: the column is missing)."""
        return "ROWEXPR6" if self.expr_six else ("ROWEXPR4" if self.expr_four else None)

    def violation(self, row, line, message):
        self.violations.append({"row": row, "line": line, "message": message})


def _parse_dtypes(token, errors, no):
    labels = token.split(",")
    ok = True
    for lab in labels:
        if not _CELL_LABEL.match(lab):
            errors.append("line %d: malformed dtype label %r" % (no, lab))
            ok = False
    if ok and len(set(labels)) != len(labels):
        errors.append("line %d: duplicate dtype label in %r" % (no, token))
        ok = False
    return labels if ok else None


def _parse_label(token, errors, no, what):
    if not re.match(r"^[A-Z][A-Z0-9_]*$", token):
        errors.append("line %d: malformed %s dtype label %r" % (no, what, token))
        return None
    return token


def _parse_names(token, errors, no, what, allow_dash=True):
    if token == "-" and allow_dash:
        return []
    names = token.split(",")
    for n in names:
        if not _NAME.match(n):
            errors.append("line %d: malformed %s %r" % (no, what, n))
            return None
    if len(set(names)) != len(names):
        errors.append("line %d: duplicate name in %s %r" % (no, what, token))
        return None
    return names


def _expr_op_names(names, expr_names, errors, no, what):
    """The ExprOp enumerators of the names of a ROWEXPR / ROWEXPR_TEMPLATE list (None when the line is malformed).  The
    renderer spells such a list with exprOpName (`input,gt,select`); the lane expression tables, the closure lists and every
    ExprOp set of this module are keyed by the enumerator (`INPUT,CMP_GT,SELECT`).  A name already spelled as an enumerator is
    taken as written (the sample form `experiment` writes from the declaration's closure); any other name is resolved through
    `expr_names`, a callable returning {exprOpName: enumerator} that is called at most once per line and only for such a name.
    A name with no table to resolve it, a name the table lacks and two names of one op are malformed lines."""
    if names is None or not EXPR_NAME_RESOLUTION:
        return names
    table = None
    ops = []
    for n in names:
        if _ENUMERATOR.match(n):
            ops.append(n)
            continue
        if expr_names is None:
            errors.append("line %d: %s %r is spelled as an exprOpName and the reader has no ExprOp name table "
                          "(coverage_source read_facts(repo).expr_names)" % (no, what, n))
            return None
        if table is None:
            table = expr_names()
        op = table.get(n)
        if op is None:
            errors.append("line %d: %s %r is neither an ExprOp enumerator nor an exprOpName of KernelExpr.cpp" % (
                no, what, n))
            return None
        ops.append(op)
    if len(set(ops)) != len(ops):
        errors.append("line %d: two names of one ExprOp in %s %r" % (no, what, ",".join(names)))
        return None
    return ops


def _parse_lane_set(token, errors, no, vocab):
    """The laneSet of a ROWTOKENS / ROWMONOID / ROWEXPR_TEMPLATE line: every name must be a ROWFACTS_LANE line."""
    if token == "-":
        return frozenset()
    names = token.split("&")
    for n in names:
        if n not in vocab.order and not vocab.add_member(n, no):
            errors.append("line %d: %r is not a LANE condition (closed list of the ROWFACTS_LANE lines: %s)" % (
                no, n, ", ".join(vocab.names) or "none"))
            return None
    if len(set(names)) != len(names):
        errors.append("line %d: duplicate lane condition in %r" % (no, token))
        return None
    return frozenset(names)


def _lane_set_text(lane_set, vocab):
    return "&".join(sorted(lane_set, key=lambda n: vocab.order[n])) if lane_set else "-"


FAMILY_LINE = "FAMILY"
MEMBER_LINE = "MEMBER"


def _parse_family_line(name, mode, group, errors, no, vocab):
    """`ROWFACTS_LANE <FAMILY>:* <TYPE|PER_CALL|DEVICE> -`, the vocabulary line of a parameterised lane-fact family
    (members `<FAMILY>:<member>`).  Registers the family on `vocab` and returns FAMILY_LINE; None when the line is not
    usable.  A family line whose name part after `:` is not `*`, and a family with an exclusive group, are structural
    findings (vocab.problems), not parse errors."""
    family, _sep, star = name.partition(":")
    if not _NAME.match(family):
        errors.append("line %d: malformed ROWFACTS_LANE family name %r" % (no, name))
        return None
    if mode not in LANE_TYPES:
        errors.append("line %d: ROWFACTS_LANE %s type must be TYPE, PER_CALL or DEVICE, got %r" % (no, name, mode))
        return None
    if group != "-" and not _NAME.match(group):
        errors.append("line %d: malformed ROWFACTS_LANE group %r" % (no, group))
        return None
    if star != "*":
        vocab.problems.append((no, "ROWFACTS_LANE %s: a parameterised family line is `%s:*` (got `%s`); the line "
                                   "declares no family" % (name, family, name)))
        vocab.seq += 1
        return FAMILY_LINE
    if family in vocab.families or family in vocab.order:
        errors.append("line %d: ROWFACTS_LANE %s:* repeats line %d" % (
            no, family, vocab.families[family]["line"] if family in vocab.families else vocab.line[family]))
        return None
    if group != "-":
        vocab.problems.append((no, "ROWFACTS_LANE %s:* declares the exclusive group %s; the members of a "
                                   "parameterised family are independent conditions (group `-`)" % (family, group)))
        group = "-"
    vocab.add_family(family, mode, None, no)
    return FAMILY_LINE


def mapped_member_parts(name):
    """(regionKey, api, entry) of a `MAPPED_CALL:<regionKey>:<api>:<entry>` name: exactly four `:`-separated parts, none
    empty; None otherwise."""
    pieces = name.split(":")
    if len(pieces) != 4 or pieces[0] != MAPPED_CALL or any(p == "" for p in pieces):
        return None
    return pieces[1], pieces[2], pieces[3]


def _parse_member_line(parts, errors, no, vocab):
    """`ROWFACTS_LANE MAPPED_CALL:<regionKey>:<api>:<entry> DEVICE api=<api>@<revision> caps=<names|-> numerics=<N>`:
    the vocabulary line of one MAPPED_CALL member, a DEVICE predicate (holds on a profile P iff P.hasApi(api, revision)
    && !P.lacks(caps); numerics is reported, not evaluated).  The attributes come only from this line.  Returns
    FAMILY_LINE-like MEMBER_LINE when registered, None when malformed (errors appended)."""
    name = parts[1]
    if len(parts) != 6 or any(p == "" for p in parts):
        errors.append("line %d: ROWFACTS_LANE %s has %d fields, expected 6 (NAME DEVICE api=<api>@<revision> caps=<names|-> "
                      "numerics=<%s>)" % (no, name, len(parts), "|".join(MAPPED_NUMERICS)))
        return None
    pieces = mapped_member_parts(name)
    if pieces is None or not _MEMBER.match(name[len(MAPPED_CALL) + 1:]):
        errors.append("line %d: malformed ROWFACTS_LANE member name %r (expected MAPPED_CALL:<regionKey>:<api>:<entry>, "
                      "four `:`-separated parts, none empty)" % (no, name))
        return None
    region_key, api, entry = pieces
    if parts[2] != "DEVICE":
        errors.append("line %d: ROWFACTS_LANE %s type must be DEVICE (a predicate of one device profile), got %r" % (
            no, name, parts[2]))
        return None
    if not parts[3].startswith("api="):
        errors.append("line %d: ROWFACTS_LANE %s field 4 must be api=<api>@<revision>, got %r" % (no, name, parts[3]))
        return None
    m = _API_REV.match(parts[3][4:])
    if m is None or int(m.group(2)) <= 0:
        errors.append("line %d: ROWFACTS_LANE %s api must be <api>@<revision> with an integer revision > 0, got %r" % (
            no, name, parts[3][4:]))
        return None
    if m.group(1) != api:
        errors.append("line %d: ROWFACTS_LANE %s names api %s but api= says %s" % (no, name, api, m.group(1)))
        return None
    if not parts[4].startswith("caps="):
        errors.append("line %d: ROWFACTS_LANE %s field 5 must be caps=<names|->, got %r" % (no, name, parts[4]))
        return None
    caps_text = parts[4][5:]
    caps = () if caps_text == "-" else tuple(caps_text.split(","))
    bad = [c for c in caps if c not in DEVICE_CAPABILITIES]
    if bad or len(set(caps)) != len(caps) or (caps_text != "-" and caps_text.startswith("-")):
        errors.append("line %d: ROWFACTS_LANE %s caps %r: not distinct DeviceCapability names (%s) or `-`" % (
            no, name, caps_text, ", ".join(DEVICE_CAPABILITIES)))
        return None
    if not parts[5].startswith("numerics=") or parts[5][9:] not in MAPPED_NUMERICS:
        errors.append("line %d: ROWFACTS_LANE %s field 6 must be numerics=<%s>, got %r" % (
            no, name, "|".join(MAPPED_NUMERICS), parts[5]))
        return None
    if name in vocab.order:
        errors.append("line %d: ROWFACTS_LANE %s repeats line %d" % (no, name, vocab.line[name]))
        return None
    vocab.add(name, "DEVICE", None, no)
    vocab.members[name] = {"regionKey": region_key, "api": api, "entry": entry, "revision": int(m.group(2)),
                           "caps": caps, "numerics": parts[5][9:], "line": no}
    return MEMBER_LINE


def _parse_lane_line(parts, errors, no, vocab):
    """`ROWFACTS_LANE <NAME> <TYPE|PER_CALL|DEVICE> <group|->` -> None (errors appended), FAMILY_LINE (a
    `<FAMILY>:*` line, registered on the vocabulary), MEMBER_LINE (a v7 MAPPED_CALL member line, registered on the
    vocabulary) or (name, type, group).
    TYPE: a fact of the registered admission lane type; PER_CALL: decided per call; DEVICE: a fact of the engine's
    admission device (HOLDS, ABSENT or decided per device at run time)."""
    if len(parts) > 1 and parts[1].startswith(MAPPED_CALL + ":") and not parts[1].endswith(":*"):
        return _parse_member_line(parts, errors, no, vocab)
    if len(parts) != 4 or any(p == "" for p in parts):
        errors.append("line %d: ROWFACTS_LANE has %d fields, expected 4 (NAME TYPE|PER_CALL|DEVICE group|-)" % (
            no, len(parts)))
        return None
    name, mode, group = parts[1], parts[2], parts[3]
    if ":" in name:
        return _parse_family_line(name, mode, group, errors, no, vocab)
    if not _NAME.match(name):
        errors.append("line %d: malformed ROWFACTS_LANE name %r" % (no, name))
        return None
    if name in vocab.order:
        errors.append("line %d: ROWFACTS_LANE %s repeats line %d" % (no, name, vocab.line[name]))
        return None
    if mode not in LANE_TYPES:
        errors.append("line %d: ROWFACTS_LANE %s type must be TYPE, PER_CALL or DEVICE, got %r" % (no, name, mode))
        return None
    if group != "-" and not _NAME.match(group):
        errors.append("line %d: malformed ROWFACTS_LANE group %r" % (no, group))
        return None
    return name, mode, (None if group == "-" else group)


def _parse_answer(token, errors, no):
    if token == "-":
        return {"state": "TOKENS", "tokens": [], "text": "-"}
    if token in _UNDECLARED_ANSWERS:
        return {"state": "UNDECLARED", "tokens": [], "text": token}
    if token in _DECLINED_ANSWERS:
        return {"state": "DECLINED", "tokens": [], "text": token}
    if ":" in token:
        errors.append("line %d: unknown answer %r" % (no, token))
        return None
    names = _parse_names(token, errors, no, "TensorOp name", allow_dash=False)
    if names is None:
        return None
    return {"state": "TOKENS", "tokens": names, "text": token}


_MONOID_PAIR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)@([A-Za-z_][A-Za-z0-9_]*)$")


def _parse_monoid_answer(token, errors, no):
    """ROWMONOID answer: `MONOID@ACCUMULATOR,...` | `-` (asks no monoid) | `UNDECLARED` | `DECLINED:DISPATCH`."""
    if token == "-":
        return {"state": "NONE", "pairs": [], "text": "-"}
    if token == "UNDECLARED":
        return {"state": "UNDECLARED", "pairs": [], "text": token}
    if token == "DECLINED:DISPATCH":
        return {"state": "DECLINED", "pairs": [], "text": token}
    pairs = []
    for item in token.split(","):
        m = _MONOID_PAIR.match(item)
        if not m:
            errors.append("line %d: ROWMONOID answer %r is not MONOID@ACCUMULATOR, -, UNDECLARED or "
                          "DECLINED:DISPATCH" % (no, token))
            return None
        pair = (m.group(1), m.group(2))
        if pair in pairs:
            errors.append("line %d: duplicate pair %s in ROWMONOID answer %r" % (no, item, token))
            return None
        pairs.append(pair)
    return {"state": "PAIRS", "pairs": pairs, "text": token}


def _parse_template_answer(token, errors, no, expr_names=None):
    """ROWEXPR_TEMPLATE list: ExprOp names | `-` | `UNDECLARED` (the items are ExprOp enumerators, _expr_op_names)."""
    if token == "UNDECLARED":
        return {"state": "UNDECLARED", "items": [], "text": token}
    names = _expr_op_names(_parse_names(token, errors, no, "ExprOp name"), expr_names, errors, no, "ExprOp name")
    if names is None:
        return None
    return {"state": "LIST", "items": names, "text": token}


def _parse_region(token, errors, no, what):
    """(semantic, reason) of a `<semantic>|NONE:<reason>` field."""
    if token.startswith("NONE:"):
        if not _REASON.match(token[len("NONE:"):]):
            errors.append("line %d: %s NONE needs a reason without spaces" % (no, what))
            return None
        return None, token[len("NONE:"):]
    if not _SEMANTIC.match(token):
        errors.append("line %d: malformed %s semantic %r" % (no, what, token))
        return None
    return token, None


_FIELDS = {"ROWFACT": 5, "ROWTOKENS": 6, "ROWREGION": 4, "ROWREGION_PART": 5, "ROWEXPR": 4, "ROWMONOID": 6,
           "ROWEXPR_TEMPLATE": 6, "ROWTYPES": 5, "ROWTYPES_PART": 6, "ROWSTATIC": 5,
           # FORMAT 2 only (ROWFACT_ERROR: `<row> <dtype> <reason...>`, more than 4 fields allowed)
           "ROWEXPR_UNDECLARED": 4, "ROWUNDERIVED": 3, "ROWFACT_ERROR": 4}

_COUNT = re.compile(r"^[0-9]+$")


def _parse_rowstatic(parts, no, rf):
    """`ROWSTATIC <row> BODY=<yes|no> BODY_INPUTS=<n|-> OUTPUTS=<n>`: one dtype-independent line per row.  BODY_INPUTS
    counts the distinct INPUT indices of the row's body graph and is `-` exactly when BODY=no; OUTPUTS is the row
    descriptor's output count.  Every malformed line, duplicate row and BODY / BODY_INPUTS contradiction is a
    violation with its line number (never a parse error, never a guess); a line that is not usable decides
    nothing (rf.rowstatic has no entry, the row is in rf.rowstatic_lines)."""
    rf.has_rowstatic = True
    row = parts[1] if len(parts) > 1 else "-"

    def bad(message):
        rf.violation(row, no, "ROWSTATIC: " + message)

    if len(parts) != 5:
        if len(parts) > 1 and _ROWNAME.match(row):
            rf.rowstatic_lines.setdefault(row, no)
        bad("%d fields, expected 5 (ROWSTATIC row BODY=<yes|no> BODY_INPUTS=<n|-> OUTPUTS=<n>)" % len(parts))
        return
    if not _ROWNAME.match(row):
        bad("malformed row name %r" % row)
        return
    first = rf.rowstatic_lines.get(row)
    if first is not None:
        bad("row %s repeats line %d" % (row, first))
        return
    rf.rowstatic_lines[row] = no
    values = {}
    for part, key in zip(parts[2:], ("BODY", "BODY_INPUTS", "OUTPUTS")):
        k, sep, v = part.partition("=")
        if k != key or not sep or v == "":
            bad("field %r is not %s=<value>" % (part, key))
            return
        values[key] = v
    if values["BODY"] not in ("yes", "no"):
        bad("BODY must be yes or no, got %r" % values["BODY"])
        return
    inputs = values["BODY_INPUTS"]
    if inputs != "-" and not _COUNT.match(inputs):
        bad("BODY_INPUTS must be a count or -, got %r" % inputs)
        return
    if not _COUNT.match(values["OUTPUTS"]):
        bad("OUTPUTS must be a count, got %r" % values["OUTPUTS"])
        return
    body = values["BODY"] == "yes"
    if body and inputs == "-":
        bad("BODY_INPUTS is - but BODY=yes (the count is `-` exactly when BODY=no)")
        return
    if not body and inputs != "-":
        bad("BODY_INPUTS=%s but BODY=no (the count is `-` exactly when BODY=no)" % inputs)
        return
    rf.rowstatic[row] = {"body": body, "bodyInputs": None if inputs == "-" else int(inputs),
                         "outputs": int(values["OUTPUTS"]), "line": no}


def parse_row_facts(text, chip=None, require_artifact=False, expr_names=None):
    """Parse ROWFACTS_FORMAT 1 or 2 text (ROW_FACTS_FORMATS).  Raises RowFactsError listing every malformed line with its number;
    otherwise returns a RowFacts whose .violations holds the structural findings (validate_row_facts).

    The ExprOp lists of the ROWEXPR and ROWEXPR_TEMPLATE lines are kept as ExprOp enumerators: a list spelled with
    exprOpName (the renderer's spelling) is resolved through `expr_names` (a callable returning {exprOpName: enumerator},
    LiveExprNames), a list already spelled with enumerators needs no table (_expr_op_names).

    Line 2 is `ROWFACTS_ARTIFACT <chip>`.  A file without it is accepted only with an explicit `chip` (the sample
    form); when both exist and disagree that is an error.  Any other format version is an error (the grammar of a
    version this reader does not know is never guessed): FORMAT 2 records (ROWEXPR_UNDECLARED, ROWUNDERIVED, ROWFACT_ERROR) in
    a FORMAT 1 file, and the 4-field ROWEXPR in a FORMAT 2 file, are errors too."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    errors = []
    if chip is not None and chip not in CHIPS:
        errors.append("chip %r is not one of %s" % (chip, ", ".join(CHIPS)))
    version = ROW_FACTS_FORMATS.get(lines[0]) if lines else None
    if version is None:
        errors.append("line 1: expected %s, got %r" % (" or ".join(repr(h) for h in sorted(ROW_FACTS_FORMATS)),
                                                       lines[0] if lines else ""))
    rf = RowFacts()
    rf.format = version or 1
    first = 1
    artifact = None
    if len(lines) > 1 and lines[1].startswith(ARTIFACT_PREFIX):
        artifact = lines[1][len(ARTIFACT_PREFIX):]
        first = 2
        if artifact not in CHIPS:
            errors.append("line 2: artifact %r is not one of %s" % (artifact, ", ".join(CHIPS)))
        elif chip is not None and chip != artifact:
            errors.append("line 2: ROWFACTS_ARTIFACT %s disagrees with the requested chip %s" % (artifact, chip))
    elif chip is None or require_artifact:
        errors.append("line 2: expected %r<chip>; a file without it needs an explicit :CHIP" % ARTIFACT_PREFIX)
    rf.artifact_declared = artifact is not None
    rf.chip = artifact if artifact is not None else chip
    while first < len(lines) and lines[first].split(" ")[0] == LANE_PREFIX.strip():
        parsed = _parse_lane_line(lines[first].split(" "), errors, first + 1, rf.vocab)
        if parsed is not None and parsed not in (FAMILY_LINE, MEMBER_LINE):
            rf.vocab.add(parsed[0], parsed[1], parsed[2], first + 1)
        first += 1
    if not rf.vocab.names and not rf.vocab.families and not rf.vocab.members and not errors:
        errors.append("line %d: expected `ROWFACTS_LANE <NAME> <TYPE|PER_CALL> <group|->` lines (the closed LANE "
                      "vocabulary) after the header" % (first + 1))
    current = None
    for no, raw in enumerate(lines, 1):
        if no <= first:
            continue
        parts = raw.split(" ")
        tag = parts[0]
        if tag not in _FIELDS:
            errors.append("line %d: unknown record %r" % (no, tag))
            continue
        if tag in FORMAT2_RECORDS and version != 2:
            errors.append("line %d: %s is a ROWFACTS_FORMAT 2 record and this file is %r" % (no, tag, lines[0]))
            continue
        if tag == "ROWSTATIC":
            _parse_rowstatic(parts, no, rf)
            continue
        if tag == "ROWEXPR" and len(parts) not in (4, 6):
            errors.append("line %d: ROWEXPR has %d fields, expected 6 (row dtypes WHOLE|POSITION laneSet|- exprOps|-) "
                          "or the 4-field per-group form (row dtypes exprOps)" % (no, len(parts)))
            continue
        if tag == "ROWEXPR" and len(parts) == 4 and version == 2:
            errors.append("line %d: ROWEXPR has the 4-field per-group form, which ROWFACTS_FORMAT 2 replaces by the 6-field "
                          "line per (presentation, laneSet) in its own dtype partition" % no)
            continue
        if tag == "ROWFACT_ERROR":
            if len(parts) < _FIELDS[tag]:
                errors.append("line %d: ROWFACT_ERROR has %d fields, expected at least 4 (row dtype reason)" % (no, len(parts)))
                continue
        elif tag != "ROWEXPR" and len(parts) != _FIELDS[tag]:
            errors.append("line %d: %s has %d fields, expected %d" % (no, tag, len(parts), _FIELDS[tag]))
            continue
        if any(p == "" for p in parts):
            errors.append("line %d: empty field in %s" % (no, tag))
            continue
        row = parts[1]
        if not _ROWNAME.match(row):
            errors.append("line %d: malformed row name %r" % (no, row))
            continue
        rec = None

        def enter(_row=row, _no=no):
            nonlocal current
            if _row != current:
                if _row in rf.rows:
                    rf.violation(_row, _no, "row appears again after other rows (input must be sorted by row)")
                elif current is not None and _row < current:
                    rf.violation(_row, _no, "row sorts before the preceding row %s (input must be sorted by row)" %
                                 current)
                current = _row
            r = rf.rows.get(_row)
            if r is None:
                r = rf.rows[_row] = RowRec(_row, _no, rf.vocab)
                rf.order.append(_row)
            return r

        if tag == "ROWUNDERIVED":
            # ROWUNDERIVED <row> <reason>: the row's central program is UNDERIVED (no program, or admission declines it on every
            # lane with every token emitted); the row has no other line, so a reader must not take it as having a program
            if not _REASON.match(parts[2]):
                errors.append("line %d: ROWUNDERIVED needs a reason without spaces" % no)
                continue
            if row in rf.underived:
                rf.violation(row, no, "row has a second ROWUNDERIVED line (first at line %d)" % rf.underived[row]["line"])
            elif row != current:
                if current is not None and row < current:
                    rf.violation(row, no, "row sorts before the preceding row %s (input must be sorted by row)" % current)
                current = row
            rf.underived.setdefault(row, {"reason": parts[2], "line": no})
            continue
        if tag == "ROWFACT_ERROR":
            # ROWFACT_ERROR <row> <dtype> <reason...>: a dtype whose facts could not be computed belongs to no group
            rf.fact_errors.append({"row": row, "dtype": parts[2], "reason": " ".join(parts[3:]), "line": no})
            rf.violation(row, no, "ROWFACT_ERROR %s: %s (the renderer could not compute this dtype's facts; it belongs to no "
                                  "group)" % (parts[2], " ".join(parts[3:])))
            continue
        if tag == "ROWTYPES":
            compute = _parse_label(parts[2], errors, no, "compute")
            storage = _parse_label(parts[3], errors, no, "storage")
            dtypes = _parse_dtypes(parts[4], errors, no)
            if compute is None or storage is None or dtypes is None:
                continue
            enter().types.append({"dtypes": dtypes, "compute": compute, "storage": storage, "line": no})
            continue
        if tag == "ROWTYPES_PART":
            if not parts[2].isdigit():
                errors.append("line %d: ROWTYPES_PART part index %r is not a number" % (no, parts[2]))
                continue
            compute = _parse_label(parts[3], errors, no, "compute")
            storage = _parse_label(parts[4], errors, no, "storage")
            dtypes = _parse_dtypes(parts[5], errors, no)
            if compute is None or storage is None or dtypes is None:
                continue
            enter().type_parts.append({"part": int(parts[2]), "dtypes": dtypes, "compute": compute,
                                       "storage": storage, "line": no})
            continue
        dtypes = _parse_dtypes(parts[2], errors, no)
        if dtypes is None:
            continue
        if tag == "ROWFACT":
            if not _NAME.match(parts[3]):
                errors.append("line %d: malformed kind %r" % (no, parts[3]))
                continue
            conds = _parse_names(parts[4], errors, no, "condition")
            if conds is None:
                continue
            enter().facts.append({"dtypes": dtypes, "kind": parts[3], "conditions": conds, "line": no})
        elif tag == "ROWTOKENS":
            if parts[3] not in ("WHOLE", "POSITION"):
                errors.append("line %d: presentation must be WHOLE or POSITION, got %r" % (no, parts[3]))
                continue
            lane_set = _parse_lane_set(parts[4], errors, no, rf.vocab)
            answer = _parse_answer(parts[5], errors, no)
            if lane_set is None or answer is None:
                continue
            enter().tokens.append({"dtypes": dtypes, "presentation": parts[3], "laneSet": lane_set,
                                   "laneSetToken": parts[4], "answer": answer, "line": no})
        elif tag in ("ROWMONOID", "ROWEXPR_TEMPLATE"):
            if parts[3] not in ("WHOLE", "POSITION"):
                errors.append("line %d: presentation must be WHOLE or POSITION, got %r" % (no, parts[3]))
                continue
            lane_set = _parse_lane_set(parts[4], errors, no, rf.vocab)
            if tag == "ROWMONOID":
                answer = _parse_monoid_answer(parts[5], errors, no)
            else:
                answer = _parse_template_answer(parts[5], errors, no, expr_names)
            if lane_set is None or answer is None:
                continue
            (enter().monoids if tag == "ROWMONOID" else enter().templates).append(
                {"dtypes": dtypes, "presentation": parts[3], "laneSet": lane_set, "laneSetToken": parts[4],
                 "answer": answer, "line": no})
        elif tag == "ROWREGION":
            region = _parse_region(parts[3], errors, no, "ROWREGION")
            if region is None:
                continue
            enter().regions.append({"dtypes": dtypes, "semantic": region[0], "reason": region[1], "line": no})
            rf.has_regions = True
        elif tag == "ROWREGION_PART":
            if not parts[3].isdigit():
                errors.append("line %d: ROWREGION_PART part index %r is not a number" % (no, parts[3]))
                continue
            region = _parse_region(parts[4], errors, no, "ROWREGION_PART")
            if region is None:
                continue
            enter().region_parts.append({"dtypes": dtypes, "part": int(parts[3]), "semantic": region[0],
                                         "reason": region[1], "line": no})
        elif tag == "ROWEXPR_UNDECLARED":
            if not _REASON.match(parts[3]):
                errors.append("line %d: ROWEXPR_UNDECLARED needs a reason without spaces" % no)
                continue
            enter().expr_undeclared.append({"dtypes": dtypes, "reason": parts[3], "line": no})
        elif len(parts) == 6:
            # ROWEXPR <row> <dtypes> <WHOLE|POSITION> <laneSet|-> <exprOps|-|UNDECLARED>: its own dtype partition, one line per
            # (presentation, lane set) like ROWMONOID.  UNDECLARED: the expression columns of these dtypes could not be derived
            # (the facts are unknown, not empty; ROWEXPR_UNDECLARED names why)
            if parts[3] not in ("WHOLE", "POSITION"):
                errors.append("line %d: presentation must be WHOLE or POSITION, got %r" % (no, parts[3]))
                continue
            lane_set = _parse_lane_set(parts[4], errors, no, rf.vocab)
            undeclared = parts[5] == "UNDECLARED"
            names = [] if undeclared else _expr_op_names(_parse_names(parts[5], errors, no, "ExprOp name"), expr_names,
                                                          errors, no, "ExprOp name")
            if lane_set is None or names is None:
                continue
            enter().expr_sets.append({"dtypes": dtypes, "presentation": parts[3], "laneSet": lane_set,
                                      "laneSetToken": parts[4], "items": names, "undeclared": undeclared, "line": no})
            rf.expr_six = True
        else:
            names = _expr_op_names(_parse_names(parts[3], errors, no, "ExprOp name"), expr_names, errors, no,
                                   "ExprOp name")
            if names is None:
                continue
            enter().exprs.append({"dtypes": dtypes, "items": names, "line": no})
            rf.expr_four = True
    if errors:
        raise RowFactsError(errors)
    for row, u in sorted(rf.underived.items()):
        if row in rf.rows:
            rf.violation(row, u["line"], "ROWUNDERIVED row also has other records (ROWUNDERIVED replaces every other line of "
                                         "the row; a reader must not take the row as having a program)")
    for r in rf.rows.values():
        r.expr_six = rf.expr_six
        r.static = rf.rowstatic.get(r.name)
    for line, message in rf.vocab.problems:
        rf.violation("-", line, message)
    validate_row_facts(rf)
    return rf


def _region_sig(rec, d):
    r = rec.region_of(d)
    parts = rec.parts_of(d)
    return (None if r is None else (r["semantic"], r["reason"]),
            tuple((p["part"], p["semantic"], p["reason"]) for p in parts))


def _validate_expr_undeclared(rec, fact_dt, bad, version=2):
    """v15 (FMT2): ROWEXPR_UNDECLARED <row> <dtypes> <reason> names exactly the dtypes whose 6-field ROWEXPR answer is UNDECLARED
    and, in a row that has ROWEXPR_TEMPLATE lines, exactly the dtypes whose ROWEXPR_TEMPLATE answer is (the facts are then unknown,
    not empty), each dtype in one such line and in a ROWFACT group.  An UNDECLARED answer is the line of laneSet `-` of its
    presentation, never a line under a lane condition."""
    named = {}
    for u in rec.expr_undeclared:
        for d in u["dtypes"]:
            if d in named:
                bad(u["line"], "dtype %s is in two ROWEXPR_UNDECLARED lines (first at line %d)" % (d, named[d]["line"]))
            elif d not in fact_dt:
                bad(u["line"], "ROWEXPR_UNDECLARED names dtype %s, which is in no ROWFACT group" % d)
            named.setdefault(d, u)
    if version != 2:
        return
    columns = [("ROWEXPR", [t for t in rec.expr_sets if t.get("undeclared")])]
    if rec.templates:
        columns.append(("ROWEXPR_TEMPLATE", [t for t in rec.templates if t["answer"]["state"] == "UNDECLARED"]))
    for label, lines in columns:
        for t in lines:
            if t["laneSet"]:
                bad(t["line"], "%s UNDECLARED answer under laneSet %s (an UNDECLARED answer is the line of laneSet `-`)" % (
                    label, t["laneSetToken"]))
        stated = set(d for t in lines for d in t["dtypes"])
        for d in sorted(stated - set(named)):
            bad(rec.line, "dtype %s has %s UNDECLARED answers and no ROWEXPR_UNDECLARED line naming the reason" % (d, label))
        for d in sorted(set(named) - stated):
            bad(named[d]["line"], "ROWEXPR_UNDECLARED names dtype %s, which has no %s UNDECLARED answer" % (d, label))


def validate_row_facts(rf):
    """Structural findings appended to rf.violations: every dtype of a row in exactly one group of each column,
    maximal groups, complete lane-set lookups per group, canonical lane sets, types that partition the row's
    dtypes, records for rows with no ROWFACT."""
    for name in rf.order:
        rec = rf.rows[name]

        def bad(line, message, _n=name):
            rf.violation(_n, line, message)

        if not rec.facts:
            bad(rec.line, "row has records but no ROWFACT line")
            continue
        if rf.has_rowstatic and name not in rf.rowstatic_lines:
            bad(rec.line, "ROWSTATIC: row has ROWFACT groups but no ROWSTATIC line (the file carries ROWSTATIC lines, "
                          "so every row needs one)")
        fact_dt = {}
        for f in rec.facts:
            for d in f["dtypes"]:
                if d in fact_dt:
                    bad(f["line"], "dtype %s is in two ROWFACT groups (first at line %d)" % (d, fact_dt[d]["line"]))
                else:
                    fact_dt[d] = f
                if not known_label(d):
                    bad(f["line"], "unknown dtype label %s" % d)
        _validate_lane_lines(rec, rec.tokens, "ROWTOKENS", fact_dt, bad, required=True)
        _validate_lane_lines(rec, rec.monoids, "ROWMONOID", fact_dt, bad)
        _validate_lane_lines(rec, rec.templates, "ROWEXPR_TEMPLATE", fact_dt, bad)
        _validate_lane_lines(rec, rec.expr_sets, "ROWEXPR", fact_dt, bad)
        _validate_expr_undeclared(rec, fact_dt, bad, rf.format)
        _validate_member_regions(rec, bad)
        if rf.expr_six:
            for r in rec.exprs:
                bad(r["line"], "4-field ROWEXPR line in a file with the 6-field form (the 6-field form replaces the "
                               "per-group 4-field form)")
        seen = {}
        for f in rec.facts:
            d0 = f["dtypes"][0]
            answers = tuple(sorted((t["presentation"], _lane_set_text(t["laneSet"], rec.vocab), t["answer"]["text"])
                                   for t in rec.tokens if d0 in t["dtypes"]))
            sig = (f["kind"], tuple(f["conditions"]), _region_sig(rec, d0), answers)
            if sig in seen:
                bad(f["line"], "ROWFACT groups at lines %d and %d share identical facts and must be one group" % (
                    seen[sig], f["line"]))
            else:
                seen[sig] = f["line"]
        if rf.has_regions:
            covered = set()
            for r in rec.regions:
                for d in r["dtypes"]:
                    if d not in fact_dt:
                        bad(r["line"], "ROWREGION dtype %s has no ROWFACT" % d)
                    covered.add(d)
            for d in fact_dt:
                if d not in covered:
                    bad(rec.line, "dtype %s has no ROWREGION line" % d)
            by_part = {}
            for r in rec.region_parts:
                for d in r["dtypes"]:
                    if d not in fact_dt:
                        bad(r["line"], "ROWREGION_PART dtype %s has no ROWFACT" % d)
                    by_part.setdefault(d, []).append(r["part"])
            for d, idx in sorted(by_part.items()):
                if sorted(idx) != list(range(len(idx))):
                    bad(rec.line, "dtype %s ROWREGION_PART indexes %s are not 0..%d" % (d, sorted(idx), len(idx) - 1))
        for label, records in (("ROWEXPR", rec.exprs),):
            if not records:
                continue
            owner = {}
            for r in records:
                for d in r["dtypes"]:
                    if d not in fact_dt:
                        bad(r["line"], "%s dtype %s has no ROWFACT" % (label, d))
                    elif d in owner:
                        bad(r["line"], "%s dtype %s is in two groups (first at line %d)" % (label, d, owner[d]))
                    else:
                        owner[d] = r["line"]
            for d in fact_dt:
                if d not in owner:
                    bad(rec.line, "dtype %s has no %s line" % (d, label))
        _validate_types(rec, fact_dt, bad)
    for name, line in sorted(rf.rowstatic_lines.items(), key=lambda kv: kv[1]):
        rec = rf.rows.get(name)
        if rec is None or not rec.facts:
            rf.violation(name, line, "ROWSTATIC: row has no ROWFACT group")


def _validate_member_regions(rec, bad):
    """v7: a MAPPED_CALL member may appear only on the lines of a row whose ROWREGION_PART key (for one of the line's
    dtypes) equals the member's regionKey: the member maps that central region part, nothing else."""
    members = rec.vocab.members
    if not members:
        return
    for label, records in (("ROWTOKENS", rec.tokens), ("ROWMONOID", rec.monoids), ("ROWEXPR_TEMPLATE", rec.templates),
                           ("ROWEXPR", rec.expr_sets)):
        for t in records:
            for n in sorted(t["laneSet"]):
                member = members.get(n)
                if member is None:
                    continue
                keys = set(p["semantic"] for p in rec.region_parts if set(p["dtypes"]) & set(t["dtypes"]))
                if member["regionKey"] not in keys:
                    bad(t["line"], "%s laneSet names %s but the row has no ROWREGION_PART %s for dtypes %s (the member "
                                   "maps that region part only; the row's parts: %s)" % (
                                       label, n, member["regionKey"], ",".join(t["dtypes"]),
                                       ", ".join(sorted(keys)) or "none"))


def _validate_lane_lines(rec, records, label, fact_dt, bad, required=False):
    """The lines of one record type that carry (dtypes, presentation, laneSet): canonical lane-set text, no repeated
    (dtype, presentation, laneSet), every dtype of the row named once a row has any line of the type (ROWTOKENS:
    always), and for every (dtype, presentation) a line for each subset of the lane conditions its own lines name.
    ROWMONOID, ROWEXPR_TEMPLATE and the 6-field ROWEXPR are their own dtype partitions: their universes are never
    taken from ROWTOKENS."""
    if not records and not required:
        return
    vocab = rec.vocab
    by_key = {}
    present = {}
    for t in records:
        text = _lane_set_text(t["laneSet"], vocab)
        if t["laneSetToken"] != text:
            bad(t["line"], "%s laneSet %s is not canonical (expected %s)" % (label, t["laneSetToken"], text))
        for d in t["dtypes"]:
            if d not in fact_dt:
                bad(t["line"], "%s dtype %s has no ROWFACT" % (label, d))
            key = (d, t["presentation"], t["laneSet"])
            if key in by_key:
                bad(t["line"], "%s dtype %s presentation %s laneSet %s repeats line %d" % (
                    label, d, t["presentation"], text, by_key[key]))
            else:
                by_key[key] = t["line"]
            present.setdefault(d, set()).add(t["presentation"])
    for d in fact_dt:
        if d not in present:
            bad(rec.line, "dtype %s has no %s line" % (d, label))
    for d, pres in sorted(present.items()):
        for p in sorted(pres):
            universe = sorted(rec.universe_of(rec.lines_for(records, d, p)), key=lambda n: vocab.order[n])
            for size in range(len(universe) + 1):
                for combo in itertools.combinations(universe, size):
                    if (d, p, frozenset(combo)) not in by_key:
                        bad(rec.line, "dtype %s presentation %s has no %s line for laneSet %s" % (
                            d, p, label, _lane_set_text(frozenset(combo), vocab)))


# True: the ROWTYPES_PART lines of one part index partition the dtypes of the groups that stage that part, the dtypes of the index's
# ROWREGION_PART lines (the groups of one row stage different numbers of parts, so a part index can exist for some dtypes only).
# False is a test double that asks every dtype of the row for every part index.
TYPES_PART_PER_GROUP = True


def _validate_types(rec, fact_dt, bad):
    """ROWTYPES lines partition the row's program dtypes exactly once.  The ROWTYPES_PART lines of one part index partition the
    dtypes whose groups state that part: those of the index's ROWREGION_PART lines when the row has any, every dtype of the row
    otherwise."""
    def partition(records, what, line_of, wanted, unstated):
        owner = {}
        for r in records:
            for d in r["dtypes"]:
                if d not in fact_dt:
                    bad(r["line"], "%s dtype %s has no ROWFACT" % (what, d))
                elif d in owner:
                    bad(r["line"], "%s dtype %s is in two lines (first at line %d)" % (what, d, owner[d]))
                else:
                    owner[d] = r["line"]
                    if d not in wanted:
                        bad(r["line"], "%s dtype %s %s" % (what, d, unstated))
        for d in fact_dt:
            if d in wanted and d not in owner:
                bad(line_of, "dtype %s has no %s line" % (d, what))

    if rec.types:
        partition(rec.types, "ROWTYPES", rec.line, set(fact_dt), "")
    staged = {}
    for r in rec.region_parts:
        staged.setdefault(r["part"], set()).update(r["dtypes"])
    for idx in sorted(set(r["part"] for r in rec.type_parts)):
        wanted = staged.get(idx, set()) if TYPES_PART_PER_GROUP and rec.region_parts else set(fact_dt)
        partition([r for r in rec.type_parts if r["part"] == idx], "ROWTYPES_PART %d" % idx, rec.line, wanted,
                  "has no ROWREGION_PART %d line" % idx)
    for r in rec.types + rec.type_parts:
        for label in (r["compute"], r["storage"]):
            if not known_label(label):
                bad(r["line"], "unknown dtype label %s" % label)


def validate_against_expected(rf, expected):
    """The descriptor dtype list of a row is COVERAGE_EXPECTED.  A descriptor dtype with no ROWFACT group has no
    central program (the format emits no line for it): it is not a violation.  A ROWFACT dtype that the descriptor
    does not list, and a facts row the census does not know, are.  expected: {row: [dtype label]}."""
    for name in rf.order:
        rec = rf.rows[name]
        if name not in expected:
            rf.violation(name, rec.line, "row has no COVERAGE_EXPECTED line in the census")
            continue
        for d in sorted(set(rec.dtypes()) - set(expected[name])):
            rf.violation(name, rec.line, "ROWFACT dtype %s is not a descriptor dtype of the row" % d)


def _set_text(lane_set, vocab):
    return _lane_set_text(lane_set, vocab)


# ---------------------------------------------------------------------------
# named conditions and atoms
# ---------------------------------------------------------------------------
_NAMED_ATOMS = {
    "DEVICE_CAPABILITY_PRESENT": "DEVICE_PROFILE",
    "DEVICE_FLOAT_COMPARISONS_EXACT": "DEVICE_PROFILE",
    SPAN_ATOM: SPAN_ATOM,
    cs.SEAL_DERIVATION_ATOM: "SEAL_DERIVATION",
}
_NAMED_PREFIXES = (("TYPE_CONDITION:", "TYPE_CONDITION"), ("PLATFORM_HELPER:", "PLATFORM_HELPER"),
                   ("LANE_CAPABILITY:", "LANE_CAPABILITY"), ("HOST_ISA:", "HOST_ISA"), ("BUILD:", "BUILD"),
                   ("DEVICE_CAPABILITY:", "DEVICE_PROFILE"), ("DEVICE_PROFILE:", "DEVICE_PROFILE"),
                   ("COMPUTE_TYPE", "COMPUTE_TYPE"), ("CONSTRAINT:", "CONSTRAINT"),
                   ("ATTRIBUTE_NAMES:", "ATTRIBUTE_NAMES"),
                   # v7 MAPPED_CALL numerics: APPROX_TRANSCENDENTAL holds at run time only under the numerics
                   # permission (the named condition APPROX_TRANSCENDENTAL); FLUSHES_SUBNORMALS never resolves under
                   # enforcement (the join's device-flush named condition)
                   ("NUMERICS_PERMISSION:", "APPROX_TRANSCENDENTAL"), ("STRUCTURAL_ONLY:", FLUSH))
_NAMED_PATTERNS = [
    (re.compile(r"default_device|Device::(?:cpu|gpu)|\bdevice\b", re.I), "DEVICE_PROFILE"),
    (re.compile(r"approx", re.I), "APPROX_TRANSCENDENTAL"),
    (re.compile(r"rout(?:e|ing)", re.I), "ROUTING_POLICY"),
    (re.compile(r"\b(?:isa|avx\w*|amx\w*|cpuHas\w*)\b", re.I), "HOST_ISA"),
    (re.compile(r"\bfma\b|contraction", re.I), "FMA_CONTRACTION"),
    (re.compile(r"fold", re.I), "FOLD_ELEMENT_COUNT"),
]


def named_condition(atom):
    """The named condition (a member of NAMED_CONDITIONS) an atom is an instance of, or 'UNNAMED:<atom>'.  A
    PER_CALL lane condition is the atom `PER_CALL:<NAME>`: its own name when that is a named condition of the closed
    list (CONTRACT_EXPANDED_FOR_CALL), else PER_CALL."""
    if atom.startswith(PER_CALL_PREFIX):
        rest = atom[len(PER_CALL_PREFIX):]
        return rest if rest in NAMED_CONDITIONS else "PER_CALL"
    if atom.startswith(PER_DEVICE_PREFIX):
        rest = atom[len(PER_DEVICE_PREFIX):]
        return rest if rest in NAMED_CONDITIONS else "PER_DEVICE"
    if atom in _NAMED_ATOMS:
        return _NAMED_ATOMS[atom]
    if atom.startswith("NOT:"):
        return named_condition(atom[len("NOT:"):])
    if atom.startswith("FOLD_EXACT_FOR_ELEMENT_COUNT"):
        return "FOLD_ELEMENT_COUNT"
    for prefix, name in _NAMED_PREFIXES:
        if atom.startswith(prefix):
            return name
    for pat, name in _NAMED_PATTERNS:
        if pat.search(atom):
            return name
    return "UNNAMED:" + atom


def condition_text(atom):
    """The condition as reported: the structured atoms keep their full text, the others their named condition."""
    if atom.startswith(PER_CALL_PREFIX):
        rest = atom[len(PER_CALL_PREFIX):]
        return rest if rest in NAMED_CONDITIONS else atom
    if atom.startswith(PER_DEVICE_PREFIX):
        rest = atom[len(PER_DEVICE_PREFIX):]
        return rest if rest in NAMED_CONDITIONS else atom
    if atom in _NAMED_ATOMS:
        return _NAMED_ATOMS[atom]
    for prefix, _name in _NAMED_PREFIXES:
        if atom.startswith(prefix):
            return atom
    return named_condition(atom)


def parse_when(when):
    """coverage_source branch condition text -> [(atom, positive)]; None / 'always' hold unconditionally."""
    if when is None or when == "always":
        return []
    parts = []
    for p in when.split(" && "):
        if p.startswith("!(") and p.endswith(")"):
            parts.append((p[2:-1], False))
        else:
            parts.append((p, True))
    return parts


def world_text(atoms, assign):
    """The text coverage_source gives one assignment of the lane's REDUCE-related conditions (cs.derive_monoids)."""
    return " && ".join(a if assign[a] else "!(%s)" % a for a in atoms) or "always"


# ---------------------------------------------------------------------------
# primitives: a status per assignment of conditions
# ---------------------------------------------------------------------------
IMPL = "IMPL"
SEAL = "SEAL"
NOT = "NOT"
IMPL_VERDICTS = frozenset(cs.TRANSLATED_CLASS | cs.COMPOSED_CLASS)


class Prim(object):
    """atoms: the conditions the status depends on; fn(assign) -> (IMPL|SEAL|NOT, cause)."""

    def __init__(self, atoms, fn):
        self.atoms = frozenset(atoms)
        self.fn = fn


def const_prim(status, cause):
    return Prim((), lambda assign, _s=status, _c=cause: (_s, _c))


def status_of_verdict(verdict):
    if verdict in IMPL_VERDICTS:
        return IMPL, verdict
    if verdict == cs.DERIVED_BY_SEAL:
        return SEAL, verdict
    return NOT, verdict


def prim_from_cell(cell):
    """A coverage_source TENSOR / EXPR cell: TRANSLATED and COMPOSED (with LIBM, TRANSLATED_OR_SUPPLIED and CENTRAL,
    cs.TRANSLATED_CLASS / cs.COMPOSED_CLASS) implement; SUPPLIED, REJECTED, UNASSIGNED, NOT_READ, UNDECIDABLE do
    not; DERIVED_BY_SEAL is a composite the lane derives when its table is sealed; CONDITIONAL follows its branches."""
    verdict = cell.get("verdict")
    if verdict != cs.CONDITIONAL:
        status, cause = status_of_verdict(verdict)
        return const_prim(status, cause)
    branches = cell.get("branches")
    if not branches:
        return const_prim(NOT, "CONDITIONAL_UNRESOLVED")
    parsed = [(parse_when(b.get("when")), b.get("verdict")) for b in branches]
    atoms = set(a for parts, _v in parsed for a, _p in parts)

    def fn(assign):
        for parts, bv in parsed:
            if all(assign[a] == pos for a, pos in parts):
                return status_of_verdict(bv)
        return NOT, cs.UNASSIGNED

    return Prim(atoms, fn)


def or_prims(prims, empty_cause):
    if not prims:
        return const_prim(NOT, empty_cause)
    atoms = set()
    for p in prims:
        atoms |= p.atoms

    def fn(assign):
        results = [p.fn(assign) for p in prims]
        for s, c in results:
            if s == IMPL:
                return s, c
        for s, c in results:
            if s == SEAL:
                return s, c
        return NOT, ",".join(sorted(set(c for _s, c in results)))

    return Prim(atoms, fn)


def _synthetic_atom(key):
    if key == "device capability":
        return "DEVICE_CAPABILITY_PRESENT"
    if key == "activeDeviceComparisonsFlush":
        return "DEVICE_FLOAT_COMPARISONS_EXACT"
    m = re.match(r"^foldsThrough\((\w+)\)$", key)
    if m:
        return "FOLD_EXACT_FOR_ELEMENT_COUNT(%s)" % m.group(1)
    return key


def accumulator_prim(res, monoids):
    """One (monoid, accumulator) verdict of cs.evaluate_pair / cs._combine_worlds as a primitive."""
    verdict = res.get("verdict", "")
    if verdict in ("TRANSLATED", "COMPOSED"):
        return const_prim(IMPL, verdict)
    if verdict.startswith("CONDITIONAL:"):
        branches = res.get("branches")
        if branches:
            atoms = list(monoids.get("atoms", []))
            subs = [(b["when"], accumulator_prim({"verdict": b["verdict"]}, monoids)) for b in branches]

            def fn(assign):
                text = world_text(atoms, assign)
                for when, sub in subs:
                    if when == text:
                        return sub.fn(assign)
                return NOT, verdict

            sub_atoms = set(atoms)
            for _w, sub in subs:
                sub_atoms |= sub.atoms
            return Prim(sub_atoms, fn)
        atom = _synthetic_atom(verdict[len("CONDITIONAL:"):])
        return Prim((atom,), lambda assign, _a=atom, _v=verdict: (IMPL, _v) if assign[_a] else (NOT, _v))
    return const_prim(NOT, verdict or "NO_VERDICT")


# The renderer's spelling of a REDUCE legality question that carries no accumulator: `SUM@ANY` is the question of a call whose own
# REDUCE EXPANDs, legality(REDUCE, monoid) alone (ProgramFold::accumulatorAsked false).  coverage_source keys a lane's per-monoid
# verdicts by accumulator dtype, so the lane's answer to it is the verdict under the key ANY when its facts state one; a lane whose
# facts state none leaves the question undecided: the named lane condition LANE_CAPABILITY:REDUCE_LEGALITY_WITHOUT_ACCUMULATOR(<monoid>),
# evaluated both ways.  False is a test double that reads the missing key as an accumulator the lane's universe does not hold.
ANY_ACCUMULATOR = "ANY"
ANY_ACCUMULATOR_FACT = "REDUCE_LEGALITY_WITHOUT_ACCUMULATOR"
ANY_ACCUMULATOR_NAMED = True


def monoid_pair_prim(monoids, monoid, accumulator):
    """One MONOID@ACCUMULATOR pair of a ROWMONOID answer against read_lane()["monoids"]["verdicts"][monoid][acc].
    The accumulator is the dispatch's DataType at the question, with no lane representation mapping applied; a
    dtype label (F32) is read as its DataType (FLOAT32).  Only TRANSLATED / COMPOSED coverage implements the pair;
    SUPPLIED, DECLINED and the rest do not.  ANY is the question that names no accumulator (ANY_ACCUMULATOR)."""
    verdicts = (monoids.get("verdicts") or {}).get(monoid)
    if not verdicts:
        return const_prim(NOT, "MONOID_NOT_DECLARED")
    res = verdicts.get(accumulator)
    if res is None and dtype_name(accumulator) is not None:
        res = verdicts.get(dtype_name(accumulator))
    if res is None and accumulator == ANY_ACCUMULATOR and ANY_ACCUMULATOR_NAMED:
        atom = "LANE_CAPABILITY:%s(%s)" % (ANY_ACCUMULATOR_FACT, monoid)
        return Prim((atom,), lambda assign, _a=atom: (IMPL, ANY_ACCUMULATOR_FACT) if assign[_a] else (NOT, ANY_ACCUMULATOR_FACT))
    if res is None:
        return const_prim(NOT, "ACCUMULATOR_NOT_IN_UNIVERSE")
    return accumulator_prim(res, monoids)


# ---------------------------------------------------------------------------
# lane source readers: whole space, fold order and the lane capability atoms
# ---------------------------------------------------------------------------
_WHOLE_MEMBER = re.compile(r"static\s+constexpr\s+bool\s+wholeSpace\s*=\s*(true|false)\s*;")
_WHOLE_TRAITS = re.compile(r"LaneTableTraits\s*\{\s*/\*\s*wholeSpace\s*=\s*\*/\s*(true|false)")
_CLASS_HEAD = re.compile(r"\b(?:struct|class)\s+(\w+)\s*(?:<[^{};]*>)?\s*(?:final\s*)?(:[^{};]*)?\{")
_LANE_REGISTRATION = re.compile(r"\bKernelLane\s*<\s*(?:\w+::)*(\w+)\s*>\s+\w+\s*\{")
_TRAITS_INIT = re.compile(r"\bLaneTableTraits\s*(?:\w+\s*)?\{")
_FOLD_LITERAL = re.compile(r"\bLaneFoldOrder::(HOST_CHUNKS|DEVICE_BLOCK)\b")
_ARTIFACT_FOLD = re.compile(r"\bnativeArtifactFoldOrder\s*\(\s*\)")
_WITH_FOLD = re.compile(r"\.withFoldOrder\s*\(\s*(?:\w+::)*(?:(nativeArtifactFoldOrder)\s*\(\s*\)|"
                        r"LaneFoldOrder::(HOST_CHUNKS|DEVICE_BLOCK))\s*\)")
_USING = re.compile(r"\busing\s+(Value|Index)\s*=\s*([^;]+);")


def _graph_rel(rel):
    return cs.graph_path(rel).replace(os.sep, "/")


def lane_files(engine):
    """The repo-relative source files coverage_source.LOCATORS names for one engine (hexagon: its own registration
    file and the cpu_mlir files it re-registers)."""
    loc = cs.LOCATORS.get(engine)
    if loc is None:
        raise JoinError("no coverage_source locator for engine %r" % engine)
    out = []

    def add(rel):
        path = _graph_rel(rel)
        if path not in out:
            out.append(path)

    if "reregister" in loc:
        add(loc["reregister"][0])
        loc = cs.LOCATORS[loc["reregister"][1]]
    for kind in ("expr", "tensor"):
        for e in loc.get(kind, []):
            add(e if isinstance(e, str) else e[0])
    for rel in loc.get("macros", []):
        add(rel)
    lift = loc.get("lift")
    if lift:
        add(lift["file"])
        add(lift["rules"])
    return out


def _read_lane_text(repo, engine):
    """[(rel, raw, comment-stripped code)] of the engine's lane files."""
    out = []
    for rel in lane_files(engine):
        with open(os.path.join(repo, rel), "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        out.append((rel, raw, cs.strip_comments(raw)))
    return out


def _line_of(raw, offset):
    return raw.count("\n", 0, offset) + 1


def read_whole_space(repo, engine):
    """(value, [file:line]) of the lane's whole-space trait, read from the lane's own source files.

    A graph lane declares `static constexpr bool wholeSpace = true` on its Lane type and registers
    LaneTableTraits{/*wholeSpace=*/true, ...}; a streamed lane declares nothing and keeps the default false
    (KernelTemplates.h LaneWholeSpace).  Declarations that disagree are an error."""
    found = []
    for rel, raw, code in _read_lane_text(repo, engine):
        if rel.endswith("HexagonLaneTables.cpp") and engine == "hexagon":
            continue
        for m in _WHOLE_MEMBER.finditer(code):
            found.append((m.group(1) == "true", "%s:%d" % (rel, _line_of(raw, m.start()))))
        for m in _WHOLE_TRAITS.finditer(raw):
            if not code.startswith("LaneTableTraits", m.start()):
                continue  # the registration text sits inside a comment
            found.append((m.group(1) == "true", "%s:%d" % (rel, _line_of(raw, m.start()))))
    values = set(v for v, _w in found)
    if len(values) > 1:
        raise JoinError("engine %s: whole-space declarations disagree: %s" % (
            engine, ", ".join("%s at %s" % (v, w) for v, w in found)))
    if not found:
        return False, []
    return values.pop(), [w for _v, w in found]


def _balanced(code, open_idx):
    depth = 0
    for i in range(open_idx, len(code)):
        c = code[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _class_members(code, start, end):
    """The class body with every nested block blanked out (offsets preserved): what the class itself declares."""
    out = []
    depth = 0
    for i in range(start, end):
        c = code[i]
        if c == "{":
            depth += 1
            out.append(c)
        elif c == "}":
            depth -= 1
            out.append(c)
        elif depth == 0 or c == "\n":
            out.append(c)
        else:
            out.append(" ")
    return "".join(out)


def _undecided(reason):
    return {"value": None, "where": [], "reason": reason}


def _decided(value, where, reason=""):
    return {"value": value, "where": where, "reason": reason}


_REGISTER_CALL = re.compile(
    r"\bregisterLaneTables\s*(?:<\s*(?:\w+::)*(\w+)\s*(?:<[^<>]*>)?\s*>)?\s*\(\s*(?:\w+::)*kEngine(\w+)\s*,"
    r"\s*&?\s*((?:\w+::)*\w+)\s*\)")
_REREGISTER_CALL = re.compile(
    r"\breRegisterLaneTablesAs\s*\(\s*(?:\w+::)*kEngine(\w+)\s*,\s*(?:\w+::)*kEngine(\w+)\s*,")
_ALIAS = re.compile(r"\busing\s+(\w+)\s*=\s*(?:\w+::)*(\w+)\s*(?:<[^;]*>)?\s*;")
_SIBLING_SUFFIXES = (".cpp", ".cu", ".h", ".hpp", ".mm", ".cc", ".cuh")


def _engine_key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _sibling_texts(repo, texts):
    """[(rel, raw, code)] of the files next to the lane files that the lane files do not already list (the
    registration call of a JIT lane sits in its backend translation unit, not in the lane's own table file)."""
    have = set(rel for rel, _raw, _code in texts)
    out = []
    for d in sorted(set(os.path.dirname(rel) for rel, _raw, _code in texts)):
        base = os.path.join(repo, d)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            rel = d + "/" + name
            if rel in have or not name.endswith(_SIBLING_SUFFIXES):
                continue
            with open(os.path.join(base, name), "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            if "registerLaneTables" in raw or "KernelLane<" in raw:
                out.append((rel, raw, cs.strip_comments(raw)))
    return out


def _find_registration(pool, key):
    """(rel, raw, code, match) of the registerLaneTables call for the engine key in a pool of lane texts; a
    `reRegisterLaneTablesAs(kEngineA, kEngine<key>, ...)` link follows engine A's registration."""
    for _hop in range(3):
        for rel, raw, code in pool:
            for m in _REGISTER_CALL.finditer(code):
                if _engine_key(m.group(2)) == key:
                    return rel, raw, code, m
        link = None
        for rel, raw, code in pool:
            for m in _REREGISTER_CALL.finditer(code):
                if _engine_key(m.group(2)) == key:
                    link = _engine_key(m.group(1))
                    break
            if link:
                break
        if link is None:
            return None
        key = link
    return None


def registered_lane_types(repo, engine, texts):
    """(registered types, emitting types, "file:line" of the registration, reason or None, extra files read).

    The registered type is the one `registerLaneTables(kEngine<X>, &fn)` stores for the engine: the explicit
    `<Type>` argument, else the `KernelLane<Type>&` function fn returns, with `using` aliases followed to the class
    (`reRegisterLaneTablesAs(kEngineA, kEngineX, ...)` follows A).  ADMISSION runs on that type, which for cpu_mlir,
    hexagon, vulkan and levelzero is a metadata lane and not the emitting lane.  The emitting types are the other
    `KernelLane<Type> name{` instances of the lane files.  No registration found is a reason, never a guess."""
    wanted = _engine_key(engine)
    found = _find_registration(texts, wanted)
    siblings = []
    if found is None:
        siblings = _sibling_texts(repo, texts)
        found = _find_registration(siblings, wanted)
    if found is None:
        return [], [], None, "no registerLaneTables(kEngine<%s>, ...) call in the lane files or beside them" % engine, []
    rel, raw, code, m = found
    where = "%s:%d" % (rel, _line_of(raw, m.start()))
    lane_rels = [t[0] for t in texts]
    extra = [rel] if rel not in lane_rels else []
    everything = list(texts) + [s for s in siblings if s[0] not in lane_rels]
    type_name = m.group(1)
    if type_name is None:
        fn = m.group(3).split("::")[-1]
        fm = re.search(r"\bKernelLane\s*<\s*(?:\w+::)*(\w+)\s*(?:<[^<>]*>)?\s*>\s*&\s*%s\s*\(" % re.escape(fn),
                       "\n".join(c for _r, _w, c in everything))
        if fm is None:
            return [], [], where, "the registered table function %s (%s) has no `KernelLane<Type>& %s()` definition" % (
                fn, where, fn), extra
        type_name = fm.group(1)
        for r2, _w2, c2 in everything:
            if re.search(r"\bKernelLane\s*<[^;{}]*>\s*&\s*%s\s*\(" % re.escape(fn), c2) and r2 not in lane_rels \
                    and r2 not in extra:
                extra.append(r2)
    for _hop in range(4):
        if any(re.search(r"\b(?:struct|class)\s+%s\b" % re.escape(type_name), c) for _r, _w, c in everything):
            break
        am = None
        for _r, _w, c in everything:
            for a in _ALIAS.finditer(c):
                if a.group(1) == type_name:
                    am = a
                    break
            if am:
                break
        if am is None:
            break
        type_name = am.group(2)
    registered = [type_name]
    emitting = []
    for _r, _w, c in texts:
        for lm in _LANE_REGISTRATION.finditer(c):
            if lm.group(1) not in registered and lm.group(1) not in emitting:
                emitting.append(lm.group(1))
    return registered, emitting, where, None, extra


_TEMPLATE_HEAD = re.compile(r"template\s*<([^<>]*(?:<[^<>]*>[^<>]*)*)>\s*$")
_BASE_SPEC = re.compile(r"^(?:::)?(?:\w+\s*::\s*)*(\w+)\s*(?:<[\s\S]*>)?$")
_ACCESS_WORDS = ("public", "protected", "private", "virtual")
_EXPANDS_ORDERED = re.compile(r"\bstatic\s+constexpr\s+bool\s+kExpandsOrderedReduce\s*=\s*([^;]+);")
_ALIAS_USING = r"\busing\s+%s\s*=\s*([^;]+);"
_ALIAS_TYPEDEF = r"\btypedef\s+([^;]+?)\s+%s\s*;"
# The arithmetic scalar spellings the readers know (coverage_source._ARITH): a class is never one of them.
ARITHMETIC_TYPES = frozenset((
    "int", "unsigned", "unsigned int", "long", "unsigned long", "long long", "unsigned long long", "short",
    "unsigned short", "char", "signed char", "unsigned char", "bool", "float", "double", "size_t", "std::size_t",
    "ssize_t", "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "std::int32_t", "std::int64_t", "std::uint32_t", "std::uint64_t", "LongType", "Nd4jLong"))
PROJECT_NAMESPACES = ("sd", "graph", "kernelspec")


def _split_top_level(text, sep=","):
    """The parts of `text` split at `sep` outside <>, () and []."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [p.strip() for p in out if p.strip()]


def _base_names(clause):
    """[base class name] of a class head's base clause (`: public A, kernelspec::B<C>`: the unqualified names, access
    words and template arguments dropped); None when a base is not a plain (qualified) class name."""
    text = (clause or "").strip()
    if text.startswith(":"):
        text = text[1:]
    out = []
    for part in _split_top_level(text):
        words = part.split()
        while words and words[0] in _ACCESS_WORDS:
            words = words[1:]
        m = _BASE_SPEC.match(" ".join(words))
        if m is None:
            return None
        out.append(m.group(1))
    return out


def _template_params(code, start):
    """The template parameter names of the class whose head starts at `start` (`template <typename V>` just before it)."""
    m = _TEMPLATE_HEAD.search(code[max(0, start - 600):start])
    if m is None:
        return frozenset()
    names = []
    for part in _split_top_level(m.group(1)):
        idents = re.findall(r"\w+", part.split("=", 1)[0])
        if idents:
            names.append(idents[-1])
    return frozenset(names)


def _lane_class(name, rel, raw, code, head, close):
    """One class body of the graph sources: its own members (nested blocks blanked), its base clause, template parameters
    and `using Value|Index = ...;` declarations."""
    members = _class_members(code, head.end(), close)
    return {"name": name, "rel": rel, "raw": raw, "bodyStart": head.end(), "members": members,
            "clause": head.group(2) or "", "params": _template_params(code, head.start()),
            "usings": dict((m.group(1), (m.group(2).strip(), m)) for m in _USING.finditer(members))}


_LITERAL = re.compile(r'R"([^()\\\s]{0,16})\((?:.|\n)*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')


def _blank_literals(code):
    """`code` with the text of every string and character literal replaced by spaces (newlines, quotes and offsets kept):
    a brace, a parenthesis or a member access inside a literal is no code."""
    def blank(m):
        t = m.group(0)
        return t[0] + "".join(c if c == "\n" else " " for c in t[1:-1]) + t[-1] if len(t) >= 2 else t
    return _LITERAL.sub(blank, code)


def _template_param_names(code):
    """The names the `template <...>` headers of `code` declare as parameters (type, non-type and template template)."""
    names = set()
    for m in re.finditer(r"\btemplate\s*<", code):
        i, depth, paren = m.end(), 1, 0
        while i < len(code) and depth:
            c = code[i]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif c == "<" and paren == 0:
                depth += 1
            elif c == ">" and paren == 0:
                depth -= 1
            elif c in ";{}":
                break
            i += 1
        if depth:
            continue
        for part in _split_top_level(code[m.end():i - 1]):
            idents = re.findall(r"\w+", part.split("=", 1)[0])
            if idents:
                names.add(idents[-1])
    return names


def _type_pattern(spelling):
    """A regex of the type spelling: its tokens in order, whitespace allowed between them (required between two words),
    never the tail of a longer name or a member (`x.T`, `a::T`)."""
    toks = re.findall(r"\w+|::|[<>,*&]", spelling)
    parts = []
    for i, t in enumerate(toks):
        if i and re.fullmatch(r"\w+", t) and re.fullmatch(r"\w+", toks[i - 1]):
            parts.append(r"\s+")
        elif i:
            parts.append(r"\s*")
        parts.append(re.escape(t))
    return re.compile(r"(?<![\w:.>])" + "".join(parts) + r"(?!\w)")


_NOT_DECL_NAMES = frozenset((
    "const", "volatile", "override", "final", "noexcept", "operator", "if", "else", "for", "while", "return", "and", "or",
    "not", "new", "delete", "throw", "do", "case", "default", "using", "typedef", "public", "private", "protected", "static",
    "constexpr", "inline", "virtual", "explicit", "template", "typename", "class", "struct", "enum", "union", "sizeof",
    "this", "mutable", "goto", "typeid", "co_return", "co_yield", "co_await", "namespace", "try", "catch", "switch"))
_CONDITION_WORDS = frozenset((
    "if", "for", "while", "switch", "catch", "sizeof", "alignof", "decltype", "noexcept", "return", "case", "else", "do",
    "throw", "static_assert", "requires", "typeid", "new", "delete", "defined", "co_return", "co_yield", "co_await"))
_DECL_WORDS = re.compile(r"(const|volatile|static|constexpr|thread_local|register|mutable|inline|extern|typename|struct|"
                         r"class|enum|union)$")


def _close_of(code, open_idx):
    """Index of the bracket that closes the `(`, `{` or `[` at open_idx (the three kinds nest as one stack), else -1."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack = []
    for i in range(open_idx, len(code)):
        c = code[i]
        if c in pairs:
            stack.append(c)
        elif c in ")}]":
            if not stack or pairs[stack[-1]] != c:
                return -1
            stack.pop()
            if not stack:
                return i
    return -1


def _enclosing_opener(code, pos):
    """(char, index) of the innermost `(` or `{` before pos that is not closed before pos, else (None, -1)."""
    paren = brace = 0
    for i in range(pos - 1, -1, -1):
        c = code[i]
        if c == ")":
            paren += 1
        elif c == "(":
            if paren == 0:
                return "(", i
            paren -= 1
        elif c == "}":
            brace += 1
        elif c == "{":
            if brace == 0:
                return "{", i
            brace -= 1
    return None, -1


def _before_decl(code, j):
    """The index just after the last significant character before a declaration's type at j (cv, storage and
    elaboration words skipped)."""
    while True:
        k = j
        while k > 0 and code[k - 1].isspace():
            k -= 1
        m = _DECL_WORDS.search(code[max(0, k - 12):k])
        if m is None:
            return k
        start = k - len(m.group(1))
        if start > 0 and (code[start - 1].isalnum() or code[start - 1] == "_"):
            return k
        j = start


def _function_body_after(code, close):
    """(body_open, body_close) of the function whose parameter list closes at `close`, or None: after the parameter list
    come qualifiers, a trailing return type, a constructor-initializer (its `({x})` / `m{x}` groups are skipped, so the
    first `{` is not necessarily the body: the body brace follows the `)` or `}` of the last initializer) and then `{`.
    `;`, `= default` and `= delete` have no body."""
    n = len(code)
    qual = re.compile(r"\s*(?:const\b|volatile\b|noexcept\b(?:\s*\([^()]*\))?|override\b|final\b|mutable\b|constexpr\b|&&|&)")
    i = close + 1
    while True:
        m = qual.match(code, i)
        if m is None:
            break
        i = m.end()
    while i < n and code[i].isspace():
        i += 1
    if code.startswith("->", i):
        depth, k = 0, i + 2
        while k < n:
            c = code[k]
            if c in "(<[":
                depth += 1
            elif c in ")>]":
                depth -= 1
            elif c in "{;" and depth <= 0:
                break
            k += 1
        i = k
    if i < n and code[i] == "{":
        end = _close_of(code, i)
        return (i, end) if end >= 0 else None
    if i < n and code[i] == ":" and code[i + 1:i + 2] != ":":
        k = i + 1
        while True:
            while k < n and code[k].isspace():
                k += 1
            m = re.compile(r"[\w:~]+").match(code, k)
            if m is None:
                return None
            k = m.end()
            while k < n and code[k].isspace():
                k += 1
            if k < n and code[k] == "<":
                depth = 0
                while k < n:
                    if code[k] == "<":
                        depth += 1
                    elif code[k] == ">":
                        depth -= 1
                        if depth == 0:
                            k += 1
                            break
                    elif code[k] in ";{}":
                        return None
                    k += 1
                while k < n and code[k].isspace():
                    k += 1
            if k >= n or code[k] not in "({":
                return None
            end = _close_of(code, k)
            if end < 0:
                return None
            k = end + 1
            while k < n and code[k].isspace():
                k += 1
            if k < n and code[k] == ",":
                k += 1
                continue
            if k < n and code[k] == "{" and code[end] in ")}":
                end = _close_of(code, k)
                return (k, end) if end >= 0 else None
            return None
    return None


def _block_end(code, open_idx):
    """Index of the `}` that closes the block opened at open_idx, or None when that brace opens a class / namespace /
    enumeration body or a braced initializer, not a block whose locals have block scope."""
    pre = code[max(0, open_idx - 400):open_idx].rstrip()
    if re.search(r"\b(?:struct|class|union|namespace|enum)\b[^;{}()]*$", pre):
        return None
    if re.search(r"(?:=|,|\(|\breturn|\bextern(?:\s*\"\s*\")?)$", pre):
        return None
    end = _close_of(code, open_idx)
    return end if end >= 0 else None


def _redeclares(body, name):
    """True when `body` may declare `name` again (a local, a parameter of a lambda or a catch clause, a structured binding,
    an init-capture): the text is then no proof for the outer declaration."""
    n = re.escape(name)
    for m in re.finditer(r"(\w+|[>\]])\s*[*&]*\s*%s\b\s*(?:[=;,)\[({]|:(?!:))" % n, body):
        if m.group(1) not in _NOT_DECL_NAMES:
            return True
    if re.search(r"\bauto\b[\s&]*\[[^\]]*\b%s\b[^\]]*\]" % n, body):
        return True
    return re.search(r"[\[,]\s*&?\s*%s\s*=(?!=)" % n, body) is not None


def _declares_other_entity(code, name, definition):
    """True when the file declares an entity spelled `name` that the alias definition at `definition` is not: a class /
    struct / union / enum head, or a second alias."""
    n = re.escape(name)
    if re.search(r"\b(?:class|struct|union|enum(?:\s+(?:class|struct))?)\s+%s\b" % n, code):
        return True
    aliases = len(re.findall(_ALIAS_USING % n, code)) + len(re.findall(_ALIAS_TYPEDEF % n, code))
    return aliases != 1


_UPPER_CALL = re.compile(r"[A-Z][A-Z0-9_]*$")
_MACRO_DEF = re.compile(r"(?m)^[ \t]*#[ \t]*define[ \t]+(\w+)\(")


def _macro_like(word, macros):
    """True when `word` as a callee is (or may be) a function-like macro: a name the graph sources #define with a parameter
    list, or any ALL_CAPS identifier (the SDK headers' macros are not in the tree, so an ALL_CAPS callee is one)."""
    return word in macros or _UPPER_CALL.match(word) is not None


def _inside_macro_call(code, pos, macros):
    """True when `pos` lies inside the argument list of a function-like macro invocation (`MACRO(... pos ...)`, at any
    parenthesis depth): a macro may rename, declare, stringify or paste the names written in its arguments."""
    i = pos
    while True:
        kind, idx = _enclosing_opener(code, i)
        if idx < 0:
            return False
        if kind == "(":
            word = re.search(r"(\w+)\s*$", code[max(0, idx - 80):idx])
            if word is not None and _macro_like(word.group(1), macros):
                return True
        i = idx


def _name_in_macro_args(text, name, macros):
    """True when `name` appears (as a whole word, anywhere) inside the argument list of a function-like macro invocation of
    the literal-free `text`."""
    word = re.compile(r"\b%s\b" % re.escape(name))
    for m in re.finditer(r"\b(\w+)\s*\(", text):
        if not _macro_like(m.group(1), macros):
            continue
        close = _close_of(text, m.end() - 1)
        args = text[m.end():close if close >= 0 else len(text)]
        if word.search(args):
            return True
    return False


def _declares_other_namespace_entity(code, name):
    """True when the file declares an entity spelled `name` besides the one `namespace <name> = ...;` alias: a class / struct /
    union / enum head, a namespace body, a type alias, or a second namespace alias."""
    n = re.escape(name)
    if re.search(r"\b(?:class|struct|union|enum(?:\s+(?:class|struct))?)\s+%s\b" % n, code):
        return True
    if re.search(r"\bnamespace\s+(?:\w+\s*::\s*)*%s\s*\{" % n, code):
        return True
    if re.search(_ALIAS_USING % n, code) or re.search(_ALIAS_TYPEDEF % n, code):
        return True
    return len(re.findall(r"\bnamespace\s+%s\s*=" % n, code)) != 1


def _member_use_in(code, pattern, floor, macros=frozenset()):
    """Offset of the first `NAME . member` / `NAME -> member` in the literal-free `code` after `floor` whose NAME is declared
    with the type `pattern` as a function parameter or a block-scope local (see GraphSources.member_use), else None.  A
    declaration inside a macro's argument list, and a region in which NAME appears inside the argument list of a function-
    like macro invocation, give no proof (`macros`: the function-like macros the graph sources define)."""
    decl = re.compile(pattern.pattern + r"\s*(?:(?:const|volatile)\b\s*)*(?:[&*]+\s*(?:(?:const|volatile)\b\s*)*)*(\w+)\s*"
                      r"(?=[,)=;{(\[]|:(?!:))")
    for m in decl.finditer(code):
        name = m.group(1)
        if m.start() < floor or name in _NOT_DECL_NAMES:
            continue
        k = _before_decl(code, m.start())
        prev = code[k - 1] if k > 0 else ""
        if not prev:
            continue
        kind, idx = _enclosing_opener(code, m.start())
        region = None
        if kind == "(" and prev in "(,":
            word = re.search(r"(\w+)\s*$", code[max(0, idx - 80):idx])
            if word is not None and (word.group(1) in _CONDITION_WORDS or _macro_like(word.group(1), macros)):
                continue
            if _inside_macro_call(code, m.start(), macros):
                continue
            close = _close_of(code, idx)
            body = _function_body_after(code, close) if close >= 0 else None
            if body is not None:
                region = (m.end(), body[1])
        elif kind == "{" and prev in ";{}:":
            end = _block_end(code, idx)
            if end is not None:
                region = (m.end(), end)
        if region is None:
            continue
        text = code[region[0]:region[1]]
        if _redeclares(text, name) or _name_in_macro_args(text, name, macros) or _inside_macro_call(code, m.start(), macros):
            continue
        use = re.search(r"(?<![\w:.>$])%s\s*(?:\.|->)\s*[A-Za-z_~]" % re.escape(name), text)
        if use is not None:
            return region[0] + use.start()
    return None


class GraphSources(object):
    """The graph sources (every .h / .hpp / .cpp / .cu / ... file under libnd4j/include/graph) read once per tree and
    searched by class name: a registered lane type's base classes sit in headers the lane files do not list
    (CpuLaneValueSpace in CpuKernelExprMetadata.h, SimtLane in SimtTokens.h).  classes(name) -> ([class record], [the
    files whose text names it]): the second list is what an answer depends on, so it is an input of the join."""

    def __init__(self, repo):
        self.repo = repo
        self._raw = None
        self._code = {}
        self._classes = {}
        self._aliases = {}
        self._alias_sites = {}
        self._scoped = {}
        self._members = {}
        self._literal_free = {}
        self._template_names = {}
        self._templates = {}
        self._macros = None
        self._nsa = None

    def _sources(self):
        if self._raw is None:
            self._raw = {}
            for dirpath, dirnames, filenames in os.walk(os.path.join(self.repo, GRAPH_DIR)):
                dirnames.sort()
                for fn in sorted(filenames):
                    if not fn.endswith(_SIBLING_SUFFIXES):
                        continue
                    path = os.path.join(dirpath, fn)
                    try:
                        with open(path, "r", encoding="utf-8", errors="replace") as f:
                            self._raw[os.path.relpath(path, self.repo).replace(os.sep, "/")] = f.read()
                    except OSError:
                        continue
        return self._raw

    def _stripped(self, rel):
        if rel not in self._code:
            self._code[rel] = cs.strip_comments(self._sources()[rel])
        return self._code[rel]

    def classes(self, name):
        if name not in self._classes:
            found, touched = [], []
            word = re.compile(r"\b%s\b" % re.escape(name))
            head = re.compile(r"\b(?:struct|class)\s+%s\b" % re.escape(name))
            for rel, raw in sorted(self._sources().items()):
                if not word.search(raw):
                    continue
                touched.append(rel)
                if not head.search(raw):
                    continue
                code = self._stripped(rel)
                for m in _CLASS_HEAD.finditer(code):
                    if m.group(1) == name:
                        close = _balanced(code, m.end() - 1)
                        if close >= 0:
                            found.append(_lane_class(name, rel, raw, code, m, close))
            self._classes[name] = (found, touched)
        return self._classes[name]

    def alias(self, name):
        """(rhs text or None, [files]): the one `using <name> = rhs;` / `typedef rhs <name>;` of the graph sources; None
        when there is no such alias or more than one (never a guess)."""
        if name not in self._aliases:
            hits, touched = [], []
            word = re.compile(r"\b%s\b" % re.escape(name))
            for rel, raw in sorted(self._sources().items()):
                if not word.search(raw):
                    continue
                touched.append(rel)
                code = self._stripped(rel)
                for pattern in (_ALIAS_USING % re.escape(name), _ALIAS_TYPEDEF % re.escape(name)):
                    hits.extend((m.group(1).strip(), rel, m.start()) for m in re.finditer(pattern, code))
            self._aliases[name] = (hits[0][0] if len(hits) == 1 else None, touched)
            self._alias_sites[name] = (hits[0][1], hits[0][2]) if len(hits) == 1 else None
        return self._aliases[name]

    def alias_site(self, name):
        """(file, offset) of the one definition of the alias `name` (alias() found exactly one), else None."""
        self.alias(name)
        return self._alias_sites[name]

    def literal_free(self, rel):
        """The comment-stripped code of `rel` with every string and character literal blanked (offsets and newlines
        kept): a brace, a parenthesis or a member access inside a literal is no code."""
        if rel not in self._literal_free:
            self._literal_free[rel] = _blank_literals(self._stripped(rel))
        return self._literal_free[rel]

    def template_param_names(self, rel):
        """The names the `template <...>` headers of `rel` declare as parameters."""
        if rel not in self._template_names:
            self._template_names[rel] = _template_param_names(self.literal_free(rel))
        return self._template_names[rel]

    def class_template(self, name):
        """("file:line" or None, [files]): the first primary `template <...> class|struct <name>` declaration of the graph
        sources, when no `template <...> using <name> =` alias template of that name exists anywhere in them (an alias
        template can expand to an arithmetic scalar; a partial specialization is not the primary).  The files are those
        whose text names `name`."""
        if name not in self._templates:
            hit, alias, touched = None, False, []
            word = re.compile(r"\b%s\b" % re.escape(name))
            head = re.compile(r"\btemplate\s*<[^;{}]*>\s*(?:class|struct)\s+%s\b(?!\s*<)" % re.escape(name))
            alias_head = re.compile(r"\btemplate\s*<[^;{}]*>\s*using\s+%s\b" % re.escape(name))
            for rel, raw in sorted(self._sources().items()):
                if not word.search(raw):
                    continue
                touched.append(rel)
                code = self._stripped(rel)
                if alias_head.search(code):
                    alias = True
                m = head.search(code)
                if m and hit is None:
                    hit = "%s:%d" % (rel, _line_of(raw, m.start()))
            self._templates[name] = (None if alias else hit, touched)
        return self._templates[name]

    def member_use(self, spelling, alias_file=None, ns_site=None):
        """("file:line" or None, [files read]): the first `NAME . member` / `NAME -> member` of the graph sources whose NAME is
        declared with the type spelling `spelling` (after _type_key: cv, `&` and `*` dropped), either as a function
        parameter (scope: the parameter list, the constructor-initializer and the body) or as a block-scope local (scope: the
        rest of its innermost enclosing brace block).  A class (`.`) or a class / pointer (`->`) is never an arithmetic scalar.
        Soundness: alias_file (the file of the one definition of an alias name) limits an alias-name spelling to that file,
        after the definition, and to a file that declares no other entity of the name (class / struct / enum / union head,
        template parameter, another alias); the other spellings may be cited anywhere in the graph sources.  A region
        that redeclares NAME (a local, a lambda parameter, a structured binding, an init-capture) gives no proof; neither
        does a file whose template headers declare a parameter spelled like the spelling; comments and string literals do
        not count (blanked); a region that cannot be bounded gives no proof."""
        key = (spelling, alias_file, ns_site)
        if key in self._members:
            return self._members[key]
        hit, touched = None, []
        pattern = _type_pattern(spelling)
        ident = re.fullmatch(r"\w+", spelling) is not None
        site = self.alias_site(spelling) if alias_file is not None else None
        if alias_file is not None and (site is None or site[0] != alias_file):
            self._members[key] = (None, [])
            return self._members[key]
        macros = self.macro_names()
        if ns_site is not None:
            # a spelling through a namespace alias: only in the alias's own file, after its one definition, where the file
            # declares no other entity of the alias's name
            files, floor = [ns_site[0]], ns_site[2]
        else:
            files, floor = ([alias_file] if alias_file is not None else sorted(self._sources())), (site[1] if site else 0)
        for rel in files:
            raw = self._sources().get(rel)
            if raw is None or pattern.search(raw) is None:
                continue
            touched.append(rel)
            if hit is not None:
                continue
            code = self.literal_free(rel)
            if ident and spelling in self.template_param_names(rel):
                continue
            if alias_file is not None and _declares_other_entity(code, spelling, site[1]):
                continue
            if ns_site is not None and _declares_other_namespace_entity(code, ns_site[1]):
                continue
            found = _member_use_in(code, pattern, floor, macros)
            if found is not None:
                hit = "%s:%d" % (rel, _line_of(raw, found))
        self._members[key] = (hit, touched)
        return self._members[key]

    def macro_names(self):
        """The identifiers the graph sources #define as function-like macros (`#define NAME(`)."""
        if self._macros is None:
            names = set()
            for rel in self._sources():
                names.update(m.group(1) for m in _MACRO_DEF.finditer(self._stripped(rel)))
            self._macros = frozenset(names)
        return self._macros

    def ns_alias_defs(self):
        """{alias: [(target, rel, offset)]}: every `namespace <alias> = <target>;` of the graph sources."""
        if self._nsa is None:
            nsa = {}
            for rel in sorted(self._sources()):
                if not re.search(r"\bnamespace\s+\w+\s*=", self._sources()[rel]):
                    continue
                for m in re.finditer(r"\bnamespace\s+(\w+)\s*=\s*([^;{}]+);", self.literal_free(rel)):
                    nsa.setdefault(m.group(1), []).append(("".join(m.group(2).split()).lstrip(":"), rel, m.start()))
            self._nsa = nsa
        return self._nsa

    def final_key_sites(self, spelling):
        """([(spelling, ns_site | None)], [files]): the spellings of the type `spelling` whose uses count as evidence about it.
        A spelling whose first segment is a namespace alias (`dg::logical_tensor`, `namespace dg = dnnl::graph;`) counts in
        two forms: the fully qualified one with the alias expanded through its ONE definition (`dnnl::graph::logical_tensor`,
        anywhere in the graph sources), and the alias-spelled one only in that alias's own file after its definition
        (ns_site = (file, alias name, offset)); another file may define the alias differently or name an SDK entity the scan
        cannot see.  An alias with several definitions gives no spelling.  Any other spelling is its own fully qualified form."""
        m = re.match(r"(\w+)::", spelling)
        defs = self.ns_alias_defs().get(m.group(1)) if m else None
        if not defs:
            return [(spelling, None)], []
        if len(defs) != 1:
            return [], sorted(set(d[1] for d in defs))
        target, rel, off = defs[0]
        return [(target + spelling[m.end() - 2:], None), (spelling, (rel, m.group(1), off))], [rel]

    def scoped_use(self, key, ns_site=None):
        """("file:line" or None, [files]): the first place the graph sources use the plain qualified name `key` as a
        nested-name-specifier (`key::member`), which only a class, an enumeration or a namespace allows; `key` also names a
        type (a lane's Value), so it is not a namespace: a class or an enumeration, never an arithmetic scalar.  A comment
        (strip_comments), a place after an odd number of `"` on its line (inside a string literal), a preprocessor line and a
        place inside the argument list of a function-like macro invocation do not count.  The files are those whose text
        names `key`.  ns_site = (file, alias name, offset) (final_key_sites): `key` is spelled through a namespace alias, so
        only that file counts, after the alias's definition, where it declares no other entity of the alias's name."""
        cache_key = (key, ns_site)
        if cache_key not in self._scoped:
            hit, touched = None, []
            word = re.compile(r"\b%s\b" % re.escape(key))
            use = re.compile(r"(?<![\w:])%s\s*::\s*[A-Za-z_]" % re.escape(key))
            macros = self.macro_names()
            for rel, raw in sorted(self._sources().items()):
                if ns_site is not None and rel != ns_site[0]:
                    continue
                if not word.search(raw):
                    continue
                touched.append(rel)
                code = self._stripped(rel)
                if ns_site is not None and _declares_other_namespace_entity(self.literal_free(rel), ns_site[1]):
                    continue
                for m in use.finditer(code) if hit is None else ():
                    if ns_site is not None and m.start() < ns_site[2]:
                        continue
                    line_start = code.rfind("\n", 0, m.start()) + 1
                    prefix = code[line_start:m.start()]
                    if prefix.replace('\\"', "").count('"') % 2 != 0 or prefix.lstrip().startswith("#"):
                        continue
                    if _inside_macro_call(self.literal_free(rel), m.start(), macros):
                        continue
                    hit = "%s:%d" % (rel, _line_of(raw, m.start()))
                    break
            self._scoped[cache_key] = (hit, touched)
        return self._scoped[cache_key]


class _LaneChain(object):
    """A registered lane type and its base classes resolved through the graph sources: the members a lane type has are its
    own and its bases' (C++ member lookup), so a form missing from the own body is missing from the type only when every
    base is read too.  A base the graph sources do not hold exactly once, or a base clause that is not a list of plain
    class names, is a problem: the chain is incomplete and an absence is then UNDECIDED, never False."""
    MAX_DEPTH = 12

    def __init__(self, graph, own):
        self.own = own
        self.classes = []
        self.bases = {}
        self.problems = []
        self.files = []
        self._expand(graph, own, 0)

    def _expand(self, graph, cls, depth):
        if any(c is cls for c in self.classes):
            return
        self.classes.append(cls)
        self.bases[id(cls)] = []
        names = _base_names(cls["clause"])
        if names is None:
            self.problems.append("the base clause of %s (%s) is not a list of plain class names" % (
                cls["name"], " ".join(cls["clause"].split())[:80]))
            return
        for base in names:
            if depth >= self.MAX_DEPTH:
                self.problems.append("the base chain of %s is deeper than %d" % (self.own["name"], self.MAX_DEPTH))
                continue
            found, touched = graph.classes(base)
            self.files.extend(f for f in touched if f not in self.files)
            if len(found) != 1:
                self.problems.append("base class %s of %s has %d class bodies under %s" % (
                    base, cls["name"], len(found), GRAPH_DIR))
                continue
            self.bases[id(cls)].append(found[0])
            self._expand(graph, found[0], depth + 1)

    def member(self, pattern):
        """(class, match) of the first class of the chain whose own members hold `pattern`, else None."""
        for cls in self.classes:
            m = re.search(pattern, cls["members"])
            if m:
                return cls, m
        return None

    @staticmethod
    def where(hit):
        cls, m = hit
        return "%s:%d" % (cls["rel"], _line_of(cls["raw"], cls["bodyStart"] + m.start()))

    def lookup_using(self, name):
        """(class, rhs, match) of the `using <name> = rhs;` the lane type sees (its own hides its bases'), None when no class
        of the chain declares it, "ambiguous" when two different base classes do."""
        hits = []
        self._using_hits(self.own, name, hits, set())
        if len(hits) > 1:
            return "ambiguous"
        return hits[0] if hits else None

    def _using_hits(self, cls, name, hits, seen):
        if id(cls) in seen:
            return
        seen.add(id(cls))
        mine = cls["usings"].get(name)
        if mine is not None:
            hits.append((cls, mine[0], mine[1]))
            return
        for base in self.bases.get(id(cls), ()):
            self._using_hits(base, name, hits, seen)

    def absence(self, forms):
        """The capability of a form no class of the chain holds: False when every base is read, UNDECIDED when one is not."""
        own = self.own["name"]
        if self.problems:
            return _undecided("no %s in %s's own members or in the bases that are read; %s" % (
                forms, own, "; ".join(self.problems)))
        if len(self.classes) == 1:
            return _decided(False, [], "%s declares no %s" % (own, forms))
        return _decided(False, [], "%s and its base classes (%s) declare no %s" % (
            own, ", ".join(c["name"] for c in self.classes[1:]), forms))


def _type_key(text):
    """The comparable spelling of a type text: `typename` / `struct` / `class`, cv-qualifiers, reference and pointer marks
    and a leading `::` dropped, whitespace collapsed."""
    t = re.sub(r"\b(?:typename|struct|class|union|enum)\s+", "", " ".join(text.split()))
    t = re.sub(r"^(?:const|volatile)\s+", "", t)
    t = re.sub(r"(?:\s*(?:const|volatile|&|\*))+$", "", t)
    return t[2:] if t.startswith("::") else t


def _resolve_chain(graph, text):
    """([(spelling, alias file or None)], [files]): every spelling of the alias chain of the type text (`OvValue`, then
    `ov::Output<ov::Node>`), the last one the resolved key.  A spelling that is an alias name carries the file of its one
    definition (the member-access proof counts it only there); a name that is not an alias, or has several definitions,
    ends the chain."""
    key, touched, chain = _type_key(text), [], []
    for _hop in range(6):
        if not re.fullmatch(r"\w+", key) or key in ARITHMETIC_TYPES:
            break
        rhs, files = graph.alias(key)
        touched.extend(f for f in files if f not in touched)
        if rhs is None:
            break
        site = graph.alias_site(key)
        chain.append((key, site[0] if site else None))
        key = _type_key(rhs)
    chain.append((key, None))
    return chain, touched


def _resolve_type(graph, text):
    """(key, [files]): the type text with the namespace-scope aliases of the graph sources followed (`OdValue` ->
    `dg::logical_tensor`); a name that is not an alias, or has several definitions, stays as it is."""
    chain, touched = _resolve_chain(graph, text)
    return chain[-1][0], touched


def _non_scalar_proof(graph, chain, files):
    """The text of the first one-way proof that a spelling of the alias chain is not an arithmetic scalar, else None; the
    files each proof read are added to `files`: the resolved key used as a nested-name-specifier (`key::member`), a
    spelling used through member access on a name declared with it (GraphSources.member_use), a spelling that is a
    template-id of a class template the graph sources declare (GraphSources.class_template)."""
    last = len(chain) - 1
    for idx, (spelling, alias_file) in enumerate(chain):
        label = "'%s'" % spelling if idx == last else "'%s' (= %s)" % (spelling, chain[-1][0])
        # v12 (D3): the final key's sites count anywhere only in their fully qualified spelling (a namespace alias expanded
        # through its one definition); a site spelled through the namespace alias counts only in that alias's own file
        if idx == last:
            variants, nsfiles = graph.final_key_sites(spelling)
            files.extend(f for f in nsfiles if f not in files)
        else:
            variants = [(spelling, None)]
        for sp, ns in variants:
            shown = label if sp == spelling else label.replace("'%s'" % spelling, "'%s' (= %s)" % (spelling, sp), 1)
            if idx == last and _plain_type(sp):
                where, used = graph.scoped_use(sp, ns)
                files.extend(f for f in used if f not in files)
                if where is not None:
                    return "%s is used as a nested-name-specifier at %s, so it is a class or an enumeration" % (shown, where)
            where, used = graph.member_use(sp, alias_file if ns is None else None, ns)
            files.extend(f for f in used if f not in files)
            if where is not None:
                return "%s is used through member access at %s, so it is a class (or a pointer)" % (shown, where)
        m = re.fullmatch(r"((?:\w+::)*)(\w+)\s*<[\s\S]*>", spelling)
        if m is not None and all(p in PROJECT_NAMESPACES for p in m.group(1).split("::") if p):
            where, used = graph.class_template(m.group(2))
            files.extend(f for f in used if f not in files)
            if where is not None:
                return "%s is a template-id of the class template declared at %s" % (label, where)
    return None


def _plain_type(key):
    return re.fullmatch(r"(?:\w+::)*\w+", key) is not None


def _user_class(graph, key):
    """True when `key` (a plain name, bare or in a project namespace) is a class the graph sources declare."""
    if not _plain_type(key):
        return False
    parts = key.split("::")
    if any(p not in PROJECT_NAMESPACES for p in parts[:-1]):
        return False
    return len(graph.classes(parts[-1])[0]) > 0


def compare_types(graph, a, b):
    """("same" | "differ" | "unknown", why, [files read]) of two type texts, deciding "differ" only where the text proves it
    (the one-way rules of coverage_source's _ref_cmp): equal spellings are the same type; a class the graph sources
    declare is a different type from any other plain spelling; a standard-library class is never an arithmetic scalar; a
    plain spelling the graph sources use as a nested-name-specifier (`dg::logical_tensor::layout_type`) is a class or an
    enumeration, never an arithmetic scalar (GraphSources.scoped_use).  Two other spellings may still name one type, so
    the text does not decide them."""
    ca, fa = _resolve_chain(graph, a)
    cb, fb = _resolve_chain(graph, b)
    ka, kb = ca[-1][0], cb[-1][0]
    files = fa + [f for f in fb if f not in fa]
    if ka == kb:
        return "same", "%s" % ka, files
    for k in (ka, kb):
        if _user_class(graph, k):
            files.extend(f for f in graph.classes(k.split("::")[-1])[1] if f not in files)
            if _plain_type(ka) and _plain_type(kb):
                return "differ", "'%s' and '%s' are different plain names and %s is a class declared in the graph sources" % (
                    ka, kb, k), files
    for p, q in ((ka, kb), (kb, ka)):
        if p in ARITHMETIC_TYPES and q.startswith("std::") and q not in ARITHMETIC_TYPES:
            return "differ", "'%s' is a standard-library class and '%s' an arithmetic scalar" % (q, p), files
    for p, chain in ((ka, cb), (kb, ca)):
        if p in ARITHMETIC_TYPES and chain[-1][0] not in ARITHMETIC_TYPES:
            proof = _non_scalar_proof(graph, chain, files)
            if proof is not None:
                return "differ", "%s, and '%s' an arithmetic scalar" % (proof, p), files
    return "unknown", "'%s' and '%s' are different spellings that the text cannot prove to be different types" % (
        ka, kb), files


def _index_bridge_cap(chain, graph):
    """The LANE_INDEX_BRIDGE capability of a lane type (LaneIndexBridge<Lane>::available, RowDispatch.h): Value and Index
    are one type, or both valueFromIndex( and indexFromValue( members exist.  The lane type's own `using` declarations
    hide its bases'; the types are compared by compare_types (alias chains followed, a difference only where provable)."""
    name = chain.own["name"]
    v, i = chain.lookup_using("Value"), chain.lookup_using("Index")
    sv, si = chain.member(r"\bvalueFromIndex\s*\("), chain.member(r"\bindexFromValue\s*\(")
    split = sv is not None and si is not None
    if v == "ambiguous" or i == "ambiguous":
        return _undecided("Value / Index is declared by two different base classes")
    if i is not None and i[0] is chain.own and i[1] == "Value":
        return _decided(True, [chain.where((i[0], i[2]))], "Value and Index are one type")
    if v is not None and v[0] is chain.own and v[1] == "Index":
        return _decided(True, [chain.where((v[0], v[2]))], "Value and Index are one type")
    # two declarations of different classes that name a template parameter are not comparable as texts (T of the base is not
    # T of the lane type)
    crossed = v is not None and i is not None and v[0] is not i[0] and any(
        re.search(r"\b%s\b" % re.escape(p), rhs) for cls, rhs in ((v[0], v[1]), (i[0], i[1])) for p in cls["params"])
    verdict, why = None, ""
    if v is not None and i is not None and not crossed:
        if _type_key(v[1]) == _type_key(i[1]):
            return _decided(True, [chain.where((i[0], i[2]))], "Value and Index are one type")
        verdict, why, files = compare_types(graph, v[1], i[1])
        chain.files.extend(f for f in files if f not in chain.files)
        if verdict == "same":
            return _decided(True, [chain.where((i[0], i[2]))], "Value and Index are one type (%s)" % why)
    if split:
        return _decided(True, [chain.where(sv)], "valueFromIndex / indexFromValue")
    if v is None or i is None:
        return _undecided("%s does not declare both `using Value` and `using Index`%s" % (
            name, "" if not chain.problems else " (and " + "; ".join(chain.problems) + ")"))
    if chain.problems:
        return _undecided("Value %s and Index %s, no split bridge in the members read; %s" % (
            v[1], i[1], "; ".join(chain.problems)))
    if crossed:
        return _undecided("Value %s and Index %s come from different classes and name template parameters" % (
            v[1], i[1]))
    if verdict == "differ":
        return _decided(False, [chain.where((i[0], i[2]))], "Value %s and Index %s differ and no split bridge (%s)" % (
            v[1], i[1], why))
    return _undecided("Value %s and Index %s, no split bridge: %s" % (v[1], i[1], why))


def _expands_ordered_reduce_cap(chain):
    """Whether the lane type declares `static constexpr bool kExpandsOrderedReduce = true;` (KernelTemplates.h
    LaneExpandsOrderedReduce): an EMIT-mode REDUCE lane that does expands a call whose resolved ReduceOrder is not trivial.
    A member of that name in another form, or an unread base, is undecided."""
    hit = chain.member(r"\bkExpandsOrderedReduce\b")
    if hit is not None:
        cls, m = hit
        declared = _EXPANDS_ORDERED.search(cls["members"], max(0, m.start() - 40))
        if declared is None or declared.start() > m.start() + 1:
            return _undecided("%s declares kExpandsOrderedReduce in a form other than `static constexpr bool "
                              "kExpandsOrderedReduce = true|false;`" % chain.own["name"])
        literal = declared.group(1).strip()
        where = [chain.where((cls, declared))]
        if literal in ("true", "false"):
            return _decided(literal == "true", where, "kExpandsOrderedReduce = %s" % literal)
        return _undecided("kExpandsOrderedReduce = %s is not a literal" % literal)
    if chain.problems:
        return _undecided("no kExpandsOrderedReduce member in the classes that are read; %s" % "; ".join(chain.problems))
    return _decided(False, [], "%s declares no kExpandsOrderedReduce" % chain.own["name"])


# ---------------------------------------------------------------------------
# v11: independent readers of the seven lane facts that only coverage_source answered
# ---------------------------------------------------------------------------
# Each is derived from its own C++ definition, never from coverage_source's code: the three LaneTableTraits bool
# members from struct LaneTableTraits (KernelTemplates.h: positional index, default, chain methods) and the registered
# traits of the lane; the four per-call facts from the central whole-space COMPACTION admission
# (IndexedWriteStageHooks.h / .cpp) and contractExpandsFor (RowDispatchTemplates.h).  A shape the reader does not
# recognise is UNDECIDABLE with the file:line that blocks it.
TRAIT_FACT_MEMBERS = (("LANE_DATA_DEPENDENT_EXTENTS", "dataDependentExtents"),
                      ("LANE_FLOAT_ONLY_INDEX_ARITHMETIC", "floatOnlyIndexArithmetic"),
                      ("LANE_GUARD_NORMALIZED_INT32_CONTROLS", "guardNormalizedInt32Controls"))
TRAIT_FACTS = dict(TRAIT_FACT_MEMBERS)
_TRACKED = tuple(m for _n, m in TRAIT_FACT_MEMBERS)
LANE_WS_COORDS = "LANE_WHOLE_SPACE_COORDINATES_FOR_CALL"
COMPACTION_SELECT_OPERANDS = "COMPACTION_SELECT_BY_OPERANDS_FOR_CALL"
COMPACTION_SELECT_POSITION = "COMPACTION_SELECT_BY_POSITION_FOR_CALL"
CALL_FACT_NAMES = (CONTRACT_EXPANDED_FOR_CALL, LANE_WS_COORDS, COMPACTION_SELECT_OPERANDS, COMPACTION_SELECT_POSITION)
NEW_LANE_FACTS = CALL_FACT_NAMES + tuple(n for n, _m in TRAIT_FACT_MEMBERS)
TRAITS_STRUCT = "LaneTableTraits"
IWH_HEADER = "libnd4j/include/graph/kernelspec/IndexedWriteStageHooks.h"
IWH_SOURCE = "libnd4j/include/graph/kernelspec/impl/IndexedWriteStageHooks.cpp"
ROW_DISPATCH_TEMPLATES = "libnd4j/include/graph/kernelspec/RowDispatchTemplates.h"
_TRAITS_BASE = re.compile(r"(?:const\s+)?(?:\w+\s*::\s*)*" + TRAITS_STRUCT + r"\s*([{(])")
_TRAITS_SITE = re.compile(r"\b" + TRAITS_STRUCT + r"\s*(\w+)?\s*\{")
_NAME_CALL = re.compile(r"((?:\w+\s*::\s*)*)(\w+)\s*(\()?")
_CONTROL_WORDS = frozenset(("if", "for", "while", "switch", "catch"))


class _Unit(object):
    """One source text: the raw text and its comment-stripped, literal-free code (offsets agree)."""

    def __init__(self, rel, raw, code):
        # preprocessor lines are blanked (offsets kept): `#if` / `#endif` between statements is not part of a statement
        self.rel, self.raw = rel, raw
        self.code = re.sub(r"(?m)^[ \t]*#(?:\\\n|[^\n])*", lambda m: re.sub(r"[^\n]", " ", m.group(0)), code)

    def where(self, offset):
        return "%s:%d" % (self.rel, _line_of(self.raw, offset))


class _CentralShape(Exception):
    def __init__(self, reason, where):
        Exception.__init__(self, reason)
        self.reason, self.where = reason, where


def _graph_unit(graph, rel):
    cache = graph.__dict__.setdefault("_units", {})
    if rel not in cache:
        cache[rel] = _Unit(rel, graph._sources()[rel], graph.literal_free(rel))
    return cache[rel]


def read_traits_struct(graph):
    """The shape of struct LaneTableTraits read from its own declaration: the data members in declaration order (the
    positional initializer index), each default, and for each const method returning a LaneTableTraits the tracked
    members it sets (a literal or one of its parameters).  {"problem": text} when the declaration is not read."""
    found, _touched = graph.classes(TRAITS_STRUCT)
    if len(found) != 1:
        return {"problem": "struct %s has %d bodies under %s" % (TRAITS_STRUCT, len(found), GRAPH_DIR)}
    cls = found[0]
    unit = _graph_unit(graph, cls["rel"])
    code, start = unit.code, cls["bodyStart"]
    close = _balanced(code, start - 1)
    if close < 0:
        return {"problem": "struct %s at %s is not balanced" % (TRAITS_STRUCT, unit.where(start))}
    members_text = _class_members(code, start, close)
    names, defaults, where = [], {}, {}
    for m in re.finditer(r"(?m)^[ \t]*(?!static\b|using\b|typedef\b|friend\b|template\b|enum\b|struct\b|class\b)"
                         r"((?:[\w:<>,*&]+[ \t]+)*[\w:<>*&]+)[ \t]+(\w+)[ \t]*(?:=[ \t\n]*([^;{}]*?))?[ \t]*;", members_text):
        name, init = m.group(2), " ".join((m.group(3) or "").split())
        names.append(name)
        defaults[name] = True if init == "true" else False if init == "false" else None
        where[name] = unit.where(start + m.start(2))
    missing = [t for t in _TRACKED if t not in names]
    if missing:
        return {"problem": "struct %s (%s) declares no data member %s" % (TRAITS_STRUCT, unit.where(start), ", ".join(missing))}
    if re.search(r"(?m)^\s*(?:constexpr\s+|explicit\s+)?%s\s*\(" % TRAITS_STRUCT, members_text):
        return {"problem": "struct %s has a user-declared constructor, so its positional initialization is not "
                           "aggregate initialization (%s)" % (TRAITS_STRUCT, unit.where(start))}
    setters, unparsed, methods = {}, {}, set()
    method_head = re.compile(r"\b(?:\w+\s*::\s*)*" + TRAITS_STRUCT + r"\s+(\w+)\s*\(([^)]*)\)\s*(?:const\b)?\s*\{")
    for m in method_head.finditer(code, start, close):
        open_idx = m.end() - 1
        end = _balanced(code, open_idx)
        body = code[open_idx + 1:end]
        params = [(re.findall(r"\w+", p) or [""])[-1] for p in _split_top_level(m.group(2))]
        methods.add(m.group(1))
        for member in _TRACKED:
            if not re.search(r"\b%s\b" % member, body):
                continue
            assigns = re.findall(r"\b%s\s*=(?!=)\s*([^;]+);" % member, body)
            spec = None
            if len(assigns) == 1:
                rhs = assigns[0].strip()
                if rhs in ("true", "false"):
                    spec = ("lit", rhs == "true")
                elif rhs in params:
                    spec = ("param", params.index(rhs))
            if spec is None:
                unparsed.setdefault(m.group(1), []).append((member, unit.where(start + m.start())))
            else:
                setters.setdefault(m.group(1), {})[member] = spec
    return {"problem": None, "rel": cls["rel"], "members": names, "defaults": defaults, "defaultWhere": where,
            "setters": setters, "unparsed": unparsed, "methods": methods, "files": [cls["rel"]]}


def _tstate_default(struct):
    return dict((m, {"v": struct["defaults"].get(m), "where": struct["defaultWhere"].get(m),
                     "why": "LaneTableTraits default member initializer"}) for m in _TRACKED)


def _tstate_unknown(reason, where=None):
    return dict((m, {"v": None, "where": where, "why": reason}) for m in _TRACKED)


def _tcopy(state):
    return dict((m, dict(e)) for m, e in state.items())


def _targ_value(text, binding):
    """(True | False | None, why): a literal argument, or a parameter the call site bound to a literal."""
    t = " ".join(text.split())
    neg = t.startswith("!")
    name = t[1:].strip() if neg else t
    val = True if name == "true" else False if name == "false" else binding.get(name) if re.fullmatch(r"\w+", name) else None
    if val is None:
        return None, "`%s` is not a true / false literal or a parameter bound to one" % t[:60]
    return (not val if neg else val), None


def _init_state(struct, unit, args_text, offset, binding):
    state = _tstate_default(struct)
    args = _split_top_level(args_text) if args_text.strip() else []
    where = unit.where(offset)
    if args and args[0].lstrip().startswith("."):
        for a in args:
            dm = re.match(r"\s*\.\s*(\w+)\s*=\s*(.*)$", a, re.S)
            if dm and dm.group(1) in _TRACKED:
                v, why = _targ_value(dm.group(2), binding)
                state[dm.group(1)] = {"v": v, "where": where, "why": "designated initializer .%s = %s" % (
                    dm.group(1), " ".join(dm.group(2).split())[:40]) if v is not None else why}
        return state
    for member in _TRACKED:
        k = struct["members"].index(member)
        if k < len(args):
            v, why = _targ_value(args[k], binding)
            state[member] = {"v": v, "where": where, "why": ("positional argument %d of %s{...}" % (k, TRAITS_STRUCT))
                             if v is not None else "positional argument %d of %s{...}: %s" % (k, TRAITS_STRUCT, why)}
    return state


def _apply_method(struct, state, name, args_text, where, binding):
    args = _split_top_level(args_text) if args_text.strip() else []
    if name in struct["setters"]:
        for member, spec in struct["setters"][name].items():
            if spec[0] == "lit":
                state[member] = {"v": spec[1], "where": where, "why": ".%s()" % name}
            else:
                v, why = _targ_value(args[spec[1]], binding) if spec[1] < len(args) else (None, "argument missing")
                state[member] = {"v": v, "where": where, "why": ".%s(...)" % name if v is not None else
                                 ".%s(...): %s" % (name, why)}
    if name in struct["unparsed"]:
        for member, at in struct["unparsed"][name]:
            state[member] = {"v": None, "where": where, "why": ".%s() sets %s in a form the reader does not parse (%s)" % (
                name, member, at)}
    elif name not in struct["setters"] and name not in struct["methods"]:
        for member in _TRACKED:
            state[member] = {"v": None, "where": where, "why": ".%s(...) is not a method of %s" % (name, TRAITS_STRUCT)}


def _find_traits_function(graph, qualifier, name):
    """({"rel", "open", "close", "params"}, None) of the one function returning a LaneTableTraits that is called `name` (a
    member of the class named by the qualifier, else a free function of the graph sources), or (None, problem)."""
    comps = re.findall(r"\w+", qualifier or "")
    owner = comps[-1] if comps and comps[-1] not in PROJECT_NAMESPACES else None
    head = re.compile(r"(?:\w+\s*::\s*)*" + TRAITS_STRUCT + r"\s+(?:\w+\s*::\s*)*%s\s*\(([^)]*)\)\s*(?:const\b|noexcept\b|\s)*\{"
                      % re.escape(name))
    hits = []
    if owner is not None:
        found, _t = graph.classes(owner)
        if len(found) != 1:
            return None, "class %s has %d bodies under %s" % (owner, len(found), GRAPH_DIR)
        unit = _graph_unit(graph, found[0]["rel"])
        end = _balanced(unit.code, found[0]["bodyStart"] - 1)
        hits = [(found[0]["rel"], m) for m in head.finditer(unit.code, found[0]["bodyStart"], end)]
    else:
        word = re.compile(r"\b%s\b" % re.escape(name))
        for rel, raw in sorted(graph._sources().items()):
            if word.search(raw):
                hits.extend((rel, m) for m in head.finditer(graph.literal_free(rel)))
    if len(hits) != 1:
        return None, "%d definitions of %s%s returning %s under %s" % (
            len(hits), (owner + "::") if owner else "", name, TRAITS_STRUCT, GRAPH_DIR)
    rel, m = hits[0]
    code = graph.literal_free(rel)
    close = _close_of(code, m.end() - 1)
    if close < 0:
        return None, "%s of %s is not balanced" % (name, rel)
    return {"rel": rel, "open": m.end() - 1, "close": close, "params": m.group(1)}, None


def _statement_end(code, i, hi):
    if code[i] == "{":
        c = _close_of(code, i)
        return c + 1 if 0 <= c < hi else None
    j = i
    while j < hi:
        if code[j] in "({[":
            k = _close_of(code, j)
            if k < 0:
                return None
            j = k + 1
            continue
        if code[j] == ";":
            return j + 1
        j += 1
    return None


def _statements(code, lo, hi):
    """[("stmt", s, e) | ("if", s, e, cond, then, else)] of the statements of [lo, hi), or None when one is not understood
    (an `else if` chain, an unbalanced bracket)."""
    out, i = [], lo
    while True:
        while i < hi and code[i].isspace():
            i += 1
        if i >= hi:
            return out
        m = re.compile(r"if\s*(?:constexpr\s*)?\(").match(code, i)
        if m is None:
            e = _statement_end(code, i, hi)
            if e is None:
                return None
            out.append(("stmt", i, e))
            i = e
            continue
        po = m.end() - 1
        pc = _close_of(code, po)
        if pc < 0 or pc >= hi:
            return None
        t = pc + 1
        while t < hi and code[t].isspace():
            t += 1
        te = _statement_end(code, t, hi) if t < hi else None
        if te is None or re.match(r"if\b", code[t:t + 3]):
            return None
        e, els, k = te, None, te
        while k < hi and code[k].isspace():
            k += 1
        if re.match(r"else\b", code[k:k + 5]):
            k += 4
            while k < hi and code[k].isspace():
                k += 1
            ee = _statement_end(code, k, hi) if k < hi else None
            if ee is None or re.match(r"if\b", code[k:k + 3]):
                return None
            els, e = (k, ee), ee
        out.append(("if", i, e, (po + 1, pc), (t, te), els))
        i = e


def _parse_traits_expr(ctx, unit, i, hi, env, binding):
    """(state | None, why, end) of the LaneTableTraits-valued expression at i: a `LaneTableTraits{...}` initializer, a
    variable of the function, or a call of a function returning one, then its `.method(...)` chain."""
    code = unit.code
    while i < hi and code[i].isspace():
        i += 1
    m = _TRAITS_BASE.match(code, i)
    if m is not None:
        open_idx = m.end() - 1
        close = _close_of(code, open_idx)
        if close < 0 or close >= hi:
            return None, "the %s initializer at %s is not balanced" % (TRAITS_STRUCT, unit.where(i)), hi
        state = _init_state(ctx["struct"], unit, code[open_idx + 1:close], i, binding)
        j = close + 1
    else:
        m = _NAME_CALL.match(code, i)
        if m is None:
            return None, "`%s` at %s is not a %s value the reader knows" % (code[i:i + 40].strip(), unit.where(i),
                                                                           TRAITS_STRUCT), hi
        qual, name, paren = m.group(1), m.group(2), m.group(3)
        if not paren and not qual and name in env:
            state, j = _tcopy(env[name]), m.end()
        elif paren:
            open_idx = m.end() - 1
            close = _close_of(code, open_idx)
            if close < 0 or close >= hi:
                return None, "the call of %s at %s is not balanced" % (name, unit.where(i)), hi
            state, why = _call_traits_function(ctx, unit, qual, name,
                                               _split_top_level(code[open_idx + 1:close]), binding, i)
            if state is None:
                return None, why, hi
            j = close + 1
        else:
            return None, "`%s` at %s is not a variable of the function" % (name, unit.where(i)), hi
    while True:
        k = j
        while k < hi and code[k].isspace():
            k += 1
        cm = re.compile(r"\.\s*(\w+)\s*\(").match(code, k)
        if cm is None:
            return state, None, j
        open_idx = cm.end() - 1
        close = _close_of(code, open_idx)
        if close < 0 or close >= hi:
            return None, "the .%s(...) call at %s is not balanced" % (cm.group(1), unit.where(k)), hi
        _apply_method(ctx["struct"], state, cm.group(1), code[open_idx + 1:close], unit.where(k), binding)
        j = close + 1


def _call_traits_function(ctx, unit, qual, name, args, binding, offset):
    fn, problem = _find_traits_function(ctx["graph"], qual, name)
    if fn is None:
        return None, "%s (called at %s)" % (problem, unit.where(offset))
    if ctx["depth"] >= 6:
        return None, "calls of %s nest deeper than 6 at %s" % (name, unit.where(offset))
    callee = _graph_unit(ctx["graph"], fn["rel"])
    ctx["files"].add(fn["rel"])
    bound = {}
    for idx, p in enumerate(_split_top_level(fn["params"])):
        pname = (re.findall(r"\w+", p) or [""])[-1]
        if idx < len(args):
            bound[pname] = _targ_value(args[idx], binding)[0]
    ctx["depth"] += 1
    try:
        state, why = _eval_function(ctx, callee, fn["open"], fn["close"], bound)
    finally:
        ctx["depth"] -= 1
    if state is None:
        return None, "%s (%s)" % (why, callee.where(fn["open"]))
    return state, None


def _exec_range(ctx, unit, rng, env, binding):
    a, b = rng
    if unit.code[a] == "{":
        a, b = a + 1, _close_of(unit.code, a)
    return _exec(ctx, unit, a, b, env, binding)


def _exec(ctx, unit, lo, hi, env, binding):
    """Run the statements of [lo, hi) over `env` (variable -> state): ("return", state) | ("end", None) | ("fail", why)."""
    code = unit.code
    stmts = _statements(code, lo, hi)
    if stmts is None:
        return "fail", "the statements at %s are not a form the reader understands" % unit.where(lo)
    struct = ctx["struct"]
    for st in stmts:
        if st[0] == "if":
            _k, s, _e, (cl, ch), then, els = st
            cond = " ".join(code[cl:ch].split())
            val = _targ_value(cond, binding)[0]
            if val is not None:
                branch = then if val else els
                if branch is not None:
                    kind, res = _exec_range(ctx, unit, branch, env, binding)
                    if kind != "end":
                        return kind, res
                continue
            env_t, env_e = dict((n, _tcopy(v)) for n, v in env.items()), dict((n, _tcopy(v)) for n, v in env.items())
            k1, r1 = _exec_range(ctx, unit, then, env_t, binding)
            k2, r2 = _exec_range(ctx, unit, els, env_e, binding) if els else ("end", None)
            if "fail" in (k1, k2):
                return "fail", r1 if k1 == "fail" else r2
            if "return" in (k1, k2):
                return "fail", "a return under `if (%s)`, which no literal argument of the call decides (%s)" % (
                    cond[:60], unit.where(s))
            for var in env:
                for m in _TRACKED:
                    a, b = env_t[var][m], env_e[var][m]
                    if a == env[var][m] and b == env[var][m]:
                        continue
                    if a["v"] is not None and a["v"] == b["v"]:
                        env[var][m] = a
                    else:
                        env[var][m] = {"v": None, "where": unit.where(s), "why": "set under `if (%s)`, which no literal "
                                       "argument of the call decides (%s)" % (cond[:60], unit.where(s))}
            continue
        _k, s, e = st
        text = code[s:e - 1].strip() if code[e - 1] == ";" else code[s:e].strip()
        if text.startswith("{"):
            kind, res = _exec_range(ctx, unit, (s, e), env, binding)
            if kind != "end":
                return kind, res
            continue
        rm = re.match(r"return\b\s*", text)
        if rm:
            state, why, _end = _parse_traits_expr(ctx, unit, s + rm.end(), e - 1 if code[e - 1] == ";" else e, env, binding)
            return ("return", state) if state is not None else ("fail", why)
        dm = re.match(r"(?:const\s+)?(auto|(?:\w+\s*::\s*)*%s)\s*&?\s*(\w+)\s*(=(?!=)|\{|\()" % TRAITS_STRUCT, text)
        am = re.match(r"(\w+)\s*=(?!=)\s*", text)
        mm = re.match(r"(\w+)\s*\.\s*(\w+)\s*=(?!=)\s*(.*)$", text, re.S)
        if dm:
            name, how = dm.group(2), dm.group(3)
            if how.startswith("="):
                state, why, _end = _parse_traits_expr(ctx, unit, s + dm.end(), e, env, binding)
            elif TRAITS_STRUCT in dm.group(1):
                close = _close_of(code, s + dm.end() - 1)
                state = _init_state(struct, unit, code[s + dm.end():close], s, binding) if 0 <= close < e else None
                why = "the initializer of %s at %s is not balanced" % (name, unit.where(s))
            else:
                state, why = None, "declaration `%s` at %s" % (text[:40], unit.where(s))
            env[name] = state if state is not None else _tstate_unknown(why, unit.where(s))
        elif am and am.group(1) in env:
            state, why, _end = _parse_traits_expr(ctx, unit, s + am.end(), e, env, binding)
            env[am.group(1)] = state if state is not None else _tstate_unknown(why, unit.where(s))
        elif mm and mm.group(1) in env:
            member = mm.group(2)
            if member in _TRACKED:
                v, why = _targ_value(mm.group(3), binding)
                env[mm.group(1)][member] = {"v": v, "where": unit.where(s), "why": "`%s.%s = %s`" % (
                    mm.group(1), member, " ".join(mm.group(3).split())[:40]) if v is not None else
                    "`%s.%s = ...`: %s" % (mm.group(1), member, why)}
            elif member not in struct["members"]:
                env[mm.group(1)] = _tstate_unknown("`%s.%s = ...` assigns a name that is not a member of %s (%s)" % (
                    mm.group(1), member, TRAITS_STRUCT, unit.where(s)), unit.where(s))
        else:
            for var in list(env):
                if re.search(r"\b%s\b" % re.escape(var), text):
                    env[var] = _tstate_unknown("the statement `%s` at %s uses %s in a form the reader does not follow" % (
                        text[:50], unit.where(s), var), unit.where(s))
    return "end", None


def _eval_function(ctx, unit, open_idx, close_idx, binding):
    """(state, None) of the LaneTableTraits the function body returns, or (None, why)."""
    kind, res = _exec(ctx, unit, open_idx + 1, close_idx, {}, binding)
    if kind == "return":
        return res, None
    return None, res if kind == "fail" else "the function at %s returns no %s" % (unit.where(open_idx), TRAITS_STRUCT)


def _enclosing_function(code, pos):
    """(open, close) of the function or lambda body around pos, None when pos is not in one."""
    while True:
        kind, idx = _enclosing_opener(code, pos)
        if kind != "{":
            return None
        pre = code[max(0, idx - 400):idx].rstrip()
        if re.search(r"\b(?:else|do|try)$", pre):
            pos = idx
            continue
        if pre.endswith(")"):
            depth, k = 0, len(pre) - 1
            while k >= 0:
                if pre[k] == ")":
                    depth += 1
                elif pre[k] == "(":
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            word = re.search(r"(\w+)\s*$", pre[:max(k, 0)])
            if word is not None and word.group(1) in _CONTROL_WORDS:
                pos = idx
                continue
        elif not (pre.endswith("]") or re.search(r"\b(?:const|noexcept|override|final|mutable)$", pre)):
            return None
        end = _close_of(code, idx)
        return (idx, end) if end >= 0 else None


def read_lane_traits(repo, engine, texts, graph, lane_types=()):
    """({member: capability}, files read, drift lines) for the three tracked LaneTableTraits bool members of the lane's
    REGISTERED traits.  The registration chain is the only source (v12): the traits function a re-registration names
    (hexagon: reRegisterLaneTablesAs(..., &fn), which replaces the source lane's traits), else `registerLaneTables(
    <engine>, &accessor)` followed to the KernelLane the accessor returns and the third initializer of that KernelLane.  A
    chain the reader cannot follow is UNDECIDABLE with the blocking line; no other LaneTableTraits expression of the lane
    files is read as the lane's traits.  A member the registered traits do not set keeps the struct's default.  The drift
    lines are informational: an emitting lane's own KernelLane traits (not the registered ones) that differ on a tracked
    fact."""
    struct = read_traits_struct(graph)
    if struct["problem"] is not None:
        return dict((m, _undecided(struct["problem"])) for m in _TRACKED), [], []
    ctx = {"graph": graph, "struct": struct, "depth": 0, "files": set(struct["files"])}
    candidates = []   # (state | None, why, site)
    units = [_Unit(rel, raw, _blank_literals(code)) for rel, raw, code in texts]
    ctx["units"] = units
    rereg = []
    for unit in units:
        for m in re.finditer(r"\breRegisterLaneTablesAs\s*\(", unit.code):
            close = _close_of(unit.code, m.end() - 1)
            args = _split_top_level(unit.code[m.end():close]) if close > 0 else []
            if len(args) >= 3:
                rereg.append((unit, m.start(), args[2]))
    if rereg:
        for unit, off, arg in rereg:
            fm = re.fullmatch(r"&?\s*((?:\w+\s*::\s*)*)(\w+)", " ".join(arg.split()))
            site = unit.where(off)
            if fm is None:
                candidates.append((None, "the traits argument `%s` of the re-registration at %s is not a function name" % (
                    arg.strip()[:50], site), site))
                continue
            state, why = _call_traits_function(ctx, unit, fm.group(1), fm.group(2), [], {}, off)
            candidates.append((state, why, site))
    registered_init = None   # (file, offset of the `{`) of the registered KernelLane initializer
    if not rereg:
        # v12 (D4): the registered traits come ONLY from the registration chain: registerLaneTables(<engine>, &accessor) ->
        # the KernelLane the accessor returns -> its traits initializer.  No other LaneTableTraits expression of the lane
        # files is read as the lane's traits; a chain the reader cannot follow is UNDECIDABLE with the blocking line.
        state, why, site, registered_init = _registered_lane_traits(ctx, repo, engine, texts, units)
        candidates.append((state, why, site))
    out = {}
    for member in _TRACKED:
        if not candidates:
            out[member] = _undecided("the lane files hold no %s initializer, spirvLaneTableTraits call or re-registration" %
                                     TRAITS_STRUCT)
            continue
        blocked = [(why if state is None else state[member]["why"], site if state is None else state[member]["where"] or site)
                   for state, why, site in candidates if state is None or state[member]["v"] is None]
        if blocked:
            out[member] = _undecided("%s (%s)" % blocked[0])
            continue
        values = set(state[member]["v"] for state, _w, _s in candidates)
        if len(values) > 1:
            out[member] = _undecided("the registrations of the lane files disagree on %s: %s" % (member, ", ".join(
                "%s at %s" % (state[member]["v"], site) for state, _w, site in candidates)))
            continue
        first = candidates[0][0][member]
        out[member] = _decided(values.pop(), [w for w in (first["where"],) if w], "%s = %s (%s)" % (
            member, str(first["v"]).lower(), first["why"]))
    drift = _emitting_traits_drift(ctx, units, lane_types, registered_init, out) if not rereg else []
    return out, sorted(ctx["files"] | set(u.rel for u in units)), drift


# a top-level `static const kernelspec::KernelLane<L> v{...};` statement of an accessor body
_KERNEL_LANE_DECL = re.compile(r"\s*(?:(?:static|const|constexpr|thread_local)\s+)*(?:\w+\s*::\s*)*KernelLane\s*<[^;{}()]*>"
                               r"\s+(\w+)\s*\{")


def _lane_accessor_head(name):
    return re.compile(r"\bKernelLane\s*<[^;{}()]*>\s*&\s*(?:\w+\s*::\s*)*%s\s*\(\s*\)\s*(?:const\b|noexcept\b|\s)*\{" %
                      re.escape(name))


def _initializer_parts(code, open_idx):
    """[(start, end)] of the top-level arguments of the braced initializer whose `{` is at open_idx, or None."""
    close = _close_of(code, open_idx)
    if close < 0:
        return None
    parts, depth, cur = [], 0, open_idx + 1
    for k in range(open_idx + 1, close):
        c = code[k]
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append((cur, k))
            cur = k + 1
    parts.append((cur, close))
    return parts


def _pool_units(ctx):
    """Every unit a lane accessor may be defined in: the engine's lane files, then the graph sources."""
    if "pool" not in ctx:
        pool = list(ctx["units"])
        have = set(u.rel for u in pool)
        graph = ctx["graph"]
        for rel in sorted(graph._sources()):
            if rel not in have:
                pool.append(_graph_unit(graph, rel))
        ctx["pool"] = pool
    return ctx["pool"]


def _find_lane_accessor(ctx, qualifier, name):
    """({"unit", "open", "close"}, None) of the one definition of the lane accessor `name` (a function returning
    `KernelLane<...>&`; a member of the class the qualifier names, found in the class or its bases, else a free function), or
    (None, problem)."""
    graph = ctx["graph"]
    head = _lane_accessor_head(name)
    comps = re.findall(r"\w+", qualifier or "")
    hits, owner = [], None
    if comps:
        found, _touched = graph.classes(comps[-1])
        if len(found) > 1:
            return None, "class %s has %d bodies under %s" % (comps[-1], len(found), GRAPH_DIR)
        owner = found[0] if found else None   # no class of that name: a namespace qualifier, a free function
    if owner is not None:
        chain = _LaneChain(graph, owner)
        for cls in chain.classes:
            unit = _graph_unit(graph, cls["rel"])
            end = _balanced(unit.code, cls["bodyStart"] - 1)
            hits = [(unit, m) for m in head.finditer(unit.code, cls["bodyStart"], end)]
            if hits:
                break
        if not hits and chain.problems:
            return None, "no %s() in class %s or the bases that are read; %s" % (name, owner["name"], "; ".join(chain.problems))
    else:
        word = re.compile(r"\b%s\b" % re.escape(name))
        for unit in _pool_units(ctx):
            if word.search(unit.raw):
                hits.extend((unit, m) for m in head.finditer(unit.code))
    if len(hits) != 1:
        return None, "%d definitions of %s%s() returning a KernelLane under %s" % (
            len(hits), ((comps[-1] + "::") if owner is not None else ""), name, GRAPH_DIR)
    unit, m = hits[0]
    close = _close_of(unit.code, m.end() - 1)
    if close < 0:
        return None, "the accessor %s of %s is not balanced" % (name, unit.rel)
    return {"unit": unit, "open": m.end() - 1, "close": close}, None


def _lane_accessor_traits(ctx, qualifier, name, depth=0):
    """(state | None, why, site, (file, offset) | None) of the traits initializer of the KernelLane the accessor returns:
    the accessor's `static const KernelLane<L> v{exprs, tensors, traits, ...}; ... return v;` (the third initializer), or a
    `return Class::accessor();` / `return accessor();` of another accessor (followed to depth 4).  Anything else is
    UNDECIDABLE with the line that blocks."""
    fn, problem = _find_lane_accessor(ctx, qualifier, name)
    if fn is None:
        return None, problem, name, None
    unit, lo, hi = fn["unit"], fn["open"] + 1, fn["close"]
    ctx["files"].add(unit.rel)
    code = unit.code
    site = unit.where(fn["open"])
    # only the accessor's own top-level statements count: a lambda inside it (`static const auto exprs = [] {... return lane;
    # }();`) has returns and locals of its own
    stmts = _statements(code, lo, hi)
    if stmts is None:
        return None, "a statement of the accessor %s at %s is not understood (an `else if` chain or an unbalanced bracket)" % (
            name, site), site, None
    locals_, returns = [], []
    for st in stmts:
        text = code[st[1]:st[2]]
        rm = re.match(r"\s*return\b([^;]*);", text)
        if rm is not None:
            returns.append(" ".join(rm.group(1).split()))
            continue
        lm = _KERNEL_LANE_DECL.match(text)
        if lm is not None:
            locals_.append((lm.group(1), st[1] + lm.start(), st[1] + lm.end() - 1))
    if locals_:
        if len(locals_) != 1 or not returns or any(r != locals_[0][0] for r in returns):
            return None, "the accessor %s at %s does not return its one static KernelLane local (%d locals, returns: %s)" % (
                name, site, len(locals_), ", ".join(returns) or "none"), site, None
        _var, start, brace = locals_[0]
        parts = _initializer_parts(code, brace)
        where = unit.where(start)
        if parts is None or len(parts) < 3:
            return None, "the KernelLane initializer at %s has no traits argument" % where, where, None
        a, b = parts[2]
        a += len(code[a:b]) - len(code[a:b].lstrip())
        state, why, _end = _parse_traits_expr(ctx, unit, a, b, {}, {})
        return state, why, unit.where(a), (unit.rel, brace)
    follow = set(returns)
    fm = re.fullmatch(r"((?:\w+\s*::\s*)*)(\w+)\s*\(\s*\)", " ".join(next(iter(follow)).split())) if len(follow) == 1 else None
    if fm is None:
        return None, "the accessor %s at %s neither returns a static KernelLane initializer nor another lane accessor " \
                     "(returns: %s)" % (name, site, ", ".join(sorted(follow)) or "none"), site, None
    if depth >= 4:
        return None, "the accessors chain %s at %s is deeper than 4" % (name, site), site, None
    return _lane_accessor_traits(ctx, fm.group(1), fm.group(2), depth + 1)


def _registered_lane_traits(ctx, repo, engine, texts, units):
    """(state | None, why, site, registered initializer key) of the REGISTERED traits of the engine: the registration
    call's accessor followed to its KernelLane (_lane_accessor_traits)."""
    wanted = _engine_key(engine)
    found = _find_registration(texts, wanted)
    if found is None:
        found = _find_registration(_sibling_texts(repo, texts), wanted)
    if found is None:
        why = "no registerLaneTables(kEngine<%s>, ...) call in the lane files or beside them" % engine
        return None, why, engine, None
    rel, raw, _code, m = found
    where = "%s:%d" % (rel, _line_of(raw, m.start()))
    ctx["files"].add(rel)
    qual_name = re.findall(r"\w+", m.group(3))
    state, why, site, key = _lane_accessor_traits(ctx, "::".join(qual_name[:-1]), qual_name[-1])
    if state is None:
        why = "%s (the registration at %s)" % (why, where)
    return state, why, site, key


def _emitting_traits_drift(ctx, units, lane_types, registered_init, registered):
    """[text]: an EMITTING lane's own KernelLane initializer (a lane the lane files instantiate that is not the registered
    one) whose traits differ from the registered traits on a tracked fact.  Informational only: admission reads the
    registered traits, so the registered verdict never moves."""
    out = []
    for unit in units:
        for m in _LANE_REGISTRATION.finditer(unit.code):
            if m.group(1) not in lane_types or registered_init == (unit.rel, m.end() - 1):
                continue
            parts = _initializer_parts(unit.code, m.end() - 1)
            if parts is None or len(parts) < 3:
                continue
            a, b = parts[2]
            state, _why, _end = _parse_traits_expr(ctx, unit, a, b, {}, {})
            if state is None:
                continue
            for member in _TRACKED:
                mine, theirs = registered[member]["value"], state[member]["v"]
                if mine is not None and theirs is not None and mine != theirs:
                    out.append("emitting lane KernelLane<%s> at %s sets %s = %s; the registered traits (%s) set it %s" % (
                        m.group(1), unit.where(m.start()), member, str(theirs).lower(),
                        ",".join(registered[member]["where"]) or "-", str(mine).lower()))
    return out


def _angle_close(code, lt):
    depth = 0
    for i in range(lt, len(code)):
        if code[i] == "<":
            depth += 1
        elif code[i] == ">":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _read_indexed_write_central(graph):
    sources = graph._sources()
    for rel in (IWH_HEADER, IWH_SOURCE, ROW_DISPATCH_TEMPLATES):
        if rel not in sources:
            raise _CentralShape("%s is not among the graph sources" % rel, rel)
    iwh = _graph_unit(graph, IWH_HEADER)
    code = iwh.code
    out = {"files": [IWH_HEADER, IWH_SOURCE, ROW_DISPATCH_TEMPLATES]}
    # 1. HasWholeSpaceCoordinates<Lane>: the member calls its true specialization detects
    heads = list(re.finditer(r"\bstruct\s+HasWholeSpaceCoordinates\s*<\s*Lane\s*,\s*std::void_t\s*<", code))
    if len(heads) != 1:
        raise _CentralShape("HasWholeSpaceCoordinates has %d void_t specializations in %s" % (len(heads), IWH_HEADER),
                            IWH_HEADER)
    lt = code.index("<", heads[0].start())
    end = _angle_close(code, lt)
    out["trait_where"] = iwh.where(heads[0].start())
    if end < 0 or not re.match(r"\s*:\s*(?:std::)?true_type\b", code[end + 1:end + 60]):
        raise _CentralShape("the HasWholeSpaceCoordinates specialization is not `: std::true_type`", out["trait_where"])
    inner = code[lt:end]
    members = []
    for m in re.finditer(r"declval\s*<\s*Lane\s*&\s*>\s*\(\s*\)\s*\.\s*(\w+)\s*\(", inner):
        close = _close_of(inner, m.end() - 1)
        if close < 0:
            raise _CentralShape("a member call of HasWholeSpaceCoordinates is not balanced", out["trait_where"])
        members.append([m.group(1), len(_split_top_level(inner[m.end():close]))])
    if not members:
        raise _CentralShape("HasWholeSpaceCoordinates detects no member call", out["trait_where"])
    out["hook_members"] = members
    # 2. admitFamilyStage(COMPACTION): the hook and the whole-operand selection sit only inside the LaneWholeSpace branch
    heads = list(re.finditer(r"RouteVerdict\s+admitFamilyStage\s*\(\s*FamilyTag\s*<\s*RowProgramKind::COMPACTION\s*>", code))
    if len(heads) != 1:
        raise _CentralShape("admitFamilyStage(FamilyTag<COMPACTION>) is defined %d times in %s" % (len(heads), IWH_HEADER),
                            IWH_HEADER)
    out["admit_where"] = iwh.where(heads[0].start())
    pc = _close_of(code, code.index("(", heads[0].start()))
    bo = code.index("{", pc) if pc > 0 else -1
    bc = _close_of(code, bo) if bo >= 0 else -1
    if bc < 0:
        raise _CentralShape("admitFamilyStage(COMPACTION) has no balanced body", out["admit_where"])
    ws = re.compile(r"if\s+constexpr\s*\(\s*LaneWholeSpace\s*<\s*Lane\s*>\s*::\s*value\s*\)\s*\{").search(code, bo, bc)
    if ws is None:
        raise _CentralShape("admitFamilyStage(COMPACTION) has no `if constexpr (LaneWholeSpace<Lane>::value)` block",
                            out["admit_where"])
    wo = ws.end() - 1
    wc = _close_of(code, wo)
    out["ws_where"] = iwh.where(ws.start())
    inside, outside = code[wo:wc], code[bo:wo] + " " + code[wc:bc]
    hook, selection, admit_sel = (r"HasWholeSpaceCoordinates\s*<\s*Lane\s*>\s*::\s*value", r"\bwholeOperandSelection\s*\(",
                                  r"\badmitWholeOperandSelection\s*\(")
    for needle, what in ((hook, "HasWholeSpaceCoordinates<Lane>::value"), (r"\bwholeSpaceCoordinatesReason\s*\(",
                                                                          "the wholeSpaceCoordinatesReason call"),
                         (selection, "wholeOperandSelection"), (admit_sel, "admitWholeOperandSelection"),
                         (r"\bwholeSpaceReason\s*\(", "wholeSpaceReason")):
        if re.search(needle, inside) is None:
            raise _CentralShape("admitFamilyStage(COMPACTION) holds no %s inside its LaneWholeSpace branch" % what,
                                out["ws_where"])
    for needle, what in ((hook, "HasWholeSpaceCoordinates<Lane>::value"), (selection, "wholeOperandSelection"),
                         (admit_sel, "admitWholeOperandSelection")):
        if re.search(needle, outside) is not None:
            raise _CentralShape("admitFamilyStage(COMPACTION) uses %s outside its LaneWholeSpace branch" % what,
                                out["admit_where"])
    for needle, what in ((r"\badmitUse\s*\(", "admitUse"), (r"\badmitPosition\s*\(", "admitPosition")):
        if re.search(needle, outside) is None:
            raise _CentralShape("admitFamilyStage(COMPACTION) has no %s after its LaneWholeSpace branch" % what,
                                out["admit_where"])
    # 3. wholeOperandSelection reads the dispatch's CompactionProgram and the lane's own tables
    wm = list(re.finditer(r"\bbool\s+wholeOperandSelection\s*\(([^)]*)\)\s*\{", code))
    if len(wm) != 1 or "CompactionProgram" not in wm[0].group(1):
        raise _CentralShape("wholeOperandSelection is not one function taking the CompactionProgram", IWH_HEADER)
    out["operands_where"] = iwh.where(wm[0].start())
    wbody = code[wm[0].end() - 1:_close_of(code, wm[0].end() - 1)]
    if re.search(r"\breturn\s+false\b", wbody) is None or "requireTokens" not in wbody or "program" not in wbody:
        raise _CentralShape("wholeOperandSelection no longer returns false on a dispatch fact or tests the lane's tokens "
                            "through requireTokens", out["operands_where"])
    if re.search(r"\bRouteVerdict\s+admitWholeOperandSelection\s*\(", code) is None:
        raise _CentralShape("admitWholeOperandSelection is not defined in %s" % IWH_HEADER, out["operands_where"])
    # 4. the position form: compactionStageTokens has a SELECT stage
    cpp = _graph_unit(graph, IWH_SOURCE)
    cm = list(re.finditer(r"\bcompactionStageTokens\s*\([^)]*\)\s*\{", cpp.code))
    if len(cm) != 1:
        raise _CentralShape("compactionStageTokens is defined %d times in %s" % (len(cm), IWH_SOURCE), IWH_SOURCE)
    cbody = cpp.code[cm[0].end() - 1:_close_of(cpp.code, cm[0].end() - 1)]
    out["position_where"] = cpp.where(cm[0].start())
    if re.search(r"\bcase\s+CompactionPart::SELECT\b", cbody) is None:
        raise _CentralShape("compactionStageTokens has no `case CompactionPart::SELECT`", out["position_where"])
    # 5. contractExpandsFor takes the call's operands, geometry and requested signatures
    rd = _graph_unit(graph, ROW_DISPATCH_TEMPLATES)
    cm = list(re.finditer(r"\bbool\s+contractExpandsFor\s*\(([^)]*)\)\s*\{", rd.code))
    if len(cm) != 1:
        raise _CentralShape("contractExpandsFor is defined %d times in %s" % (len(cm), ROW_DISPATCH_TEMPLATES),
                            ROW_DISPATCH_TEMPLATES)
    out["contract_where"] = rd.where(cm[0].start())
    for token in ("SlotOperand", "ContractGeometry", "ContractSignature"):
        if token not in cm[0].group(1):
            raise _CentralShape("contractExpandsFor no longer takes a %s (a per-call argument)" % token, out["contract_where"])
    if "emitsContract" not in rd.code[cm[0].end() - 1:_close_of(rd.code, cm[0].end() - 1)]:
        raise _CentralShape("contractExpandsFor no longer asks the lane's tensor table emitsContract", out["contract_where"])
    return out


def read_indexed_write_central(graph):
    """The central whole-space COMPACTION admission and contractExpandsFor, read once per tree: a dict, or {"problem",
    "where"} naming the line whose shape is not the expected one."""
    cached = graph.__dict__.get("_central_cache")
    if cached is None:
        try:
            cached = _read_indexed_write_central(graph)
        except _CentralShape as exc:
            cached = {"problem": exc.reason, "where": exc.where}
        graph.__dict__["_central_cache"] = cached
    return cached


def _hook_cap(chain, central):
    """Whether the lane type declares every member HasWholeSpaceCoordinates detects, each with the arity of the trait's call."""
    if "problem" in central:
        return _undecided(central["problem"])
    wheres, names = [], []
    for name, arity in central["hook_members"]:
        found, mismatch = None, None
        for cls in chain.classes:
            for m in re.finditer(r"\b%s\s*\(" % re.escape(name), cls["members"]):
                close = _close_of(cls["members"], m.end() - 1)
                if close < 0:
                    continue
                params = _split_top_level(cls["members"][m.end():close])
                if sum(1 for p in params if "=" not in p) <= arity <= len(params):
                    found = "%s:%d" % (cls["rel"], _line_of(cls["raw"], cls["bodyStart"] + m.start()))
                    break
                mismatch = "%s declares %s with %d parameters, HasWholeSpaceCoordinates calls it with %d" % (
                    cls["name"], name, len(params), arity)
            if found is not None:
                break
        if found is None:
            return _undecided(mismatch) if mismatch else chain.absence("member function %s" % name)
        wheres.append(found)
        names.append(name)
    return _decided(True, wheres, "declares %s" % " and ".join(names))


def own_call_fact(raw, name, whole_space, contract_mode):
    """The fallback reader's fact for one per-call lane fact (CALL_FACT_NAMES).  The presentation (whole_space) is the
    lane's wholeSpace read from its own source; raw: the read_lane_capabilities result."""
    central = raw.get("central")
    if central is None:
        return _fact("UNDECIDABLE", "capabilities not read")
    if "problem" in central:
        return _fact("UNDECIDABLE", central["problem"], [central["where"]] if central.get("where") else [])
    if name == CONTRACT_EXPANDED_FOR_CALL:
        return _fact("PER_CALL", "decided per dispatch: contractExpandsFor takes the call's operands, geometry and "
                     "requested signatures (%s); this lane's CONTRACT mode is %s" % (central["contract_where"], contract_mode),
                     [central["contract_where"]])
    if name == LANE_WS_COORDS:
        if not whole_space:
            return _fact("ABSENT", "POSITION lane: admitFamilyStage(COMPACTION) consults HasWholeSpaceCoordinates only inside "
                         "`if constexpr (LaneWholeSpace<Lane>::value)` (%s)" % central["ws_where"], [central["ws_where"]])
        hooks = raw.get("wholeSpaceHooks")
        if hooks is None or hooks["value"] is None:
            return _fact("UNDECIDABLE", (hooks or {}).get("reason") or "the whole-space hooks are not read", (hooks or {}).get("where"))
        if not hooks["value"]:
            return _fact("ABSENT", "WHOLE lane without the hook (%s; HasWholeSpaceCoordinates, %s): %s" % (
                hooks["reason"], central["trait_where"], "the coordinate stage is declined"), [central["trait_where"]])
        return _fact("PER_CALL", "WHOLE lane with the hook (%s): admitFamilyStage(COMPACTION) asks it for every coordinate "
                     "stage dispatch (%s)" % (hooks["reason"], central["admit_where"]), hooks["where"])
    if name == COMPACTION_SELECT_OPERANDS:
        if not whole_space:
            return _fact("ABSENT", "POSITION lane: wholeOperandSelection / admitWholeOperandSelection sit inside `if constexpr "
                         "(LaneWholeSpace<Lane>::value)` (%s)" % central["ws_where"], [central["ws_where"]])
        return _fact("PER_CALL", "WHOLE lane: wholeOperandSelection (%s) decides per dispatch from the CompactionProgram and "
                     "the lane's tensor tokens" % central["operands_where"], [central["operands_where"]])
    if name == COMPACTION_SELECT_POSITION:
        if not whole_space:
            return _fact("HOLDS", "POSITION lane: the SELECT stage always runs per position (admitUse / admitPosition after the "
                         "branch, %s; compactionStageTokens, %s)" % (central["admit_where"], central["position_where"]),
                         [central["position_where"]])
        return _fact("PER_CALL", "WHOLE lane: the fall-through taken when wholeOperandSelection is false (%s)" %
                     central["operands_where"], [central["position_where"]])
    return None


def read_lane_capabilities(repo, engine, graph=None):
    """The lane facts behind the LANE conditions of the row-facts format, read from lane source text.

    The lane type is the REGISTERED admission type (registered_lane_types: registerLaneTables followed to its
    type), not an emitting lane.  Each atom has one exact C++ form in that type's own members or its base classes' (the
    bases are read from the graph sources, GraphSources / _LaneChain; a base that cannot be read leaves an absence
    UNDECIDED).  graph: a GraphSources of the tree (one per tree is shared between the engines):
      LANE_INDEX_BRIDGE               `using Value = X; using Index = X;` (same type), or both valueFromIndex( and
                                      indexFromValue( members (LaneIndexBridge<Lane>::available, RowDispatch.h)
      LANE_INPUT_WRITE                `static constexpr bool mutableTensorArguments = true;` or both
                                      storeInputTensor( and loadOutputTensor( members (LaneInputWrite<Lane>)
      LANE_OUTPUT_READ                a loadOutputTensor( member (HasOutputRead<Lane>, KernelTemplates.h)
      LANE_TENSORIZED_CARRIED_REGION  a `TensorizedCarriedRegionProvider` member type (CarriedStageHooks.h)
      LANE_NATIVE_SCAN_REGION         both admitNativeScan( and emitNativeScan( members (ScanStageHooks.h)
      LANE_CHUNKED_FOLD               a parallelChunks( member or `kFoldsChunksInProgram = true`
                                      (LaneHasParallelChunks / LaneFoldsChunksInProgram, KernelTemplates.h)
      fold order                      LaneTableTraits{wholeSpace, LaneFoldOrder::X} and .withFoldOrder(...) text
                                      (LaneTableTraits::foldOrder, default DEVICE_BLOCK; nativeArtifactFoldOrder()
                                      follows the artifact)
    A form that is absent from a lane type whose base classes are not all read, a lane type that is not in the lane
    files, or an ambiguous form gives value None (UNDECIDED), never False.  The result's `expandsOrderedReduce` is the
    lane type's `static constexpr bool kExpandsOrderedReduce` (KernelTemplates.h LaneExpandsOrderedReduce)."""
    texts = _read_lane_text(repo, engine)
    if graph is None:
        graph = GraphSources(repo)
    caps = {}
    names, emitting, registered_at, reason, extra_files = registered_lane_types(repo, engine, texts)
    defs = []
    for name in names:
        for rel, raw, code in texts:
            for m in _CLASS_HEAD.finditer(code):
                if m.group(1) != name:
                    continue
                close = _balanced(code, m.end() - 1)
                if close < 0:
                    continue
                defs.append(_lane_class(name, rel, raw, code, m, close))
    selected = []
    if reason is None:
        for name in names:
            found = [d for d in defs if d["name"] == name]
            if len(found) != 1:
                reason = "the registered lane type %s has %d class bodies in the lane files" % (name, len(found))
                break
            selected.append(found[0])
    per_class = []
    ordered = []
    hooks = []
    chain_files = []
    central = read_indexed_write_central(graph)
    for lane_type in selected:
        caps = {}
        chain = _LaneChain(graph, lane_type)
        name = lane_type["name"]
        where = chain.where
        member = chain.member
        absent = lambda forms, _chain=chain: _chain.absence(forms)

        caps[LANE_INDEX_BRIDGE] = _index_bridge_cap(chain, graph)
        mutable = member(r"static\s+constexpr\s+bool\s+mutableTensorArguments\s*=\s*true\s*;")
        store = member(r"\bstoreInputTensor\s*\(")
        load = member(r"\bloadOutputTensor\s*\(")
        if mutable:
            caps[LANE_INPUT_WRITE] = _decided(True, [where(mutable)], "mutableTensorArguments")
        elif store and load:
            caps[LANE_INPUT_WRITE] = _decided(True, [where(store), where(load)], "storeInputTensor + loadOutputTensor")
        else:
            caps[LANE_INPUT_WRITE] = absent("mutableTensorArguments or storeInputTensor + loadOutputTensor")
        caps[LANE_OUTPUT_READ] = _decided(True, [where(load)], "loadOutputTensor") if load else absent(
            "loadOutputTensor")
        prov = member(r"\bTensorizedCarriedRegionProvider\b")
        caps[LANE_TENSORIZED_CARRIED_REGION] = _decided(True, [where(prov)], "TensorizedCarriedRegionProvider") \
            if prov else absent("TensorizedCarriedRegionProvider")
        admit = member(r"\badmitNativeScan\s*\(")
        emit = member(r"\bemitNativeScan\s*\(")
        caps[LANE_NATIVE_SCAN_REGION] = _decided(True, [where(admit), where(emit)], "admitNativeScan + emitNativeScan") \
            if admit and emit else absent("admitNativeScan + emitNativeScan")
        chunks = member(r"\bparallelChunks\s*\(")
        folds = member(r"\bkFoldsChunksInProgram\s*=\s*true\s*;")
        if chunks or folds:
            caps[LANE_CHUNKED_FOLD] = _decided(True, [where(x) for x in (chunks, folds) if x],
                                               "parallelChunks" if chunks else "kFoldsChunksInProgram")
        else:
            caps[LANE_CHUNKED_FOLD] = absent("parallelChunks or kFoldsChunksInProgram")
        per_class.append((name, caps))
        ordered.append((name, _expands_ordered_reduce_cap(chain)))
        hooks.append((name, _hook_cap(chain, central)))
        chain_files.extend(f for f in chain.files if f not in chain_files)   # the bases and aliases the answers read
    caps = _merge_class_caps(per_class, reason)
    caps["foldOrder"] = _read_fold_order(repo, texts)
    expands_ordered = _merge_one_cap(ordered, reason)
    # v11: the lane's registered LaneTableTraits bool members and the whole-space hooks of the lane type
    trait_caps, trait_files, traits_drift = read_lane_traits(repo, engine, texts, graph, list(names) + list(emitting))
    hook_cap = _merge_one_cap(hooks, reason)
    # A tree without the profile header / SelectCompareIdiom enum (a synthetic one) leaves these two answers
    # unread: the facts then read UNDECIDABLE ("no source answers"), never a guessed value.
    try:
        flush = read_device_flush(repo)
        device_flush = device_flush_fact(flush, engine)
        flush_files = flush["files"]
    except OSError:
        device_flush, flush_files = None, []
    try:
        idioms = dict(read_idioms(repo, texts), laneFiles=len(texts))
    except OSError:
        idioms = None
    # v7: the declared device profiles the MAPPED_CALL members are evaluated on (one read per tree, shared by engines)
    try:
        profiles = read_declared_profiles(repo)
        profile_files = profiles["files"]
    except OSError:
        profiles, profile_files = None, []
    files = list(extra_files)
    central_files = central.get("files", [])
    files.extend(f for f in chain_files + flush_files + profile_files + trait_files + central_files if f not in files)
    return {"laneType": ",".join(n for n, _c in per_class) or (",".join(names) or None),
            "emittingType": ",".join(emitting) or None, "registeredAt": registered_at,
            "files": files, "capabilities": caps, "idioms": idioms, "deviceFlush": device_flush, "profiles": profiles,
            "expandsOrderedReduce": expands_ordered, "traits": trait_caps, "traitsDrift": traits_drift,
            "wholeSpaceHooks": hook_cap, "central": central}


def _merge_one_cap(entries, reason):
    """One capability value over every registered lane type: decided when all of them decide it the same way."""
    if reason is not None or not entries:
        return _undecided(reason or "no lane type")
    vals = set(e["value"] for _n, e in entries)
    if None in vals:
        return _undecided("; ".join("%s: %s" % (n, e["reason"]) for n, e in entries if e["value"] is None))
    if len(vals) > 1:
        return _undecided("lane types disagree: %s" % ", ".join("%s=%s" % (n, e["value"]) for n, e in entries))
    return _decided(vals.pop(), [w for _n, e in entries for w in e["where"]], entries[0][1]["reason"])


def _merge_class_caps(per_class, reason):
    """One value per atom over every registered lane type: decided when all of them decide it the same way."""
    out = {}
    for cond in CAPABILITY_CONDITIONS[:5] + (LANE_CHUNKED_FOLD,):
        if reason is not None or not per_class:
            out[cond] = _undecided(reason or "no lane type")
            continue
        entries = [(n, c[cond]) for n, c in per_class]
        vals = set(e["value"] for _n, e in entries)
        if None in vals:
            out[cond] = _undecided("; ".join("%s: %s" % (n, e["reason"]) for n, e in entries if e["value"] is None))
        elif len(vals) > 1:
            out[cond] = _undecided("lane types disagree: %s" % ", ".join("%s=%s" % (n, e["value"])
                                                                         for n, e in entries))
        else:
            out[cond] = _decided(vals.pop(), [w for _n, e in entries for w in e["where"]], entries[0][1]["reason"])
    return out


SPIRV_TRAITS_FILE = "libnd4j/include/graph/kernelspec/impl/SpirvFlavor.cpp"
_SPIRV_TRAITS_CALL = re.compile(r"\bspirvLaneTableTraits\s*\(")
_SPIRV_TRAITS_DEF = re.compile(r"\bLaneTableTraits\s+spirvLaneTableTraits\s*\(")


def _spirv_fold_order(repo):
    """The fold order of the shared SPIR-V lane traits function (SpirvFlavor.cpp spirvLaneTableTraits)."""
    with open(os.path.join(repo, SPIRV_TRAITS_FILE), "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    code = cs.strip_comments(raw)
    fn = _SPIRV_TRAITS_DEF.search(code)
    if fn is None:
        return _undecided("%s has no spirvLaneTableTraits definition" % SPIRV_TRAITS_FILE)
    open_idx = code.find("{", fn.end())
    close = _balanced(code, open_idx) if open_idx >= 0 else -1
    if close < 0:
        return _undecided("%s: spirvLaneTableTraits body not balanced" % SPIRV_TRAITS_FILE)
    body = code[open_idx:close + 1]
    inits = list(_TRAITS_INIT.finditer(body))
    if len(inits) != 1 or re.search(r"\bfoldOrder\s*=|\.withFoldOrder\s*\(", body):
        return _undecided("%s: spirvLaneTableTraits does not hold one plain LaneTableTraits initializer" %
                          SPIRV_TRAITS_FILE)
    lit = _FOLD_LITERAL.search(body[inits[0].end() - 1:])
    if lit is None:
        return _undecided("%s: the LaneTableTraits initializer names no LaneFoldOrder" % SPIRV_TRAITS_FILE)
    return _decided(lit.group(1), ["%s:%d" % (SPIRV_TRAITS_FILE, _line_of(raw, open_idx + inits[0].start()))])


def _read_fold_order(repo, texts):
    """foldOrder of the lane's LaneTableTraits registration: HOST_CHUNKS, DEVICE_BLOCK or ARTIFACT (the artifact's
    own nativeArtifactFoldOrder()); None when the lane files hold no LaneTableTraits initializer or disagree."""
    found = []
    for rel, raw, code in texts:
        for m in _TRAITS_INIT.finditer(code):
            close = _balanced(code, m.end() - 1)
            if close < 0:
                continue
            init = code[m.end() - 1:close + 1]
            lit = _FOLD_LITERAL.search(init)
            if lit:
                value = lit.group(1)
            elif _ARTIFACT_FOLD.search(init):
                value = "ARTIFACT"
            else:
                value = "DEVICE_BLOCK"
            end = code.find(";", close)
            chain = _WITH_FOLD.search(code[close + 1:end if end >= 0 else len(code)])
            if chain:
                value = "ARTIFACT" if chain.group(1) else chain.group(2)
            found.append((value, "%s:%d" % (rel, _line_of(raw, m.start()))))
    values = set(v for v, _w in found)
    if not found and any(_SPIRV_TRAITS_CALL.search(code) for _rel, _raw, code in texts):
        return _spirv_fold_order(repo)
    if not found:
        return _undecided("the lane files hold no LaneTableTraits initializer")
    if len(values) > 1:
        return _undecided("LaneTableTraits initializers disagree: %s" % ", ".join("%s at %s" % fw for fw in found))
    value = values.pop()
    out = _decided(value, [w for _v, w in found])
    if value == "ARTIFACT":
        # v16 (T2): the artifact's own order is the value of nativeArtifactFoldOrder() in each chip's native artifact,
        # read from the function's condition and the chip build files (coverage_source.read_artifact_fold); a reader that
        # cannot decide it states why, never the old `cuda:DEVICE_BLOCK other:HOST_CHUNKS` guess
        try:
            out["artifact"] = cs.read_artifact_fold(repo)
        except (cs._Undecidable, cs.LocatorError) as exc:
            out["artifact"] = {"error": getattr(exc, "why", None) or str(exc)}
    return out


_MAP_IDIOM = re.compile(r"\bmapIdiom\s*\(\s*(?:\w+::)*SelectCompareIdiom::(\w+)\s*,")
_IF_HEAD = re.compile(r"\bif\s*\(([^{};]*)\)\s*$")
_CALL_NAME = re.compile(r"\b(\w+)\s*\(\s*\)")
_IDIOM_ENUM = re.compile(r"\benum\s+class\s+SelectCompareIdiom\s*\{([^}]*)\}")


def _enclosing_if(code, offset):
    """The condition text of the innermost `if (<cond>) {` block that encloses `offset`, or None when no if block
    does (function, lambda and namespace bodies are walked past)."""
    depth = 0
    i = offset - 1
    while i >= 0:
        ch = code[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth > 0:
                depth -= 1
            else:
                m = _IF_HEAD.search(code[max(0, i - 600):i].rstrip())
                if m:
                    return m.group(1).strip()
        i -= 1
    return None


def read_idioms(repo, texts):
    """{X: {"value": True | None, "where": [...], "reason": str}} of every `.mapIdiom(kernelspec::
    SelectCompareIdiom::X, ...)` call of a lane's files (comments stripped), and the SelectCompareIdiom enumerators
    (KernelExpr.h).  A call inside `if (<probe>())` is a run-time probe: value None (UNDECIDABLE), the probe named
    with the file:line of its `bool <probe>()` definition; an unconditional call is True.  An enumerator no call
    names is False (the lane's table never maps it)."""
    with open(os.path.join(repo, KERNEL_EXPR_ENUM), "r", encoding="utf-8", errors="replace") as f:
        enum_code = cs.strip_comments(f.read())
    em = _IDIOM_ENUM.search(enum_code)
    if em is None:
        raise JoinError("%s has no `enum class SelectCompareIdiom {...}`" % KERNEL_EXPR_ENUM)
    enumerators = [x.strip() for x in em.group(1).split(",") if x.strip() and x.strip() != "NONE"]
    found = {}
    for rel, raw, code in texts:
        for m in _MAP_IDIOM.finditer(code):
            where = "%s:%d" % (rel, _line_of(raw, m.start()))
            cond = _enclosing_if(code, m.start())
            if cond is None:
                entry = {"value": True, "where": [where], "reason": ".mapIdiom registration, unconditional"}
            else:
                calls = _CALL_NAME.findall(cond)
                probe = calls[-1] if calls else cond
                defined = ""
                for r2, w2, c2 in texts:
                    pm = re.search(r"\bbool\s+%s\s*\(" % re.escape(probe), c2)
                    if pm:
                        defined = " (%s:%d)" % (r2, _line_of(w2, pm.start()))
                        break
                entry = {"value": None, "where": [where],
                         "reason": ".mapIdiom registered only when the run-time probe %s()%s passes at %s: "
                                   "evaluated both ways" % (probe, defined, where)}
            prior = found.get(m.group(1))
            if prior is None or (prior["value"] is None and entry["value"] is True):
                found[m.group(1)] = entry
            elif prior is not None and prior["value"] == entry["value"]:
                prior["where"].extend(entry["where"])
    return {"enumerators": enumerators, "found": found}


_CTRL_WORDS = {"if": "if", "while": "loop", "for": "loop", "switch": "switch", "catch": "catch"}
_GUARD_KINDS = ("if", "else", "switch", "loop", "catch", "lambda")
_FN_QUALIFIER = re.compile(r"\s(?:const|noexcept|override|final|mutable|volatile)$")
_WORD_BEFORE = re.compile(r"[A-Za-z_]\w*$")
_ELSE_BEFORE = re.compile(r"(?:^|\W)else$")
_WORD_AT = re.compile(r"[A-Za-z_]\w*")
_CONTAINER_HEAD = re.compile(r"\b(?:namespace|class|struct|union|enum)\b|\bextern\s*\"")
_PP_DIRECTIVE = re.compile(r"#\s*(\w+)\s*(.*)")


class _Block(object):
    """One `{ ... }` of a control_context walk: kind is function | lambda | if | else | switch | loop | catch | try |
    container | init | block; start / end are code offsets (end None while open)."""

    def __init__(self, kind, head, start):
        self.kind = kind
        self.head = head
        self.start = start
        self.end = None


def _match_open_paren(code, close_idx):
    """Offset of the `(` that closes at code[close_idx] == ')', or -1."""
    depth = 0
    i = close_idx
    while i >= 0:
        ch = code[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return i
        i -= 1
    return -1


def _classify_open_brace(code, idx):
    """(kind, head text) of the `{` at code[idx]: the text before it decides.  `<word> (...)` with word if / while /
    for / switch / catch is that control block, any other `<name> (...)` (with optional trailing const / noexcept /
    override / final) a function, `]` or `] (...)` a lambda, `else` / `do` / `try` themselves, a `namespace` /
    `class` / `struct` / `union` / `enum` / `extern "C"` statement a container, an empty head a plain block,
    anything else (`= {`, `, {`, `Type name {`) an initializer list."""
    e = idx
    while e > 0 and code[e - 1].isspace():
        e -= 1
    while True:
        m = _FN_QUALIFIER.search(code, max(0, e - 14), e)
        if m is None:
            break
        e = m.start()
        while e > 0 and code[e - 1].isspace():
            e -= 1
    if e == 0:
        return "block", ""
    last = code[e - 1]
    if last == ")":
        o = _match_open_paren(code, e - 1)
        if o >= 0:
            k = o
            while k > 0 and code[k - 1].isspace():
                k -= 1
            if k > 0 and code[k - 1] == "]":
                return "lambda", "lambda"
            w = _WORD_BEFORE.search(code, max(0, k - 64), k)
            word = w.group(0) if w else ""
            return _CTRL_WORDS.get(word, "function"), " ".join(code[(w.start() if w else o):e].split())
    elif last == "]":
        return "lambda", "lambda"
    else:
        w = _WORD_BEFORE.search(code, max(0, e - 64), e)
        if w is not None and w.group(0) in ("else", "do", "try"):
            return {"else": "else", "do": "loop", "try": "try"}[w.group(0)], w.group(0)
    b = max(code.rfind(";", 0, e), code.rfind("{", 0, e), code.rfind("}", 0, e)) + 1
    if _CONTAINER_HEAD.search(code, b, e):
        return "container", ""
    if last in ";{}:" or not code[b:e].strip():
        return "block", ""
    return "init", ""


def _braceless_guard(code, i):
    """The text of the `if (...)` / `while (...)` / `for (...)` / `else` that directly governs the braceless statement
    starting at code[i], else None."""
    e = i
    while e > 0 and code[e - 1].isspace():
        e -= 1
    if e == 0:
        return None
    if code[e - 1] == ")":
        o = _match_open_paren(code, e - 1)
        if o >= 0:
            k = o
            while k > 0 and code[k - 1].isspace():
                k -= 1
            w = _WORD_BEFORE.search(code, max(0, k - 16), k)
            if w is not None and w.group(0) in ("if", "while", "for"):
                return " ".join(code[w.start():e].split())
        return None
    if _ELSE_BEFORE.search(code, max(0, e - 5), e):
        return "else"
    return None


def _pp_text(rec):
    return rec["text"] if rec["branch"] is None else "%s (branch of %s)" % (rec["branch"], rec["text"])


def control_context(code, raw, offset):
    """The conditions that make the statement at `code[offset]` not run unconditionally in its function.  `code` is
    comment-stripped C++ (offsets equal those of `raw`).  Returns a list of (kind, text, first line, last line or
    None): ("pp", "#if defined(X)") for every open preprocessor conditional region inside the function body (#if /
    #ifdef / #ifndef, or the branch after #elif / #else); ("build", ...) for a region opened before the function's
    brace (it encloses the whole function: informational, not a condition of the statement); ("block", head) for every enclosing if / else / switch / loop / catch / lambda
    block between the function body and the statement; ("early-return", head) for a `return` / `throw` before the
    statement that is itself conditional (inside a closed conditional block or preprocessor region of the same
    function body, or directly governed by a braceless `if` / `else`) -- the statement is then reached only when
    that branch was not taken; ("scope", ...) when no function body encloses the statement.  An empty list means
    the statement is a top-level statement of its function.  The function body is found by braces with
    string / character literals skipped and preprocessor lines treated as directives, not code."""
    stack = []
    pps = []
    events = []
    n = min(offset, len(code))
    i = 0
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "#" and not code[code.rfind("\n", 0, i) + 1:i].strip():
            j = i
            while True:
                nl = code.find("\n", j)
                if nl < 0:
                    nl = len(code)
                    break
                # the RAW text decides whether the line continues: line splicing precedes comment removal, and `code` has
                # blanked a backslash that sits inside a block comment spanning the lines of a #define
                if raw[nl - 1] == "\\":
                    j = nl + 1
                    continue
                break
            m = _PP_DIRECTIVE.match(" ".join(code[i:nl].replace("\\\n", " ").split()))
            if m is not None:
                name, rest = m.group(1), m.group(2).strip()
                text = "#%s%s" % (name, (" " + rest) if rest else "")
                if name in ("if", "ifdef", "ifndef"):
                    pps.append({"text": text, "branch": None, "start": i, "end": None})
                elif name in ("elif", "elifdef", "elifndef", "else") and pps:
                    pps[-1]["branch"] = text
                elif name == "endif" and pps:
                    pps.pop()["end"] = i
            i = nl
            continue
        if ch == "_" or ch.isalpha():
            m = _WORD_AT.match(code, i)
            if m.group(0) in ("return", "throw"):
                events.append((i, list(stack), [dict(r) for r in pps], _braceless_guard(code, i)))
            i = m.end()
            continue
        if ch == "{":
            kind, head = _classify_open_brace(code, i)
            stack.append(_Block(kind, head, i))
        elif ch == "}" and stack:
            stack.pop().end = i
        i += 1
    fi = -1
    for k in range(len(stack) - 1, -1, -1):
        if stack[k].kind == "function":
            fi = k
            break
    if fi < 0:
        return [("pp", _pp_text(r), _line_of(raw, r["start"]), None) for r in pps] + [
            ("scope", "not inside a function body", None, None)]
    func = stack[fi]
    # a preprocessor region opened before the function body's brace encloses the whole function (a build
    # guard such as `#if HAVE_MLX`): it decides whether the function exists, not whether the statement runs in it
    guards = [("build" if r["start"] < func.start else "pp", _pp_text(r), _line_of(raw, r["start"]), None)
              for r in pps]
    for b in stack[fi + 1:]:
        if b.kind in _GUARD_KINDS:
            guards.append(("block", b.head, _line_of(raw, b.start), None))
    open_blocks = set(id(b) for b in stack)
    open_pps = set(r["start"] for r in pps)
    seen = set()
    for pos, snap, ppsnap, braceless in events:
        idx = [k for k, b in enumerate(snap) if b is func]
        if not idx:
            continue
        inner = snap[idx[0] + 1:]
        if any(b.kind in ("lambda", "function") for b in inner):
            continue
        found = None
        for b in inner:
            if b.kind in _GUARD_KINDS and id(b) not in open_blocks and b.end is not None:
                found = ("early-return", b.head, _line_of(raw, b.start), _line_of(raw, b.end))
                break
        if found is None:
            for r in ppsnap:
                if r["start"] > func.start and r["start"] not in open_pps:
                    found = ("early-return", _pp_text(r), _line_of(raw, r["start"]), None)
                    break
        if found is None and braceless is not None:
            found = ("early-return", braceless, _line_of(raw, pos), None)
        if found is not None and found[:3] not in seen:
            seen.add(found[:3])
            guards.append(found)
    return guards


def guard_text(rel, guards):
    """The human text of control_context's guards: `early return in `if (...)` (rel:95-101); `#if defined(X)`
    (rel:102)`."""
    parts = []
    for kind, text, first, last in guards:
        if first is None:
            where = rel
        elif last is None or last == first:
            where = "%s:%d" % (rel, first)
        else:
            where = "%s:%d-%d" % (rel, first, last)
        if kind == "early-return":
            parts.append("early return in `%s` (%s)" % (text, where))
        elif kind == "block":
            parts.append("inside `%s` (%s)" % (text, where))
        elif kind == "pp":
            parts.append("`%s` (%s)" % (text, where))
        elif kind == "build":
            parts.append("build guard `%s` encloses the whole function (%s)" % (text, where))
        else:
            parts.append("%s (%s)" % (text, where))
    return "; ".join(parts)


_PROFILE_ENGINE = re.compile(r"\.engine\s*=\s*(?:\w+::)*kEngine(\w+)\s*;")
_FLOAT_ENV_ASSIGN = re.compile(r"\bfloatEnvironment\s*\.\s*(comparisonsPreserveSubnormals|preservesInfNan)\s*=(?!=)"
                               r"\s*([^;]+);")
_FLUSH_FILES = []
_FLUSH_CACHE = {}


def _source_code(sources, rel):
    """The comment-stripped code of `sources[rel]` ([raw, code | None]), stripped on first use."""
    if sources[rel][1] is None:
        sources[rel][1] = cs.strip_comments(sources[rel][0])
    return sources[rel][1]


def _function_block_around(code, offset):
    """The innermost function block (_function_blocks) whose body encloses code[offset], None when there is none."""
    best = None
    for block in _function_blocks(code):
        if block["start"] < offset < block["end"] and (best is None or block["start"] > best["start"]):
            best = block
    return best


def _profile_params(head):
    """[(index, name)] of the mutable `DeviceProfile&` / `DeviceProfile*` parameters of a function head `name(params)`."""
    hm = re.match(r"[\w:~]+\s*\((.*)\)\s*(?:const)?$", head, re.S)
    return [(k, name) for k, (typ, name, _default) in enumerate(_parse_params(hm.group(1)) if hm else [])
            if "DeviceProfile" in typ and ("&" in typ or "*" in typ) and not re.search(r"\bconst\b", typ)]


def _flush_fact_engines(rel, hit, sources):
    """[(engine key, control context of the call, file of the call)] of the profiles the device-fact function that holds the
    `floatEnvironment.<property> = ..;` write `hit` (a match on the code of `rel`) is applied to.  The function takes the
    profile as a mutable `DeviceProfile&` / `*` parameter and the write goes through it; the profiles are those of the calls
    `f(<profile>, ..)` under libnd4j/include/graph whose calling function sets `<profile>.engine = kernelspec::kEngine<X>;`
    before the call (_fact_function_engines).  A write that is not in such a function, or that no builder applies, is an
    error: its engine is never guessed."""
    raw, code = sources[rel][0], _source_code(sources, rel)
    where = "%s:%d" % (rel, _line_of(raw, hit.start()))
    fn = _function_block_around(code, hit.start())
    recv =re.search(r"(\w+)\s*(?:\.|->)\s*$", code[max(0, hit.start() - 80):hit.start()])
    idx = [k for k, n in _profile_params(fn["head"]) if recv is not None and n == recv.group(1)] if fn is not None else []
    if not idx:
        raise JoinError("%s assigns floatEnvironment.%s before any `.engine = kernelspec::kEngine<X>;`, and not through the "
                        "`DeviceProfile&` parameter of a function" % (where, hit.group(1)))
    applied = _fact_function_engines(fn["name"], idx[0], sources, 0, ())
    if not applied:
        raise JoinError("%s assigns floatEnvironment.%s in %s(), which no profile builder applies: no call `%s(<profile>, ..)` "
                        "follows a `<profile>.engine = kernelspec::kEngine<X>;` in its function" % (
                            where, hit.group(1), fn["name"], fn["name"]))
    return applied


def _fact_function_engines(fname, idx, sources, depth, seen):
    """[(engine key, control context, file)] of the calls `fname(.., <profile>, ..)` (the profile at argument `idx`) of the
    graph sources: a caller that sets `<profile>.engine = kernelspec::kEngine<X>;` before the call names the engine; a caller
    that only fills the profile it was handed (a `DeviceProfile&` parameter of its own) is applied in turn, at most four
    functions deep."""
    out = []
    call = re.compile(r"(?<![\w.>])(?:\w+::)*%s\s*\(" % re.escape(fname))
    for rel in sorted(sources):
        raw = sources[rel][0]
        if fname not in raw:
            continue
        code = _source_code(sources, rel)
        for m in call.finditer(code):
            try:
                close = _paren_close(code, m.end() - 1)
            except JoinError:
                continue
            k = _skip_ws(code, close + 1, len(code))
            if k >= len(code) or code[k] != ";":
                continue            # a definition or a declaration, not a call statement
            args = _split_top(code[m.end():close])
            var = _strip_ref(args[idx]) if idx < len(args) else ""
            if not re.match(r"^[A-Za-z_]\w*$", var):
                continue
            caller = _function_block_around(code, m.start())
            if caller is None:
                continue
            own = list(re.compile(r"\b%s\s*\.\s*engine\s*=\s*(?:\w+::)*kEngine(\w+)\s*;" % re.escape(var)).finditer(
                code, caller["start"], m.start()))
            if own:
                out.append((_engine_key(own[-1].group(1)), control_context(code, raw, m.start()), rel))
                continue
            handed = [i for i, n in _profile_params(caller["head"]) if n == var]
            if handed and depth < 4 and (caller["name"], handed[0]) not in seen:
                out.extend(_fact_function_engines(caller["name"], handed[0], sources, depth + 1,
                                                  seen + ((fname, idx),)))
    return out


def read_device_flush(repo):
    """{engine key: {"verdict": HOLDS | ABSENT | PER_DEVICE, "detail", "where"}} of activeDeviceComparisonsFlush()
    (kernelspec/impl/DeviceProfile.cpp:230) = !comparisonsPreserveSubnormals || !preservesInfNan of the engine's
    admission device, read from the profiles in libnd4j/include/graph: every `floatEnvironment.<property> = <expr>;`
    belongs to the engine of the nearest preceding `.engine = kernelspec::kEngine<X>;` of its file.  A literal false
    that is the property's only assignment AND provably unconditional (a top-level statement of its function:
    control_context finds no enclosing #if region, no if / else / switch / loop block, no earlier conditional
    return) holds the flush; an expression decided at run time (a device query), or any assignment control_context
    guards, makes it PER_DEVICE with the guard named in the detail; no assignment leaves the FloatEnvironment
    default (DeviceProfile.h).  The second key "defaults" is the default of each property.  An assignment before
    any `.engine =` is an error."""
    if repo in _FLUSH_CACHE:
        return _FLUSH_CACHE[repo]
    with open(os.path.join(repo, DEVICE_PROFILE_HEADER), "r", encoding="utf-8", errors="replace") as f:
        header_raw = f.read()
    members = read_header_members(header_raw, structs=("FloatEnvironment",))
    defaults = {}
    for prop in ("comparisonsPreserveSubnormals", "preservesInfNan"):
        spec = members.get("floatEnvironment." + prop)
        if spec is None or spec["kind"] != "bool" or not spec["explicit"]:
            raise JoinError("%s has no `bool %s = true|false;` default in `struct FloatEnvironment`" % (
                DEVICE_PROFILE_HEADER, prop))
        defaults[prop] = (spec["default"], spec["where"])
    files = [DEVICE_PROFILE_HEADER]
    per_engine = {}
    sources = {}        # {rel: [raw, comment-stripped code | None]} of every source file under libnd4j/include/graph
    pending = []        # the writes that precede every `.engine =` of their file: (rel, hit, control context)
    base = os.path.join(repo, GRAPH_DIR)
    for root, _dirs, names in os.walk(base):
        for name in sorted(names):
            if not name.endswith(_REGISTRATION_SUFFIXES):
                continue
            path = os.path.join(root, name)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            rel = os.path.relpath(path, repo).replace(os.sep, "/")
            sources[rel] = [raw, None]
            if "floatEnvironment" not in raw:
                continue
            code = cs.strip_comments(raw)
            sources[rel][1] = code
            hits = list(_FLOAT_ENV_ASSIGN.finditer(code))
            if not hits:
                continue
            files.append(rel)
            engines = list(_PROFILE_ENGINE.finditer(code))
            for h in hits:
                owner = None
                for e in engines:
                    if e.start() < h.start():
                        owner = e
                found = control_context(code, raw, h.start())
                if owner is None:
                    pending.append((rel, h, found))
                    continue
                expr = h.group(2).strip()
                per_engine.setdefault(_engine_key(owner.group(1)), {}).setdefault(h.group(1), []).append(
                    ({"true": True, "false": False}.get(expr), expr, "%s:%d" % (rel, _line_of(raw, h.start())),
                     guard_text(rel, found) if any(g[0] != "build" for g in found) else "", guard_text(rel, found)))
    for rel, h, found in pending:
        # a write inside a device-fact function (kernelspec::applyMlxDeviceFacts: `<param>.floatEnvironment.x = ..` in a
        # function that never sets `.engine`) belongs to the engines of the profiles the function is applied to, under
        # the guards of the call as well as its own
        expr = h.group(2).strip()
        where = "%s:%d" % (rel, _line_of(sources[rel][0], h.start()))
        for key, call_found, call_rel in _flush_fact_engines(rel, h, sources):
            inner = guard_text(rel, found) if any(g[0] != "build" for g in found) else ""
            outer = guard_text(call_rel, call_found) if any(g[0] != "build" for g in call_found) else ""
            entry = ({"true": True, "false": False}.get(expr), expr, where, "; ".join(x for x in (inner, outer) if x),
                     "; ".join(x for x in (guard_text(rel, found), guard_text(call_rel, call_found)) if x))
            slot = per_engine.setdefault(key, {}).setdefault(h.group(1), [])
            if entry not in slot:
                slot.append(entry)
            if call_rel not in files:
                files.append(call_rel)
    out = {}
    for key, props in per_engine.items():
        definite = []
        runtime = []
        where = []
        builds = []
        for prop, assigns in sorted(props.items()):
            where.extend(a[2] for a in assigns)
            builds.extend(a[4] for a in assigns if a[4] and not a[3])
            guarded = [a for a in assigns if a[3]]
            if len(assigns) == 1 and assigns[0][0] is False and not guarded:
                definite.append("%s = false (%s)" % (prop, assigns[0][2]))
            elif guarded or any(a[0] is None or (a[0] is False) for a in assigns):
                runtime.append("%s = %s (%s)%s" % (prop, " | ".join(a[1] for a in assigns), assigns[0][2],
                                                   "; conditional, not provably unconditional: " + "; ".join(
                                                       sorted(set(a[3] for a in guarded))) if guarded else ""))
        defaults_false = [p for p in ("comparisonsPreserveSubnormals", "preservesInfNan")
                          if p not in props and not defaults[p][0]]
        if definite or defaults_false:
            out[key] = {"verdict": "HOLDS", "where": where, "buildGuards": sorted(set(builds)),
                        "detail": "; ".join(definite + ["%s defaults to false (%s)" % (p, defaults[p][1])
                                                        for p in defaults_false])}
        elif runtime:
            out[key] = {"verdict": "PER_DEVICE", "where": where,
                        "detail": "set per device at run time: " + "; ".join(runtime)}
        else:
            out[key] = {"verdict": "ABSENT", "where": where, "detail": "the profile keeps both properties true"}
    result = {"engines": out, "defaults": dict((p, v[0]) for p, v in defaults.items()),
              "defaultsWhere": dict((p, v[1]) for p, v in defaults.items()), "files": sorted(set(files))}
    _FLUSH_FILES[:] = result["files"]
    _FLUSH_CACHE[repo] = result
    return result


def device_flush_fact(flush, engine):
    """The DEVICE_COMPARISONS_FLUSH fact of one engine from read_device_flush: an engine none of the profiles name
    keeps the defaults (ABSENT when both default true)."""
    hit = flush["engines"].get(_engine_key(engine))
    if hit is not None:
        return {"verdict": hit["verdict"], "detail": hit["detail"], "where": hit["where"]}
    if all(flush["defaults"].values()):
        return {"verdict": "ABSENT", "where": [flush["defaultsWhere"][p] for p in sorted(flush["defaultsWhere"])],
                "detail": "no profile of the engine sets either property; the defaults are true (%s)" % ", ".join(
                    flush["defaultsWhere"][p] for p in sorted(flush["defaultsWhere"]))}
    return {"verdict": "HOLDS", "where": [flush["defaultsWhere"][p] for p in sorted(flush["defaultsWhere"])],
            "detail": "no profile of the engine sets the properties; a default is false"}


# ---------------------------------------------------------------------------
# declared device profiles (v7): what DeviceProfile::hasApi / has() read, per engine
# ---------------------------------------------------------------------------
PROFILE_CPP = "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp"
_PROFILE_CACHE = {}
_DECL_PROFILE = re.compile(r"\b(?:kernelspec::)?DeviceProfile\s+(\w+)\s*(?:=\s*([^;]+))?;")
_FIELD_ASSIGN = re.compile(r"\b(\w+)(?:\s*\[\s*(\d+)\s*\])?\s*\.\s*(\w+)\s*=(?!=)\s*([^;]+);")
_APIS_ASSIGN = re.compile(r"\b(\w+)\s*\.\s*apis\s*=(?!=)\s*([^;]+);")
_API_PAIR = re.compile(r"\{\s*(\"[^\"]+\"|\w+)\s*,\s*(\w+)\s*\}")

# v14: every statement that changes a list member of a DeviceProfile (every `std::vector<..>` member of DeviceProfile.h:
# storageTypes, computeTypes, matrixUnitTypes, atomicTypes, quantizedFormats, apis).  _ProfileReader.scan_list_refs files each
# reference to such a member of the profile being read as ONE of: an assignment (`= value`: write_field / assign_apis own it), a
# method statement this reader executes (_LIST_EXECUTED), a read, or a form it does not execute -- the member is then UNDECIDABLE
# on that path (unexecuted_list_use) and the statement's file:line is kept, so no statement that changes a list is skipped
# without a trace.  Before v14 only `clear` / `push_back` / `emplace_back` were read and every other form (the `insert(end(),
# {..})` of VulkanDeviceContext.cpp's vulkanDeviceProfile) was silently dropped.
_LIST_EXECUTED = frozenset(("clear", "push_back", "emplace_back", "insert", "emplace", "assign"))
_LIST_NOOP = frozenset(("reserve", "shrink_to_fit"))    # capacity only: the elements are what they were
_LIST_READS = frozenset(("empty", "size", "capacity", "max_size", "cbegin", "cend", "crbegin", "crend", "get_allocator"))
_LIST_ELEMENTS = frozenset(("front", "back", "at"))     # a read unless the element reference is assigned through or bound
_LIST_ITERATORS = frozenset(("begin", "end", "rbegin", "rend"))
# the algorithms whose list arguments are only read; every other call that is handed a list may change it unless the tree's own
# declaration of the callee says its parameter is by value or `const`
_READ_ONLY_CALLS = frozenset(("find", "find_if", "find_if_not", "count", "count_if", "any_of", "all_of", "none_of", "accumulate",
                              "equal", "binary_search", "distance", "min_element", "max_element", "includes", "lower_bound",
                              "upper_bound", "is_sorted", "size", "empty", "to_string"))
_ITERATOR_CALLS = frozenset(("begin", "end", "cbegin", "cend", "rbegin", "rend"))
_ASSIGN_OP = re.compile(r"(?:=(?!=)|(?:<<|>>)=|[-+*/%|&^]=)")
_ASSIGN_AFTER = re.compile(r"\s*(?:=(?!=)|(?:<<|>>)=|[-+*/%|&^]=|\+\+|--)")
_NOT_CALLS = frozenset(("if", "for", "while", "switch", "return", "sizeof", "catch", "throw", "else", "do", "case"))
C_LIST_UNEXECUTED = "LIST_MUTATION_UNEXECUTED"
_EVERY_LIST_MEMBER = "<every list member>"
# a reference / pointer bound to a whole profile (`DeviceProfile& other = profile;`, `auto* p = &profile;`): a name the profile goes by
# from then on.  A callee's body is interpreted with that name an alias of the profile (run_simple); in the statements a function
# builds a profile with, a statement through it is not followed, so the binding makes every list member UNDECIDABLE (alias_bound)
_PROFILE_ALIAS = re.compile(r"(?<![\w:])((?:const\s+)?(?:(?:\w+::)*DeviceProfile|auto))\s*([&*]{1,2})\s*(\w+)\s*=\s*(&?)\s*(\w+)\s*;")
_PROFILE_ALIAS_BIND = re.compile(r"^((?:const\s+)?(?:(?:\w+::)*DeviceProfile|auto))\s*[&*]{1,2}\s*(\w+)\s*=\s*&?\s*(\w+)$")


def _bracket_close(code, open_idx):
    """Offset of the `]` closing the `[` at code[open_idx] (literals skipped), -1 when it never closes."""
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _code_before(code, lo, o):
    """code[lo:o] without trailing whitespace and without the preprocessor lines (`#if X`, `#endif`) that end it: what a
    statement at code[o] follows."""
    end = o
    while True:
        while end > lo and code[end - 1].isspace():
            end -= 1
        ls = max(code.rfind("\n", lo, end) + 1, lo)
        if end > lo and code[ls:end].lstrip().startswith("#"):
            end = ls
            continue
        return code[lo:end]


def _statement_start(code, lo, o):
    """True when the reference at code[o] starts a statement of code[lo:]: it follows a `;`, `{` or `}`, opens the range, is
    the body of a braceless `if` / `else` / loop, or follows a `case` / `default` label."""
    before = _code_before(code, lo, o)
    if not before or before[-1] in ";{}":
        return True
    if _braceless_guard(code, o) is not None:
        return True
    return re.search(r"(?:\bcase\b[^;{}]*|\bdefault\s*):$", before) is not None


def _statement_text_start(code, lo, o):
    """Offset of the first token of the statement of code[lo:] that holds code[o]: after the last `;`, `{` or `}` before it, past
    any `case X:` / `default:` label and any braceless `if (..)` / `else` / `while (..)` / `for (..)` head that governs it."""
    a = max(max(code.rfind(";", lo, o), code.rfind("{", lo, o), code.rfind("}", lo, o)) + 1, lo)
    while True:
        a = _skip_ws(code, a, o)
        while a < o and code[a] == "#":                                  # a preprocessor line is no part of the statement
            a = _skip_ws(code, _skip_directive(code, a), o)
        m = re.compile(r"(?:case\b[^;{}:]*|default\s*):(?!:)").match(code, a, o)
        if m is not None:
            a = m.end()
            continue
        m = re.compile(r"(?:else\s+)?(?:if|while|for)\s*\(").match(code, a, o)
        if m is not None:
            try:
                close = _paren_close(code, m.end() - 1)
            except JoinError:
                return a
            if close >= o:      # the reference is in the head itself: the head is the statement
                return a
            a = close + 1
            continue
        m = re.compile(r"else\b").match(code, a, o)
        if m is not None:
            a = m.end()
            continue
        return a


def _enclosing_calls(code, lo, o):
    """[(callee name, argument index, argument count)] of the calls whose argument list encloses code[o], innermost first: a
    `(` that is not a call (a grouping parenthesis, `if (`, `static_cast<T>(`) is skipped.  The callee is the last segment of
    its qualified name."""
    out = []
    depth = 0
    k = o - 1
    while k >= lo:
        ch = code[k]
        if ch in ")]}":
            depth += 1
        elif ch in "([{":
            if depth > 0:
                depth -= 1
            elif ch == "(":
                m = re.search(r"((?:[A-Za-z_]\w*::)*([A-Za-z_]\w*))\s*$", code[lo:k])
                if m is not None and m.group(2) not in _NOT_CALLS:
                    try:
                        count = len(_split_top(code[k + 1:_paren_close(code, k)]))
                    except JoinError:
                        count = 0
                    head = code[k + 1:o]
                    parts = _split_top(head)
                    # `f(a, b, <ref>`: two finished arguments, the reference starts the third; `f(a, g + <ref>`: it is in the second
                    index = 0 if not head.strip() else (len(parts) if head.rstrip().endswith(",") else len(parts) - 1)
                    out.append((m.group(2), index, count))
            else:
                break
        k -= 1
    return out
_REGISTER_PROFILE_CALL = re.compile(r"(?<![\w])registerDeviceProfile\s*\(")
_FLOAT_ASSIGN = re.compile(r"\b(\w+)\s*\.\s*floatEnvironment\s*\.\s*(\w+)\s*=(?!=)\s*([^;]+);")
_CALL_HEAD = re.compile(r"(?<![\w.>])(?!(?:if|for|while|switch|return|else|do|case|sizeof)\b)"
                        r"((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*\(")


def _call_statements(code, start, end):
    """[(offset, name, argument text)] of the call statements `name(args);` of code[start:end].  The closing parenthesis
    is found by balance and must be followed by `;`: a call whose `;` is the next statement's (`switch (f()) { case A:
    g(x);`) is never read as `f` with the arguments `) { case A: g(x`, which swallowed `g(x);` whole."""
    out = []
    for m in _CALL_HEAD.finditer(code, start, end):
        try:
            close = _paren_close(code, m.end() - 1)
        except JoinError:
            continue
        k = _skip_ws(code, close + 1, end)
        if close < end and k < end and code[k] == ";":
            out.append((m.start(), m.group(1), code[m.end():close]))
    return out
_ENGINE_BRANCH = re.compile(r"\bif\s*\(\s*((?:engine\s*==\s*(?:\w+::)*kEngine\w+\s*(?:\|\|\s*)?)+)\)\s*\{")


def _skip_directive(code, i):
    j = i
    while True:
        nl = code.find("\n", j)
        if nl < 0:
            return len(code)
        if code[nl - 1] == "\\":
            j = nl + 1
            continue
        return nl


def _match_brace(code, open_idx):
    """Offset of the `}` closing the `{` at code[open_idx] (string / character literals skipped)."""
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise JoinError("unbalanced braces from offset %d" % open_idx)


def _split_top(text, sep=","):
    """`text` split at the top-level `sep` (parentheses, braces, brackets and literals respected), items stripped."""
    out = []
    cur = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"' or ch == "'":
            j = cs._skip_literal(text, i)
            cur.append(text[i:j])
            i = j
            continue
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(" ".join("".join(cur).split()))
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = " ".join("".join(cur).split())
    if tail:
        out.append(tail)
    return out


def _function_blocks(code):
    """[{"name", "start", "end"}] of every function body `{...}` of comment-stripped C++ (control_context's block
    classification)."""
    stack = []
    out = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "#" and not code[code.rfind("\n", 0, i) + 1:i].strip():
            i = _skip_directive(code, i)
            continue
        if ch == "{":
            kind, head = _classify_open_brace(code, i)
            stack.append((kind, head, i))
        elif ch == "}" and stack:
            kind, head, start = stack.pop()
            if kind == "function":
                m = re.match(r"([A-Za-z_]\w*)\s*\(", head)
                out.append({"name": m.group(1) if m else head, "start": start, "end": i, "head": head})
        i += 1
    return out


def read_device_capabilities(repo):
    """The DeviceCapability enumerators of kernelspec/DeviceProfile.h, in declaration order."""
    with open(os.path.join(repo, DEVICE_PROFILE_HEADER), "r", encoding="utf-8", errors="replace") as f:
        code = cs.strip_comments(f.read())
    m = re.search(r"enum\s+class\s+DeviceCapability\b[^{]*\{([^}]*)\}", code)
    if m is None:
        raise JoinError("%s has no `enum class DeviceCapability {...}`" % DEVICE_PROFILE_HEADER)
    return [x.split("=")[0].strip() for x in m.group(1).split(",") if x.strip()]


def read_capability_fields(repo, names):
    """{capability: ("bool"|"nonempty", field)}: the DeviceProfile field DeviceProfile::has(capability) reads
    (DeviceProfile.cpp `case DeviceCapability::X: return <expr>;`; an `unrestricted() ||` prefix is irrelevant to a named
    profile)."""
    with open(os.path.join(repo, PROFILE_CPP), "r", encoding="utf-8", errors="replace") as f:
        code = cs.strip_comments(f.read())
    m = re.search(r"bool\s+DeviceProfile::has\s*\(\s*DeviceCapability\s+\w+\s*\)\s*const\s*\{", code)
    if m is None:
        raise JoinError("%s has no DeviceProfile::has(DeviceCapability)" % PROFILE_CPP)
    body = code[m.end():_match_brace(code, m.end() - 1)]
    out = {}
    for cm in re.finditer(r"case\s+DeviceCapability::(\w+)\s*:\s*return\s+([^;]+);", body):
        expr = cm.group(2)
        ne = re.search(r"!\s*(\w+)\s*\.\s*empty\s*\(\s*\)", expr)
        if ne:
            out[cm.group(1)] = ("nonempty", ne.group(1))
        else:
            ids = [x for x in re.findall(r"[A-Za-z_]\w*", expr) if x != "unrestricted"]
            out[cm.group(1)] = ("bool", ids[-1])
    missing = [c for c in names if c not in out]
    if missing:
        raise JoinError("%s: DeviceProfile::has does not read %s" % (PROFILE_CPP, ", ".join(missing)))
    return out


_HEADER_STRUCTS = (("FloatEnvironment", "floatEnvironment."), ("DeviceProfile", ""))
_HEADER_MEMBER = re.compile(r"(?:^|(?<=[;:]))\s*((?:const\s+)?(?:std::string|std::vector\s*<[^;>]*>|bool|int|LongType|"
                            r"[A-Za-z_][\w:]*))\s+(\w+)\s*(?:=\s*([^;()]+))?;")


def read_header_members(header_raw, structs=("FloatEnvironment", "DeviceProfile")):
    """{member: {"kind": bool | int | string | vector | other, "default", "explicit", "where"}} of the named structs of
    kernelspec/DeviceProfile.h (a FloatEnvironment member is `floatEnvironment.<m>`), each read from ITS OWN struct
    body.  The ONE reader of the header's defaults: a member name two structs share (`struct HexagonArchCapability`
    declares `bool fp16 = false;` ahead of `struct DeviceProfile`'s `bool fp16 = true;`) belongs to the struct asked
    for, never to the first declaration of the header.  explicit: the member carries a `= <value>` default (a bool's
    only when that value is the literal true | false); where: its file:line."""
    header = cs.strip_comments(header_raw)
    out = {}
    for struct, prefix in _HEADER_STRUCTS:
        if struct not in structs:
            continue
        m = re.search(r"\bstruct\s+%s\s*\{" % struct, header)
        if m is None:
            raise JoinError("%s has no `struct %s {...}`" % (DEVICE_PROFILE_HEADER, struct))
        start = m.end()
        end = _match_brace(header, start - 1)
        flat, pos = [], []
        depth = 0
        for k in range(start, end):
            ch = header[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif depth == 0:
                flat.append(ch)
                pos.append(k)
        for dm in _HEADER_MEMBER.finditer("".join(flat)):
            typ, name, default = " ".join(dm.group(1).split()), dm.group(2), (dm.group(3) or "").strip()
            where = "%s:%d" % (DEVICE_PROFILE_HEADER, _line_of(header_raw, pos[dm.start(2)]))
            if typ == "bool":
                spec = {"kind": "bool", "default": default == "true", "explicit": default in ("true", "false")}
            elif typ in ("int", "LongType"):
                spec = {"kind": "int", "default": int(default) if re.match(r"^-?\d+$", default) else 0,
                        "explicit": bool(default)}
            elif typ == "std::string":
                spec = {"kind": "string", "default": "", "explicit": bool(default)}
            elif typ.startswith("std::vector"):
                spec = {"kind": "vector", "default": (), "explicit": bool(default)}
            else:
                spec = {"kind": "other", "default": None, "explicit": bool(default)}
            spec["where"] = where
            out[prefix + name] = spec
    return out


class _Unreducible(Exception):
    """An expression, a statement or a function the profile reader cannot reduce to a value: the caller states the
    result as runtime-valued (a named condition carrying the text), never guesses."""


_EXPR_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d*)?(?:[uUlLfF]+)?)|(?P<str>\"(?:[^\"\\]|\\.)*\")|"
    r"(?P<id>[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)|(?P<op>\|\||&&|==|!=|<=|>=|->|[-+*/%<>!?:(),.&|]))")


def _expr_tokens(text):
    """[(kind, text)] of a C++ scalar expression (num | str | id | op), None for a character outside that grammar."""
    out = []
    i = 0
    text = text.rstrip()
    while i < len(text):
        m = _EXPR_TOKEN.match(text, i)
        if m is None or m.end() == i:
            return None
        kind = m.lastgroup
        val = m.group(kind)
        out.append((kind, "".join(val.split()) if kind == "id" else val))
        i = m.end()
    return out


class _Enum(object):
    """A scoped enumerator (`HostCpuLane::OPENVINO`, `MlxBackendKind::CPU`) as a value of the profile reader's expressions:
    equal only to the same enumerator of the same enum.  It has no truth value and no arithmetic: using one as a number or
    a condition is _Unreducible (the expression is then run-time valued, never guessed)."""

    __slots__ = ("kind", "name")

    def __init__(self, kind, name):
        self.kind = kind
        self.name = name

    def __eq__(self, other):
        return isinstance(other, _Enum) and (self.kind, self.name) == (other.kind, other.name)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.kind, self.name))

    def __repr__(self):
        return "%s::%s" % (self.kind, self.name)

    def _no_number(self, *_args):
        raise _Unreducible("the enumerator %r is not a number" % self)

    __bool__ = __int__ = __index__ = __neg__ = __abs__ = __add__ = __radd__ = __sub__ = __rsub__ = _no_number
    __mul__ = __rmul__ = __lt__ = __le__ = __gt__ = __ge__ = _no_number


def _tr(value):
    return None if value is None or isinstance(value, _Enum) else bool(value)


def _cdiv(a, b):
    """C integer division (truncation toward zero)."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


class _ExprParser(object):
    """Constant folding of one C++ scalar expression: integers, booleans, strings, `! - * / % + - < <= > >= == != && ||
    ?:`, parentheses, casts, `std::to_string`, `std::string`, and calls of a tree function whose body is one `return
    <expr>;`.  A name bound in `env` is evaluated in its own environment; any other name, member access or call is
    unknown (None); `false && <unknown>` and `true || <unknown>` are decided."""

    def __init__(self, reader, toks, env, depth):
        self.r = reader
        self.t = toks
        self.env = env
        self.depth = depth
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def op(self, *ops):
        k, v = self.peek()
        return k == "op" and v in ops

    def expect(self, o):
        if not self.op(o):
            raise _Unreducible("expected %s" % o)
        self.take()

    def ternary(self):
        c = self.orr()
        if self.op("?"):
            self.take()
            a = self.ternary()
            self.expect(":")
            b = self.ternary()
            return None if c is None else (a if c else b)
        return c

    def orr(self):
        left = self.andd()
        while self.op("||"):
            self.take()
            right = self.andd()
            a, b = _tr(left), _tr(right)
            left = True if a is True or b is True else (None if a is None or b is None else False)
        return left

    def andd(self):
        left = self.eq()
        while self.op("&&"):
            self.take()
            right = self.eq()
            a, b = _tr(left), _tr(right)
            left = False if a is False or b is False else (None if a is None or b is None else True)
        return left

    def eq(self):
        left = self.rel()
        while self.op("==", "!="):
            o = self.take()[1]
            right = self.rel()
            if left is None or right is None or isinstance(left, str) != isinstance(right, str):
                left = None
            else:
                left = (left == right) if o == "==" else (left != right)
        return left

    def rel(self):
        left = self.add()
        while self.op("<", "<=", ">", ">="):
            o = self.take()[1]
            right = self.add()
            if left is None or right is None or isinstance(left, str) != isinstance(right, str):
                left = None
            else:
                left = {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right}[o]
        return left

    def add(self):
        left = self.mul()
        while self.op("+", "-"):
            o = self.take()[1]
            right = self.mul()
            if left is None or right is None:
                left = None
            elif isinstance(left, str) or isinstance(right, str):
                left = left + right if o == "+" and isinstance(left, str) and isinstance(right, str) else None
            else:
                left = left + right if o == "+" else left - right
        return left

    def mul(self):
        left = self.unary()
        while self.op("*", "/", "%"):
            o = self.take()[1]
            right = self.unary()
            if left is None or right is None or isinstance(left, (str, float)) or isinstance(right, (str, float)):
                left = None
            elif o == "*":
                left = left * right
            elif right == 0:
                left = None
            elif o == "/":
                left = _cdiv(left, right)
            else:
                left = left - right * _cdiv(left, right)
        return left

    def unary(self):
        if self.op("!"):
            self.take()
            v = self.unary()
            return None if v is None else (not v)
        if self.op("-"):
            self.take()
            v = self.unary()
            return None if v is None or isinstance(v, str) else -v
        return self.primary()

    def primary(self):
        kind, val = self.take()
        if kind == "num":
            digits = val.rstrip("uUlLfF")
            return float(digits) if "." in digits else int(digits)
        if kind == "str":
            return val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        if kind == "op" and val == "(":
            x = self.ternary()
            self.expect(")")
            return x
        if kind == "id":
            return self.ident(val)
        raise _Unreducible("unexpected token")

    def skip_group(self):
        depth = 0
        while True:
            k, v = self.take()
            if k is None:
                raise _Unreducible("unbalanced")
            if k == "op" and v == "(":
                depth += 1
            elif k == "op" and v == ")":
                depth -= 1
                if depth == 0:
                    return

    def ident(self, name):
        if name in ("true", "false"):
            return name == "true"
        if name in ("static_cast", "reinterpret_cast", "const_cast"):
            if self.op("<"):
                depth = 0
                while True:
                    k, v = self.take()
                    if k is None:
                        raise _Unreducible("cast")
                    if k == "op" and v == "<":
                        depth += 1
                    elif k == "op" and v == ">":
                        depth -= 1
                        if depth == 0:
                            break
            self.expect("(")
            x = self.ternary()
            self.expect(")")
            return x
        called = False
        if self.op("("):
            value = self.r.call_scalar(name, self.call_args(), self.depth)
            called = True
        else:
            value = self.r.enumerator(name)     # `Enum::NAME` of an `enum class` of the tree is a value of its own
            if value is None:
                value = self.r.lookup(name, self.env, self.depth)
        first = True
        obj = None if called else self.r.object_binding(name, self.env)
        while self.op(".", "->"):
            self.take()
            fk, fv = self.take()
            if self.op("("):
                args = self.method_args()
                if first and obj is not None:
                    value = self.r.object_method(obj, fv, args, self.depth)    # a method the object's struct defines
                elif fv == "c_str" and args == [] and isinstance(value, str):
                    pass                                                       # `s.c_str()` is s
                else:
                    value = None
            elif first and not called and fk == "id":
                value = self.r.object_member(name, fv, self.env, self.depth)   # a member of an object / constant aggregate
            else:
                value = None
            first = False
        return value

    def call_args(self):
        """The evaluated arguments of the call whose `(` is next; consumes through the matching `)`."""
        self.expect("(")
        args = []
        if not self.op(")"):
            args.append(self.ternary())
            while self.op(","):
                self.take()
                args.append(self.ternary())
        self.expect(")")
        return args

    def method_args(self):
        """call_args of a method call, None (the group skipped) when an argument is not reducible."""
        start = self.i
        try:
            return self.call_args()
        except _Unreducible:
            self.i = start
            self.skip_group()
            return None


def _skip_ws(code, i, end):
    while i < end and code[i].isspace():
        i += 1
    return i


def _word_at(code, i, word):
    j = i + len(word)
    return code.startswith(word, i) and (j >= len(code) or not (code[j].isalnum() or code[j] == "_")) and (
        i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_"))


def _paren_close(code, open_idx):
    """Offset of the `)` closing the `(` at code[open_idx] (literals skipped)."""
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise JoinError("unbalanced parentheses from offset %d" % open_idx)


def _stmt_extent(code, i, end):
    """Offset just after the statement starting at code[i] (a block, an `if` with its `else`, a loop / switch / try, or a
    simple statement up to its top-level `;`)."""
    if code[i] == "{":
        return _match_brace(code, i) + 1
    if code[i] == "#":
        return _skip_directive(code, i)
    for word in ("if", "for", "while", "switch"):
        if _word_at(code, i, word):
            j = _skip_ws(code, i + len(word), end)
            if j < end and code[j] == "(":
                b = _skip_ws(code, _paren_close(code, j) + 1, end)
                e = _stmt_extent(code, b, end) if b < end else b
                if word == "if":
                    k = _skip_ws(code, e, end)
                    if _word_at(code, k, "else"):
                        return _stmt_extent(code, _skip_ws(code, k + 4, end), end)
                return e
    if _word_at(code, i, "do"):
        e = _stmt_extent(code, _skip_ws(code, i + 2, end), end)
        k = _skip_ws(code, e, end)
        return code.find(";", k) + 1 if code.find(";", k) >= 0 else end
    if _word_at(code, i, "try"):
        e = _stmt_extent(code, _skip_ws(code, i + 3, end), end)
        while True:
            k = _skip_ws(code, e, end)
            if not _word_at(code, k, "catch"):
                return e
            j = _skip_ws(code, k + 5, end)
            e = _stmt_extent(code, _skip_ws(code, _paren_close(code, j) + 1, end), end)
    depth = 0
    j = i
    while j < end:
        ch = code[j]
        if ch == '"' or ch == "'":
            j = cs._skip_literal(code, j)
            continue
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == ";" and depth <= 0:
            return j + 1
        j += 1
    return end


def _parse_params(text):
    """[(type text, name, has default)] of a C++ parameter list."""
    out = []
    for p in _split_top(text):
        if not p or p == "void":
            continue
        core = p.split("=")[0].strip()
        ids = re.findall(r"[A-Za-z_]\w*", core)
        if not ids:
            continue
        name = ids[-1]
        out.append((core[:core.rfind(name)].strip(), name, "=" in p))
    return out


def _strip_ref(arg):
    return arg.strip().lstrip("&*").strip()


def _strip_parens(e):
    """`e` without the parentheses that wrap the whole expression."""
    e = e.strip()
    while e.startswith("(") and e.endswith(")") and _paren_close(e, 0) == len(e) - 1:
        e = e[1:-1].strip()
    return e


def _split_ternary(e):
    """(condition, true branch, false branch) of a top-level `c ? a : b` (nested `?:` of either branch respected, a `::`
    scope operator never the colon), None for an expression that is not one."""
    depth = nest = 0
    q = None
    i = 0
    n = len(e)
    while i < n:
        ch = e[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(e, i)
            continue
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif depth == 0:
            if ch == "?":
                if q is None:
                    q = i
                else:
                    nest += 1
            elif ch == ":" and q is not None:
                if (i + 1 < n and e[i + 1] == ":") or (i > 0 and e[i - 1] == ":"):
                    i += 1
                    continue
                if nest == 0:
                    return e[:q].strip(), e[q + 1:i].strip(), e[i + 1:].strip()
                nest -= 1
        i += 1
    return None


def _dedupe_alts(alts):
    """The alternatives of a device id with adjacent literals joined, empty literals dropped and repeats removed (order
    kept)."""
    out, seen = [], set()
    for alt in alts:
        merged = []
        for kind, text in alt:
            if kind == "lit" and text == "":
                continue
            if kind == "lit" and merged and merged[-1][0] == "lit":
                merged[-1] = ("lit", merged[-1][1] + text)
            else:
                merged.append((kind, text))
        key = tuple(merged)
        if key not in seen:
            seen.add(key)
            out.append(merged)
    return out


def _id_text(alts):
    """The rendering of a profile's device-id alternatives: literal text as is, a run-time part as `<text>`, the
    alternatives joined by ` | `."""
    return " | ".join("".join(t if k == "lit" else "<%s>" % t for k, t in alt) or "<no deviceId>" for alt in alts)


def _last_statement(t):
    """The last top-level statement of the C++ text `t` ('' when it has none): a `;`-terminated one, or a block that
    closes at the top level."""
    stmts = []
    depth = start = i = 0
    n = len(t)
    while i < n:
        ch = t[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(t, i)
            continue
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
            if ch == "}" and depth == 0:
                stmts.append(t[start:i + 1])
                start = i + 1
        elif ch == ";" and depth == 0:
            stmts.append(t[start:i + 1])
            start = i + 1
        i += 1
    tail = t[start:].strip()
    if tail:
        stmts.append(tail)
    return stmts[-1].strip() if stmts else ""


def _terminates(text):
    """True when the statements of a switch section end in `break` / `continue` / `return` / `throw` / `goto` (a section
    wrapped in one `{ .. }` block ends where that block's last statement does): the case does not fall through."""
    t = text.strip()
    while t.startswith("{") and _match_brace(t, 0) == len(t) - 1:
        t = t[1:-1].strip()
    return re.match(r"^(?:break|continue|return|throw|goto)\b", _last_statement(t)) is not None


def _case_colon(code, k, limit):
    """Offset of the `:` that ends the case label starting at code[k] (a `::` scope operator, a colon inside
    parentheses and literals are not it), -1 when there is none."""
    depth = 0
    i = k
    while i < limit:
        ch = code[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(code, i)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            if code.startswith("::", i):
                i += 2
                continue
            return i
        i += 1
    return -1


_GUARD_PART_START = re.compile(r"; (?=(?:early return in |inside |build guard |any push_back runs: |`))")


def _guard_parts(text):
    """The guard texts guard_text joined with `; ` (a `;` inside a `for (..; ..)` head is not a separator)."""
    return [x for x in _GUARD_PART_START.split(text) if x] if text else []


def _value_text(v):
    if v is True:
        return "true"
    if v is False:
        return "false"
    if v is None:
        return "?"
    if isinstance(v, tuple):
        return "{%s}" % ", ".join(str(x) for x in v)
    if isinstance(v, str):
        return '"%s"' % v
    return str(v)


def _state_text(st):
    """One capability fact ({"value", "reason", "guards", "where"}) as text: yes / no for a value, the named condition's
    expression for a run-time one, its guards after IF, its file:line (`default` for the header's default) after it."""
    v = st["value"]
    text = {True: "yes", False: "no"}.get(v) if v is not None else (st["reason"] or "?")
    if st["guards"]:
        text += " IF " + st["guards"]
    if st["where"]:
        text += " (%s)" % st["where"]
    elif v is not None and str(st["reason"]).startswith("default"):
        text += " (default)"
    return text


_IF_GUARD = re.compile(r"^inside `if \((.*)\)` \(([^()]*)\)$", re.S)
_GE_LITERAL = re.compile(r">=\s*(\"[^\"]*\"|\d+)")
_NEGATION = re.compile(r"!(?!=)")


def _guard_condition(text):
    """The C++ condition of one `inside `if (<cond>)` (file:line)` guard text (guard_text), None for any other guard."""
    m = _IF_GUARD.match(text)
    return None if m is None else " ".join(m.group(1).split())


def _or_condition(conds):
    """The OR of the C++ conditions `conds` as one condition text.  Repeats are dropped, and so is a condition that
    another one of the list implies: two conditions that read the same apart from the literal of ONE `>= <literal>`
    operand (a number, or a string compared as std::string compares) and contain no negation are monotone in that
    literal, so the one with the smaller literal holds whenever the other does (`sm >= 70`, `sm >= 75`, `sm >= 89` is
    `sm >= 70`; `(cdna && arch >= "gfx908") || rdna3` absorbs the same condition with "gfx90a")."""
    kept = []
    smallest = {}
    for cond in conds:
        ms = list(_GE_LITERAL.finditer(cond))
        if len(ms) == 1 and not _NEGATION.search(cond):
            lit = ms[0].group(1)
            template = cond[:ms[0].start(1)] + "\0" + cond[ms[0].end(1):]
            rank = (0, int(lit), "") if lit.isdigit() else (1, 0, lit.strip('"'))
            if template not in smallest:
                smallest[template] = (rank, cond)
                kept.append(("t", template))
            elif rank < smallest[template][0]:
                smallest[template] = (rank, cond)
            continue
        if ("c", cond) not in kept:
            kept.append(("c", cond))
    out = [smallest[x][1] if k == "t" else x for k, x in kept]
    if len(out) == 1:
        return out[0]
    return " || ".join("(%s)" % c if re.search(r"&&|\|\||\?", c) else c for c in out)


def id_pattern(alts):
    """The compiled regular expression (anchored) a profile with the device-id alternatives `alts` can print as its
    census id: a literal is itself, a run-time part is `.*` (a wildcard); None when there are no alternatives."""
    if not alts:
        return None
    return re.compile("^(?:%s)$" % "|".join(
        "".join(re.escape(t) if k == "lit" else ".*" for k, t in alt) for alt in alts))


# v12 (D2): the profileKey members that name a device, not a capability: a canonical sample's id is a label
_IDENTITY_MEMBERS = frozenset(("engine", "deviceId", "acceleratorName"))
_VARIANT_CAP = 512


def _dedupe_variants(variants):
    out, seen = [], set()
    for v in variants:
        sig = tuple(sorted((k, repr(x)) for k, x in v.items()))
        if sig not in seen:
            seen.add(sig)
            out.append(v)
    return out


def _cap_variants(variants):
    """At most _VARIANT_CAP variants: beyond it the variants collapse into one in which every member they disagree on is any
    (None), a superset of them, so the cap can only hide a contradiction, never make one."""
    if len(variants) <= _VARIANT_CAP:
        return variants
    merged = {}
    for name in variants[0]:
        if name == "#d":
            continue
        values = [v.get(name) for v in variants]
        merged[name] = values[0] if all(x == values[0] for x in values) else None
    return [merged]


def _apis_value(profile):
    """The apis of a profile as a tuple of (name, revision) when every entry is unguarded and concrete, else None (any)."""
    apis = profile["apis"]
    if profile.get("apisRuntime") is not None or profile.get("oneOf") is not None or profile.get("unknownWrites") or \
            any(a["guards"] or a["api"] is None or a["revision"] is None for a in apis):
        return None
    return tuple((a["api"], a["revision"]) for a in apis)


def _seal_variants(profile):
    """Once a profile is fully read, its apis (kept apart from the key members while the interpreter runs) join every
    variant."""
    value = _apis_value(profile)
    variants = profile.get("variants")
    if variants is None:
        return
    for v in variants:
        v["apis"] = value
        v.pop("#d", None)    # the guard decisions only correlate writes while the registration is read
    profile["variants"] = _dedupe_variants(variants)


class _Run(object):
    """One interpretation of function bodies: the profile it writes (None for a value function), the names that alias
    that profile, the local DeviceApi lists, the `return`ed lists of a value function."""

    def __init__(self, profile, aliases, is_list=False, depth=0):
        self.profile = profile
        self.aliases = set(aliases)
        self.is_list = is_list
        self.depth = depth
        self.lists = {}
        self.dirty = set()
        self.rets = []
        self.broken = None


class _ProfileReader(object):
    """One read of the profile declarations of a tree (cached per repo by read_declared_profiles)."""

    def __init__(self, repo):
        self.repo = repo
        self.files = [DEVICE_PROFILE_HEADER, PROFILE_CPP]
        self.caps = read_device_capabilities(repo)
        if tuple(self.caps) != DEVICE_CAPABILITIES:
            raise JoinError("%s: DeviceCapability is %s, this tool's DEVICE_CAPABILITIES is %s" % (
                DEVICE_PROFILE_HEADER, ",".join(self.caps), ",".join(DEVICE_CAPABILITIES)))
        self.cap_fields = read_capability_fields(repo, self.caps)
        with open(os.path.join(repo, DEVICE_PROFILE_HEADER), "r", encoding="utf-8", errors="replace") as f:
            self.header_raw = f.read()
        self.header = cs.strip_comments(self.header_raw)
        # the members of DeviceProfile / FloatEnvironment, each from its own struct: the ONE source of every default a
        # profile starts from (the capability facts below and the profileKey members of new_profile)
        self.members = read_header_members(self.header_raw)
        self.defaults = {}
        self.default_where = {}
        for cap, (kind, field) in sorted(self.cap_fields.items()):
            spec = self.members.get(field)
            if kind == "bool":
                if spec is None or spec["kind"] != "bool" or not spec["explicit"]:
                    raise JoinError("%s has no `bool %s = true|false;` default in `struct DeviceProfile`" % (
                        DEVICE_PROFILE_HEADER, field))
                self.defaults[field] = spec["default"]
            elif spec is None or spec["kind"] != "vector":
                raise JoinError("%s has no `std::vector<DataType> %s;` (empty default) in `struct DeviceProfile`" % (
                    DEVICE_PROFILE_HEADER, field))
            else:
                self.defaults[field] = False
            self.default_where[field] = spec["where"]
        self.texts = {}
        self.pool = {}
        self._graph_texts()
        self.cpp_code = self.texts[PROFILE_CPP][1]
        self.cpp_raw = self.texts[PROFILE_CPP][0]
        self._callees = {}
        self._blocks = {}
        self._structs = {}
        self._vscope = 0
        self._vseq = 0
        self._canonical = None
        self._consts = None
        self._aggs = None
        self._enums = None
        self.unread_engines = set()     # engine keys with a registration registered() could not read (None: engine unknown)
        self._list_fields = None        # v14: the std::vector members of DeviceProfile (list_fields)
        self._list_ref = None           # v14: the compiled reference pattern of those members
        self.unexecuted_sites = {}      # v14: (where, text) -> the record of a list statement met with no profile to carry it
        self.key_members = self._read_key_members()

    # -- what DeviceProfile::profileKey serializes ---------------------------
    def _read_key_members(self):
        """The members DeviceProfile::profileKey (DeviceProfile.cpp) serializes, read from its body; `apis` is compared
        as its (name, revision) list."""
        m = re.search(r"std::string\s+DeviceProfile::profileKey\s*\(\s*\)\s*const\s*\{", self.cpp_code)
        if m is None:
            raise JoinError("%s has no DeviceProfile::profileKey()" % PROFILE_CPP)
        body = self.cpp_code[m.end():_match_brace(self.cpp_code, m.end() - 1)]
        keys = set()
        for name in self.members:
            if "." in name:
                if re.search(r"\bfloatEnvironment\s*\.\s*%s\b" % re.escape(name.split(".")[1]), body):
                    keys.add(name)
            elif re.search(r"(?<![\w.])%s\b" % re.escape(name), body):
                keys.add(name)
        keys.discard("apis")
        return set(k for k in keys if self.members[k]["kind"] != "other")

    # -- sources ---------------------------------------------------------
    def _graph_texts(self):
        for rel in (PROFILE_CPP, DEVICE_PROFILE_HEADER):
            with open(os.path.join(self.repo, rel), "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            self.texts[rel] = (raw, cs.strip_comments(raw))
        base = os.path.join(self.repo, GRAPH_DIR)
        for root, _dirs, names in os.walk(base):
            for name in sorted(names):
                if not name.endswith(_REGISTRATION_SUFFIXES):
                    continue
                path = os.path.join(root, name)
                rel = os.path.relpath(path, self.repo).replace(os.sep, "/")
                if rel in self.texts:
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    raw = f.read()
                if "DeviceProfile" not in raw:
                    self.pool[rel] = raw    # read on demand: a helper the profile code calls may be defined here
                    continue
                self.texts[rel] = (raw, cs.strip_comments(raw))

    def where(self, rel, offset):
        return "%s:%d" % (rel, _line_of(self.texts[rel][0], offset))

    def guards(self, rel, offset, skip=()):
        """[(kind, text, first, last)] guarding the statement at `offset` (no build guards, no engine-branch selectors,
        the braceless `if` directly governing it included), minus the tuples in `skip`."""
        raw, code = self.texts[rel]
        found = [g for g in control_context(code, raw, offset) if g[0] != "build" and
                 not re.search(r"\bengine\s*==|\bkEngine", g[1])]
        brace = _braceless_guard(code, offset)
        if brace is not None:
            found.append(("block", brace, _line_of(raw, offset), None))
        return [g for g in found if g not in skip]

    # -- profiles ----------------------------------------------------------
    def new_profile(self, pid, where):
        fields = {}
        for field, value in self.defaults.items():
            fields[field] = {"value": value, "reason": "default (%s)" % self.default_where[field], "guards": "",
                             "where": ""}
        key = {name: {"static": True, "value": self.members[name]["default"], "reason": ""}
               for name in sorted(self.key_members)}
        # v12 (D2): `variants` is the set of the profileKey vectors the registration can produce, one per feasible path
        # through its control flow ({member: value | None (any: run-time valued)}); a guarded write forks every variant (the
        # guard may not hold), a switch is the union of its cases' variants, an unconditional write updates every variant
        variant = dict((n, k["value"]) for n, k in key.items() if n not in _IDENTITY_MEMBERS)
        variant["apis"] = ()
        return {"id": pid, "idAlts": None, "where": where, "fields": fields, "apis": [], "apisRuntime": None, "note": "",
                "key": key, "variants": [variant]}

    def unknown_profile(self, pid, where, why):
        p = self.new_profile(pid, where)
        for field in p["fields"]:
            p["fields"][field] = {"value": None, "reason": why, "guards": "", "where": where}
        for name in p["key"]:
            p["key"][name] = {"static": False, "value": None, "reason": why}
        p["variants"] = [dict((n, None) for n in p["variants"][0])]
        p["note"] = why
        return p

    def vupdate(self, profile, update, path):
        """Apply `update(variant) -> {member: value | None}` to the profile's variants.  An unconditional write (`path` empty)
        updates every variant.  A guarded one forks: a variant that already decided one of its guards false is left alone,
        one that decided them all true takes the write, and an undecided one splits into "the first undecided guard fails" /
        "it holds and the next fails" / ... / "all hold, the write applies".  A decision is remembered per variant under the
        guard's text within one invocation (`_vscope`: a helper called twice, or one iteration of an unrolled loop, decides
        its guards anew), so the writes of one `if` body happen together, and every path through them is a variant.  The
        guards of different statements stay independent (a superset of the real paths)."""
        old = profile.get("variants")
        if old is None:
            return
        atoms = list(dict.fromkeys((self._vscope, g) for g in path))
        out = []
        for v in old:
            decided = dict(v.get("#d", ()))
            if not atoms or all(decided.get(a) is True for a in atoms):
                nv = dict(v)
                nv.update(update(v))
                out.append(nv)
                continue
            if any(decided.get(a) is False for a in atoms):
                out.append(v)
                continue
            base = dict(decided)
            for a in [a for a in atoms if a not in decided]:
                skipped = dict(base)
                skipped[a] = False
                nv = dict(v)
                nv["#d"] = tuple(sorted(skipped.items(), key=repr))
                out.append(nv)
                base[a] = True
            nv = dict(v)
            nv.update(update(v))
            nv["#d"] = tuple(sorted(base.items(), key=repr))
            out.append(nv)
        profile["variants"] = _cap_variants(_dedupe_variants(out))

    def new_scope(self):
        """A fresh invocation scope for the guard decisions of vupdate: (the scope to restore, nothing else to undo)."""
        saved = self._vscope
        self._vseq += 1
        self._vscope = self._vseq
        return saved

    # -- values ------------------------------------------------------------
    @staticmethod
    def env_of(binds):
        """An evaluation environment: {name: ("e", expression text, its environment) | ("v", value)}; plain text
        bindings (a helper's arguments at the call site) are expressions of the empty environment."""
        return {k: (("e", v, {}) if isinstance(v, str) else v) for k, v in (binds or {}).items()}

    def ev(self, text, env, depth=0):
        """The value (int | bool | str) of a C++ scalar expression in `env`, None when it depends on anything the reader
        cannot read (a runtime value, an SDK call)."""
        toks = _expr_tokens(text)
        if not toks:
            return None
        parser = _ExprParser(self, toks, env, depth)
        try:
            value = parser.ternary()
        except _Unreducible:
            return None
        return value if parser.i == len(toks) else None

    def consts(self):
        """{name: expression text} of the namespace-scope `constexpr` / `const` scalars of the tree (a name declared
        inside a function body is that function's local, never a constant of the tree)."""
        if self._consts is None:
            self._consts = {}
            for rel in sorted(self.texts):
                code = self.texts[rel][1]
                # a namespace-scope declaration starts its line (this tree does not indent namespace contents); an
                # indented one is a local of a function or a member of a class
                for m in re.finditer(r"^(?:static\s+|inline\s+)*(?:constexpr|const)\s+(?:const\s+char\s*\*|std::string|int|"
                                     r"bool|long|unsigned|size_t|LongType|int64_t|uint32_t|auto)\s*(\w+)\s*=\s*([^;]+);",
                                     code, re.M):
                    self._consts.setdefault(m.group(1), " ".join(m.group(2).split()))
        return self._consts

    _SCALAR_MEMBER = re.compile(r"^(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:int|bool|long|short|size_t|int32_t|int64_t|"
                                r"uint32_t|uint64_t|LongType|float|double)\s+(\w+(?:\s*,\s*\w+)*)$")

    def aggregates(self):
        """{name: {field: expression text}} of the namespace-scope `constexpr` / `const` aggregates of the tree whose
        type is a plain struct of scalar members (`constexpr Version kTarget = {25, 4};`, positional or designated):
        what `kTarget.major` reads."""
        if self._aggs is None:
            structs = {}
            for rel in sorted(self.texts):
                code = self.texts[rel][1]
                for m in re.finditer(r"\b(?:struct|class)\s+(\w+)\s*\{", code):
                    body = code[m.end():_match_brace(code, m.end() - 1)]
                    if "(" in body or "{" in body:
                        continue
                    names, plain = [], True
                    for decl in body.split(";"):
                        decl = re.sub(r"\s*=\s*[^,]+", "", " ".join(decl.split())).strip()
                        if not decl:
                            continue
                        fm = self._SCALAR_MEMBER.match(decl)
                        if fm is None:
                            plain = False
                            break
                        names.extend(n.strip() for n in fm.group(1).split(","))
                    if plain and names:
                        structs[m.group(1)] = names
            self._aggs = {}
            for rel in sorted(self.texts):
                code = self.texts[rel][1]
                for m in re.finditer(r"^(?:static\s+|inline\s+)*(?:constexpr|const)\s+(?:\w+::)*(\w+)\s+(\w+)\s*=\s*"
                                     r"\{([^;]*)\}\s*;", code, re.M):
                    fields = structs.get(m.group(1))
                    if fields is None:
                        continue
                    entry = {}
                    for idx, item in enumerate(_split_top(m.group(3))):
                        dm = re.match(r"^\.\s*(\w+)\s*=\s*(.+)$", item, re.S)
                        if dm is not None:
                            entry[dm.group(1)] = " ".join(dm.group(2).split())
                        elif idx < len(fields):
                            entry[fields[idx]] = " ".join(item.split())
                    self._aggs.setdefault(m.group(2), entry)
        return self._aggs

    def member_value(self, name, field, env, depth):
        """`name.field` where `name` is a namespace-scope constant aggregate of the tree (a name bound in `env` shadows
        it)."""
        base = name.split("::")[-1]
        if depth > 30 or name in env or base in env:
            return None
        text = self.aggregates().get(base, {}).get(field)
        return None if text is None else self.ev(text, {}, depth + 1)

    def function_blocks(self, rel):
        if rel not in self._blocks:
            self._blocks[rel] = _function_blocks(self.texts[rel][1])
        return self._blocks[rel]

    def lookup(self, name, env, depth):
        if depth > 30:
            return None
        for key in (name, name.split("::")[-1]):
            ent = env.get(key)
            if ent is not None:
                if ent[0] == "o":
                    return None         # an object is no scalar: its members are read through object_binding
                return ent[1] if ent[0] == "v" else self.ev(ent[1], ent[2], depth + 1)
        text = self.consts().get(name.split("::")[-1])
        return None if text is None else self.ev(text, {}, depth + 1)

    # -- objects: a struct value bound in an environment ("o" entry) ---------------
    def object_binding(self, name, env, depth=0):
        """The object `name` is bound to in `env`: an ("o", object) entry, an ("e", text, env) entry whose text is just
        another such name (a parameter bound to the caller's object), or one whose text is the brace-initialisation
        `Type{a, b}` of a struct of the tree (an argument written at the call site, a local `constexpr Type k = {a, b};`:
        literal_object).  None otherwise."""
        if depth > 8:
            return None
        for key in (name, name.split("::")[-1]):
            ent = env.get(key)
            if ent is None:
                continue
            if ent[0] == "o":
                return ent[1]
            text = " ".join(ent[1].split()) if ent[0] == "e" else ""
            if re.match(r"^[A-Za-z_]\w*$", text):
                return self.object_binding(text, ent[2], depth + 1)
            return self.literal_object(text, ent[2]) if text else None
        return None

    _BRACE_INIT = re.compile(r"^(?:\w+::)*(\w+)\s*(\{.*\})$", re.S)

    def literal_object(self, text, env):
        """The object the brace-initialisation `Type{a, b, .m = c}` of a struct of the tree denotes (`kernelspec::HostCpuIsa{
        facts.fp16, facts.bf16}`), its members evaluated in `env` (a member the reader cannot reduce is None and keeps its
        expression: make_object); None when `text` is not exactly one such initialisation of a struct the tree declares."""
        m = self._BRACE_INIT.match(text)
        if m is None or self.struct_info(m.group(1)) is None:
            return None
        try:
            if _match_brace(m.group(2), 0) != len(m.group(2)) - 1:
                return None
        except JoinError:
            return None
        return self.make_object(m.group(1), m.group(2), env)

    def object_member(self, name, field, env, depth=0):
        """`name.field` of a struct value: a member of the object `name` is bound to (object_binding), reached through the
        parameters that were bound to the caller's expressions, else of a namespace-scope constant aggregate of the tree
        (`constexpr HostCpuIsa kHostCpuLibraryIsa = {true, true};`, member_value); None when it cannot be reduced."""
        obj = self.object_binding(name, env)
        if obj is not None:
            return obj["members"].get(field)
        ent = env.get(name) or env.get(name.split("::")[-1])
        if ent is not None and ent[0] == "e" and depth < 8:
            text = " ".join(ent[1].split())
            if re.match(r"^[A-Za-z_][\w:]*$", text):
                return self.object_member(text, field, ent[2], depth + 1)
        return self.member_value(name, field, env, depth)

    # -- scoped enumerators --------------------------------------------------
    def enums(self):
        """{enum type: {enumerator}} of the `enum class` / `enum struct` declarations of the tree files read."""
        if self._enums is None:
            self._enums = {}
            for rel in sorted(self.texts):
                for m in re.finditer(r"\benum\s+(?:class|struct)\s+(\w+)\b[^{;]*\{([^}]*)\}", self.texts[rel][1]):
                    self._enums.setdefault(m.group(1), set()).update(
                        x.split("=")[0].strip() for x in m.group(2).split(",") if x.strip())
        return self._enums

    def enumerator(self, name):
        """The _Enum the spelling `[ns::]Enum::NAME` denotes when Enum is an `enum class` of the tree with the enumerator NAME,
        None for any other name."""
        parts = name.split("::")
        if len(parts) < 2:
            return None
        names = self.enums().get(parts[-2])
        return _Enum(parts[-2], parts[-1]) if names is not None and parts[-1] in names else None

    def value_type(self, name):
        """True when `name` is an `enum class` or a plain struct of scalar members of the tree: a type whose values a local
        binds and the reader compares / reads members of."""
        if name in self.enums():
            return True
        info = self.struct_info(name)
        return info is not None and bool(info["members"]) and all(member[2] for member in info["members"])

    def object_method(self, obj, method, args, depth):
        """`obj.method(args)` for a method the object's struct defines inline as `return <expr>;` (the members of the
        object are its bare names, the parameters the arguments); None for any other method or an unreduced argument
        list."""
        info = self.struct_info(obj["type"])
        m = None if info is None or args is None else info["methods"].get(method)
        if m is None or depth > 8 or len(args) != len(m["params"]):
            return None
        env = {k: ("v", v) for k, v in obj["members"].items()}
        env.update({p[1]: ("v", a) for p, a in zip(m["params"], args)})
        return self.ev(m["expr"], env, depth + 1)

    def struct_info(self, name):
        """{"members": [(name, default text, scalar, type)], "methods": {name: {"params", "expr"}}} of the tree's
        `struct <name> {...}`: the data members in declaration order (an aggregate initialiser fills them in that order),
        a method only when its body is one `return <expr>;`.  None when the tree declares no such struct."""
        if name in self._structs:
            return self._structs[name]
        info = None
        for rel in sorted(self.texts):
            code = self.texts[rel][1]
            m = re.search(r"\bstruct\s+%s\s*\{" % re.escape(name), code)
            if m is None:
                continue
            start, end = m.end(), _match_brace(code, m.end() - 1)
            members, methods = [], {}
            head, i = [], start
            while i < end:
                ch = code[i]
                if ch == "{":
                    close = _match_brace(code, i)
                    text = " ".join("".join(head).split())
                    mm = re.match(r"^[\w:<>,\s&*]+?\s(\w+)\s*\(([^()]*)\)\s*(?:const\s*)?(?:noexcept\s*)?$", text)
                    rm = re.match(r"^\s*return\s+(.+?)\s*;\s*$", code[i + 1:close], re.S)
                    if mm is not None and rm is not None:
                        methods[mm.group(1)] = {"params": _parse_params(mm.group(2)), "expr": " ".join(rm.group(1).split())}
                    head, i = [], close + 1
                    continue
                if ch == ";":
                    text = " ".join("".join(head).split())
                    dm = re.match(r"^(?!static\b)(?:const\s+|mutable\s+)*([\w:<>,\s*&]+?)\s+(\w+)\s*(?:=\s*(.+))?$", text)
                    if dm is not None and "(" not in text.split("=")[0]:
                        typ = dm.group(1).strip()
                        scalar = bool(re.match(r"^(?:unsigned\s+|signed\s+)?(?:int|bool|long|short|size_t|int32_t|int64_t|"
                                               r"uint32_t|uint64_t|LongType|float|double)$", typ))
                        members.append((dm.group(2), (dm.group(3) or "").strip(), scalar, typ))
                    head = []
                    i += 1
                    continue
                head.append(ch)
                i += 1
            info = {"members": members, "methods": methods}
            self.touch(rel)
            break
        self._structs[name] = info
        return info

    def array_items(self, name):
        """(element type, [item text]) of a namespace-scope `const T name[] = {...};` of the tree, None when it declares no
        such array."""
        for rel in sorted(self.texts):
            code = self.texts[rel][1]
            m = re.search(r"^(?:static\s+|inline\s+)*(?:constexpr\s+|const\s+)+(?:\w+::)*(\w+)\s+%s\s*\[[^\]]*\]\s*=\s*\{" %
                          re.escape(name), code, re.M)
            if m is not None:
                self.touch(rel)
                open_ = m.end() - 1
                return m.group(1), [x for x in _split_top(code[open_ + 1:_match_brace(code, open_)]) if x]
        return None

    def make_object(self, type_name, item, env=None):
        """The object an aggregate initialiser `{a, b, .m = c}` of struct `type_name` denotes, its listed members evaluated
        in `env`: every member the list does not name takes its default; a value the reader cannot reduce is None, and
        `exprs` keeps the text and environment of each listed member (what a run-time fact reports as its name).  None when
        the struct or the item is not readable."""
        info = self.struct_info(type_name)
        text = " ".join(item.split())
        if info is None or not (text.startswith("{") and text.endswith("}")):
            return None
        env = env or {}
        values, exprs = {}, {}
        for member, default, scalar, typ in info["members"]:
            if not scalar:
                values[member] = None
            elif default:
                values[member] = self.ev(default, {})
            else:
                values[member] = False if typ == "bool" else (0.0 if typ in ("float", "double") else 0)   # value-initialised
        for idx, part in enumerate(_split_top(text[1:-1])):
            dm = re.match(r"^\.\s*(\w+)\s*=\s*(.+)$", part, re.S)
            if dm is not None:
                member, expr = dm.group(1), dm.group(2)
            elif idx < len(info["members"]):
                member, expr = info["members"][idx][0], part
            else:
                continue
            values[member] = self.ev(expr, env)
            exprs[member] = (expr.strip(), env)
        return {"type": type_name, "members": values, "exprs": exprs}

    def call_scalar(self, name, args, depth):
        """The value of a call inside an expression: std::to_string / std::string / std::move, or a tree function whose
        body is one `return <expr>;`."""
        base = name.split("::")[-1]
        if base == "to_string":
            return None if not args or args[0] is None or isinstance(args[0], str) else str(int(args[0]))
        if base in ("string", "move"):
            return args[0] if len(args) == 1 and isinstance(args[0], str if base == "string" else (str, int, bool)) \
                else None
        if depth > 8:
            return None
        c = self.pick(base, len(args))
        if c is None or "void" in c["ret"].split():
            return None
        body = self.texts[c["rel"]][1][c["start"]:c["end"]]
        m = re.match(r"^\s*return\s+([^;]+);\s*$", body)
        if m is None:
            return None
        self.touch(c["rel"])
        env = {p[1]: ("v", a) for p, a in zip(c["params"], args)}
        return self.ev(m.group(1), env, depth + 1)

    def resolve_text(self, expr, env):
        """(text, env) of `expr` with `std::move(x)` unwrapped and a name bound to an expression replaced by it."""
        e = " ".join(expr.split())
        for _ in range(12):
            m = re.match(r"^std::move\(\s*(.+)\s*\)$", e)
            if m is not None:
                e = m.group(1).strip()
                continue
            if re.match(r"^[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*$", e):
                ent = env.get(e) or env.get(e.split("::")[-1])
                if ent is not None:
                    if ent[0] == "e":
                        e, env = " ".join(ent[1].split()), ent[2]
                        continue
                    if ent[0] == "o":
                        break
                    v = ent[1]
                    return ({True: "true", False: "false"}[v] if isinstance(v, bool) else
                            ('"%s"' % v if isinstance(v, str) else str(v))), env
            mm = re.match(r"^([A-Za-z_]\w*)\s*\.\s*(\w+)$", e)
            if mm is not None:
                # `isa.fp16` of a parameter bound to `AclNeonIsa{has(FLOAT16_COMPUTE), ..}`: the member's own expression
                obj = self.object_binding(mm.group(1), env)
                member = (obj or {}).get("exprs", {}).get(mm.group(2))
                if member is not None:
                    e, env = " ".join(member[0].split()), member[1]
                    continue
            break
        return e, env

    def vector_value(self, expr, env, profile, names=None):
        """tuple of the item texts of a braced list expression (a bound name, `std::move(x)`, another profile
        field, a tree function returning one braced list), None when it is not readable.  `names` (v14: the names the profile
        being read goes by): when given, a `<name>.<field>` of any other receiver is not this profile's list and is not read."""
        text, env2 = self.resolve_text(expr, env)
        if text.startswith("{") and text.endswith("}"):
            inner = text[1:-1].strip()
            return tuple(_split_top(inner)) if inner else ()
        m = re.match(r"^(\w+)(?:\s*\[\s*(\d+)\s*\])?\s*\.\s*(\w+)$", text)
        if m is not None and profile is not None and m.group(3) in profile["key"] and (
                names is None or m.group(1) + ("[%s]" % m.group(2) if m.group(2) is not None else "") in names):
            k = profile["key"][m.group(3)]
            return k["value"] if k["static"] and isinstance(k["value"], tuple) else None
        m = re.match(r"^(?:[\w:]+::)?(\w+)\s*\((.*)\)$", text, re.S)
        if m is not None:
            args = _split_top(m.group(2))
            c = self.pick(m.group(1), len(args))
            if c is not None:
                body = self.texts[c["rel"]][1][c["start"]:c["end"]]
                rm = re.match(r"^\s*return\s+(\{.*\})\s*;\s*$", body, re.S) or re.match(
                    r"^\s*(?:using\s+[^;]+;\s*)*static\s+const\s+std::vector\s*<[^>]*>\s+(\w+)\s*=\s*(\{.*\})\s*;\s*"
                    r"return\s+\1\s*;\s*$", body, re.S)
                if rm is not None:
                    self.touch(c["rel"])
                    return self.vector_value(rm.group(rm.lastindex),
                                             {p[1]: ("e", a, env2) for p, a in zip(c["params"], args)}, profile)
        return None

    # -- field writes ------------------------------------------------------
    def write_field(self, profile, field, expr, env, path, where):
        """`<profile>.<field> = expr` under the guard texts `path` ([] = unconditional): the capability fact
        DeviceProfile::has reads (HOLDS / ABSENT when the expression folds to a constant, otherwise the named condition
        carrying its text; under a guard a fact stays what it was only if the new value is the same) and the member
        DeviceProfile::profileKey serializes."""
        if field == "floatEnvironment":
            # `profile.floatEnvironment = FloatEnvironment();` puts every float-environment member back to its header default
            if re.match(r"^(?:\w+::)*FloatEnvironment\s*(?:\(\s*\)|\{\s*\})$", " ".join(expr.split())):
                for name, member in sorted(self.members.items()):
                    if name.startswith("floatEnvironment.") and member["kind"] == "bool" and member["explicit"]:
                        self.write_field(profile, name, "true" if member["default"] else "false", env, path, where)
            return
        spec = self.members.get(field)
        if spec is None or spec["kind"] == "other":
            return
        kind = spec["kind"]
        text = " ".join(expr.split())
        runtime = None
        if kind == "vector":
            value = self.vector_value(text, env, profile)
        else:
            value = self.ev(text, env)
            if isinstance(value, _Enum):
                value = None            # an enumerator is no value of a bool / int / string member
            if value is not None and kind == "bool":
                value = bool(value)
        if value is None:
            runtime = self.expand_call_text(self.resolve_text(text, env)[0])
        guards = "; ".join(path)
        key = profile["key"].get(field)
        if key is not None:
            if field not in _IDENTITY_MEMBERS:
                self.vupdate(profile, lambda _v: {field: value}, path)
            if not path:
                profile["key"][field] = {"static": value is not None, "value": value, "reason": runtime or ""}
            elif not (key["static"] and value is not None and key["value"] == value):
                profile["key"][field] = {"static": False, "value": None, "reason": "%s = %s" % (field, text)}
        cap = profile["fields"].get(field)
        if cap is not None:
            fact = value if kind != "vector" or value is None else len(value) > 0
            if path:
                if not (cap["value"] is not None and fact is not None and cap["value"] == fact):
                    profile["fields"][field] = {"value": None, "reason": "%s = %s" % (
                        field, self.expand_call_text(text) if fact is None else text), "guards": guards,
                                                "where": where}
            else:
                profile["fields"][field] = {"value": fact, "reason": runtime if fact is None else "%s = %s" % (field, text),
                                            "guards": "", "where": where}

    def expand_call_text(self, text):
        """`f(args)` of a tree function whose body is one `return <expr>;` as `f(args) = <expr> (file:line of f)`, so a
        run-time fact names the predicate it is, not just the call; any other text unchanged."""
        m = re.match(r"^(?:[\w:]+::)?(\w+)\s*\((.*)\)$", text, re.S)
        if m is None:
            return text
        c = self.pick(m.group(1), len(_split_top(m.group(2))))
        if c is None or "void" in c["ret"].split():
            return text
        rm = re.match(r"^\s*return\s+([^;]+);\s*$", self.texts[c["rel"]][1][c["start"]:c["end"]])
        if rm is None:
            return text
        self.touch(c["rel"])
        return "%s = %s (%s)" % (text, " ".join(rm.group(1).split()), self.where(c["rel"], c["start"]))

    def vector_op(self, profile, field, op, arg, env, path, where, items=None, front=False, label=None):
        """`<profile>.<field>.clear()` / `.push_back(arg)` of a vector member (v14: also an `insert` / `emplace` of `items` at
        the end or, with `front`, the beginning of the list, which `list_method` reduces to this).  The capability fact is
        `!<field>.empty()`.  After the last unconditional write (a `clear()`, an assignment, an unguarded push_back: a
        push_back leaves the list non-empty whatever it held) the fact is what that write left; every guarded op after
        it is kept (state["vec"]) and the fact is derived from all of them (vector_state), not from the last one.  `items`
        (default: the one item `arg`) are the elements an op `push_back` adds, `label` the statement as the table shows it."""
        spec = self.members.get(field)
        if spec is None or spec["kind"] != "vector":
            return
        key = profile["key"].get(field)
        cap = profile["fields"].get(field)
        known = key is not None and key["static"] and isinstance(key["value"], tuple)
        arg_text = " ".join(arg.split())
        added = tuple(items) if items is not None else (arg_text,)
        text = label or "%s.%s(%s)" % (field, op, arg_text)
        merge = (lambda old: added + old) if front else (lambda old: old + added)
        if op == "clear":
            new = ()
        else:
            new = merge(key["value"]) if known else None
        if key is not None:
            self.vupdate(profile, (lambda _v: {field: ()}) if op == "clear" else (
                lambda v: {field: merge(v[field]) if isinstance(v.get(field), tuple) else None}), path)
            if not path:
                profile["key"][field] = {"static": new is not None, "value": new, "reason": text}
            elif not (known and new == key["value"]):
                profile["key"][field] = {"static": False, "value": None, "reason": text}
        if cap is None:
            return
        if not path:
            profile["fields"][field] = {"value": op == "push_back", "reason": text, "guards": "", "where": where}
            return
        vec = cap.get("vec")
        base_state = dict(vec["baseState"]) if vec is not None else {k: v for k, v in cap.items() if k != "vec"}
        events = (list(vec["events"]) if vec is not None else []) + [
            {"op": op, "arg": arg_text, "label": text, "guards": list(path), "where": where}]
        profile["fields"][field] = self.vector_state(field, base_state, events)

    @staticmethod
    def vector_state(field, base, events):
        """The capability fact `!<field>.empty()` of a list whose state after its last unconditional write is `base` (a
        capability fact state: {"value", "reason", "guards", "where"}) followed by the guarded ops `events` ([{"op":
        "push_back" | "clear", "arg", "guards": [guard text], "where"}], in source order).  A list that is non-empty
        and is only pushed to stays non-empty; one that is empty and is only cleared stays empty; one that is empty and
        only pushed to is non-empty iff some push_back runs, the OR of the guards of its push_backs (the guards every
        push shares, such as an early return before them, stated once; `= <condition>` when each push is under one
        `if` and the conditions fold into one).  Any other mix (a guarded clear after a guarded push, a base that is not
        known) is the named condition listing the ops in order."""
        value = base["value"]
        pushes = [e for e in events if e["op"] == "push_back"]
        clears = [e for e in events if e["op"] == "clear"]
        if (value is True and not clears) or (value is False and not pushes):
            return dict(base)
        last = events[-1]
        vec = {"base": value, "baseState": dict(base), "events": events}
        if value is False and not clears:
            parts = [list(e["guards"]) for e in pushes]
            common = [g for g in parts[0] if all(g in p for p in parts)]
            alts = []
            for p in parts:
                alt = [g for g in p if g not in common]
                if alt not in alts:
                    alts.append(alt)
            if any(not alt for alt in alts):
                # a push that only the shared guards govern: non-empty exactly when they hold
                return {"value": None, "reason": "%s non-empty" % field, "guards": "; ".join(common),
                        "where": pushes[0]["where"], "vec": vec}
            if len(alts) == 1:
                return {"value": None, "reason": "%s non-empty" % field, "guards": "; ".join(common + alts[0]),
                        "where": pushes[0]["where"], "vec": vec}
            conds = [_guard_condition(alt[0]) if len(alt) == 1 else None for alt in alts]
            normal = _or_condition(conds) if all(c is not None for c in conds) else None
            alt_text = " OR ".join(" AND ".join(alt) for alt in alts)
            return {"value": None, "reason": "%s non-empty%s" % (field, " = %s" % normal if normal else ""),
                    "guards": "; ".join(common + ["any push_back runs: %s" % alt_text]),
                    "where": pushes[0]["where"], "vec": vec}
        listing = "; ".join("%s%s" % (e.get("label") or "%s.%s(%s)" % (field, e["op"], e["arg"]),
                                      " IF " + "; ".join(e["guards"]) if e["guards"] else "") for e in events)
        return {"value": None, "reason": "%s after %s" % (field, listing), "guards": "", "where": last["where"],
                "vec": vec}

    # -- v14: every statement that changes a list member ---------------------------------------------------------------
    def list_fields(self):
        """The std::vector members of DeviceProfile.h (storageTypes, computeTypes, matrixUnitTypes, atomicTypes, quantizedFormats,
        apis, and any a later header adds), read from the header's own struct."""
        if self._list_fields is None:
            self._list_fields = sorted(n for n, s in self.members.items() if s["kind"] == "vector" and "." not in n)
        return self._list_fields

    def list_pattern(self):
        if self._list_ref is None:
            self._list_ref = re.compile(r"(?<![\w.>])(\w+)(?:\s*\[\s*(\d+)\s*\])?\s*(?:\.|->)\s*(%s)\b" % "|".join(
                re.escape(f) for f in self.list_fields()))
        return self._list_ref

    @staticmethod
    def list_target(var, index=None):
        """The receiver test of scan_list_refs for the profile `var` (the `profiles[<index>]` element of a canonical list
        included)."""
        def target(name, idx):
            return (name == var and idx is None) or (name == "profiles" and idx is not None and index is not None and
                                                      int(idx) == index and var.startswith("profiles["))
        return target

    @staticmethod
    def alias_target(aliases):
        """The receiver test of scan_list_refs for a body that reaches the profile through the names `aliases`."""
        return lambda name, idx: idx is None and name in aliases

    def scan_list_refs(self, code, start, end, is_target, statement=True):
        """[occurrence] of the references `<profile>.<list member>` (receiver accepted by `is_target(name, index text)`) in
        code[start:end], in order.  An occurrence is {"offset", "field", "ref", "kind", ..} with kind "assign" (`= value`:
        write_field / assign_apis own it), "method" (a method statement this reader executes: "method", "args", "end", "text"),
        "read", "noop", or "unexecuted" ("why", "text": the statement).  `statement`: code[start:end] is statements, so a method
        call that starts one is a statement; False for an expression (an `if` condition, a returned value), where a method that
        changes the list is not a form this reader executes.  The arguments of a method statement belong to it and are not
        scanned again."""
        out = []
        pat = self.list_pattern()
        pos = start
        while True:
            m = pat.search(code, pos, end)
            if m is None:
                return out
            pos = m.end()
            if not is_target(m.group(1), m.group(2)):
                continue
            occ = self.classify_list_ref(code, start, m.start(), m.end(), end, statement)
            occ["offset"] = m.start()
            occ["field"] = m.group(3)
            occ["ref"] = re.sub(r"\s+", "", code[m.start():m.end()]).replace("->", ".")
            if occ["kind"] == "method":
                occ["text"] = " ".join(code[m.start():occ["end"]].split())
                pos = occ["end"]
            elif occ["kind"] == "unexecuted":
                occ["text"] = self.list_statement_text(code, start, m.start(), end)
                occ["stmt"] = _statement_text_start(code, start, m.start())
            out.append(occ)

    @staticmethod
    def list_statement_text(code, lo, o, hi):
        """The statement around code[o] on one line, as the table shows it (without the braceless `if` / `else` / loop head or the
        `case` label that governs it)."""
        a = _statement_text_start(code, lo, o)
        head = re.compile(r"(?:if|while|for|switch)\s*\(").match(code, a, hi)
        if head is not None:                    # the reference is in the head of a compound statement: the head is the text
            try:
                close = _paren_close(code, head.end() - 1)
            except JoinError:
                close = -1
            end = close + 1 if close >= o else None
        else:
            end = None
        if end is None:
            b = code.find(";", o, hi)
            end = b + 1 if b >= 0 else hi
        text = " ".join(code[a:end].split())
        return text if len(text) <= 200 else text[:197] + "..."

    def classify_list_ref(self, code, lo, o, e, hi, statement):
        """How the reference to a list member at code[o:e] is used (the statements being code[lo:hi]): see scan_list_refs."""
        def unexecuted(why):
            return {"kind": "unexecuted", "why": why}

        k = _skip_ws(code, e, hi)
        tail = code[k:hi]
        am = _ASSIGN_OP.match(tail)
        if am is not None:
            if am.group(0) == "=":
                if statement and _statement_start(code, lo, o):
                    return {"kind": "assign"}       # a statement `<profile>.<list> = value;`: write_field / assign_apis own it
                return unexecuted("an assignment inside an expression (a chained assignment, a condition, an argument) is not a "
                                  "form this reader executes")
            return unexecuted("a compound assignment (`%s`) is not a form this reader executes" % am.group(0))
        mm = re.match(r"(?:\.|->)\s*(\w+)\s*\(", tail)
        if mm is not None:
            method = mm.group(1)
            open_idx = k + mm.end() - 1
            try:
                close = _paren_close(code, open_idx)
            except JoinError:
                return unexecuted("the parentheses of `%s(` do not close" % method)
            if method in _LIST_EXECUTED:
                semi = _skip_ws(code, close + 1, hi)
                if statement and _statement_start(code, lo, o) and semi < hi and code[semi] == ";":
                    return {"kind": "method", "method": method, "args": _split_top(code[open_idx + 1:close]),
                            "end": semi + 1}
                return unexecuted("`%s` is used inside an expression, not as a statement of its own" % method)
            if method in _LIST_NOOP:
                return {"kind": "noop"}
            if method in _LIST_READS:
                return {"kind": "read"}
            if method in _LIST_ELEMENTS:
                if _ASSIGN_AFTER.match(code[close + 1:hi]):
                    return unexecuted("an element of the list is assigned through `%s()`" % method)
                return self.list_value_use(code, lo, o)
            if method in _LIST_ITERATORS:
                return self.list_iterator_use(code, lo, o, method, close, hi)
            return unexecuted("the method `%s` is not a form this reader executes" % method)
        if tail.startswith("["):
            close = _bracket_close(code, k)
            if close < 0 or _ASSIGN_AFTER.match(code[close + 1:hi]):
                return unexecuted("an element of the list is assigned")
        return self.list_value_use(code, lo, o)

    def list_value_use(self, code, lo, o):
        """A reference to a list that is used as a value (not assigned, not called through): a read when it is copied, compared,
        returned or handed to something that only reads it; a form this reader does not execute when a non-const reference or
        pointer is bound to it, its address is taken or it is handed to a call that may change it."""
        def unexecuted(why):
            return {"kind": "unexecuted", "why": why}

        before = _code_before(code, lo, o)
        if not before or before[-1] in ";{}":
            return {"kind": "read"}
        ch = before[-1]
        if ch == "&" and not before.endswith("&&"):
            return unexecuted("the address of the list is taken")
        if ch == "=":
            if re.search(r"[=!<>]=$", before):
                return {"kind": "read"}
            decl = before[max(before.rfind(";"), before.rfind("{"), before.rfind("}")) + 1:]
            if re.search(r"[&*]\s*\w+\s*=$", decl) and not re.search(r"\bconst\b", decl):
                return unexecuted("a non-const reference or pointer is bound to the list")
            return {"kind": "read"}
        if ch in "(,":
            return self.list_argument_use(code, lo, o)
        if ch == ":" and not before.endswith("::"):
            fm = re.search(r"\bfor\s*\(([^;()]*)\s*:$", before)
            if fm is not None and "&" in fm.group(1) and not re.search(r"\bconst\b", fm.group(1)):
                return unexecuted("a range-for binds a non-const reference to the elements")
            return {"kind": "read"}
        if re.search(r"\b(?:return|throw)$", before) or ch in "!<>?+-*/%|^~)]&":
            return {"kind": "read"}
        return unexecuted("a use of the list this reader does not classify")

    def list_argument_use(self, code, lo, o):
        """The reference at code[o] is an argument of a call: a read when the callee only reads it."""
        for name, index, count in _enclosing_calls(code, lo, o):
            if name in _ITERATOR_CALLS:
                continue
            if self.call_reads_argument(name, index, count):
                return {"kind": "read"}
            return {"kind": "unexecuted", "why": "the list is handed to `%s(...)` (argument %d), which this reader does not "
                                                  "know to only read it" % (name, index + 1)}
        return {"kind": "read"}

    def list_iterator_use(self, code, lo, o, method, close, hi):
        """The reference at code[o:close + 1] is `<list>.begin()` / `.end()`: a read as an operand of a comparison (`it !=
        l.end()`) or an argument of a read-only algorithm (`std::find(l.begin(), l.end(), x)`); held in a variable or dereferenced,
        it can change the list."""
        for name, index, count in _enclosing_calls(code, lo, o):
            if name in _ITERATOR_CALLS:
                continue
            if name in _READ_ONLY_CALLS:
                return {"kind": "read"}
            return {"kind": "unexecuted", "why": "an iterator of the list is handed to `%s(...)`, which this reader does "
                                                  "not know to only read it" % name}
        if re.search(r"(?:[=!<>]=|<|>)$", _code_before(code, lo, o)) or re.match(r"\s*(?:[=!<>]=|<(?!<)|>(?!>))",
                                                                                code[close + 1:hi]):
            return {"kind": "read"}
        return {"kind": "unexecuted", "why": "`%s()` of the list is held or dereferenced outside a read-only algorithm" % method}

    def call_reads_argument(self, name, index, count):
        """True when the call `name(<count arguments>)` only reads its argument number `index`: a standard read-only algorithm, or a
        function the tree defines or declares whose every overload of that arity takes the parameter by value or `const`."""
        if name in _READ_ONLY_CALLS:
            return True
        defs = [c for c in self.callees(name) + self.declarations(name)
                if sum(1 for p in c["params"] if not p[2]) <= count <= len(c["params"])]
        if not defs:
            return False
        for c in defs:
            ptype = c["params"][index][0]
            if ("&" in ptype or "*" in ptype) and not re.search(r"\bconst\b", ptype):
                return False
        return True

    def list_method(self, profile, field, method, args, env, path, where, text, ref, names):
        """Execute one method statement on a list member (a "method" occurrence of scan_list_refs) under the guard texts `path`:
        `clear()`, `push_back(x)` / `emplace_back(x)`, `insert(<begin() | end()>, ..)` / `emplace(..)` and `assign(..)`.  A
        statement whose elements this reader cannot reduce makes the member UNDECIDABLE on this path (unexecuted_list_use)."""
        spec = self.members.get(field)
        if spec is None or spec["kind"] != "vector":
            return
        if field == "apis":
            self.apis_method(profile, method, args, env, path, where, text, ref)
            return
        if method == "clear":
            if args:
                self.unexecuted_list_use(profile, field, text, path, where, "`clear` takes no argument")
            else:
                self.vector_op(profile, field, "clear", "", env, path, where)
            return
        if method in ("push_back", "emplace_back"):
            if len(args) != 1:
                self.unexecuted_list_use(profile, field, text, path, where, "`%s` of %d arguments" % (method, len(args)))
            else:
                self.vector_op(profile, field, "push_back", args[0], env, path, where)
            return
        got = self.list_items(profile, field, method, args, env, ref, names)
        if isinstance(got, str):
            self.unexecuted_list_use(profile, field, text, path, where, got)
        elif method == "assign":
            self.write_field(profile, field, "{%s}" % ", ".join(got[1]), env, path, where)
        elif got[1]:
            self.vector_op(profile, field, "push_back", ", ".join(got[1]), env, path, where, items=got[1], front=got[0],
                           label="%s.%s(%s)" % (field, method, ", ".join(args)))

    def list_items(self, profile, field, method, args, env, ref, names):
        """(front, items) of the `insert` / `emplace` / `assign` statement `method(args)` on the list `ref`: the elements it adds
        (assign: the new content) and whether they go in front, or the reason it is not one this reader reduces.  The position of
        an insert is the begin() or end() of that list; the elements are a braced list, one value, `n, value` with a count that
        folds, or the begin() / end() pair of a list this reader knows."""
        front = False
        rest = list(args)
        if method in ("insert", "emplace"):
            if not rest:
                return "`%s` has no position" % method
            pos = re.sub(r"\s+", "", rest[0]).replace("->", ".")
            pm = re.match(r"^(.+)\.c?(begin|end)\(\)$", pos)
            if pm is None or pm.group(1) != ref:
                return "the position `%s` is not the begin() or end() of `%s`" % (rest[0], ref)
            front = pm.group(2) == "begin"
            rest = rest[1:]
            if method == "emplace":
                return (front, (rest[0],)) if len(rest) == 1 else "`emplace` of %d element arguments" % len(rest)
        if len(rest) == 1:
            arg = rest[0]
            try:
                braced = arg.startswith("{") and arg.endswith("}") and _match_brace(arg, 0) == len(arg) - 1
            except JoinError:
                braced = False
            if braced:
                inner = arg[1:-1].strip()
                return front, (tuple(_split_top(inner)) if inner else ())
            if method == "assign":
                return "`assign(%s)` is not a braced list" % arg
            return front, (arg,)
        if len(rest) == 2:
            first, last = rest
            fm = re.match(r"^(.+?)\s*\.\s*c?begin\s*\(\s*\)$", first, re.S)
            lm = re.match(r"^(.+?)\s*\.\s*c?end\s*\(\s*\)$", last, re.S)
            if fm is not None and lm is not None and re.sub(r"\s+", "", fm.group(1)) == re.sub(r"\s+", "", lm.group(1)):
                value = self.vector_value(fm.group(1), env, profile, names)
                if value is None:
                    return "the elements of `%s` are not a list this reader knows" % fm.group(1)
                return front, value
            count = self.ev(first, env)
            if isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 64:
                return front, (last,) * count
            return "`%s` copies of `%s`: the count does not fold to a small integer" % (first, last)
        return "`%s` of %d arguments" % (method, len(args))

    def apis_method(self, profile, method, args, env, path, where, text, ref):
        """The method statements on `apis`: `clear()`, `push_back({name, revision})` / `emplace_back(name, revision)`,
        `insert(end(), {{name, revision}, ..})` / `emplace(end(), name, revision)` and `assign({..})`; any other form leaves the
        list a run-time value (unexecuted_list_use)."""
        guards = "; ".join(path)
        if method == "clear" and not args:
            if not path:
                profile["apis"] = []
            else:
                profile["apisRuntime"] = {"expr": "apis.clear()", "where": where, "guards": guards}
            return
        if method in ("push_back", "emplace_back") and args:
            self.add_api(profile, ", ".join(args), env, where, guards)
            return
        if method == "assign" and len(args) == 1:
            self.assign_apis(profile, args[0], env, where, path)
            return
        if method in ("insert", "emplace") and len(args) >= 2:
            pos = re.sub(r"\s+", "", args[0]).replace("->", ".")
            if pos in (ref + ".end()", ref + ".cend()"):
                try:
                    entries = self.apis_entries("{%s}" % ", ".join(args[1:]) if method == "emplace" else args[1], env, None)
                except _Unreducible as exc:
                    self.unexecuted_list_use(profile, "apis", text, path, where, "the entries %s are not a value this reader "
                                                                                 "reduces" % exc)
                    return
                for ent in entries:
                    profile["apis"].append(dict(ent, guards="; ".join(x for x in (guards, ent["guards"]) if x), where=where))
                return
            self.unexecuted_list_use(profile, "apis", text, path, where, "the position `%s` is not the end() of `%s`" % (
                args[0], ref))
            return
        self.unexecuted_list_use(profile, "apis", text, path, where, "the method `%s` of %d arguments is not a form this "
                                                                     "reader executes on apis" % (method, len(args)))

    def note_unexecuted(self, profile, field, text, guards, where, why):
        """Keep a list statement this reader does not execute: profile["unexecuted"] ({"field", "text", "where", "guards",
        "reason"}, one per statement and member), or, with no profile to carry it (a value function's own list), the reader's
        own `unexecuted_sites`."""
        record = {"field": field, "text": text, "where": where, "guards": guards, "reason": why}
        if profile is None:
            self.unexecuted_sites.setdefault((where, text), record)
            return
        seen = profile.setdefault("unexecuted", [])
        if not any(r["where"] == where and r["text"] == text and r["field"] == field for r in seen):
            seen.append(record)

    def alias_bound(self, profile, alias, text, path, where):
        """A non-const reference or pointer `alias` is bound to the whole profile in the statements the profile is built with:
        what is done through it is not followed, so every list member is UNDECIDABLE on the paths the binding is on, and the
        binding is kept (one statement, field `<every list member>`)."""
        why = "the non-const alias `%s` of the profile is bound here: the statements through it are not followed" % alias
        self.note_unexecuted(profile, _EVERY_LIST_MEMBER, text, "; ".join(path), where, why)
        for field in self.list_fields():
            self.unexecuted_list_use(profile, field, text, path, where, why, note=False)

    def unexecuted_list_use(self, profile, field, text, path, where, why, note=True):
        """A statement that changes (or may change) the list member `field` in a form this reader does not execute: the member is
        UNDECIDABLE on the paths the statement is on -- a run-time value, never the value it had before the statement and never
        a guess -- and the statement is kept with its file:line (note_unexecuted)."""
        guards = "; ".join(path)
        if note:
            self.note_unexecuted(profile, field, text, guards, where, why)
        if field == "apis":
            profile["apisRuntime"] = {"expr": text, "where": where, "guards": guards}
            return
        reason = "%s after `%s` (%s), a form this reader does not execute: %s" % (field, text, where, why)
        if profile["key"].get(field) is not None:
            self.vupdate(profile, lambda _v: {field: None}, path)
            profile["key"][field] = {"static": False, "value": None, "reason": reason}
        if profile["fields"].get(field) is not None:
            profile["fields"][field] = {"value": None, "reason": reason, "guards": guards, "where": where}

    def audit_expression(self, run, text, path, where):
        """The references to a list member of the profile of `run` in an expression the run path only evaluates (an `if` condition,
        a returned value): a read when the list is compared, measured or searched; anything that could change it (a method that
        changes it, an assignment, a non-const binding) is a form this reader does not execute -- the member is UNDECIDABLE on
        this path and the statement is kept (unexecuted_list_use)."""
        if run.profile is None or not run.aliases:
            return
        for occ in self.scan_list_refs(text, 0, len(text), self.alias_target(run.aliases), statement=False):
            if occ["kind"] == "unexecuted":
                self.unexecuted_list_use(run.profile, occ["field"], occ["text"], path, where, occ["why"])

    def mark_unknown(self, profile, reason, guards, where, fields=None):
        """Every capability fact (or the named `fields`) the reader cannot reduce: the named condition `reason`.  A call
        without `fields` replaces the whole profile with something unread: counted in profile["unknownWrites"]."""
        if fields is None:
            profile["unknownWrites"] = profile.get("unknownWrites", 0) + 1
        names = [n for n in (fields if fields is not None else list(profile["key"])) if n in profile["key"] and
                 n not in _IDENTITY_MEMBERS] + (["apis"] if fields is None else [])
        self.vupdate(profile, lambda _v: dict((n, None) for n in names), [g for g in (guards or "").split("; ") if g])
        for field in (fields if fields is not None else list(profile["fields"])):
            if field in profile["fields"]:
                profile["fields"][field] = {"value": None, "reason": reason, "guards": guards, "where": where}
        for name in (fields if fields is not None else list(profile["key"])):
            if name in profile["key"]:
                profile["key"][name] = {"static": False, "value": None, "reason": reason}

    def write_id(self, profile, expr, env, path, where):
        """`<profile>.deviceId = expr`: the alternatives the expression denotes (id_alts); a write under a guard adds its
        alternatives to those already there (the guard may not hold), an unconditional one replaces them."""
        alts = self.id_alts(expr, env)
        if path and profile.get("idAlts"):
            alts = _dedupe_alts(profile["idAlts"] + alts)
        profile["idAlts"] = alts
        profile["id"] = _id_text(alts)
        value = self.ev(expr, env)
        if "deviceId" in profile["key"]:
            profile["key"]["deviceId"] = {"static": isinstance(value, str) and not path, "value": value,
                                          "reason": "" if isinstance(value, str) else " ".join(expr.split())}

    # -- apis ----------------------------------------------------------------
    def api_pair(self, text, env):
        m = _API_PAIR.fullmatch(text.strip())
        if m is None:
            raise _Unreducible("api entry `%s`" % text)
        nm, rv = m.group(1), m.group(2)
        name = nm[1:-1] if nm.startswith('"') else self.ev(nm, env)
        rev = self.ev(rv, env)
        return {"api": name if isinstance(name, str) else None, "apiExpr": nm,
                "revision": rev if isinstance(rev, int) and not isinstance(rev, bool) else None, "revisionExpr": rv,
                "guards": ""}

    def apis_entries(self, expr, env, run):
        """[api entry] a DeviceApi-list expression denotes: a braced list of pairs, a local list, or a call of a tree
        function that returns one (its `return`s evaluated under their own guards).  _Unreducible otherwise."""
        e = " ".join(expr.split())
        e = re.sub(r"^std::vector\s*<[^>]*>\s*(?=\{)", "", e)
        if e.startswith("{") and e.endswith("}"):
            inner = e[1:-1].strip()
            if not inner:
                return []
            items = _split_top(inner)
            if all(it.startswith("{") for it in items):
                return [self.api_pair(it, env) for it in items]
            return [self.api_pair("{" + inner + "}", env)]
        if run is not None and e in run.lists:
            if e in run.dirty:
                raise _Unreducible("list `%s` is filled in a loop" % e)
            return [dict(x) for x in run.lists[e]]
        m = re.match(r"^(?:[\w:]+::)?(\w+)\s*\((.*)\)$", e, re.S)
        if m is not None:
            return self.call_apis(m.group(1), _split_top(m.group(2)), env, run.depth if run is not None else 0)
        raise _Unreducible("`%s`" % e)

    def call_apis(self, fname, args, env, depth):
        c = self.pick(fname, len(args))
        if c is None or "DeviceApi" not in c["ret"] or depth > 6:
            raise _Unreducible("`%s(...)` is not a DeviceApi list function of the tree" % fname)
        self.touch(c["rel"])
        cenv = {p[1]: ("e", a, env) for p, a in zip(c["params"], args)}
        run = _Run(None, (), True, depth + 1)
        self.run_block(run, c["rel"], c["start"], c["end"], cenv, [])
        if run.broken:
            raise _Unreducible(run.broken)
        out = []
        for path, entries in run.rets:
            g = "; ".join(path)
            for ent in entries:
                out.append(dict(ent, guards="; ".join(x for x in (g, ent["guards"]) if x)))
        return out

    def add_api(self, profile, pair_text, env, where, guards_text):
        try:
            ent = self.api_pair("{" + pair_text.strip().lstrip("{").rstrip("}") + "}", env)
        except _Unreducible:
            profile["apisRuntime"] = {"expr": " ".join(pair_text.split()), "where": where, "guards": guards_text}
            return
        profile["apis"].append(dict(ent, guards="; ".join(x for x in (guards_text, ent["guards"]) if x), where=where))

    def assign_apis(self, profile, expr, env, where, path, run=None):
        """`<profile>.apis = expr`: an unconditional assignment replaces the list; a reducible expression contributes its
        entries (each with its own guards), anything else is the runtime-valued `apis = <expr>`."""
        guards = "; ".join(path)
        try:
            entries = self.apis_entries(expr, env, run)
        except _Unreducible:
            profile["apisRuntime"] = {"expr": " ".join(expr.split()), "where": where, "guards": guards}
            return
        if not path:
            profile["apis"] = []
            profile["apisRuntime"] = None
        for ent in entries:
            profile["apis"].append(dict(ent, guards="; ".join(x for x in (guards, ent["guards"]) if x), where=where))

    # -- function bodies ---------------------------------------------------
    def touch(self, rel):
        if rel not in self.files:
            self.files.append(rel)

    def callees(self, name):
        """[{"rel", "ret", "params", "start", "end"}] of the definitions of function `name` of the tree (a qualified
        `Class::name` definition included; `ret` is the text before the name)."""
        if name in self._callees:
            return self._callees[name]
        out = self._scan_callees(name, sorted(self.texts))
        if not out:
            # a helper the profile code calls may be defined in a graph file that never names DeviceProfile
            call = re.compile(r"(?<![\w.>])%s\s*\(" % re.escape(name))
            promoted = [rel for rel, raw in sorted(self.pool.items()) if call.search(raw)]
            for rel in promoted:
                raw = self.pool.pop(rel)
                self.texts[rel] = (raw, cs.strip_comments(raw))
            out = self._scan_callees(name, promoted)
            defining = set(c["rel"] for c in out)
            for rel in promoted:
                if rel not in defining:
                    self.pool[rel] = self.texts.pop(rel)[0]
            if defining:
                # a file that joined the tree may declare the constants, aggregates and enums a body reads
                self._consts = None
                self._aggs = None
                self._enums = None
        self._callees[name] = out
        return out

    def declarations(self, name):
        """[{"params", ...}] of the body-less declarations `Ret name(params);` of `name` in the files read: what a call
        of a function whose definition is not in the tree may do to a profile it is handed (a `const` parameter
        reads it)."""
        key = "decl:" + name
        if key not in self._callees:
            self._callees[key] = self._scan_callees(name, sorted(self.texts), ";")
        return self._callees[key]

    def _scan_callees(self, name, rels, terminator="{"):
        out = []
        pat = re.compile(r"(?<![\w.>])((?:[A-Za-z_]\w*::)*)%s\s*\(" % re.escape(name))
        for rel in rels:
            code = self.texts[rel][1]
            if name not in code:
                continue
            for m in pat.finditer(code):
                close = _paren_close(code, m.end() - 1)
                k = _skip_ws(code, close + 1, len(code))
                while True:
                    qm = re.compile(r"(?:const|noexcept|override|final)\b").match(code, k)
                    if qm is None:
                        break
                    k = _skip_ws(code, qm.end(), len(code))
                if k >= len(code) or code[k] != terminator:
                    continue
                b = max(code.rfind(";", 0, m.start()), code.rfind("{", 0, m.start()), code.rfind("}", 0, m.start()))
                seg = " ".join("\n".join(l for l in code[b + 1:m.start()].split("\n")
                                         if not l.strip().startswith("#")).split())
                if not seg or not re.match(r"^[\w:<>,\s&*]+$", seg) or re.match(r"^(?:return|else|new|delete|case|goto|"
                                                                               r"throw)\b", seg):
                    continue
                out.append({"rel": rel, "ret": seg, "params": _parse_params(code[m.end():close]), "start": k + 1,
                            "end": _match_brace(code, k) if terminator == "{" else k, "name": name})
        return out

    def pick(self, name, nargs, ret=None):
        for c in self.callees(name):
            required = sum(1 for p in c["params"] if not p[2])
            if required <= nargs <= len(c["params"]) and (ret is None or ret in c["ret"]):
                return c
        return None

    def run_return(self, run, expr, env, path):
        if not run.is_list or not expr:
            return
        try:
            run.rets.append((list(path), self.apis_entries(expr, env, run)))
        except _Unreducible as exc:
            run.broken = "return %s" % exc

    def run_block(self, run, rel, i, end, env, path):
        """Interpret the statements code[i:end] of `rel` in source order against `run`: (status, path) where status is
        "all" when every path through them returns, "maybe" when some does, else "no"; `path` is the guard texts that
        hold for what follows (an early return in a conditional adds `early return in `if (..)``).  A condition that
        folds to a constant takes (or skips) its branch outright; one that reads a runtime value is a guard text."""
        raw, code = self.texts[rel]
        env = dict(env)
        path = list(path)
        status = "no"
        while True:
            i = _skip_ws(code, i, end)
            if i >= end:
                break
            ext = _stmt_extent(code, i, end)
            st, path = self.run_stmt(run, rel, i, ext, env, path)
            if st == "all":
                return "all", path
            if st == "maybe":
                status = "maybe"
            i = ext
        return status, path

    def run_stmt(self, run, rel, i, ext, env, path):
        raw, code = self.texts[rel]
        where = self.where(rel, i)
        if code[i] == "#":
            return "no", path
        if code[i] == "{":
            return self.run_block(run, rel, i + 1, ext - 1, env, path)
        if _word_at(code, i, "if"):
            j = _skip_ws(code, i + 2, ext)
            c = _paren_close(code, j)
            cond = " ".join(code[j + 1:c].split())
            self.audit_expression(run, cond, path, where)
            b = _skip_ws(code, c + 1, ext)
            te = _stmt_extent(code, b, ext)
            k = _skip_ws(code, te, ext)
            has_else = _word_at(code, k, "else")
            eb = ee = None
            if has_else:
                eb = _skip_ws(code, k + 4, ext)
                ee = _stmt_extent(code, eb, ext)
            val = _tr(self.ev(cond, env))
            if val is True:
                return self.run_block(run, rel, b, te, env, path)
            if val is False:
                return self.run_block(run, rel, eb, ee, env, path) if has_else else ("no", path)
            taken = "inside `if (%s)` (%s)" % (cond, where)
            skipped = "not `if (%s)` (%s)" % (cond, where)
            ts, tp = self.run_block(run, rel, b, te, env, path + [taken])
            es, ep = self.run_block(run, rel, eb, ee, env, path + [skipped]) if has_else else ("no", path)
            t_maybe = ts == "maybe" or (ts == "no" and tp != path + [taken])
            e_maybe = es == "maybe" or (es == "no" and has_else and ep != path + [skipped])
            if ts == "all" and es == "all":
                return "all", path
            if ts == "all" and es == "no" and not e_maybe:
                return "no", path + ["early return in `if (%s)` (%s)" % (cond, where)]
            if es == "all" and ts == "no" and not t_maybe:
                return "no", path + ["early return in the `else` of `if (%s)` (%s)" % (cond, where)]
            if t_maybe or e_maybe or ts == "maybe" or es == "maybe" or ts == "all" or es == "all":
                return "maybe", path + ["early return in `if (%s)` (%s)" % (cond, where)]
            return "no", path
        for word in ("for", "while", "switch", "do", "try"):
            if _word_at(code, i, word):
                if word == "switch":
                    decided = self.run_switch(run, rel, i, ext, env, path)
                    if decided is not None:
                        return decided
                return self.run_compound(run, rel, i, ext, word, env, path, where)
        text = " ".join(code[i:ext].split()).rstrip(";").strip()
        if _word_at(code, i, "return"):
            self.audit_expression(run, text[6:].strip(), path, where)
            self.run_return(run, text[6:].strip(), env, path)
            return "all", path
        if _word_at(code, i, "throw"):
            return "all", path
        self.run_simple(run, rel, text, env, path, where)
        return "no", path

    def run_switch(self, run, rel, i, ext, env, path):
        """(status, path) of a `switch (cond) { case ..: .. }` whose condition folds to a value in `env` (an enum argument a
        caller bound to a constant, `HostCpuLane::OPENVINO`): the statements of the case whose label equals it are interpreted
        (a fallthrough continuing into the next sections; `default:` when no label matches; nothing when there is none), and no
        other.  None when the switch is not that shape, the condition or a label does not fold, or the selected statements
        leave the section by anything but one closing `break` (the caller then reads the switch as a loop body: everything it
        writes is a named condition)."""
        raw, code = self.texts[rel]
        sw = self.parse_switch(rel, i, ext)
        if sw is None:
            return None
        j = _skip_ws(code, i + len("switch"), ext)
        value = self.ev(" ".join(code[j + 1:_paren_close(code, j)].split()), env)
        if value is None:
            return None
        chosen, fallback = None, None
        for sec in sw["paths"]:
            for kind, text in sec["labels"]:
                if kind == "default":
                    fallback = sec
                    continue
                label = self.ev(text[len("case "):], env)
                if label is None:
                    return None
                if label == value and chosen is None:
                    chosen = sec
        chosen = chosen or fallback
        if chosen is None:
            return "no", path
        status = "no"
        for s, e in chosen["ranges"]:
            body = code[s:e].strip()
            while body.startswith("{") and _match_brace(body, 0) == len(body) - 1:
                body = body[1:-1].strip()
            leaves = re.findall(r"\b(?:break|continue|goto)\b", body)
            if len(leaves) > 1 or (leaves and not re.search(r"\bbreak\s*;\s*$", body)):
                return None
            st, path = self.run_block(run, rel, s, e, env, path)
            if st == "all":
                return "all", path
            if st == "maybe":
                status = "maybe"
        return status, path

    def run_compound(self, run, rel, i, ext, word, env, path, where):
        """A loop / switch / try: every profile fact it writes is a named condition (inside `for (...)`), a list it
        pushes to is not reducible; a `return` inside makes what follows conditional."""
        raw, code = self.texts[rel]
        if word == "for":
            unrolled = self.unroll_for(run, rel, i, ext, env, path)
            if unrolled is not None:
                return unrolled
        head = " ".join(code[i:min(ext, i + 90)].split()).split("{")[0].strip()
        guard = "inside `%s` (%s)" % (head, where)
        body = code[i:ext]
        if run.profile is not None and run.aliases:
            names = "|".join(re.escape(a) for a in sorted(run.aliases))
            body = re.sub(r"\b(%s)\s*->" % names, r"\1.", body)
            export = self.export_loop(code, i, ext) if word == "for" else None
            for m in re.finditer(r"(?<![\w.])\*?\s*(?:%s)\s*=(?!=)\s*([^;]+);" % names, body):
                if _strip_ref(m.group(1)) in run.aliases or self.is_memo_read(run, m.group(1)):
                    continue
                if export is not None and " ".join(m.group(1).split()) == export[0]:
                    self.bind_export_profile(run.profile, rel, i, export, path + [guard], where)
                    continue
                self.mark_unknown(run.profile, "profile assigned from `%s` inside `%s`" % (" ".join(m.group(1).split()),
                                                                                           head), "; ".join(path + [guard]),
                                  where)
            for m in re.finditer(r"\b(?:%s)\s*\.\s*(\w+)\s*=(?!=)" % names, body):
                if m.group(1) == "apis":
                    run.profile["apisRuntime"] = {"expr": "<%s>" % head, "where": where, "guards": guard}
                else:
                    self.mark_unknown(run.profile, "%s written inside `%s`" % (m.group(1), head),
                                      "; ".join(path + [guard]), where, [m.group(1)])
            # v14: a list member the loop changes by any method statement (or by a form this reader does not execute: that one is
            # kept with its own file:line) is a named condition, as every other fact the loop writes
            for occ in self.scan_list_refs(code, i, ext, self.alias_target(run.aliases)):
                if occ["kind"] not in ("method", "unexecuted"):
                    continue
                if occ["kind"] == "unexecuted":
                    self.note_unexecuted(run.profile, occ["field"], occ["text"], "; ".join(path + [guard]),
                                         self.where(rel, occ["stmt"]), occ["why"])
                if occ["field"] == "apis":
                    run.profile["apisRuntime"] = {"expr": "<%s>" % head, "where": where, "guards": guard}
                else:
                    self.mark_unknown(run.profile, "%s written inside `%s`" % (occ["field"], head),
                                      "; ".join(path + [guard]), where, [occ["field"]])
            for m in re.finditer(r"\b(?:%s)\s*\.\s*floatEnvironment\s*\.\s*(\w+)\s*=(?!=)" % names, body):
                self.mark_unknown(run.profile, "floatEnvironment.%s written inside `%s`" % (m.group(1), head),
                                  "; ".join(path + [guard]), where, ["floatEnvironment." + m.group(1)])
            for m in re.finditer(r"(?<![\w.>])((?:\w+::)*\w+)\s*\(([^;]*)\)\s*;", body):
                args = _split_top(m.group(2))
                if any(_strip_ref(a) in run.aliases for a in args):
                    self.exec_call(run, m.group(1), args, env, path + [guard], where)
        # a list the loop fills: every push of a literal-named entry is a guarded entry (its revision is a value only
        # when it does not read what the loop declares); a push whose name is not a literal makes the list unreadable
        declared = set(re.findall(r"(?:\bauto|\bint|\blong|\bsize_t|\bunsigned|\bint64_t|\bbool|\w+::\w+)\s*&{0,2}\s*"
                                  r"(\w+)\s*(?:=|:(?!:)|\{|;|\))", body))
        env_loop = dict(env)
        for n in declared:
            env_loop[n] = ("v", None)
        for m in re.finditer(r"\b(\w+)\s*\.\s*(?:push_back|emplace_back)\s*\(((?:[^()]|\([^()]*\))*)\)", body):
            if m.group(1) not in run.lists:
                continue
            try:
                ent = self.api_pair("{" + m.group(2).strip().lstrip("{").rstrip("}") + "}", env_loop)
            except _Unreducible:
                run.dirty.add(m.group(1))
                continue
            if ent["api"] is None:
                run.dirty.add(m.group(1))
                continue
            run.lists[m.group(1)].append(dict(ent, guards="; ".join(path + [guard]), where=where))
        if run.lists:
            # v14: any other method on a local list the loop touches (clear, insert, erase, assign, ...) is not a form this reader
            # executes: the list is a run-time value (a profile that takes it gets `apis` as a run-time value), the statement kept
            for m in re.compile(r"(?<![\w.>])(\w+)\s*\.\s*(\w+)\s*\(").finditer(code, i, ext):
                if m.group(1) in run.lists and m.group(2) not in ("push_back", "emplace_back") and \
                        m.group(2) not in _LIST_READS and m.group(2) not in _LIST_NOOP:
                    run.dirty.add(m.group(1))
                    self.note_unexecuted(None, m.group(1), self.list_statement_text(code, i, m.start(), ext),
                                         "; ".join(path + [guard]), self.where(rel, m.start()),
                                         "the method `%s` of the local list `%s` inside `%s` is not a form this reader executes" % (
                                             m.group(2), m.group(1), head))
        if re.search(r"\breturn\b", body):
            return "maybe", path + ["early return in `%s` (%s)" % (head, where)]
        return "no", path

    _EXPORT_FOR = re.compile(r"^(?:const\s+)?(?:(?:\w+::)*DeviceProfile|auto)\s*&{0,2}\s*(\w+)\s*:\s*"
                             r"(?:\w+::)*artifactExportProfiles\s*\((.*)\)$", re.S)

    def export_loop(self, code, i, ext):
        """(loop variable, engine expression) of the range-for at code[i] when it is `for (const DeviceProfile& v :
        artifactExportProfiles(<engine>))`, else None."""
        j = _skip_ws(code, i + 3, ext)
        if j >= ext or code[j] != "(":
            return None
        m = self._EXPORT_FOR.match(" ".join(code[j + 1:_paren_close(code, j)].split()))
        return None if m is None else (m.group(1), m.group(2).strip())

    def bind_export_profile(self, profile, rel, off, export, path, where):
        """`*profile = <v>;` inside `for (const DeviceProfile& <v> : artifactExportProfiles(<engine>))`: the profile is one
        of that engine's export profiles -- coverageDeviceProfiles entries with ordinal < 0 (kernelspec/impl/
        ArtifactIdentity.cpp), which differ from the canonical samples by `ordinal` and `engine` alone.  Recorded as
        profile["oneOf"] (read_declared_profiles states which samples they are); every fact is a named condition
        meanwhile.  `state` snapshots what the profile holds at the binding: a write after it makes the profile no
        longer one of the samples."""
        engines, why = self.engine_keys(rel, off, export[1])
        guards = "; ".join(path)
        prior = profile.get("unknownWrites", 0)
        if not engines:
            self.mark_unknown(profile, "profile assigned from `%s` inside `for (... : artifactExportProfiles(%s))` (%s)" % (
                export[0], export[1], why), guards, where)
            return
        self.mark_unknown(profile, "one of the export profiles of %s (artifactExportProfiles(%s) at %s)" % (
            ", ".join(engines), export[1], where), guards, where)
        profile["oneOf"] = {"engines": engines, "where": where, "guards": guards, "prior": prior,
                            "state": self.one_of_state(profile)}

    @staticmethod
    def one_of_state(profile):
        return copy.deepcopy((profile["fields"], profile["key"], profile["apis"], profile["apisRuntime"],
                              profile.get("unknownWrites", 0)))

    _FOR_TYPES = r"(?:const\s+)?(?:unsigned\s+)?(?:int|long|size_t|int64_t|uint32_t|auto|LongType)\s+"
    _FOR_CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
                ">=": lambda a, b: a >= b, "!=": lambda a, b: a != b}
    _FOR_MAX_ITERATIONS = 256

    def counted_values(self, parts, env):
        """(variable, [value]) of the three parts of a counted loop head `T v = a; v <op> b; ++v | v++ | --v | v-- | v += k |
        v -= k` whose bounds fold to integers in `env` (at most _FOR_MAX_ITERATIONS passes); None when the head is not
        that shape."""
        if len(parts) != 3:
            return None
        im = re.match(r"^(?:%s)?(\w+)\s*=\s*(.+)$" % self._FOR_TYPES, " ".join(parts[0].split()))
        cm = re.match(r"^(\w+)\s*(<=|<|>=|>|!=)\s*(.+)$", " ".join(parts[1].split()))
        if im is None or cm is None or cm.group(1) != im.group(1):
            return None
        var = im.group(1)
        step = " ".join(parts[2].split())
        sm = re.fullmatch(r"(?:\+\+\s*%s|%s\s*\+\+)" % (var, var), step)
        delta = 1 if sm else None
        if delta is None and re.fullmatch(r"(?:--\s*%s|%s\s*--)" % (var, var), step):
            delta = -1
        if delta is None:
            km = re.fullmatch(r"%s\s*([+-])=\s*(\d+)" % var, step)
            if km is not None and int(km.group(2)) > 0:
                delta = int(km.group(2)) * (1 if km.group(1) == "+" else -1)
        if delta is None:
            return None
        start, bound = self.ev(im.group(2), env), self.ev(cm.group(3), env)
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (start, bound)):
            return None
        test = self._FOR_CMP[cm.group(2)]
        values, v = [], start
        while test(v, bound):
            values.append(v)
            v += delta
            if len(values) > self._FOR_MAX_ITERATIONS:
                return None
        return var, values

    def unroll_for(self, run, rel, i, ext, env, path):
        """(status, path) of a counted loop `for (T v = a; v <op> b; ++v | v++ | --v | v-- | v += k | v -= k)` whose bounds
        fold to integers (at most _FOR_MAX_ITERATIONS passes), the body interpreted once per value of `v`; None when it is
        not that shape (a range-for, a bound that is a runtime value) or the body can leave early (`break` / `continue` /
        `return` / `throw`) or assigns a variable of the enclosing scope."""
        raw, code = self.texts[rel]
        j = _skip_ws(code, i + 3, ext)
        if j >= ext or code[j] != "(":
            return None
        c = _paren_close(code, j)
        counted = self.counted_values(_split_top(code[j + 1:c], ";"), env)
        if counted is None:
            return None
        var, values = counted
        b = _skip_ws(code, c + 1, ext)
        body = code[b:ext]
        if re.search(r"\b(?:break|continue|return|goto|throw)\b", body):
            return None
        for m in re.finditer(r"(?<![\w.>])(\w+)\s*(?:\+\+|--|[-+*/%|&^]=|=(?!=))|(?:\+\+|--)\s*(\w+)", body):
            name = m.group(1) or m.group(2)
            if name == var or name in env:
                return None
        for value in values:
            env2 = dict(env)
            env2[var] = ("v", value)
            saved = self.new_scope()   # every pass of the loop decides its guards anew (see vupdate)
            try:
                self.run_block(run, rel, b, ext, env2, path)
            finally:
                self._vscope = saved
        return "no", path

    def run_simple(self, run, rel, text, env, path, where):
        profile = run.profile
        al = "|".join(re.escape(a) for a in sorted(run.aliases)) or "(?!)"
        text = re.sub(r"\b(%s)\s*->" % al, r"\1.", text)       # a profile passed by pointer
        if profile is not None and run.aliases:
            # v14: the method statements on a list member (executed) and every reference to one that is neither a read, an
            # assignment (the branches below) nor such a statement: the member is UNDECIDABLE on this path, never skipped
            acted = False
            for occ in self.scan_list_refs(text + ";", 0, len(text) + 1, self.alias_target(run.aliases)):
                if occ["kind"] == "method":
                    self.list_method(profile, occ["field"], occ["method"], occ["args"], env, path, where, occ["text"],
                                     occ["ref"], run.aliases)
                    acted = True
                elif occ["kind"] == "unexecuted":
                    self.unexecuted_list_use(profile, occ["field"], occ["text"], path, where, occ["why"])
            if acted:
                return
            m = _PROFILE_ALIAS_BIND.match(text)
            if m is not None and "const" not in m.group(1) and m.group(3) in run.aliases:
                run.aliases.add(m.group(2))     # a non-const alias of the profile: what is done through it is done to the profile
                return
        m = re.match(r"^\*?\s*(?:%s)\s*=(?!=)\s*(.+)$" % al, text)
        if m and profile is not None:                        # the whole profile is replaced
            if _strip_ref(m.group(1)) not in run.aliases and not self.is_memo_read(run, m.group(1)):
                # (`out = profile;` hands over the profile being built; `out = it->second;` reads back the memo of it)
                self.mark_unknown(profile, "profile assigned from `%s`" % " ".join(m.group(1).split()),
                                  "; ".join(path), where)
            return
        m = re.match(r"^(?:%s)\s*\.\s*floatEnvironment\s*\.\s*(\w+)\s*=(?!=)\s*(.+)$" % al, text)
        if m and profile is not None:
            self.write_field(profile, "floatEnvironment." + m.group(1), m.group(2), env, path, where)
            return
        m = re.match(r"^(?:%s)\s*\.\s*(\w+)\s*=(?!=)\s*(.+)$" % al, text)
        if m and profile is not None:
            field, expr = m.group(1), m.group(2)
            if field == "apis":
                self.assign_apis(profile, expr, env, where, path, run)
            elif field == "deviceId":
                self.write_id(profile, expr, env, path, where)
            else:
                self.write_field(profile, field, expr, env, path, where)
            return
        m = re.match(r"^(\w+)\s*\.\s*(push_back|emplace_back|clear)\s*\((.*)\)$", text, re.S)
        if m and m.group(1) in run.lists:
            if m.group(2) == "clear":
                run.lists[m.group(1)] = []
                return
            try:
                ent = self.api_pair("{" + m.group(3).strip().lstrip("{").rstrip("}") + "}", env)
            except _Unreducible:
                run.dirty.add(m.group(1))
                return
            run.lists[m.group(1)].append(dict(ent, guards="; ".join(path), where=where))
            return
        m = re.match(r"^(\w+)\s*\.\s*(\w+)\s*\(", text)
        if m and m.group(1) in run.lists and m.group(2) not in _LIST_READS and m.group(2) not in _LIST_NOOP:
            # v14: any other method on a local DeviceApi list (insert, erase, assign, ...) is not a form this reader executes: the list
            # is a run-time value from here on (a profile that takes it gets `apis` as a run-time value) and the statement is kept
            run.dirty.add(m.group(1))
            self.note_unexecuted(None, m.group(1), text + ";", "; ".join(path), where,
                                 "the method `%s` of the local list `%s` is not a form this reader executes" % (
                                     m.group(2), m.group(1)))
            return
        m = re.match(r"^(?:const\s+)?std::vector\s*<\s*(?:[\w:]+::)?DeviceApi\s*>\s+(\w+)\s*(?:=\s*(.+)|\{(.*)\})?$", text,
                     re.S)
        if m:
            run.lists[m.group(1)] = []
            init = m.group(2) if m.group(2) is not None else ("{%s}" % m.group(3) if m.group(3) is not None else None)
            if init is not None:
                try:
                    run.lists[m.group(1)] = [dict(x, where=where) for x in self.apis_entries(init, env, run)]
                except _Unreducible:
                    run.dirty.add(m.group(1))
            return
        m = re.match(r"^(?:(?:const|constexpr|static)\s+)*(?:(?:unsigned\s+)?(?:int|bool|long|size_t|LongType|int64_t|"
                     r"uint32_t|auto|float|double|std::string)\s+|char\s*\*\s*)(\w+)\s*(?:=\s*(.+)|\{(.*)\})?$", text, re.S)
        if m:
            init = m.group(2) if m.group(2) is not None else m.group(3)
            if init is None:
                env[m.group(1)] = ("v", None)
            else:
                value = self.ev(init, env)
                env[m.group(1)] = ("v", value) if value is not None else ("e", init, dict(env))
            return
        m = re.match(r"^(?:(?:const|constexpr|static)\s+)*(?:\w+::)*(\w+)\s+(\w+)\s*(?:=\s*(.+)|(\{.*\}))$", text, re.S)
        if m and self.value_type(m.group(1)):
            # a local of an enum / plain-struct type of the tree (`const HostCpuLane lane = HostCpuLane::CPU_MLIR;`,
            # `constexpr HostCpuIsa kIsa = {false, true};`, `AclNeonIsa isa{a, b, c};`): its initialiser, as an expression
            init = (m.group(3) if m.group(3) is not None else m.group(4)).strip()
            if init.startswith("{"):
                init = m.group(1) + init
            env[m.group(2)] = ("e", init, dict(env))
            return
        m = re.match(r"^(\w+)\s*=(?!=)\s*(.+)$", text, re.S)
        if m and m.group(1) in env and m.group(1) not in run.aliases:
            value = self.ev(m.group(2), env)
            env[m.group(1)] = ("v", value) if value is not None else ("e", m.group(2), dict(env))
            return
        m = re.match(r"^(?:\w+\s*=\s*)?(?:!\s*)?((?:\w+::)*\w+)\s*\((.*)\)$", text, re.S)
        if m and profile is not None:
            self.exec_call(run, m.group(1), _split_top(m.group(2)), env, path, where)

    @staticmethod
    def is_memo_read(run, rhs):
        """`it->second` where `it = X.find(..)` and the same function inserts the profile it builds into X
        (`X.emplace(key, profile)`): a read of the memo of the very profile this function builds, not another one."""
        body = getattr(run, "body", "") or ""
        m = re.match(r"^(\w+)\s*(?:->|\.)\s*second$", rhs.strip())
        if m is None or not run.aliases:
            return False
        names = "|".join(re.escape(a) for a in sorted(run.aliases))
        for cm in re.finditer(r"\b%s\s*=\s*(\w+)\s*\.\s*find\b" % re.escape(m.group(1)), body):
            if re.search(r"\b%s\s*\.\s*(?:emplace|insert)\s*\([^;]*\b(?:%s)\b" % (re.escape(cm.group(1)), names), body):
                return True
        return False

    def exec_call(self, run, name, args, env, path, where):
        """`name(args)` where an argument is the profile being built: when the tree defines `name` with a mutable
        DeviceProfile& parameter at that position its body is interpreted with the parameters bound to the arguments;
        an `apply...` function the tree does not define leaves every capability fact `set by name(args)`."""
        base = name.split("::")[-1]
        profile = run.profile
        c = self.pick(base, len(args))
        if c is None:
            for d in self.declarations(base):
                if len(d["params"]) == len(args) and not any(
                        "DeviceProfile" in p[0] and ("&" in p[0] or "*" in p[0]) and not re.search(r"\bconst\b", p[0])
                        and _strip_ref(a) in run.aliases for p, a in zip(d["params"], args)):
                    return      # declared with `const` / by-value profile parameters only: it reads the profile
            if any(_strip_ref(a) in run.aliases for a in args):
                self.mark_unknown(profile, ("set by %s(%s)" if base.startswith("apply") else
                                            "filled by %s(%s) (definition not read)") % (
                                      base, " ".join(", ".join(args).split())), "; ".join(path), where)
            return
        idx = [k for k, p in enumerate(c["params"]) if k < len(args) and "DeviceProfile" in p[0] and
               ("&" in p[0] or "*" in p[0]) and not re.search(r"\bconst\b", p[0]) and
               _strip_ref(args[k]) in run.aliases]
        if not idx:
            return
        if run.depth > 6:
            self.mark_unknown(profile, "set by %s(%s) (call depth)" % (base, ", ".join(args)), "; ".join(path), where)
            return
        self.touch(c["rel"])
        cenv = {p[1]: ("e", a, env) for k, (p, a) in enumerate(zip(c["params"], args)) if k not in idx}
        code = self.texts[c["rel"]][1]
        body = code[c["start"]:c["end"]]
        aliases = set(c["params"][k][1] for k in idx)
        for local in re.finditer(r"\b(%s)\s*=\s*(\w+)\s*;" % "|".join(re.escape(a) for a in aliases), body):
            if re.search(r"\bDeviceProfile\s+%s\b" % re.escape(local.group(2)), body):
                aliases.add(local.group(2))
        callee = _Run(profile, aliases, False, run.depth + 1)
        callee.body = body
        saved = self.new_scope()   # a helper called twice decides its guards anew each time (see vupdate)
        try:
            self.run_block(callee, c["rel"], c["start"], c["end"], cenv, path)
        finally:
            self._vscope = saved

    def eval_statements(self, rel, profile, var, start, end, binds, base_guards, index=None):
        """Apply, in source order, the assignments / apis pushes / calls on `var` found in code[start:end] of `rel` to
        `profile`: a call of a tree function that takes the profile by reference is interpreted (exec_call) with its
        parameters bound to the arguments; a guard of the statement that reads a runtime value is its guard text."""
        self.eval_ranges(rel, profile, var, [(start, end)], self.env_of(binds), base_guards, index)

    def statement_events(self, rel, var, start, end, index):
        """[(offset, kind, a, b)] of the statements of code[start:end] that write the profile `var` (a field, the id, an
        apis push / assignment, a floatEnvironment property) or hand it to a call."""
        raw, code = self.texts[rel]
        events = []
        for m in _FIELD_ASSIGN.finditer(code, start, end):
            name, idx, field, expr = m.group(1), m.group(2), m.group(3), m.group(4)
            if not ((name == var and idx is None) or (name == "profiles" and idx is not None and index is not None and
                                                      int(idx) == index and var.startswith("profiles["))):
                continue
            if field == "deviceId":
                events.append((m.start(), "id", expr, None))
            elif field == "apis":
                continue
            else:
                events.append((m.start(), "field", field, expr))
        for m in _APIS_ASSIGN.finditer(code, start, end):
            if m.group(1) == var:
                events.append((m.start(), "apis", m.group(2), None))
        for m in _FLOAT_ASSIGN.finditer(code, start, end):
            if m.group(1) == var:
                events.append((m.start(), "float", m.group(2), m.group(3)))
        # v14: the method statements on every list member (apis included) and the references to a list that are neither those nor
        # reads: scan_list_refs files each one, so a form this reader does not execute is an event of its own, not a skipped line
        for occ in self.scan_list_refs(code, start, end, self.list_target(var, index)):
            if occ["kind"] == "method":
                events.append((occ["offset"], "vec", occ["field"], (occ["method"], occ["args"], occ["ref"], occ["text"])))
            elif occ["kind"] == "unexecuted":
                events.append((occ["offset"], "vecunread", occ["field"], (occ["text"], occ["why"], occ["stmt"])))
        for m in _PROFILE_ALIAS.finditer(code, start, end):
            if "const" not in m.group(1) and m.group(5) == var and index is None:
                events.append((m.start(), "alias", m.group(3), " ".join(m.group(0).split())))
        for off, name, args_text in _call_statements(code, start, end):
            args = _split_top(args_text)
            if var in [_strip_ref(a) for a in args]:
                events.append((off, "call", name, args))
        return events

    def eval_ranges(self, rel, profile, var, ranges, env, base_guards, index=None):
        """eval_statements over the source ranges [(start, end)] taken one after the other (the sections a fallthrough
        concatenates): a `switch` of a range is one event of its own, evaluated per path (apply_switch); the
        statements inside it are not events of this level."""
        switches = []
        for s, e in ranges:
            switches.extend(self.top_switches(rel, s, e))
        events = []
        for s, e in ranges:
            events.extend(ev for ev in self.statement_events(rel, var, s, e, index)
                          if not any(sw["start"] <= ev[0] < sw["end"] for sw in switches))
        events.extend((sw["start"], "switch", sw, None) for sw in switches)
        for off, kind, a, b in sorted(events, key=lambda e: e[0]):
            if kind == "switch":
                self.apply_switch(rel, profile, var, a, env, base_guards, index)
                continue
            where = self.where(rel, off)
            gtext = guard_text(rel, self.guards(rel, off, skip=base_guards))
            path = [gtext] if gtext else []
            if kind == "id":
                self.write_id(profile, a, env, path, where)
            elif kind == "field":
                self.write_field(profile, a, b, env, path, where)
            elif kind == "float":
                self.write_field(profile, "floatEnvironment." + a, b, env, path, where)
            elif kind == "apis":
                self.assign_apis(profile, a, env, where, path)
            elif kind == "vec":
                self.list_method(profile, a, b[0], b[1], env, path, where, b[3], b[2], {var})
            elif kind == "vecunread":
                self.unexecuted_list_use(profile, a, b[0], path, self.where(rel, b[2]), b[1])
            elif kind == "alias":
                self.alias_bound(profile, a, b, path, where)
            else:
                self.exec_call(_Run(profile, {var}, False, 0), a.split("::")[-1], b, env, path, where)

    # -- switch statements: one path per case, merged ------------------------
    def top_switches(self, rel, start, end):
        """[switch] of the `switch (..) { .. }` statements of code[start:end] that no other switch of it encloses
        (parse_switch)."""
        raw, code = self.texts[rel]
        out = []
        for m in re.finditer(r"\bswitch\s*\(", code[start:end]):
            off = start + m.start()
            if any(sw["start"] <= off < sw["end"] for sw in out):
                continue
            sw = self.parse_switch(rel, off, end)
            if sw is not None:
                out.append(sw)
        return out

    def parse_switch(self, rel, off, limit):
        """{"start", "end", "guard", "paths": [{"label", "guard", "ranges"}], "hasDefault"} of the switch at code[off],
        None when it is not `switch (cond) { case ..: .. }`.  Each case label starts one path: its own statements up to
        its `break` / `return` / `throw`, a case that ends without one continuing into the statements of the next
        (fallthrough concatenates the paths); labels with no statements between them share the path of the next."""
        raw, code = self.texts[rel]
        j = _skip_ws(code, off + len("switch"), limit)
        if j >= limit or code[j] != "(":
            return None
        close = _paren_close(code, j)
        b = _skip_ws(code, close + 1, limit)
        if b >= limit or code[b] != "{":
            return None
        bend = _match_brace(code, b)
        labels = []     # (kind, label text, offset of the label, offset of its first statement)
        depth = 0
        i = b + 1
        while i < bend:
            ch = code[i]
            if ch == '"' or ch == "'":
                i = cs._skip_literal(code, i)
                continue
            if ch == "#":
                i = _skip_directive(code, i)
                continue
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                depth -= 1
            elif depth == 0 and _word_at(code, i, "case"):
                colon = _case_colon(code, i + 4, bend)
                if colon < 0:
                    return None
                labels.append(("case", "case " + " ".join(code[i + 4:colon].split()), i, colon + 1))
                i = colon + 1
                continue
            elif depth == 0 and _word_at(code, i, "default"):
                k = _skip_ws(code, i + 7, bend)
                if k < bend and code[k] == ":" and not code.startswith("::", k):
                    labels.append(("default", "default", i, k + 1))
                    i = k + 1
                    continue
            i += 1
        if not labels:
            return None
        guard = next((g for g in reversed(control_context(code, raw, b + 1))
                      if g[0] == "block" and g[1].startswith("switch")), None)
        if guard is None:
            return None
        sections, pending = [], []
        for n, (kind, text, loff, body) in enumerate(labels):
            nxt = labels[n + 1][2] if n + 1 < len(labels) else bend
            pending.append((kind, text))
            if n + 1 < len(labels) and not code[body:nxt].strip():
                continue
            sections.append({"labels": pending, "start": body, "end": nxt})
            pending = []
        paths = []
        for n, sec in enumerate(sections):
            ranges = [(sec["start"], sec["end"])]
            k = n
            while not _terminates(code[ranges[-1][0]:ranges[-1][1]]) and k + 1 < len(sections):
                k += 1
                ranges.append((sections[k]["start"], sections[k]["end"]))
            label = " / ".join(text for _kind, text in sec["labels"])
            paths.append({"label": label, "ranges": ranges, "labels": list(sec["labels"]),
                          "guard": "inside `%s` of `%s` (%s:%d)" % (label, guard[1], rel, guard[2])})
        return {"start": off, "end": bend + 1, "guard": guard, "paths": paths,
                "hasDefault": any(kind == "default" for kind, _t, _o, _b in labels), "line": guard[2], "rel": rel}

    def apply_switch(self, rel, profile, var, sw, env, base_guards, index):
        """The profile after the switch: every path is evaluated on its own copy of the profile as it was before the
        switch (a path that does not write a fact leaves it as it was), then merge_paths states each fact as the set of
        its per-path values.  Without a `default:` the profile also keeps its pre-switch state on the path that no
        case matches."""
        skip = list(base_guards) + [sw["guard"]]
        results = []
        for path in sw["paths"]:
            q = copy.deepcopy(profile)
            self.eval_ranges(rel, q, var, path["ranges"], env, skip, index)
            results.append((path, q))
        if not sw["hasDefault"]:
            label = "no case of `%s` matches" % sw["guard"][1]
            results.append(({"label": label, "guard": "%s (%s:%d)" % (label, rel, sw["line"])}, copy.deepcopy(profile)))
        self.merge_paths(profile, results)

    @staticmethod
    def _groups(states, pre):
        """[[labels], state] of (label, state) pairs with equal states joined; the group whose state is the one the fact
        had before the switch is labelled `otherwise` (every path that leaves it as it was)."""
        groups = []
        for label, st in states:
            for g in groups:
                if g[1] == st:
                    g[0].append(label)
                    break
            else:
                groups.append([[label], st])
        if len(groups) > 1:
            for g in groups:
                if g[1] == pre:
                    g[0] = ["otherwise"]
        return groups

    def merge_paths(self, profile, results):
        """Fold the per-path profiles `results` [(path, profile)] into `profile`: a capability fact, a profileKey member,
        the apis and the device id of every path are compared; facts the paths agree on stay, any other becomes the
        named condition listing each case label with its value (`alts` keeps them as data)."""
        pre = copy.deepcopy(profile)
        if all(q.get("variants") is not None for _p, q in results):
            # the paths of a switch: the profileKey vectors of every case (and of the no-case-matches path) side by side
            profile["variants"] = _cap_variants(_dedupe_variants([v for _p, q in results for v in q["variants"]]))
        for field in list(profile["fields"]):
            states = [(p["label"], q["fields"][field]) for p, q in results]
            if all(st == states[0][1] for _l, st in states):
                profile["fields"][field] = copy.deepcopy(states[0][1])
                continue
            groups = self._groups(states, pre["fields"][field])
            values = [g[1]["value"] for g in groups]
            same = None not in values and all(v == values[0] for v in values)
            # an `early return in ..` guard every written path carries (the function returns before it writes) is the
            # fact's own guard, stated once; what each path adds stays with its alternative
            parts = [_guard_parts(g[1]["guards"]) for g in groups]
            guarded = [p for p in parts if p]
            common = [x for x in (guarded[0] if guarded else []) if x.startswith("early return in ") and
                      all(x in p for p in guarded)]
            profile["fields"][field] = {
                "value": values[0] if same else None,
                "reason": "; ".join("%s: %s" % (", ".join(g[0]), _state_text(
                    dict(g[1], guards="; ".join(x for x in p if x not in common)))) for g, p in zip(groups, parts)),
                "guards": "; ".join(common), "where": next((g[1]["where"] for g in groups if g[1]["where"]), ""),
                "alts": [{"labels": list(g[0]), "value": g[1]["value"], "reason": g[1]["reason"],
                          "guards": g[1]["guards"], "where": g[1]["where"]} for g in groups]}
        for name in list(profile["key"]):
            states = [(p["label"], q["key"][name]) for p, q in results]
            if all(st == states[0][1] for _l, st in states):
                profile["key"][name] = copy.deepcopy(states[0][1])
                continue
            if all(st["static"] and st["value"] == states[0][1]["value"] for _l, st in states):
                profile["key"][name] = {"static": True, "value": states[0][1]["value"], "reason": ""}
                continue
            groups = self._groups(states, pre["key"][name])
            profile["key"][name] = {"static": False, "value": None, "reason": "; ".join(
                "%s: %s" % (", ".join(g[0]), _value_text(g[1]["value"]) if g[1]["static"] else (g[1]["reason"] or "run-time"))
                for g in groups)}
        ids = [q.get("idAlts") for _p, q in results]
        if any(i is not None for i in ids):
            profile["idAlts"] = _dedupe_alts([alt for i in ids for alt in (i if i is not None else [[]])])
            profile["id"] = _id_text(profile["idAlts"])
        runtimes = [(p, q["apisRuntime"]) for p, q in results if q["apisRuntime"] is not None]
        if any(q["apis"] != results[0][1]["apis"] for _p, q in results) or (
                runtimes and any(q["apisRuntime"] != results[0][1]["apisRuntime"] for _p, q in results)):
            every = lambda ent: all(ent in q["apis"] for _p, q in results)
            merged = []
            for p, q in results:
                for ent in q["apis"]:
                    item = ent if every(ent) else dict(ent, guards="; ".join(x for x in (p["guard"], ent["guards"]) if x))
                    if item not in merged:
                        merged.append(item)
            profile["apis"] = merged
            if runtimes:
                p, rt = runtimes[0]
                profile["apisRuntime"] = dict(rt, guards="; ".join(x for x in (p["guard"], rt["guards"]) if x))
        # v14: a list statement this reader does not execute stays on the profile whichever case met it (each case's profile is a
        # copy of this one, so the records of before the switch come back unchanged and are not counted twice)
        for p, q in results:
            for rec in q.get("unexecuted", ()):
                seen = profile.setdefault("unexecuted", [])
                if not any(r["where"] == rec["where"] and r["text"] == rec["text"] and r["field"] == rec["field"] for r in seen):
                    seen.append(dict(rec, guards="; ".join(x for x in (p["guard"], rec["guards"]) if x)
                                     if rec not in pre.get("unexecuted", ()) else rec["guards"]))

    _ID_MAX_ALTS = 32

    def id_alts(self, expr, env, depth=0):
        """[[segment]]: the strings a `deviceId` expression denotes, one alternative per run-time choice, a segment being
        ("lit", text) or ("var", text of the run-time part).  A ternary whose condition folds takes its branch; one that
        reads a run-time value distributes over a concatenation (`std::string("mlx:") + (c ? "CPU" : label()) + ":" +
        std::to_string(i)` is `mlx:CPU:<i>` and `mlx:<label()>:<i>`); `std::to_string(x)` is the run-time part `<x>`,
        `std::string(x)` / `x.c_str()` are x, a name bound in `env` is its expression.  A part the reader cannot
        reduce is a ("var", its text), never a guess."""
        e = _strip_parens(" ".join(expr.split()))
        if depth > 8:
            return [[("var", e)]]
        value = self.ev(e, env)
        if isinstance(value, str):
            return [[("lit", value)]]
        tern = _split_ternary(e)
        if tern is not None:
            cond, a, b = tern
            known = _tr(self.ev(cond, env))
            if known is True:
                return self.id_alts(a, env, depth + 1)
            if known is False:
                return self.id_alts(b, env, depth + 1)
            return _dedupe_alts(self.id_alts(a, env, depth + 1) + self.id_alts(b, env, depth + 1))
        pieces = _split_top(e, "+")
        if len(pieces) > 1:
            alts = [[]]
            for piece in pieces:
                sub = self.id_alts(piece, env, depth + 1)
                alts = [x + y for x, y in itertools.product(alts, sub)]
                if len(alts) > self._ID_MAX_ALTS:
                    return [[("var", e)]]
            return _dedupe_alts(alts)
        m = re.match(r'^(?:"(?:[^"\\]|\\.)*"\s*)+$', e)
        if m is not None:                       # adjacent string literals are one literal
            return [[("lit", "".join(x[1:-1] for x in re.findall(r'"(?:[^"\\]|\\.)*"', e)))]]
        m = re.match(r"^(?:std::)?to_string\s*\((.*)\)$", e, re.S)
        if m is not None:
            inner = m.group(1).strip()
            number = self.ev(inner, env)
            if isinstance(number, int) and not isinstance(number, bool):
                return [[("lit", str(number))]]
            return [[("var", inner)]]
        m = re.match(r"^(?:std::)?string\s*\((.*)\)$", e, re.S)
        if m is not None and len(_split_top(m.group(1))) == 1:
            return self.id_alts(m.group(1), env, depth + 1)
        m = re.match(r"^(.+?)\s*\.\s*c_str\s*\(\s*\)$", e, re.S)
        if m is not None:
            return self.id_alts(m.group(1), env, depth + 1)
        if re.match(r"^[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*$", e):
            ent = env.get(e) or env.get(e.split("::")[-1])
            if ent is not None and ent[0] == "e":
                return self.id_alts(ent[1], ent[2], depth + 1)
            if ent is not None and ent[0] == "v" and isinstance(ent[1], str):
                return [[("lit", ent[1])]]      # a local the enclosing loop body folded to a string
        return [[("var", e)]]

    def pick_builder(self, name, nargs):
        """The definition of the DeviceProfile-returning function `name` of the tree (any file under libnd4j/include/
        graph), or None."""
        return self.pick(name, nargs, ret="DeviceProfile")

    def from_init(self, init, where, base_guards, args_env=None):
        """The profile an initializer expression builds: a tree function returning a DeviceProfile (DeviceProfile.cpp's
        samples, a backend's builder) evaluated with its parameters bound to the arguments (expressions of `args_env`,
        the environment of the initializer), or the default-constructed profile (no initializer)."""
        if not init:
            return self.new_profile(None, where)
        m = re.match(r"^(?:[\w:]+::)?(\w+)\s*\((.*)\)$", init.strip(), re.S)
        args = _split_top(m.group(2)) if m else []
        c = self.pick_builder(m.group(1), len(args)) if m else None
        if c is None:
            return self.unknown_profile(None, where, "built by `%s` (definition not read)" % " ".join(init.split()))
        self.touch(c["rel"])
        env = {p[1]: ("e", a, args_env or {}) for p, a in zip(c["params"], args)}
        profile = self.new_profile(None, where)
        dm = _DECL_PROFILE.search(self.texts[c["rel"]][1], c["start"], c["end"])
        if dm is not None:
            self.eval_statements(c["rel"], profile, dm.group(1), c["start"], c["end"], env, [])
        return profile

    _RANGE_FOR = re.compile(r"^(?:const\s+)?(auto|[\w:]+)\s*&{0,2}\s*(\w+)\s*:\s*(\w+(?:::\w+)*)$")

    def declare_locals(self, rel, start, end, env):
        """`env` extended with the scalar locals code[start:end] declares at its top level, in order (what run_simple's
        declaration branch binds); a statement that reaches past `end` ends the scan."""
        raw, code = self.texts[rel]
        run = _Run(None, ())
        env = dict(env)
        i = start
        while True:
            i = _skip_ws(code, i, end)
            if i >= end:
                break
            ext = _stmt_extent(code, i, end)
            if ext > end:
                break
            if code[i] not in "#{" and not any(_word_at(code, i, w) for w in ("if", "for", "while", "switch", "do", "try",
                                                                              "return", "throw")):
                self.run_simple(run, rel, " ".join(code[i:ext].split()).rstrip(";").strip(), env, [], self.where(rel, i))
            i = ext
        return env

    def loop_iterations(self, rel, bstart, bend, off):
        """[(env, start, end)] of the innermost `for` loop of code[bstart:bend] whose body encloses code[off]: one entry per
        iteration -- the loop variable bound (an element of a namespace-scope array of aggregates, or a counted value) and
        the locals the body declares before `off` evaluated -- with the range of the body.  None when no loop encloses
        `off` or the loop is neither of those two shapes."""
        raw, code = self.texts[rel]
        best = None
        for m in re.finditer(r"\bfor\s*\(", code[bstart:bend]):
            j = bstart + m.end() - 1
            c = _paren_close(code, j)
            b = _skip_ws(code, c + 1, bend)
            if b >= bend:
                continue
            e = _stmt_extent(code, b, bend)
            if b <= off < e and (best is None or j > best[0]):
                best = (j, c, b, e)
        if best is None:
            return None
        j, c, b, e = best
        head = " ".join(code[j + 1:c].split())
        s, t = (b + 1, e - 1) if code[b] == "{" else (b, e)
        rm = self._RANGE_FOR.match(head)
        if rm is not None:
            arr = self.array_items(rm.group(3))
            if arr is None:
                return None
            typ = arr[0] if rm.group(1) == "auto" else rm.group(1).split("::")[-1]
            binds = []
            for item in arr[1]:
                obj = self.make_object(typ, item)
                if obj is None:
                    return None
                binds.append({rm.group(2): ("o", obj)})
        else:
            counted = self.counted_values(_split_top(code[j + 1:c], ";"), {})
            if counted is None:
                return None
            binds = [{counted[0]: ("v", v)} for v in counted[1]]
        return [(self.declare_locals(rel, s, off, bind), s, t) for bind in binds]

    def canonical(self):
        """{engineKey: [profile]}: DeviceProfile.cpp canonicalProfiles(engine) per engine branch."""
        if self._canonical is not None:
            return self._canonical
        raw, code = self.texts[PROFILE_CPP]
        fm = re.search(r"std::vector<DeviceProfile>\s+canonicalProfiles\s*\(\s*const\s+std::string&\s+\w+\s*\)\s*\{", code)
        if fm is None:
            raise JoinError("%s has no canonicalProfiles(const std::string& engine)" % PROFILE_CPP)
        fstart, fend = fm.end() - 1, _match_brace(code, fm.end() - 1)
        out = {}
        for bm in _ENGINE_BRANCH.finditer(code, fstart, fend):
            engines = [_engine_key(e) for e in re.findall(r"kEngine(\w+)", bm.group(1))]
            bstart, bend = bm.end(), _match_brace(code, bm.end() - 1)
            base = self.guards(PROFILE_CPP, bstart)
            locals_ = {}
            for dm in _DECL_PROFILE.finditer(code, bstart, bend):
                locals_[dm.group(1)] = {"init": dm.group(2), "off": dm.start()}
            sources = []   # (var, init, offset, index)
            lm = re.search(r"\bprofiles\s*=\s*\{", code[bstart:bend])
            listed = set()
            if lm is not None:
                lstart = bstart + lm.end() - 1
                lend = _match_brace(code, lstart)
                for i, item in enumerate(_split_top(code[lstart + 1:lend])):
                    if item in locals_:
                        sources.append((item, locals_[item]["init"], locals_[item]["off"], i))
                        listed.add(item)
                    else:
                        sources.append(("profiles[%d]" % i, item, bstart + lm.start(), i))
            for var, d in locals_.items():
                if var not in listed and re.search(r"\bprofiles\s*\.\s*push_back\s*\(\s*%s\s*\)" % re.escape(var),
                                                   code[bstart:bend]):
                    sources.append((var, d["init"], d["off"], None))
            profiles = []
            for var, init, off, idx in sources:
                where = self.where(PROFILE_CPP, off)
                decl_guards = self.guards(PROFILE_CPP, off) if var in locals_ else base
                # a profile a loop builds and pushes is one profile per iteration (the loop variable bound to the
                # element, the locals the body declares evaluated); a loop the reader cannot unroll stays one profile
                # whose iteration-dependent facts are run-time valued
                iterations = self.loop_iterations(PROFILE_CPP, bstart, bend, off) if var in locals_ and idx is None else None
                # outside a loop the environment is the branch's own locals declared before the profile (`const HostCpuLane
                # lane = HostCpuLane::CPU_MLIR;`, `constexpr HostCpuIsa kIsa = {false, true};`): what a sample's arguments name
                branch_env = self.declare_locals(PROFILE_CPP, bstart, off, {}) if iterations is None else {}
                for env, s, e in (iterations if iterations is not None else [(branch_env, bstart, bend)]):
                    p = self.from_init(" ".join(init.split()) if init else None, where, decl_guards, env)
                    p["id"] = p["id"] or "%s (id not read)" % var
                    self.eval_statements(PROFILE_CPP, p, var, s, e, env, decl_guards, index=idx)
                    p["origin"] = "canonical"
                    profiles.append(p)
            for key in engines:
                for p in profiles:
                    q = copy.deepcopy(p)
                    q["origin"] = "canonical"
                    if "engine" in q["key"]:
                        q["key"]["engine"] = {"static": True, "value": key, "reason": ""}   # the loop's `p.engine = engine`
                    out.setdefault(key, []).append(q)
        self._canonical = out
        return out

    def engine_keys(self, rel, off, expr, depth=0):
        """([engine key], why not): the engine a `registerDeviceProfile(<expr>, ...)` at code[off] of `rel` registers
        for: a `kEngine<X>` constant; `<profile>.engine` (the `.engine =` assignment in this function, or in the
        function an out-parameter call fills the profile in); a parameter of the enclosing function (every call of
        that function binds it, so the union over the calls' arguments)."""
        e = " ".join(expr.split())
        m = re.match(r"^(?:\w+::)*kEngine(\w+)$", e)
        if m is not None:
            return [_engine_key(m.group(1))], ""
        if depth > 6:
            return [], "engine expression `%s` is bound through more than 6 calls" % e
        code = self.texts[rel][1]
        owner = next((b for b in self.function_blocks(rel) if b["start"] < off < b["end"]), None)
        if owner is None:
            return [], "engine expression `%s` is outside a function" % e
        body = code[owner["start"]:owner["end"]]
        mv = re.match(r"^(\w+)\s*\.\s*engine$", e)
        if mv is not None:
            v = mv.group(1)
            am = re.search(r"\b%s\s*\.\s*engine\s*=(?!=)\s*([^;]+);" % re.escape(v), body)
            if am is not None:
                return self.engine_keys(rel, owner["start"] + am.start(), am.group(1), depth + 1)
            for cm in re.finditer(r"(?<![\w.>])((?:\w+::)*\w+)\s*\(([^;]*)\)\s*;", body):
                cargs = [_strip_ref(a) for a in _split_top(cm.group(2))]
                c = self.pick(cm.group(1).split("::")[-1], len(cargs)) if v in cargs else None
                if c is None:
                    continue
                pname = c["params"][cargs.index(v)][1]
                cbody = self.texts[c["rel"]][1][c["start"]:c["end"]]
                aliases = {pname}
                for local in re.finditer(r"\b%s\s*=\s*(\w+)\s*;" % re.escape(pname), cbody):
                    aliases.add(local.group(1))
                em = re.search(r"\b(?:%s)\s*\.\s*engine\s*=(?!=)\s*([^;]+);" % "|".join(re.escape(a) for a in aliases),
                               cbody)
                if em is not None:
                    self.touch(c["rel"])
                    return self.engine_keys(c["rel"], c["start"] + em.start(), em.group(1), depth + 1)
            return [], "`%s.engine` is assigned neither in the registering function nor in a function that fills `%s`" % (
                v, v)
        hm = re.match(r"[\w:~]+\s*\((.*)\)\s*(?:const)?$", owner["head"], re.S)
        names = [p[1] for p in _parse_params(hm.group(1))] if hm is not None else []
        if re.match(r"^\w+$", e) and e in names:
            idx = names.index(e)
            keys, whys = set(), []
            for crel in sorted(self.texts):
                ccode = self.texts[crel][1]
                if owner["name"] not in ccode:
                    continue
                for cm in re.finditer(r"(?<![\w.>])(?:\w+::)*%s\s*\(" % re.escape(owner["name"]), ccode):
                    cclose = _paren_close(ccode, cm.end() - 1)
                    cargs = _split_top(ccode[cm.end():cclose])
                    if len(cargs) <= idx or re.match(r"^(?:const\s+)?[\w:]+[\s*&]+\w+$", cargs[idx]) or \
                            ccode[_skip_ws(ccode, cclose + 1, len(ccode)):][:1] == "{":
                        continue
                    ks, why = self.engine_keys(crel, cm.start(), cargs[idx], depth + 1)
                    keys.update(ks)
                    if not ks:
                        whys.append("%s: %s" % (self.where(crel, cm.start()), why))
                    else:
                        self.touch(crel)
            if keys:
                return sorted(keys), ""
            return [], "engine parameter `%s` of %s() is bound by no caller to a kEngine constant%s" % (
                e, owner["name"], " (" + "; ".join(whys) + ")" if whys else "")
        return [], "engine expression `%s` is not bound to a kEngine constant" % e

    def assigned_values(self, rel, owner, off, name):
        """(base, overlays) of the lvalue `name` -- a member, or a local the registering function does not declare as a
        DeviceProfile -- registered at code[off] of the function block `owner`, or the reason it cannot be read.
        base is (rhs, offset) of the last assignment `name = rhs;` before the registration that dominates it (every
        block that encloses the assignment encloses the registration, so it ran on every path to it), None when there
        is none; overlays are the assignments after it that do not dominate it, each (rhs, offset, guard text): on a
        path where that guard held the lvalue holds its rhs instead."""
        raw, code = self.texts[rel]
        start = owner["start"]
        hits = [(start + m.start(), " ".join(m.group(1).split())) for m in re.finditer(
            r"(?<![\w.>:])(?:this\s*->\s*)?%s\s*=(?!=)\s*([^;]+);" % re.escape(name), code[start:off])]
        if not hits:
            return "profile `%s` is neither declared nor assigned in the registering function %s()" % (
                name, owner["name"])
        here = self.guards(rel, off)
        base, overlays = None, []
        for aoff, rhs in hits:
            extra = [g for g in self.guards(rel, aoff) if g not in here]
            if extra:
                overlays.append((rhs, aoff, guard_text(rel, extra)))
            else:
                base, overlays = (rhs, aoff), []
        return base, overlays

    def lvalue_profile(self, rel, code, owner, off, expr, where):
        """(profile, file) registered through the lvalue `expr` (see assigned_values): the profile its last dominating
        assignment stores, built as a builder call or a local profile is, then every later conditional assignment
        merged in as the path on which its guard held (merge_paths: a fact the two paths agree on stays, any other
        becomes the named condition).  With no dominating assignment the other path holds whatever the lvalue held
        before, which this function does not say: every fact it disagrees on is a named condition."""
        bound = self.assigned_values(rel, owner, off, expr)
        if isinstance(bound, str):
            return bound
        base, overlays = bound
        cur, drel = None, rel
        if base is not None:
            built = self.registered_profile(rel, code, base[1], base[0], where)
            if isinstance(built, str):
                return built
            cur, drel = built
        for rhs, aoff, guard in overlays:
            built = self.registered_profile(rel, code, aoff, rhs, where)
            if isinstance(built, str):
                return built
            q, drel = built
            unassigned = cur is None
            if unassigned:
                cur = self.unknown_profile(None, where, "`%s` is not assigned on every path to the registration in %s()" % (
                    expr, owner["name"]))
            merged = copy.deepcopy(cur)
            self.merge_paths(merged, [({"label": guard, "guard": guard}, q),
                                      ({"label": "otherwise", "guard": "not " + guard}, cur)])
            if unassigned:
                merged["idAlts"], merged["id"] = q["idAlts"], q["id"]
            cur = merged
        cur["origin"] = "registered"
        cur["where"] = where
        return cur, drel

    def registered_profile(self, rel, code, off, expr, where):
        """(profile, file) the registered `expr` denotes, or the reason it is not read: a builder call (its parameters
        bound to the call's arguments; an argument read from a device query is runtime-valued), a local profile of
        the registering function (default-constructed or initialised by a builder, then written / filled in), or an
        lvalue (a member) the registering function assigns a builder's result to."""
        cm = re.match(r"^(?:[\w:]+::)?(\w+)\s*\((.*)\)$", expr, re.S)
        env = {}
        if cm is not None:
            cargs = _split_top(cm.group(2))
            c = self.pick_builder(cm.group(1), len(cargs))
            if c is None:
                return "builder `%s` is not defined under %s" % (expr, GRAPH_DIR)
            dm = _DECL_PROFILE.search(self.texts[c["rel"]][1], c["start"], c["end"])
            if dm is None:
                return "builder `%s` declares no local DeviceProfile" % expr
            env = {p[1]: ("e", a, {}) for p, a in zip(c["params"], cargs)}
            var, init, drel, start, end = dm.group(1), dm.group(2), c["rel"], c["start"], c["end"]
            init_at, decl_at = dm.start(2), dm.start()
        elif re.match(r"^\w+$", expr):
            owner = next((b for b in self.function_blocks(rel) if b["start"] < off < b["end"]), None)
            if owner is None:
                return "registration of `%s` is outside a function" % expr
            dm = re.search(r"\b(?:kernelspec::)?DeviceProfile\s+%s\s*(?:=\s*([^;]+))?;" % re.escape(expr),
                           code[owner["start"]:owner["end"]])
            if dm is None:
                return self.lvalue_profile(rel, code, owner, off, expr, where)
            var, init, drel, start, end = expr, dm.group(1), rel, owner["start"], owner["end"]
            init_at, decl_at = owner["start"] + dm.start(1) if dm.group(1) else -1, owner["start"] + dm.start()
        else:
            return "registered expression `%s` is not a builder call or a local profile" % expr
        dcode = self.texts[drel][1]
        if init and init.lstrip().startswith("[") and init_at >= 0:
            # `static const DeviceProfile p = [] { DeviceProfile host; ...; return host; }();`: the lambda's local
            lstart = dcode.index("{", init_at)
            lend = _match_brace(dcode, lstart)
            inner = _DECL_PROFILE.search(dcode, lstart, lend)
            if inner is None:
                return "the lambda that initialises `%s` declares no local DeviceProfile" % var
            var, init, start, end = inner.group(1), inner.group(2), lstart, lend
            decl_at = inner.start()
        # what encloses the profile's own declaration (a device loop, an early return before it, the lambda it is
        # built in) decides whether the profile is registered, not what it holds
        base = self.guards(drel, decl_at)
        p = self.from_init(" ".join(init.split()) if init else None, self.where(drel, start), [])
        self.eval_statements(drel, p, var, start, end, env, base)
        p["id"] = p["id"] or "%s (id not read)" % var
        p["origin"] = "registered"
        p["where"] = where
        return p, drel

    def valid_one_of(self, p, engines):
        """p["oneOf"] while the registered profile is still exactly one of the export profiles of the engine(s) it is
        registered for, else None (it is then an ordinary registered profile whose facts are named conditions): a write
        after the binding, an unread whole-profile write before it, an export set of another engine, or a profileKey that
        serializes `ordinal` (the export copy sets it, so it would no longer have its sample's key) all end it."""
        one = p["oneOf"]
        if one["prior"] != 0 or one["state"] != self.one_of_state(p):
            return None
        if sorted(one["engines"]) != sorted(engines) or "ordinal" in self.key_members:
            return None
        return one

    def registered(self):
        """({engineKey: [profile]}, [unread registration (where, reason)]): the live registration of each backend: every
        `registerDeviceProfile(<engine>, <profile>)` of the tree, in any expression context (`x |= ...`, `if (...)`,
        `return ...`): the engine as engine_keys binds it, the profile as registered_profile reads it."""
        out = {}
        unread = []
        for rel in sorted(self.texts):
            if rel in (PROFILE_CPP, DEVICE_PROFILE_HEADER):
                continue
            raw, code = self.texts[rel]
            if "registerDeviceProfile" not in code:
                continue
            for m in _REGISTER_PROFILE_CALL.finditer(code):
                args = _split_top(code[m.end():_paren_close(code, m.end() - 1)])
                if len(args) != 2 or re.match(r"^(?:const\s+)?(?:std::)?string\b", args[0]):
                    continue    # the declaration, not a registration
                where = self.where(rel, m.start())
                engines, why = self.engine_keys(rel, m.start(), args[0])
                if not engines:
                    unread.append((where, why))
                    self.unread_engines.add(None)       # the engine is not known: any engine may be incomplete
                    continue
                built = self.registered_profile(rel, code, m.start(), " ".join(args[1].split()), where)
                if isinstance(built, str):
                    unread.append((where, built))
                    self.unread_engines.update(engines)
                    continue
                p, drel = built
                if p.get("oneOf") is not None:
                    p["oneOf"] = self.valid_one_of(p, engines)
                # the file and the preprocessor conditions the registration is compiled under (registration_scope)
                p["build"] = {"file": rel, "conds": pp_conditions(code, m.start())}
                self.touch(rel)
                self.touch(drel)
                for key in engines:
                    q = copy.deepcopy(p)
                    if "engine" in q["key"]:
                        q["key"]["engine"] = {"static": True, "value": key, "reason": ""}
                    out.setdefault(key, []).append(q)
            if rel not in self.files and any(rel == w[0].split(":")[0] for w in unread):
                self.files.append(rel)
        return out, unread


def profile_key(profile):
    """(key, runtime fields) of one declared profile: DeviceProfile::profileKey() serializes the members the reader
    tracks per profile (`key`) and the apis as (name, revision) in order; the key is a tuple of them when every one is
    a static value, None (with the names of the runtime-valued members) when any is runtime-valued, guarded or
    unread."""
    parts = []
    runtime = []
    for name in sorted(profile["key"]):
        k = profile["key"][name]
        if not k["static"]:
            runtime.append(name)
        parts.append((name, k["value"]))
    apis = profile["apis"]
    if profile.get("apisRuntime") is not None or any(a["guards"] or a["api"] is None or a["revision"] is None
                                                      for a in apis):
        runtime.append("apis")
    parts.append(("apis", tuple((a["api"], a["revision"]) for a in apis)))
    return (None if runtime else tuple(parts)), runtime


# ---------------------------------------------------------------------------
# the type legalizations an engine's lowering declares (ADR-0184)
# ---------------------------------------------------------------------------
# DeviceProfile::lacks(mask) is empty when the device has every capability of the mask OR hasOrLegalizes it
# (DeviceProfile.cpp:216-223): has(capability), or the engine's lowering declared the legalization of that capability
# (`registerEngineTypeLegalizations(kEngine<X>, typeLegalizationBit(TypeLegalization::<L>) | ..)`, a promise that admission
# equals build: the pass that applies it is built) while the device lacks the capability natively (legalizes, :187-200).
# typeLegalizationOfCapability (:109-118) names the legalization of FP64, INT64, STORAGE8, STORAGE16 and FP8.  A requirement
# of such a capability (admissionDeviceLacks, KernelLaneTables.h:1731-1741) is therefore met on a device without it when
# the lane's engine declares the legalization: Vulkan's `REQUIRE(POSITIONS, INT64)` holds on a device without shaderInt64
# through INT64_WORD_PAIR (ensureVulkanKernelLaneMetadata, VulkanOpLowerings.cpp:1362).
_TYPE_LEGALIZATION_ENUM = re.compile(r"\benum\s+class\s+TypeLegalization\b[^{;]*\{([^}]*)\}")
_LEGALIZATION_OF_CAPABILITY = re.compile(
    r"\bcase\s+(?:\w+::)*DeviceCapability::(\w+)\s*:\s*legalization\s*=\s*(?:\w+::)*TypeLegalization::(\w+)\s*;"
    r"\s*return\s+true\s*;")
_LEGALIZATION_CALL = re.compile(r"(?<![\w.>])(?:\w+::)*registerEngineTypeLegalizations\s*\(")
_LEGALIZATION_BIT = re.compile(r"(?:\w+::)*typeLegalizationBit\s*\(\s*(?:\w+::)*TypeLegalization::(\w+)\s*\)")
_DECLARATION_BEFORE = re.compile(r"\b(?:bool|void|auto|static|inline)\s+(?:\w+::)*$")


def read_engine_legalizations(repo):
    """{"names": [TypeLegalization enumerators], "ofCapability": {DeviceCapability name: legalization name},
    "byEngine": {engine key: {legalization name: {"where": [file:line], "guard": "" | the conditions the call sits under}}},
    "unread": [(where, why)], "files": [...]}.  A tree whose DeviceProfile.h has no `enum class TypeLegalization` has no
    legalization at all (has() alone decides).  An engine is the `kEngine<X>` constant of the call's first argument and its
    legalizations the `typeLegalizationBit(TypeLegalization::<L>)` terms of the second; a call that names its engine or
    mask any other way is `unread`, never guessed.  Preprocessor regions around a file-scope call are build guards (the
    lane tables of the same file sit under them): a call is conditional only under a block, an early return or an #if
    inside its function."""
    out = {"names": [], "ofCapability": {}, "byEngine": {}, "unread": [], "files": [DEVICE_PROFILE_HEADER]}
    with open(os.path.join(repo, DEVICE_PROFILE_HEADER), "r", encoding="utf-8", errors="replace") as f:
        enum = _TYPE_LEGALIZATION_ENUM.search(cs.strip_comments(f.read()))
    if enum is None:
        return out
    out["names"] = re.findall(r"\b([A-Z][A-Z0-9_]*)\b", enum.group(1))
    out["files"].append(PROFILE_CPP)
    with open(os.path.join(repo, PROFILE_CPP), "r", encoding="utf-8", errors="replace") as f:
        profile_raw = f.read()
    out["ofCapability"] = dict(_LEGALIZATION_OF_CAPABILITY.findall(cs.strip_comments(profile_raw)))
    if not out["ofCapability"]:
        out["unread"].append((PROFILE_CPP, "typeLegalizationOfCapability maps no capability to a TypeLegalization the reader "
                                           "can read"))
    base = os.path.join(repo, GRAPH_DIR)
    for root, _dirs, names in os.walk(base):
        for name in sorted(names):
            if not name.endswith(_REGISTRATION_SUFFIXES):
                continue
            path = os.path.join(root, name)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            if "registerEngineTypeLegalizations" not in raw:
                continue
            rel = os.path.relpath(path, repo).replace(os.sep, "/")
            code = cs.strip_comments(raw)
            for m in _LEGALIZATION_CALL.finditer(code):
                where = "%s:%d" % (rel, _line_of(raw, m.start()))
                try:
                    close = _paren_close(code, m.end() - 1)
                except JoinError:
                    out["unread"].append((where, "the registerEngineTypeLegalizations call's parentheses do not balance"))
                    continue
                args = _split_top(code[m.end():close])
                if _DECLARATION_BEFORE.search(code[max(0, m.start() - 40):m.start()]):
                    continue    # the declaration (DeviceProfile.h) or the definition (DeviceProfile.cpp), not a call
                if rel not in out["files"]:
                    out["files"].append(rel)
                engine = re.match(r"^(?:\w+::)*kEngine(\w+)$", args[0].strip()) if len(args) == 2 else None
                if engine is None:
                    out["unread"].append((where, "the engine argument is not a kEngine<X> constant (or the call has not "
                                                 "two arguments): `%s`" % " ".join(code[m.end():close].split())[:80]))
                    continue
                mask = args[1]
                bits = _LEGALIZATION_BIT.findall(mask)
                if re.sub(r"[\s|]", "", _LEGALIZATION_BIT.sub("", mask)) or not bits or any(b not in out["names"] for b in bits):
                    out["unread"].append((where, "the mask is not an OR of typeLegalizationBit(TypeLegalization::<L>) terms: "
                                                 "`%s`" % " ".join(mask.split())[:80]))
                    continue
                found = control_context(code, raw, m.start())
                if found and found[-1][0] == "scope":
                    found = []
                guard = guard_text(rel, [g for g in found if g[0] != "build"])
                per = out["byEngine"].setdefault(_engine_key(engine.group(1)), {})
                for bit in bits:
                    slot = per.setdefault(bit, {"where": [], "guard": guard})
                    slot["where"].append(where)
                    if not guard:
                        slot["guard"] = ""      # registerEngineTypeLegalizations ORs the masks: one unconditional call suffices
    return out


def engine_legalizes(declared, engine, capability):
    """("DECLARED" | "CONDITIONAL" | "NONE", text): whether `engine`'s lowering declares the legalization of `capability`
    (read_engine_legalizations, carried by the declared profiles).  DECLARED: unconditionally; CONDITIONAL: only under a
    condition, or an unread registerEngineTypeLegalizations call may declare it; NONE: the capability has no legalization,
    or the engine declares none (a tree without the legalization policy has none at all)."""
    leg = declared.get("legalizations") or {}
    name = (leg.get("ofCapability") or {}).get(capability)
    if name is None:
        return "NONE", ""
    entry = (leg.get("byEngine") or {}).get(_engine_key(engine), {}).get(name)
    if entry is not None:
        if entry["guard"]:
            return "CONDITIONAL", "%s is declared only under %s (%s)" % (name, entry["guard"], ", ".join(entry["where"]))
        return "DECLARED", "%s declared at %s" % (name, ", ".join(entry["where"]))
    if leg.get("unread"):
        where, why = leg["unread"][0]
        return "CONDITIONAL", "%s may be declared by an unread registerEngineTypeLegalizations call (%s: %s)" % (name, where, why)
    return "NONE", ""


def read_declared_profiles(repo):
    """{"engines": {engineKey: {"canonical": [profile], "registered": [profile], "deduped": [{"profile", "where",
    "sameAs", "sameAsWhere", "build"}]}}, "unread": [(where, reason)],
    "capabilities": [...], "capabilityFields": {...}, "files": [...]}: every profile DeviceProfile::hasApi / has() can
    be asked about, read from source: the canonical samples (DeviceProfile.cpp canonicalProfiles, per engine branch)
    and each backend's live registration.  A profile is {"id", "where", "origin", "fields": {field: {"value" True |
    False | None, "reason", "guards", "where"}}, "apis": [{"api", "revision", "guards", "where"...}], "apisRuntime"}.
    A guarded or runtime-valued field (value None) carries its guard / expression text: a named condition, never a
    guess.  Mirrors coverageDeviceProfiles(engine) = canonicalProfiles(engine) + the registered profiles."""
    if repo in _PROFILE_CACHE:
        return _PROFILE_CACHE[repo]
    reader = _ProfileReader(repo)
    canonical = reader.canonical()
    registered, unread = reader.registered()
    for plist in list(canonical.values()) + list(registered.values()):
        for p in plist:
            _seal_variants(p)
    engines = {}
    for key in sorted(set(canonical) | set(registered)):
        seen = {}
        for p in canonical.get(key, []):
            k, p["keyRuntime"] = profile_key(p)
            if k is not None:
                seen.setdefault(k, p)
        kept, dropped = [], []
        for p in registered.get(key, []):
            one = p.get("oneOf")
            if one is not None:
                # `*profile = <export profile>`: one of the canonical samples, each with the key it has in the set
                # (artifactExportProfiles changes only ordinal and engine, and ordinal is not a profileKey member)
                ids = " | ".join(c["id"] for c in canonical.get(key, []))
                if not ids:
                    unread.append((p["where"], "the export profiles of %s are empty: no profile registers through "
                                               "artifactExportProfiles (%s)" % (key, one["where"])))
                    continue
                dropped.append({"profile": ids, "where": p["where"], "sameAs": ids, "oneOf": one["where"],
                                "sameAsWhere": ", ".join(sorted(set(c["where"] for c in canonical.get(key, [])))),
                                "build": p.get("build"), "record": p})
                continue
            k, p["keyRuntime"] = profile_key(p)
            if k is not None and k in seen:
                dropped.append({"profile": p["id"], "where": p["where"], "sameAs": seen[k]["id"],
                                "sameAsWhere": seen[k]["where"], "build": p.get("build"), "record": p})
            else:
                kept.append(p)
                if k is not None:
                    seen[k] = p
        engines[key] = {"canonical": canonical.get(key, []), "registered": kept, "deduped": dropped}
    legalizations = read_engine_legalizations(repo)
    result = {"engines": engines, "unread": unread, "capabilities": list(reader.caps),
              "capabilityFields": dict(reader.cap_fields), "files": sorted(set(reader.files) | set(legalizations["files"])),
              "repo": repo, "legalizations": legalizations,
              "unreadEngines": sorted(e for e in reader.unread_engines if e is not None),
              "unreadAnyEngine": None in reader.unread_engines,
              "unexecutedListMutations": _collect_unexecuted(engines, reader)}
    _PROFILE_CACHE[repo] = result
    return result


def _collect_unexecuted(engines, reader):
    """[{"where", "text", "field", "reason", "guards", "profiles": [{"engine", "profile", "origin"}]}] (C_LIST_UNEXECUTED): every
    statement that changes a list member of a DeviceProfile (storageTypes, computeTypes, apis, ...) in a form the reader does not
    execute, one entry per statement and member however many profiles and engines it builds (`profiles` names them: a canonical
    sample, a registered or a deduped profile, or a value function's own list with `engine` None).  The member is UNDECIDABLE on
    the paths such a statement is on; the table and the JSON list each one with its file:line, and the summary line counts them."""
    found = {}

    def add(rec, engine, pid, origin):
        slot = found.setdefault((rec["where"], rec["text"], rec["field"]), dict(rec, profiles=[]))
        ref = {"engine": engine, "profile": pid, "origin": origin}
        if ref not in slot["profiles"]:
            slot["profiles"].append(ref)

    for key in sorted(engines):
        entry = engines[key]
        for origin in ("canonical", "registered"):
            for p in entry[origin]:
                for rec in p.get("unexecuted", ()):
                    add(rec, key, p["id"], origin)
        for d in entry["deduped"]:
            for rec in d["record"].get("unexecuted", ()):
                add(rec, key, d["profile"], "deduped")
    for rec in reader.unexecuted_sites.values():
        add(rec, None, None, "value function")
    return sorted(found.values(), key=lambda r: (r["where"], r["text"], r["field"]))


# -- which registrations a native artifact compiles ---------------------------------------------------------------
_PP_DIRECTIVE_LINE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_PP_DEFINE_LINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+(\w+)(?:[ \t]+(.*?))?[ \t]*$")
_CHIP_BUILDS = {}
_SCOPE_CACHE = {}


def pp_conditions(code, offset):
    """[{"expr", "text", "line"}] of the preprocessor conditions that must all hold for code[offset] to be compiled: one
    per open #if / #ifdef / #ifndef region (the whole file's and the function's alike), `expr` the C++ condition of the
    region's active branch with every earlier branch of its chain false (`!(A) && (B)` after `#if A` / `#elif B`), `text`
    the directive that opened the active branch, `line` the region's own first line.  `code` is comment-stripped."""
    regions = []
    lines = code[:offset].split("\n")
    i = 0
    while i < len(lines):
        m = _PP_DIRECTIVE_LINE.match(lines[i])
        first = i + 1
        if m is not None:
            name, rest = m.group(1), m.group(2)
            while rest.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                rest = rest.rstrip()[:-1] + " " + lines[i]
            rest = " ".join(rest.split())
            if name in ("if", "ifdef", "ifndef"):
                expr = rest if name == "if" else ("defined(%s)" % rest if name == "ifdef" else "!defined(%s)" % rest)
                regions.append({"line": first, "branches": [(name, expr, "#%s %s" % (name, rest))]})
            elif name == "elif" and regions:
                regions[-1]["branches"].append(("elif", rest, "#elif %s" % rest))
            elif name == "else" and regions:
                regions[-1]["branches"].append(("else", None, "#else"))
            elif name == "endif" and regions:
                regions.pop()
        i += 1
    out = []
    for r in regions:
        *before, (kind, expr, text) = r["branches"]
        terms = ["!(%s)" % b[1] for b in before]
        if expr is not None:
            terms.append("(%s)" % expr)
        out.append({"expr": " && ".join(terms), "text": text if not before else "%s (after %s)" % (
            text, ", ".join(b[2] for b in before)), "line": r["line"]})
    return out


class _PpEnv(object):
    """The reader interface _ExprParser needs for a preprocessor condition: a name is its value in the environment, and
    nothing else (a function-like macro, a member, an object) is known."""

    @staticmethod
    def lookup(name, env, depth):
        ent = env.get(name)
        return None if ent is None else ent[1]

    @staticmethod
    def call_scalar(name, args, depth):
        return None

    @staticmethod
    def object_binding(name, env, depth=0):
        return None

    @staticmethod
    def member_value(name, field, env, depth):
        return None

    @staticmethod
    def enumerator(name):
        return None

    @staticmethod
    def object_member(name, field, env, depth):
        return None


def eval_preprocessor(expr, defines, undefined=(), defined_in=None):
    """(True | False | None, reason): the value of one #if condition under `defines` ({name: int | str}); an identifier
    that is not in `defines` is undecided (None: a header or the compiler may define it), never 0, unless it is in
    `undefined` (the names that are provably defined nowhere for this translation unit: `defined(X)` is false and X is 0
    in an #if).  defined_in {name: "file:line"}: the project macros that are not in `defines` but are `#define`d in the
    tree; they stay undecided and the reason names that place.  The three-valued && / || / ! of the expression reader
    decide what they can (`0 && X` is false whatever X is)."""
    names = {}
    undefined = set(undefined)
    defined_in = dict(defined_in or {})

    def defined(m):
        name = m.group(1) or m.group(2)
        key = "__defined_%s" % name
        names[key] = ("v", True if name in defines else (False if name in undefined else None))
        return key

    text = re.sub(r"\bdefined\s*(?:\(\s*(\w+)\s*\)|\s+(\w+))", defined, expr)
    env = dict(names)
    unknown = []
    for ident in sorted(set(re.findall(r"[A-Za-z_]\w*", text))):
        if ident in names or ident in ("true", "false"):
            continue
        value = defines.get(ident)
        if value is None and ident in undefined:
            value = 0
        env[ident] = ("v", value if isinstance(value, int) else None)
        if not isinstance(value, int):
            unknown.append(ident)
    toks = _expr_tokens(text)
    if not toks:
        return None, "condition `%s` is outside the reader's grammar" % expr
    parser = _ExprParser(_PpEnv(), toks, env, 0)
    try:
        value = parser.ternary()
    except _Unreducible:
        return None, "condition `%s` is outside the reader's grammar" % expr
    if value is None or parser.i != len(toks):
        names_ = sorted(set(unknown) | set(k[len("__defined_"):] for k, v in names.items() if v[1] is None))
        where = "; ".join("%s is `#define`d at %s, which the join does not trace (the translation units that include "
                          "it are not known)" % (n, defined_in[n]) for n in names_ if n in defined_in)
        return None, "condition `%s` depends on %s, which neither config.h nor the compile command defines%s" % (
            expr, ", ".join(names_) or "an expression the reader cannot reduce", " (%s)" % where if where else "")
    gone = set(undefined) - set(defines)
    absent = "%s is not defined (not in config.h, not on the compile command, no `#define %s` under libnd4j)"
    shown = ", ".join(("%s=%s" % (k, v[1])) if v[1] is not None and k not in gone else (
        absent % (k, k) if k in gone else "%s undefined" % k)
                      for k, v in sorted(env.items()) if not k.startswith("__defined_") and
                      re.search(r"\b%s\b" % re.escape(k), text))
    for k, v in sorted(names.items()):
        n = k[len("__defined_"):]
        if v[1] is False and n in gone and n not in env:
            shown += (", " if shown else "") + absent % (n, n)
    return bool(value), "condition `%s`%s" % (expr, " (%s)" % shown if shown else "")


# -- project macros that no tracked source defines ---------------------------------------------------------------
PROJECT_MACRO_PREFIXES = ("SD_", "HAVE_", "HAS_")
MACRO_SEARCH_SKIP = frozenset(("blasbuild", "build", "cmake-build-debug", "preprocessed", "target", ".cache", ".idea",
                               ".vscode", ".git"))
_MACRO_SUFFIXES = (".h", ".hpp", ".hh", ".hxx", ".inc", ".inl", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".mm",
                   ".m", ".in")
_MACRO_DEFS = {}


def project_macro(name):
    """True for a macro of the project's own namespace (the config.h / CMake definitions: SD_*, HAVE_*, HAS_*).  A
    compiler-predefined macro (`__APPLE__`, `__x86_64__`, `_WIN32`, `__ANDROID_API__`) or one an SDK header defines
    (`VK_KHR_*`, `DNNL_*`, `CUDA_VERSION`) is not: a search of libnd4j cannot say it is undefined."""
    return any(name.startswith(p) and len(name) > len(p) for p in PROJECT_MACRO_PREFIXES)


def macro_definitions(repo, names):
    """{name: [(repo-relative file, line)]}: every `#define <name>` of the tracked sources under libnd4j, for each of
    `names` (an empty list: defined nowhere).  Build output is not searched (MACRO_SEARCH_SKIP: blasbuild/<chip> holds each
    chip's generated config.h, which chip_build reads for that chip alone), nor are the `-D` options a CMake file passes
    (they are on the chip's compile command, which registration_scope reads)."""
    want = sorted(n for n in set(names) if (repo, n) not in _MACRO_DEFS)
    if want:
        found = dict((n, []) for n in want)
        pats = dict((n, re.compile(r"^[ \t]*#[ \t]*define[ \t]+%s\b" % re.escape(n), re.M)) for n in want)
        root = os.path.join(repo, "libnd4j")
        for base, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in MACRO_SEARCH_SKIP)
            for name in sorted(files):
                if not name.endswith(_MACRO_SUFFIXES):
                    continue
                path = os.path.join(base, name)
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except OSError:
                    continue
                for n in want:
                    if n not in text:
                        continue
                    for m in pats[n].finditer(text):
                        found[n].append((os.path.relpath(path, repo).replace(os.sep, "/"), _line_of(text, m.start())))
        for n in want:
            _MACRO_DEFS[(repo, n)] = found[n]
    return dict((n, list(_MACRO_DEFS[(repo, n)])) for n in set(names))


def find_compile_db(build_dir):
    """The compile database of a build directory: a file path is returned as is, else the directory's own
    compile_commands.json, else the one `*/compile_commands.json` below it; anything else is a ValueError."""
    root = Path(build_dir).resolve()
    if root.is_file():
        return str(root)
    direct = root / "compile_commands.json"
    if direct.is_file():
        return str(direct)
    nested = sorted(root.glob("*/compile_commands.json")) if root.is_dir() else []
    if len(nested) != 1:
        raise ValueError("expected exactly one compile_commands.json under %s, found %s" % (root, nested))
    return str(nested[0])


def chip_build(repo, chip):
    """What the native artifact of `chip` compiles, read from its build tree libnd4j/blasbuild/<chip>: {"db": the
    compile database path or None, "why": why there is none, "sources": {repo-relative source: [compile command
    arguments]}, "defines": config.h's `#define NAME VALUE` lines ({name: int | str}) or None, "definesWhy"}."""
    key = (repo, chip)
    if key in _CHIP_BUILDS:
        return _CHIP_BUILDS[key]
    build_dir = os.path.join(repo, "libnd4j", "blasbuild", chip)
    info = {"db": None, "why": "", "sources": {}, "defines": None, "definesWhy": "", "dir": build_dir}
    if not os.path.isdir(build_dir):
        info["why"] = "chip %s has no build tree libnd4j/blasbuild/%s" % (chip, chip)
    else:
        try:
            info["db"] = find_compile_db(build_dir)
        except (ValueError, OSError) as exc:
            info["why"] = "chip %s has no compile database (%s)" % (chip, exc)
    if info["db"] is not None:
        root = os.path.realpath(repo)
        try:
            with open(info["db"], "r", encoding="utf-8", errors="replace") as f:
                entries = json.load(f)
        except (OSError, ValueError) as exc:
            info["db"], info["why"] = None, "chip %s: %s is unreadable (%s)" % (chip, info["db"], exc)
            entries = []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("file"):
                continue
            path = os.path.realpath(os.path.join(entry.get("directory", ""), entry["file"]))
            if path.startswith(root + os.sep):
                args = entry.get("arguments")
                if not args:
                    import shlex
                    try:
                        args = shlex.split(entry.get("command", ""))
                    except ValueError:
                        args = []
                info["sources"].setdefault(os.path.relpath(path, root), []).append(list(args))
    # config.h sits in the build directory the compile database is in (a chip built into a platform subdirectory,
    # blasbuild/vulkan/linux-x86_64, keeps it there), else directly under the chip's build directory
    configs = []
    if info["db"] is not None:
        configs.append(os.path.join(os.path.dirname(info["db"]), "include", "config.h"))
    configs.append(os.path.join(build_dir, "include", "config.h"))
    for config in configs:
        try:
            with open(config, "r", encoding="utf-8", errors="replace") as f:
                defines = {}
                for line in f:
                    m = _PP_DEFINE_LINE.match(line.rstrip("\n"))
                    if m is not None:
                        value = (m.group(2) or "").strip()
                        defines[m.group(1)] = int(value) if re.match(r"^-?\d+$", value) else value
            info["defines"] = defines
            break
        except OSError:
            continue
    if info["defines"] is None:
        info["definesWhy"] = "chip %s has no %s" % (chip, os.path.relpath(os.path.realpath(configs[0]),
                                                                          os.path.realpath(repo)))
    _CHIP_BUILDS[key] = info
    return info


def command_defines(args):
    """{name: int | str} of the `-D` options of one compile command."""
    out = {}
    i = 0
    while i < len(args):
        a = args[i]
        spec = None
        if a == "-D" and i + 1 < len(args):
            spec, i = args[i + 1], i + 1
        elif a.startswith("-D"):
            spec = a[2:]
        if spec:
            name, _eq, value = spec.partition("=")
            out[name] = int(value) if re.match(r"^-?\d+$", value) else (value if _eq else 1)
        i += 1
    return out


def declared_condition_macros(declared):
    """The project macros (project_macro) read by the preprocessor conditions around any registration of `declared`
    (registered and deduped), so that one search of the tree answers all of them."""
    names = set()
    for entry in declared["engines"].values():
        for p in list(entry["registered"]) + list(entry.get("deduped", [])):
            for cond in (p.get("build") or {}).get("conds", ()):
                names.update(n for n in re.findall(r"[A-Za-z_]\w*", cond["expr"])
                             if n not in ("defined", "true", "false") and project_macro(n))
    return names


def undefined_project_macros(repo, conds, defines, config_read=True):
    """(set of names, {name: "file:line"}) for the preprocessor conditions `conds` of one registration under the macros
    `defines` (the chip's config.h plus the translation unit's own `-D` options): the project macros (project_macro) the
    conditions read that `defines` lacks and no tracked source `#define`s, which are undefined for that translation unit
    (`#ifdef` false, `#ifndef` true, 0 in an `#if`); and, for those a tracked source does define, the first place (a header
    keeps the condition undecided, the place named).  config_read False (the chip has no config.h, so any macro may be
    defined there): nothing is undefined."""
    names = set()
    for cond in conds:
        names.update(n for n in re.findall(r"[A-Za-z_]\w*", cond["expr"])
                     if n not in ("defined", "true", "false") and n not in defines and project_macro(n))
    if not names:
        return set(), {}
    defs = macro_definitions(repo, names)
    placed = dict((n, "%s:%d" % defs[n][0]) for n in names if defs[n])
    return (set(n for n in names if not defs[n]) if config_read else set()), placed


def registration_scope(declared, profile, chip):
    """("built" | "not-built" | "unknown", reason): whether the registration of `profile` is compiled into the native
    artifact of `chip`.  Not built when its file is not a translation unit of the chip's compile database (whatever
    config.h says), or a preprocessor condition around it is false under the chip's config.h and the file's own -D
    options (a project macro neither defines and no tracked source `#define`s is undefined: undefined_project_macros).
    Unknown (kept in the set, with the reason as its note) when the chip has no compile database, the registration is in
    a header, or a condition depends on a macro neither defines that something else may define (every macro of a chip
    with no config.h; a compiler or SDK macro; a project macro a header defines): never a guess."""
    build = profile.get("build")
    repo = declared.get("repo")
    if build is None or repo is None:
        return "unknown", "the registration's file and guards were not recorded"
    key = (repo, chip, build["file"], tuple(c["expr"] for c in build["conds"]))
    if key in _SCOPE_CACHE:
        return _SCOPE_CACHE[key]
    info = chip_build(repo, chip)
    rel = build["file"]
    if info["db"] is None:
        out = ("unknown", "%s: build membership of %s is not checked" % (info["why"], rel))
    elif os.path.splitext(rel)[1] in (".h", ".hpp", ".hh", ".inc"):
        out = ("unknown", "%s is a header: the translation units that include it are not traced" % rel)
    elif rel not in info["sources"]:
        out = ("not-built", "%s is not a translation unit of %s" % (
            rel, os.path.relpath(info["db"], os.path.realpath(repo))))
    else:
        verdicts = []
        # one pass over the tree for the macros of every registration's conditions (not one per registration)
        macro_definitions(repo, declared_condition_macros(declared))
        for args in info["sources"][rel]:
            defines = dict(info["defines"] or {})
            defines.update(command_defines(args))
            undefined, defined_in = undefined_project_macros(repo, build["conds"], defines, info["defines"] is not None)
            state, why = "built", ""
            for cond in build["conds"]:
                value, detail = eval_preprocessor(cond["expr"], defines, undefined, defined_in)
                if value is False:
                    state, why = "not-built", "%s at %s:%d is false, %s" % (cond["text"], rel, cond["line"], detail)
                    break
                if value is None and state == "built":
                    state, why = "unknown", "%s at %s:%d: %s%s" % (
                        cond["text"], rel, cond["line"], detail, "; " + info["definesWhy"] if info["defines"] is None else "")
            verdicts.append((state, why))
        out = next((v for v in verdicts if v[0] == "built"), None) or next(
            (v for v in verdicts if v[0] == "unknown"), None) or verdicts[0]
    _SCOPE_CACHE[key] = out
    return out


def engine_profiles(declared, engine, chip=None):
    """The coverageDeviceProfiles(engine) set of a read_declared_profiles result: the canonical samples, then the
    registered profiles; [] when the engine names no profile source at all.  With `chip`, a registered profile whose
    registration the chip's native artifact does not compile (registration_scope) is not in the set; one whose scope is
    unknown stays."""
    hit = declared["engines"].get(_engine_key(engine))
    if hit is None:
        return []
    registered = list(hit["registered"])
    if chip is not None:
        registered = [p for p in registered if registration_scope(declared, p, chip)[0] != "not-built"]
    return list(hit["canonical"]) + registered


def _api_state(profile, api, revision):
    """("HOLDS" | "ABSENT" | "CONDITIONAL", text): DeviceProfile::hasApi(api, revision) on one declared profile."""
    cond = []
    for entry in profile["apis"]:
        if entry["api"] is not None and entry["api"] != api:
            continue
        if entry["api"] is None:
            cond.append("api name %s at %s" % (entry["apiExpr"], entry["where"]))
            continue
        if entry["revision"] is not None and entry["revision"] != revision:
            continue
        if entry["revision"] is None:
            cond.append("revision %s (%s)" % (entry["revisionExpr"], entry["where"]))
        elif entry["guards"]:
            cond.append("%s (%s)" % (entry["guards"], entry["where"]))
        else:
            return "HOLDS", "apis lists %s@%d (%s)" % (api, revision, entry["where"])
    runtime = profile.get("apisRuntime")
    if runtime is not None:
        cond.append("apis = %s (%s)%s" % (runtime["expr"], runtime["where"],
                                          "; " + runtime["guards"] if runtime["guards"] else ""))
    if cond:
        return "CONDITIONAL", "; ".join(cond)
    return "ABSENT", "apis does not list %s@%d" % (api, revision)


def _cap_state(declared, profile, cap):
    """("HOLDS" | "ABSENT" | "CONDITIONAL", text): DeviceProfile::has(cap) on one declared profile."""
    kind, field = declared["capabilityFields"][cap]
    f = profile["fields"][field]
    if f["value"] is True:
        return "HOLDS", "%s (%s)" % (cap, f["reason"])
    if f["value"] is False:
        return "ABSENT", "%s lacks %s (%s)" % (profile["id"], cap, f["reason"] or "false")
    return "CONDITIONAL", "%s: %s%s%s" % (cap, f["reason"], " [" + f["guards"] + "]" if f["guards"] else "",
                                          " (%s)" % f["where"] if f["where"] else "")


def evaluate_member(declared, member, profile):
    """The verdict of one MAPPED_CALL member on one declared profile: {"verdict": HOLDS | ABSENT | CONDITIONAL |
    NUMERICS_PERMISSION | STRUCTURAL_ONLY, "detail"}.  The member holds iff profile.hasApi(api, revision) &&
    !profile.lacks(caps) (resolveProgramRegionMapping :1892 / :1897); numerics is reported, not evaluated (the
    structural probe passes enforceNumericsPermission=false): a member that structurally holds is HOLDS (EXACT),
    NUMERICS_PERMISSION (APPROX_TRANSCENDENTAL: holds at run time only under the numerics permission) or
    STRUCTURAL_ONLY (FLUSHES_SUBNORMALS: never resolves under enforcement); a guarded or runtime-valued fact is
    CONDITIONAL carrying its guard text."""
    conds = []
    state, text = _api_state(profile, member["api"], member["revision"])
    if state == "ABSENT":
        return {"verdict": PV_ABSENT, "detail": text}
    if state == "CONDITIONAL":
        conds.append(text)
    for cap in member["caps"]:
        cstate, ctext = _cap_state(declared, profile, cap)
        if cstate == "ABSENT":
            return {"verdict": PV_ABSENT, "detail": ctext}
        if cstate == "CONDITIONAL":
            conds.append(ctext)
    if conds:
        return {"verdict": PV_CONDITIONAL, "detail": "; ".join(conds)}
    verdict = {"EXACT": PV_HOLDS, "APPROX_TRANSCENDENTAL": PV_NUMERICS, "FLUSHES_SUBNORMALS": PV_STRUCTURAL}[
        member["numerics"]]
    return {"verdict": verdict, "detail": "hasApi(%s, %d) and has(%s)" % (
        member["api"], member["revision"], ",".join(member["caps"]) or "-")}


def member_profile_verdicts(declared, member, engine, chip=None):
    """[{"profile", "origin", "verdict", "detail"}] of one member over coverageDeviceProfiles(engine) of the chip's
    native artifact (engine_profiles: a registration the chip does not compile is not in the set)."""
    out = []
    for p in engine_profiles(declared, engine, chip):
        v = evaluate_member(declared, member, p)
        out.append({"profile": p["id"], "origin": p["origin"], "verdict": v["verdict"], "detail": v["detail"]})
    return out


def aggregate_profile_verdicts(verdicts):
    """The engine cell's verdict over its profiles (KernelLaneCoverage.cpp engineLaneCoverage: the first profile of the
    best rank; a cell admits when ANY profile admits): the best verdict by PROFILE_VERDICT_RANK, HOLDS > CONDITIONAL >
    NUMERICS_PERMISSION > STRUCTURAL_ONLY > ABSENT; ABSENT when the engine has no profile."""
    best = None
    for v in verdicts:
        if best is None or PROFILE_VERDICT_RANK[v["verdict"]] > PROFILE_VERDICT_RANK[best["verdict"]]:
            best = v
    return best["verdict"] if best is not None else PV_ABSENT


# ---------------------------------------------------------------------------
# the device capability a lane table cell requires (W12)
# ---------------------------------------------------------------------------
# A lane table declares, as table data, a device capability one token needs: `require(TensorOp::POSITIONS,
# DeviceCapability::INT64)` (TensorLaneTable::require, KernelLaneTables.h:1404; ExprLaneTable::require,
# KernelExprEmitter.h:1575: both `entries_[op].requirements |= deviceCapabilityBit(capability)`).  legality(TensorOp)
# answers a token that has a mode (EMIT / EXPAND) with a PRIMITIVE_DEVICE decline when admissionDeviceLacks(requirements)
# names a capability the active admission device does not have (KernelLaneTables.h:1731-1741); a SUPPLY / REJECT /
# UNASSIGNED token has answered before the requirement is read, so the requirement only ever limits a token the lane
# implements.  The engine's cell admits when the central dispatch admits on at least ONE of its coverage device profiles
# (KernelLaneCoverage.cpp engineLaneCoverage, :1607-1683), so the requirement's answer is the best verdict of the
# engine's profiles, the aggregation the MAPPED_CALL members use (aggregate_profile_verdicts):
#   HOLDS        some profile has every capability: the requirement never limits the cell (reported, not a condition)
#   CONDITIONAL  no profile holds them for certain and some profile decides one at run time: the named condition
#                DEVICE_CAPABILITY:<names>, evaluated both ways
#   ABSENT       no profile has them (or the engine has no coverage profile): the token is declined, so the cell is NOT
_REQUIRED_CAPABILITY = re.compile(r"^(?:\w+::)*DeviceCapability::(\w+)$")
REQUIREMENT_ABSENT_CAUSE = "DEVICE_LACKS_CAPABILITY"


def profile_requirement_verdict(declared, profile, names, engine=None):
    """{"profile", "origin", "verdict", "detail"}: whether one declared device profile has every capability of `names`
    (DeviceProfile::lacks(mask) is empty: hasOrLegalizes for each).  A capability the profile does not have natively and
    the profile's engine does not legalize makes it ABSENT (the first one is cited, as admissionDeviceLacksCapability does);
    one it decides at run time, or whose legalization is conditional, makes it CONDITIONAL.  A capability the engine's
    lowering legalizes (engine_legalizes) is met either way: `has() || legalizes()`."""
    conds, via = [], []
    for name in names:
        if name not in declared["capabilityFields"]:
            conds.append("%s is not a capability field of the profile reader" % name)
            continue
        state, text = _cap_state(declared, profile, name)
        if state == "HOLDS":
            continue
        how, why = engine_legalizes(declared, engine, name) if engine else ("NONE", "")
        if how == "DECLARED":
            via.append("%s %s; %s" % (name, "is decided at run time" if state == "CONDITIONAL" else "is not native",
                                      "met by the engine's legalization (%s)" % why))
        elif state == "ABSENT" and how == "NONE":
            return {"profile": profile["id"], "origin": profile["origin"], "verdict": PV_ABSENT, "detail": text}
        else:
            conds.append(text if how == "NONE" else "%s; %s" % (text, why))
    if conds:
        return {"profile": profile["id"], "origin": profile["origin"], "verdict": PV_CONDITIONAL,
                "detail": "; ".join(conds)}
    return {"profile": profile["id"], "origin": profile["origin"], "verdict": PV_HOLDS,
            "detail": "; ".join(via) or "has(%s)" % ",".join(names)}


def cell_requirement(cell, declared, engine, chip=None):
    """The device requirement of one coverage_source TENSOR / EXPR cell, None when the cell requires nothing:
    {"capabilities": [DeviceCapability names], "unread": [require() arguments that are not a DeviceCapability
    enumerator], "where": [the require() statements' file:line], "guarded": [their run-time conditions], "profiles":
    [{"profile", "origin", "verdict", "detail"}], "legalized": [the capabilities the engine's lowering legalizes],
    "best": HOLDS | CONDITIONAL | ABSENT, "why"}.  `declared`: the
    read_declared_profiles result (None: the profiles were not read, so the answer is the named condition); `chip`: the
    native artifact whose build decides which registrations count (engine_profiles).  An argument the reader cannot name
    as an enumerator, and a require() under a run-time condition, are never guessed: the requirement is CONDITIONAL."""
    texts = list(cell.get("requires") or ())
    if not texts:
        return None
    names, unread = [], []
    for text in texts:
        m = _REQUIRED_CAPABILITY.match(str(text).strip())
        if m is not None and m.group(1) in DEVICE_CAPABILITIES:
            if m.group(1) not in names:
                names.append(m.group(1))
        elif str(text) not in unread:
            unread.append(str(text))
    names.sort(key=DEVICE_CAPABILITIES.index)
    guarded = sorted(set(c for conds in (cell.get("requiresWhen") or ()) for c in conds))
    where = list(cell.get("requiresAt") or ()) or ([cell["line"]] if cell.get("line") else [])
    rec = {"capabilities": names, "unread": unread, "where": where, "guarded": guarded, "profiles": [], "legalized": [],
           "best": PV_CONDITIONAL, "why": ""}
    if unread:
        rec["why"] = "the require() argument %s is not a DeviceCapability enumerator the reader knows" % ", ".join(unread)
    elif guarded:
        rec["why"] = "a require() sits under the run-time condition %s" % " && ".join(guarded)
    elif declared is None:
        rec["why"] = "the device profiles are not read"
    else:
        # the capabilities the engine's lowering legalizes (a profile without them natively still meets the requirement)
        rec["legalized"] = ["%s: %s" % (n, why) for n in names
                            for how, why in [engine_legalizes(declared, engine, n)] if how == "DECLARED"]
        rec["profiles"] = [profile_requirement_verdict(declared, p, names, engine)
                           for p in engine_profiles(declared, engine, chip)]
        rec["best"] = aggregate_profile_verdicts(rec["profiles"])
        rec["why"] = "best over %d coverage device profile(s) of %s" % (len(rec["profiles"]), engine)
    return rec


def requirement_atom(rec):
    """The named condition (DEVICE_PROFILE) of a CONDITIONAL requirement: DEVICE_CAPABILITY:<names>."""
    if rec["unread"]:
        return "DEVICE_CAPABILITY:unread (%s)" % ", ".join(rec["unread"])
    if rec["guarded"]:
        return "DEVICE_CAPABILITY:%s when %s" % (",".join(rec["capabilities"]), " && ".join(rec["guarded"]))
    return "DEVICE_CAPABILITY:%s" % ",".join(rec["capabilities"])


def requirement_prim(prim, rec):
    """`prim` (the cell's own primitive) limited by the cell's device requirement: an implementing cell stays implemented
    where the requirement HOLDS, is declined (cause DEVICE_LACKS_CAPABILITY:<names>) where it is ABSENT, and holds only
    in the worlds where the named condition DEVICE_CAPABILITY:<names> holds where it is CONDITIONAL.  A cell the lane
    does not implement (supply, reject, unassigned, a seal-derived composite) is unchanged: the mode answers before the
    requirement is read."""
    best = rec["best"]
    if best == PV_HOLDS:
        return prim
    if best == PV_ABSENT:
        cause = "%s:%s" % (REQUIREMENT_ABSENT_CAUSE, ",".join(rec["capabilities"]))

        def lacking(assign, _inner=prim.fn, _cause=cause):
            status, why = _inner(assign)
            return (NOT, _cause) if status == IMPL else (status, why)

        return Prim(prim.atoms, lacking)
    atom = requirement_atom(rec)

    def conditional(assign, _inner=prim.fn, _atom=atom):
        status, why = _inner(assign)
        return (NOT, _atom) if status == IMPL and not assign[_atom] else (status, why)

    return Prim(prim.atoms | {atom}, conditional)


def sample_contradictions(declared):
    """[{"engine", "sample", "sampleWhere", "kind", "fact", "sampleValue", "produced", "verb", "places", "text", "paths"}]:
    the canonical samples that no single registration path can be.  v12 (D2): a sample is consistent only when ONE path of
    ONE registration gives, for EVERY member DeviceProfile::profileKey serializes (the capability booleans, the storage /
    compute / matrix-unit / atomic type sets, the quantized formats, the apis, the sizes, the floatEnvironment members), either
    a run-time value (any) or exactly the sample's constant.  The paths of a registration are its variants (the profile reader
    forks one at every guarded write and unions a switch's cases), over every registration on ANY chip (a registration the chip
    does not compile is still a registration of the engine).  The identity members (engine, deviceId, acceleratorName) name a
    device and are not compared: a sample's id is a label.  A sample no path matches is reported once, with each path's
    differing members; no sample is matched to a path by a heuristic.  The set-valued members compare as sets of type names
    (qualifiers dropped).  An engine with no registration, or one a registration of which could not be read
    (declared["unread*"]), is not checked (it has no path set).  The variants over-approximate the paths (two guards on one
    condition fork independently), so the check can only miss a contradiction, never invent one."""
    out = []
    for key, entry in sorted(declared["engines"].items()):
        regs = list(entry["registered"]) + [d["record"] for d in entry.get("deduped", ()) if d.get("record") is not None]
        if not regs or key in declared.get("unreadEngines", ()) or declared.get("unreadAnyEngine"):
            continue
        for s in entry["canonical"]:
            want = _sample_vector(s)
            if not want:
                continue
            paths, consistent = [], False
            for r in regs:
                seen = set()
                for variant in r.get("variants") or ():
                    diffs = [(name, value, variant[name]) for name, value in sorted(want.items())
                             if variant.get(name) is not None and _variant_text(name, variant[name]) != _variant_text(name, value)]
                    if not diffs:
                        consistent = True
                        break
                    sig = tuple((n, _variant_text(n, b)) for n, _a, b in diffs)
                    if sig not in seen:
                        seen.add(sig)
                        paths.append({"registration": r["where"], "differs": diffs})
                if consistent:
                    break
            if consistent or not paths:
                continue
            paths.sort(key=lambda p: (len(p["differs"]), p["registration"]))
            shown = "; ".join("path of the registration at %s differs in %s" % (p["registration"], ", ".join(
                "%s (sample %s, path %s)" % (n, _variant_text(n, a), _variant_text(n, b)) for n, a, b in p["differs"]))
                              for p in paths[:6])
            if len(paths) > 6:
                shown += " (+%d more paths)" % (len(paths) - 6)
            fields = sorted(set(n for p in paths for n, _a, _b in p["differs"]))
            places = []
            for p in paths:
                if p["registration"] not in places:
                    places.append(p["registration"])
            text = "profileKey vector (sample %s: no single registered path gives the sample's constant for every member; %s)" % (
                s["id"], shown)
            out.append({"engine": key, "sample": s["id"], "sampleWhere": s["where"], "kind": "vector",
                        "fact": ",".join(fields), "sampleValue": dict((n, want[n]) for n in fields), "produced": [],
                        "verb": "differs", "places": places, "text": text, "paths": paths})
    return out


def _variant_text(name, value):
    """A profileKey member value as comparable text: a set-valued member as the sorted type names with their qualifiers
    dropped (`DataType::FLOAT32` and `FLOAT32` are one name), any other value as it is."""
    if isinstance(value, tuple):
        if name == "apis":
            return "{%s}" % ", ".join("%s@%s" % (a, r) for a, r in value)
        return "{%s}" % ", ".join(sorted(set(re.sub(r"^(?:\w+\s*::\s*)+", "", str(t)).strip() for t in value)))
    return _value_text(value)


def _sample_vector(sample):
    """{member: constant} of a canonical sample's profileKey members that are constants (a run-time-valued member holds
    any value, so it constrains nothing), the apis included when they are concrete."""
    out = dict((n, k["value"]) for n, k in sample["key"].items() if k["static"] and n not in _IDENTITY_MEMBERS)
    apis = _apis_value(sample)
    if apis is not None:
        out["apis"] = apis
    return out


def read_flush_composition(repo):
    """{"MIN": (ops...), "MAX": (ops...)}: the ExprOps of the central composition a flushing device expands a
    lane-mapped MIN / MAX to (KernelExprMath.cpp composeMinTernary / composeMaxTernary: `select(a < b, a, b)`).
    The comparison becomes its CMP_* op, plus SELECT.  A source form this does not recognise is an error."""
    with open(os.path.join(repo, KERNEL_EXPR_MATH), "r", encoding="utf-8", errors="replace") as f:
        code = cs.strip_comments(f.read())
    out = {}
    for op, fn in (("MIN", "composeMinTernary"), ("MAX", "composeMaxTernary")):
        m = re.search(r"\bExpr\s+%s\s*\([^)]*\)\s*\{\s*return\s+select\s*\(\s*a\s*(<=|>=|==|!=|<|>)\s*b\s*,\s*a\s*,\s*b\s*\)"
                      r"\s*;\s*\}" % fn, code)
        if m is None:
            raise JoinError("%s: %s is not `return select(a <cmp> b, a, b);`" % (KERNEL_EXPR_MATH, fn))
        out[op] = (_COMPARISON_OPS[m.group(1)], "SELECT")
    return out


def _fact(verdict, detail="", where=None, answered_by=ANSWERED_BY_JOIN, emitting=None, atoms=(), fn=None):
    """One normalized lane fact.  atoms / fn: a fact of the fallback readers that depends on named conditions of the
    lane's world (verdict CONDITIONAL); fn(assign) -> True | False."""
    out = {"verdict": verdict, "detail": detail, "where": list(where or []), "answeredBy": answered_by,
           "atoms": tuple(atoms), "fn": fn}
    if emitting is not None:
        out["emittingVerdict"] = emitting
    return out


def own_capability_fact(raw, name):
    """The fallback reader's fact for one LANE condition, or None when no reader knows the name.  raw: the
    read_lane_capabilities result."""
    caps = raw["capabilities"]
    if name in (LANE_FOLD_ORDER_HOST_CHUNKS, LANE_FOLD_ORDER_DEVICE_BLOCK):
        fold = caps["foldOrder"]
        value = fold["value"]
        where = fold["where"]
        if value is None:
            return _fact("UNDECIDABLE", fold["reason"], where)
        if value == "ARTIFACT":
            art = fold.get("artifact")
            if art is None:
                return _fact("UNDECIDABLE", "the lane's fold order is nativeArtifactFoldOrder(); the function was not read",
                             where)
            if "error" in art:
                return _fact("UNDECIDABLE", "the lane's fold order is nativeArtifactFoldOrder(), which is not read: %s" %
                             art["error"], where)
            # one `<chip>:<VALUE>` token per chip whose artifact decides the function's condition (fact_value reads them); a
            # chip left out is undecided, never defaulted
            detail = "%s (nativeArtifactFoldOrder: %s when `%s`, else %s; %s)%s" % (
                " ".join("%s:%s" % (c, v) for c, v in art["chips"].items() if v), art["ifValue"], art["guard"],
                art["elseValue"], art["where"],
                "; undecided: %s" % "; ".join("%s (%s)" % kv for kv in sorted(art["undecided"].items()))
                if art["undecided"] else "")
            return _fact("PER_ARTIFACT", detail, where)
        holds = name.endswith("_" + value)
        return _fact("HOLDS" if holds else "ABSENT", "foldOrder %s" % value, where)
    if name in CAPABILITY_CONDITIONS:
        cap = caps[name]
        if cap["value"] is None:
            return _fact("UNDECIDABLE", cap["reason"], cap["where"])
        return _fact("HOLDS" if cap["value"] else "ABSENT", cap["reason"], cap["where"])
    if name in TRAIT_FACTS:
        cap = (raw.get("traits") or {}).get(TRAIT_FACTS[name])
        if cap is None:
            return _fact("UNDECIDABLE", "capabilities not read")
        if cap["value"] is None:
            return _fact("UNDECIDABLE", cap["reason"], cap["where"])
        return _fact("HOLDS" if cap["value"] else "ABSENT", cap["reason"], cap["where"])
    if name == FLUSH and raw.get("deviceFlush") is not None:
        flush = raw["deviceFlush"]
        return _fact(flush["verdict"], flush["detail"], flush["where"])
    if name.startswith("IDIOM_") and raw.get("idioms") is not None:
        idioms = raw["idioms"]
        idiom = name[len("IDIOM_"):]
        if idiom not in idioms["enumerators"]:
            return _fact("UNDECIDABLE", "%s is not a SelectCompareIdiom enumerator (%s)" % (
                idiom, ", ".join(idioms["enumerators"])))
        if not idioms.get("laneFiles"):
            return _fact("UNDECIDABLE", "the engine has no lane files to read .mapIdiom registrations from")
        hit = idioms["found"].get(idiom)
        if hit is None:
            return _fact("ABSENT", "the lane files hold no .mapIdiom(SelectCompareIdiom::%s, ...) call" % idiom)
        if hit["value"] is None:
            return _fact("UNDECIDABLE", hit["reason"], hit["where"])
        return _fact("HOLDS", hit["reason"], hit["where"])
    return None


def fact_value(fact, name, chip):
    """True / False / None (not decided: a named condition) of one normalized fact for one chip.  PER_ARTIFACT
    reads `<chip>:<VALUE> ... other:<VALUE>` of its detail: the condition holds when VALUE is HOLDS, or when the
    condition's name ends in `_<VALUE>` (LANE_FOLD_ORDER_DEVICE_BLOCK holds for DEVICE_BLOCK)."""
    v = fact["verdict"]
    if v == "HOLDS":
        return True
    if v == "ABSENT":
        return False
    if v == "PER_ARTIFACT":
        table = {}
        for tok in fact.get("detail", "").split():
            key, sep, val = tok.partition(":")
            if sep and val:
                table[key] = val
        value = table.get(chip, table.get("other"))
        if value is None:
            return None
        if value in ("HOLDS", "ABSENT"):
            return value == "HOLDS"
        return name.endswith("_" + value)
    return None


# ---------------------------------------------------------------------------
# engines of the eager delegation backends
# ---------------------------------------------------------------------------
ENGINE_ENUM_FILE = "libnd4j/include/execution/Engine.h"
DELEGATION_REGISTRATION_DIR = "libnd4j/include/ops/declarable/platform"
_REGISTRATION_SUFFIXES = (".cpp", ".cu", ".h", ".hpp", ".mm", ".cc", ".cuh")
_ENGINE_ENUMERATOR = re.compile(r"\b(ENGINE_\w+)\s*=\s*(\d+)")
_DELEGATION_PROVIDER = re.compile(
    r"\bregisterDelegationBackendProvider\s*\(\s*\"([^\"]+)\"\s*,\s*(?:\w+::)*(ENGINE_\w+)\s*,")
_DELEGATION_DIRECT = re.compile(r"\bregisterDelegationBackend\s*\(\s*(?:\w+::)*(ENGINE_\w+)\s*,")


def read_engine_map(repo):
    """The samediff::Engine of the eager delegation backends: the Engine enum (Engine.h) and every
    registerDelegationBackendProvider("<name>", samediff::Engine::ENGINE_X, ...) /
    registerDelegationBackend(ENGINE_X, ...) call of the platform directory (comments stripped).  The census names a
    platform-helper decline by `engine N`: byNumber maps N to the enumerator, `backends` to the delegation backend
    names registered for it.  {"enum": {ENGINE_X: N}, "byNumber": {N: ENGINE_X}, "registrations": [{backend, engine,
    number, where}], "files": [repo-relative files read]}"""
    with open(os.path.join(repo, ENGINE_ENUM_FILE), "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    enum = dict((m.group(1), int(m.group(2))) for m in _ENGINE_ENUMERATOR.finditer(cs.strip_comments(raw)))
    files = [ENGINE_ENUM_FILE]
    regs = []
    base = os.path.join(repo, DELEGATION_REGISTRATION_DIR)
    for root, _dirs, names in os.walk(base):
        for name in sorted(names):
            if not name.endswith(_REGISTRATION_SUFFIXES):
                continue
            rel = os.path.relpath(os.path.join(root, name), repo).replace(os.sep, "/")
            with open(os.path.join(root, name), "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            if "registerDelegationBackend" not in text:
                continue
            code = cs.strip_comments(text)
            hits = [(m.group(1), m.group(2), m.start()) for m in _DELEGATION_PROVIDER.finditer(code)]
            hits += [(None, m.group(1), m.start()) for m in _DELEGATION_DIRECT.finditer(code)]
            if hits:
                files.append(rel)
            for backend, engine, off in hits:
                regs.append({"backend": backend, "engine": engine, "number": enum.get(engine),
                             "where": "%s:%d" % (rel, _line_of(code, off))})
    regs.sort(key=lambda r: (r["where"], r["engine"]))
    providers, platform_impl, extra_files = _read_deferred_providers(repo, enum)
    files.extend(extra_files)
    skipped, skipped_files, platform_rejection_active = read_centrally_skipped_engines_status(repo, enum)
    files.extend(skipped_files)
    labels = dict((m.group(1), m.group(2)) for m in _ENGINE_LABEL.finditer(cs.strip_comments(raw)))
    engines = []
    for name, number in sorted(enum.items(), key=lambda kv: kv[1]):
        entry_providers = [{"kind": "delegation", "provider": r["backend"] or "<direct registerDelegationBackend>",
                            "phase": "MAPPED_DELEGATION", "where": r["where"], "laneEngines": [], "guard": None}
                           for r in regs if r["engine"] == name]
        entry_providers += [p for p in providers if name in p["engines"]]
        engines.append({"engine": name, "number": number, "label": labels.get(name), "providers": entry_providers,
                        "handWrittenPlatformImpl": platform_impl.get(name, 0)})
    return {"enum": enum, "byNumber": dict((n, e) for e, n in enum.items()), "registrations": regs,
            "engines": engines, "lanePhaseProviders": [p for p in providers if p["phase"] == "LANE_COVERAGE"],
            "centrallySkippedEngines": skipped, "platformHelperRejectionActive": platform_rejection_active,
            "files": sorted(set(files))}


# The engines the central platform-helper decline never asks (v16, W3).  platformHelperRejection (AttentionStageHooks.cpp) loops
# over KernelDispatchHelper::helperEngines() and `continue`s past an engine BEFORE its enabled / registered / accepts probes, so a
# helper of such an engine is never the "platform helper native execution runs" that declines a row, on ANY lane.  ENGINE_MLIR is
# one: mlirUtils.cpp registers one MlirEagerHelper per row the CPU-MLIR lane admits and that helper executes the row's own central
# program through the shared lane (not a foreign arithmetic order).  The statements are READ here, never listed: the function, the
# `count = helperEngines(engines)` call and the loop over it are verified (a form the file no longer has is a JoinError, never a
# silently stale model), and every unconditional `if (<engine> == samediff::ENGINE_X) continue;` of the loop body is one skip.
#
# platformHelperRejection may instead ask the native-helper runtime oracle (nativeHelperEngineFor, RuntimeOracles.cpp), which
# evaluates liveNativeHelperEngine; the loop then lives there, and every link of that chain is verified the same way.  Inside
# the loop a skip is either one literal engine, or the lane-backed skip `if (!eagerLaneOfHelperEngine(engine).empty())
# continue;`, which skips every engine a registerEagerLaneHelperEngine(samediff::ENGINE_X, ...) call registers: those
# registrations are READ from the source tree (EAGER_LANE_SOURCE_ROOT), never listed here.
HELPER_REJECTION_FILE = "libnd4j/include/graph/kernelspec/impl/AttentionStageHooks.cpp"
HELPER_ORACLE_FILE = "libnd4j/include/graph/dispatch/impl/RuntimeOracles.cpp"
EAGER_LANE_SOURCE_ROOT = "libnd4j/include"
_HELPER_REJECTION_FN = re.compile(
    r"\bstd::string\s+platformHelperRejection\s*\(\s*const\s+RowDispatch\s*&\s*\w+\s*\)\s*\{")
_HELPER_ORACLE_CALL = re.compile(r"\b(?:\w+::)*nativeHelperEngineFor\s*\(")
_HELPER_ORACLE_FN = re.compile(r"\bint\s+nativeHelperEngineFor\s*\(\s*const\s+SlotDescriptor\s*&\s*\w+\s*\)\s*\{")
_HELPER_LIVE_CALL = re.compile(r"\b(?:\w+::)*liveNativeHelperEngine\s*\(")
_HELPER_LIVE_FN = re.compile(r"\bint\s+liveNativeHelperEngine\s*\(\s*const\s+SlotDescriptor\s*&\s*\w+\s*\)\s*\{")
_HELPER_LANE_SKIP = re.compile(
    r"\bif\s*\(\s*!\s*(?:\w+::)*eagerLaneOfHelperEngine\s*\(\s*(\w+)\s*\)\s*\.\s*empty\s*\(\s*\)\s*\)\s*"
    r"(?:continue\s*;|\{\s*continue\s*;\s*\})")
_EAGER_LANE_REGISTRATION = re.compile(r"\b(?:\w+::)*registerEagerLaneHelperEngine\s*\(\s*(?:\w+::)*(ENGINE_\w+)\s*,")
_EAGER_LANE_SOURCE_SUFFIXES = (".cpp", ".cu", ".h", ".hpp", ".cuh")
_HELPER_ENGINES_CALL = re.compile(
    r"\bconst\s+int\s+(\w+)\s*=\s*(?:\w+::)*KernelDispatchHelper::helperEngines\s*\(\s*(\w+)\s*\)\s*;")
_HELPER_ENGINE_LOOP = re.compile(
    r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\+\+\1\s*\)\s*\{\s*"
    r"const\s+(?:\w+::)*Engine\s+(\w+)\s*=\s*(\w+)\s*\[\s*\1\s*\]\s*;")
_HELPER_ENGINE_SKIP = re.compile(
    r"\bif\s*\(\s*(\w+)\s*==\s*(?:\w+::)*(ENGINE_\w+)\s*\)\s*(?:continue\s*;|\{\s*continue\s*;\s*\})")
_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"')


def _read_helper_function(repo, rel, fn_re, what):
    """(raw, code, body offset, body) of the function fn_re defines in rel; a missing file or definition is a JoinError
    naming rel."""
    path = os.path.join(repo, rel)
    if not os.path.isfile(path):
        raise JoinError("%s: missing, so %s cannot be read: the engines the central platform-helper decline never asks "
                        "cannot be read" % (rel, what))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    code = cs.strip_comments(raw)
    fn = _HELPER_REJECTION_FN.search(code) if fn_re is None else fn_re.search(code)
    if fn is None:
        raise JoinError("%s: no %s definition: the engines the central platform-helper decline never asks cannot be "
                        "read" % (rel, what))
    body_lo = fn.end()
    return raw, code, body_lo, code[body_lo:cs.skip_balanced(code, fn.end() - 1) - 1]


def _unconditional_in(loop_body, offset):
    """Whether the statement at offset of a loop body sits at the body's own brace depth (not under another condition)."""
    before = _STRING_LITERAL.sub('""', loop_body[:offset])
    return before.count("{") - before.count("}") == 0


def read_eager_lane_registrations(repo):
    """[{"engine": ENGINE_X, "where": "file:line"}]: every registerEagerLaneHelperEngine(samediff::ENGINE_X, ...) call under
    EAGER_LANE_SOURCE_ROOT, in path order.  The declaration and definition (an Engine parameter, not an ENGINE_ value)
    are no registration."""
    out = []
    root = os.path.join(repo, EAGER_LANE_SOURCE_ROOT)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if not name.endswith(_EAGER_LANE_SOURCE_SUFFIXES):
                continue
            path = os.path.join(dirpath, name)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            if "registerEagerLaneHelperEngine" not in raw:
                continue
            code = cs.strip_comments(raw)
            rel = os.path.relpath(path, repo).replace(os.sep, "/")
            for m in _EAGER_LANE_REGISTRATION.finditer(code):
                out.append({"engine": m.group(1), "where": "%s:%d" % (rel, _line_of(raw, m.start()))})
    return out


def read_centrally_skipped_engines(repo, enum):
    """([{"engine": ENGINE_X, "number", "where": "file:line", "function"[, "registeredAt": "file:line"]}], [files read]):
    the engines platformHelperRejection skips unasked (see the block comment above).  A tree without
    AttentionStageHooks.cpp or with platformHelperRejection retired (ADR-0201 Decision 4) has no central
    platform-helper decline to read."""
    skipped, files, _active = read_centrally_skipped_engines_status(repo, enum)
    return skipped, files


def read_centrally_skipped_engines_status(repo, enum):
    """(skipped, files, active): reads platformHelperRejection from AttentionStageHooks.cpp when present.
    When AttentionStageHooks.cpp has retired platformHelperRejection (ADR-0201 Decision 4: neither
    platformHelperRejection nor any helperEngines/nativeHelperEngineFor call remains in stripped code),
    returns ([], [HELPER_REJECTION_FILE], False).  A renamed function that still probes helperEngines or
    nativeHelperEngineFor still fails closed with JoinError."""
    path = os.path.join(repo, HELPER_REJECTION_FILE)
    if not os.path.isfile(path):
        return [], [], False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw_check = f.read()
    code_check = cs.strip_comments(raw_check)
    if _HELPER_REJECTION_FN.search(code_check) is None:
        if _HELPER_ENGINES_CALL.search(code_check) is None and _HELPER_ORACLE_CALL.search(code_check) is None:
            return [], [HELPER_REJECTION_FILE], False
    raw, code, body_lo, body = _read_helper_function(
        repo, HELPER_REJECTION_FILE, None, "`std::string platformHelperRejection(const RowDispatch&)`")
    files = [HELPER_REJECTION_FILE]
    loop_file, loop_fn = HELPER_REJECTION_FILE, "platformHelperRejection"
    if _HELPER_ENGINE_LOOP.search(body) is None and _HELPER_ORACLE_CALL.search(body) is not None:
        # platformHelperRejection asks the native-helper oracle; the oracle evaluates liveNativeHelperEngine.
        _, _, _, oracle_body = _read_helper_function(
            repo, HELPER_ORACLE_FILE, _HELPER_ORACLE_FN,
            "`int nativeHelperEngineFor(const SlotDescriptor&)` (the oracle platformHelperRejection asks)")
        files.append(HELPER_ORACLE_FILE)
        if _HELPER_LIVE_CALL.search(oracle_body) is None:
            raise JoinError("%s: nativeHelperEngineFor no longer evaluates liveNativeHelperEngine: the engines the central "
                            "platform-helper decline skips cannot be read" % HELPER_ORACLE_FILE)
        raw, code, body_lo, body = _read_helper_function(
            repo, HELPER_ORACLE_FILE, _HELPER_LIVE_FN, "`int liveNativeHelperEngine(const SlotDescriptor&)`")
        loop_file, loop_fn = HELPER_ORACLE_FILE, "liveNativeHelperEngine"
    call = _HELPER_ENGINES_CALL.search(body)
    loop = _HELPER_ENGINE_LOOP.search(body)
    if call is None or loop is None or loop.group(2) != call.group(1) or loop.group(4) != call.group(2):
        raise JoinError("%s: %s no longer loops `for (int i = 0; i < count; ++i) { const samediff::Engine "
                        "engine = engines[i]; ...}` over `count = KernelDispatchHelper::helperEngines(engines)`: the engines it "
                        "skips cannot be read" % (loop_file, loop_fn))
    engine_var = loop.group(3)
    brace = body_lo + loop.start() + loop.group(0).index("{")
    loop_lo = brace + 1
    loop_body = code[loop_lo:cs.skip_balanced(code, brace) - 1]
    out = []
    for m in _HELPER_ENGINE_SKIP.finditer(loop_body):
        if m.group(1) != engine_var or not _unconditional_in(loop_body, m.start()):
            continue  # another variable, or nested under another condition: not an unconditional skip
        out.append({"engine": m.group(2), "number": enum.get(m.group(2)),
                    "where": "%s:%d" % (loop_file, _line_of(raw, loop_lo + m.start())), "function": loop_fn})
    lane_skips = [m for m in _HELPER_LANE_SKIP.finditer(loop_body)
                  if m.group(1) == engine_var and _unconditional_in(loop_body, m.start())]
    if lane_skips:
        where = "%s:%d" % (loop_file, _line_of(raw, loop_lo + lane_skips[0].start()))
        seen = set(s["engine"] for s in out)
        registrations = read_eager_lane_registrations(repo)
        for r in registrations:
            if r["engine"] in seen:
                continue
            seen.add(r["engine"])
            out.append({"engine": r["engine"], "number": enum.get(r["engine"]), "where": where, "function": loop_fn,
                        "registeredAt": r["where"]})
        files.extend(sorted(set(r["where"].rsplit(":", 1)[0] for r in registrations)))
    return out, files, True


_ENGINE_LABEL = re.compile(r"\bcase\s+(?:\w+::)*(ENGINE_\w+)\s*:\s*return\s+\"([^\"]*)\"\s*;")
_DEFERRED_PROVIDER = re.compile(
    r"\bregisterDeferredHelperProvider\s*\(\s*\"([^\"]+)\"\s*,\s*&?\s*(\w+)\s*(?:,\s*(?:\w+::)*DeferredHelperPhase::"
    r"(\w+))?\s*\)")
_DEFERRED_DRAIN = re.compile(r"\bregisterDeferredHelperProvider\s*\(\s*name\s*,\s*&\s*(\w+)\s*\)")
_ENGINE_USE = re.compile(r"\bsamediff::(ENGINE_\w+)")
_LANE_ENGINE_USE = re.compile(r"\bkernelspec::kEngine(\w+)")
_PLATFORM_IMPL = re.compile(r"\bPLATFORM_IMPL\w*\s*\(\s*\w+\s*,\s*(?:\w+::)*(ENGINE_\w+)")
_FILE_GUARD = re.compile(r"^\s*#\s*if\s+(?:defined\s*\(\s*(HAVE_\w+)\s*\)|(HAVE_\w+))", re.M)
HELPER_CMAKE = "libnd4j/cmake/HelperConfiguration.cmake"
_CMAKE_IF = re.compile(r"^\s*if\s*\(\s*(HAVE_\w+)\s*[()\s]")


def _cmake_guard(repo, rel):
    """(macro, "file:line") of the `if(HAVE_X)` block of HelperConfiguration.cmake whose source glob names the
    directory of `rel` (platform/<dir>/*.cpp), or None."""
    directory = os.path.dirname(rel).split("ops/declarable/platform/", 1)[-1].split("/")[0]
    path = os.path.join(repo, HELPER_CMAKE)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    for i, text in enumerate(lines):
        if "platform/%s/" % directory in text and "GLOB" not in text:
            for j in range(i, -1, -1):
                m = _CMAKE_IF.match(lines[j])
                if m:
                    return m.group(1), "%s:%d" % (HELPER_CMAKE, j + 1)
    return None


_ACL_FILTER_FORMS = (
    # (filter, regex over the comment-stripped armDerivedEagerHelpers.cpp): the source form each modelled filter must
    # still have; a form the file no longer has is an error, never a silently stale model.
    ("BODYLESS", r"if\s*\(\s*row\.row\s*==\s*nullptr\s*\)\s*return\s+false\s*;\s*if\s*\(\s*!\s*row\.row\s*->\s*hasBody\s*\)"
                 r"\s*\{\s*return\s+row\.row\s*->\s*category\s*==\s*kernelspec::KernelCategory::NORMALIZATION\s*;\s*\}"),
    ("UNTRANSLATED_OR_SUPPLIED",
     r"translation\s*==\s*kernelspec::PrimitiveTranslation::NOT_TRANSLATED\s*\|\|\s*translation\s*==\s*kernelspec::"
     r"PrimitiveTranslation::SUPPLIED\s*\)\s*return\s+true\s*;"),
    ("SINGLE_TENSOR", r"if\s*\(\s*tensorInput\s*>=\s*0\s*&&\s*node\.index\s*!=\s*tensorInput\s*\)\s*singleTensor\s*=\s*false"
                      r"\s*;[\s\S]{0,200}?return\s+singleTensor\s*&&\s*tensorInput\s*>=\s*0\s*;"),
    ("MULTI_OUTPUT", r"getNumberOfOutputs\s*\(\s*\)\s*!=\s*1\s*\)\s*\{\s*excluded\.push_back"),
    ("ALREADY_CLAIMED", r"hasHelper\s*\(\s*row\.opHash\s*,\s*samediff::ENGINE_ARM\s*\)"),
    ("RUNTIME_USABLE", r"return\s+armKernelExprUsable\s*\(\s*block\s*,\s*_hash\s*,\s*output\s*\)"),
)


def read_acl_filters(rel, raw, code):
    """{filter: {"where": "file:line", "form": matched source text}} of the ACL derived eager provider's exclusions
    (armDerivedEagerHelpers.cpp: rowExcludedFromAclDerivedEager and registerDerivedAclHelpers), each located by its
    source form (_ACL_FILTER_FORMS).  A filter whose form is missing is an error."""
    out = {}
    for name, pattern in _ACL_FILTER_FORMS:
        m = re.search(pattern, code)
        if m is None:
            raise JoinError("%s: the ACL derived-helper filter %s has no source form matching /%s/" % (
                rel, name, pattern))
        out[name] = {"where": "%s:%d" % (rel, _line_of(raw, m.start())), "form": " ".join(m.group(0).split())}
    return out


def _read_deferred_providers(repo, enum):
    """([provider], {ENGINE_X: hand-written PLATFORM_IMPL count}, files read): every
    registerDeferredHelperProvider("<name>", &fn, DeferredHelperPhase::<phase>) call under libnd4j/include/ops and
    libnd4j/include/graph (comments stripped).  A provider's engines are the samediff::ENGINE_X tokens of its file
    (the helper constructors name theirs), its lane engines the kernelspec::kEngine<X> tokens (the lane whose
    admission picks its rows), its guard the file's `#if HAVE_X` or the CMake block that globs its directory.  The
    delegation provider of DelegationBackend.cpp is the generic drain registerDelegationBackendProvider schedules,
    not an engine of its own (kind "delegation-drain"): its backends are the registerDelegationBackend rows."""
    out = []
    platform_impl = {}
    files = []
    for top in ("libnd4j/include/ops", GRAPH_DIR):
        for root, _dirs, names in os.walk(os.path.join(repo, top)):
            for name in sorted(names):
                if not name.endswith(_REGISTRATION_SUFFIXES):
                    continue
                path = os.path.join(root, name)
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    raw = f.read()
                if "registerDeferredHelperProvider" not in raw and "PLATFORM_IMPL" not in raw:
                    continue
                rel = os.path.relpath(path, repo).replace(os.sep, "/")
                code = cs.strip_comments(raw)
                for m in _PLATFORM_IMPL.finditer(code):
                    platform_impl[m.group(1)] = platform_impl.get(m.group(1), 0) + 1
                drain = _DEFERRED_DRAIN.search(code)
                if drain:
                    # registerDelegationBackendProvider's single deferred provider (the pending-backend drain); the
                    # engines it serves are the registerDelegationBackend(Provider) rows, not this file's tokens
                    files.append(rel)
                    out.append({"kind": "delegation-drain", "provider": "registerDelegationBackendProvider drain",
                                "phase": "MAPPED_DELEGATION", "where": "%s:%d" % (rel, _line_of(raw, drain.start())),
                                "function": drain.group(1), "engines": [], "laneEngines": [], "guard": None})
                hits = list(_DEFERRED_PROVIDER.finditer(code))
                if not hits:
                    continue
                files.append(rel)
                for m in hits:
                    # a provider passes a string literal name, which the declaration / definition in
                    # PlatformHelperProviders.h / .cpp do not
                    phase = m.group(3) or "MAPPED_DELEGATION"
                    engines = sorted(set(e.group(1) for e in _ENGINE_USE.finditer(code) if e.group(1) in enum))
                    lanes = sorted(set(l.group(1) for l in _LANE_ENGINE_USE.finditer(code)))
                    guard = _FILE_GUARD.search(code)
                    guard_macro = (guard.group(1) or guard.group(2)) if guard else None
                    guard_where = "%s:%d" % (rel, _line_of(raw, guard.start())) if guard else None
                    if guard_macro is None:
                        cg = _cmake_guard(repo, rel)
                        if cg:
                            guard_macro, guard_where = cg
                    out.append({"kind": "lane-coverage" if phase == "LANE_COVERAGE" else "mapped-delegation",
                                "provider": m.group(1), "phase": phase,
                                "where": "%s:%d" % (rel, _line_of(raw, m.start())), "function": m.group(2),
                                "engines": engines, "laneEngines": lanes,
                                "guard": {"macro": guard_macro, "where": guard_where} if guard_macro else None,
                                "filters": read_acl_filters(rel, raw, code)
                                if m.group(2) == "registerDerivedAclHelpers" else None})
    if os.path.isfile(os.path.join(repo, HELPER_CMAKE)):
        files.append(HELPER_CMAKE)
    out.sort(key=lambda p: (p["phase"], p["provider"]))
    return out, platform_impl, files


def engine_backends(engine_map, number):
    """(ENGINE_X or None, [lower-cased delegation backend names registered for it]) of a census `engine N`."""
    name = engine_map["byNumber"].get(number)
    backends = sorted(set(r["backend"].lower() for r in engine_map["registrations"]
                          if r["engine"] == name and r["backend"]))
    return name, backends


# ---------------------------------------------------------------------------
# lane model
# ---------------------------------------------------------------------------
def normalize_source_fact(engine, name, rec):
    """One entry of coverage_source.read_lane_admission(...)["facts"] as a normalized fact; an unknown verdict is an
    error, never a guess."""
    v = rec.get("verdict") if isinstance(rec, dict) else None
    if v == cs.CONDITIONAL:
        # coverage_source's CONDITIONAL: a fact under a guard it evaluates both ways (true -> HOLDS, false -> ABSENT; the
        # detail names the guard).  The join takes it as the named condition an UNDECIDABLE fact is, detail kept.
        v = "UNDECIDABLE"
    if v not in FACT_VERDICTS:
        raise JoinError("lane facts of %s: %s has verdict %r (closed list: %s)" % (
            engine, name, v, ", ".join(FACT_VERDICTS)))
    src = rec.get("source")
    return _fact(v, rec.get("detail", "") or "", [src] if src else [], ANSWERED_BY_SOURCE,
                 rec.get("emitting_verdict"))


def _lane_problems(engine, label, problems):
    """The problems coverage_source.read_mapped_calls reports for the lane `engine/label` (its self-checks: a member
    line that does not parse, the instance count, the structural walk)."""
    return [p for p in problems if p.startswith("%s/%s:" % (engine, label)) or p.startswith("%s/%s " % (engine, label))]


def _member_problems(name, problems, conflicts):
    """The problems / conflicts read_mapped_calls reports that name the member `name` (a member line it cannot parse,
    attributes two lanes build it with differently)."""
    return [p for p in list(problems) + [c if isinstance(c, str) else json.dumps(c, sort_keys=True) for c in conflicts]
            if name in p]


def _mapped_label_verdict(engine, label, name, member, recs, problems, conflicts):
    """(verdict, detail, where) of one lane label for the MAPPED_CALL member `name`: HOLDS when read_mapped_calls lists
    the member in the lane's mapping table; ABSENT when the table is read in full (no problem, no conflict, no site it
    cannot read) and lacks it, or the lane has no mapping table; UNDECIDABLE otherwise, the detail naming the problem, the
    conflict or the unreadable sites.  `member` carries the facts file's attributes of the member (api, revision, caps,
    numerics); a lane that builds the name with other attributes is UNDECIDABLE, never HOLDS."""
    listed = [(r, m) for r in recs for m in r.get("members", ()) if m["name"] == name]
    sick = _member_problems(name, problems, conflicts)
    for r in recs:
        for u in r.get("undecidable", ()):
            if u.get("reason") == "conflicting_attributes" and name in (u.get("detail") or ""):
                sick.append("%s: %s" % (u.get("name"), u.get("detail")))
    if listed:
        r, m = listed[0]
        if sick:
            return "UNDECIDABLE", "the lane %s lists %s but read_mapped_calls reports: %s" % (label, name, "; ".join(sick)), \
                list(m.get("where") or ())
        diff = [what for what, a, b in (
            ("api", m["api"], member["api"]), ("revision", m["revision"], member["revision"]),
            ("caps", sorted(m["caps"]), sorted(member["caps"])), ("numerics", m["numerics"], member["numerics"]))
                if a != b]
        if diff:
            return "UNDECIDABLE", ("the lane %s maps %s with %s that differ from the member line (lane: %s@%d caps=%s "
                                   "numerics=%s; line: %s@%d caps=%s numerics=%s)" % (
                                       label, name, ", ".join(diff), m["api"], m["revision"], ",".join(m["caps"]) or "-",
                                       m["numerics"], member["api"], member["revision"],
                                       ",".join(member["caps"]) or "-", member["numerics"])), list(m.get("where") or ())
        return "HOLDS", "the lane %s maps %s (%s)" % (label, name, ", ".join(m.get("where") or ())), list(
            m.get("where") or ())
    sites = [(u.get("reason") or "unspecified", u.get("n", 1)) for r in recs for u in r.get("undecidable", ())]
    lane_problems = [p for p in _lane_problems(engine, label, problems)] + [
        "the lane's self-check failed" for r in recs if r.get("check") is False]
    if sick or lane_problems:
        return "UNDECIDABLE", "the lane %s does not list %s and read_mapped_calls reports: %s" % (
            label, name, "; ".join(sick + lane_problems)), []
    if sites:
        total = sum(n for _r, n in sites)
        shown = ", ".join("%s x%d" % (reason, n) for reason, n in sites[:4]) + (", ..." if len(sites) > 4 else "")
        return "UNDECIDABLE", ("the lane %s does not list %s and its mapping builder has %d site%s read_mapped_calls "
                               "cannot read (%s), so the lane may map it" % (label, name, total, "" if total == 1 else "s",
                                                                             shown)), []
    maps = [r for r in recs if r.get("builder") not in (None, "-")]
    if not maps:
        return "ABSENT", "the lane %s has no mapping table (its KernelLane construction passes no mappings argument%s)" % (
            label, ": " + recs[0]["note"] if recs[0].get("note") else ""), []
    return "ABSENT", "the lane %s maps %s members through %s (%s); %s is none of them" % (
        label, sum(len(r.get("members", ())) for r in recs), ", ".join(sorted(set(r["builder"] for r in maps))),
        ", ".join(sorted(set(r.get("builder_where") or "?" for r in maps))), name), [
            r["builder_where"] for r in maps if r.get("builder_where")][:1]


def mapped_call_lane_side(engine, name, member, mc, admission):
    """(verdict, detail, where): the lane side of the MAPPED_CALL member `name` of the lane `engine`: does the lane map
    the member's part?  mc: that engine's read_mapped_calls records ({"lanes": [lane record], "problems", "conflicts"});
    admission: the engine's admission lane type (read_lane_admission's `admission_type`: a lane label, a list of
    {"lane", "guard", "where"} for several PLANNER registrations, or None).  Decided against the admission lane(s):
    several of them that disagree are UNDECIDABLE (the registrations are under different guards), like a fact the
    PLANNER registrations disagree on."""
    labels = [] if admission is None else ([admission] if isinstance(admission, str) else [a["lane"] for a in admission])
    if not labels:
        return "UNDECIDABLE", ("the engine has no admission lane type (no registerLaneTables / reRegisterLaneTablesAs call "
                               "names it): no lane mapping table decides %s" % name), []
    per = []
    for label in labels:
        recs = [r for r in mc["lanes"] if r["lane"] == label and r.get("role") != "registered-only"]
        if not recs:
            per.append((label, "UNDECIDABLE", "read_mapped_calls has no record of the admission lane %s" % label, []))
            continue
        per.append((label,) + _mapped_label_verdict(engine, label, name, member, recs, mc.get("problems") or (),
                                                    mc.get("conflicts") or ()))
    if len(set(p[1] for p in per)) == 1:
        where = []
        for p in per:
            where.extend(w for w in p[3] if w not in where)
        return per[0][1], "; ".join(p[2] for p in per), where
    return "UNDECIDABLE", "the PLANNER registrations name different lane types and they differ on this member: %s" % (
        "; ".join("%s: %s" % (p[0], p[1]) for p in per)), []


class LaneModel(object):
    def __init__(self, engine, chip=None):
        self.engine = engine
        self.chip = chip
        self.kind = None
        self.whole_space = False
        self.whole_space_where = []
        self.presentation_source = ANSWERED_BY_JOIN
        self.tensor = {}
        self.expr = {}
        self.monoid_raw = {}
        self._pairs = {}
        self.reduce_atoms = ()
        self.reduce_fn = lambda assign: None
        self.reduce_mode_text = "NONE"
        self.contract_mode_text = "UNKNOWN"
        self.offset_atoms = ()
        self.offset_fn = lambda assign: None
        self.offset_mode_text = "NONE"
        self.offset_where = []
        self.offset_via = None
        self.below_atoms = ()
        self.below_fn = lambda assign: None
        self.below_mode_text = "NONE"
        self.below_where = []
        self.below_via = None
        self.requirements = {}   # (table, op) -> cell_requirement record: the cells that carry a require() (W12)
        self.shape_gates = None  # coverage_source.read_shape_gates result, {"error": why} when it did not read, None: not handed (T8)
        self.expanded = frozenset()
        self.cap_raw = None   # the fallback readers' read_lane_capabilities result
        self.src = None       # coverage_source.read_lane_admission record of the engine, or None
        self.flush_composition = dict(FLUSH_COMPOSITION)   # MIN / MAX -> the ops a flushing device expands them to
        self.member_attrs = {}   # v7: the facts file's MAPPED_CALL member lines ({name: attrs}), bound by bind_members
        self.mc = None        # v10: coverage_source.read_mapped_calls records of this engine ({"lanes", "problems", "conflicts"})
        self.assumed_maps = set()   # experiment only (--assume-lane-maps): members taken as listed by the lane model
        self._facts = {}

    @property
    def presentation(self):
        return "WHOLE" if self.whole_space else "POSITION"

    def monoid_pair(self, monoid, accumulator):
        """The primitive of one MONOID@ACCUMULATOR pair of this lane (monoid_pair_prim)."""
        key = (monoid, accumulator)
        if key not in self._pairs:
            self._pairs[key] = monoid_pair_prim(self.monoid_raw, monoid, accumulator)
        return self._pairs[key]

    def fact(self, name):
        """The normalized fact of one LANE condition: coverage_source's answer when it gives one, else the fallback
        reader's, else UNDECIDABLE (no source answers)."""
        if name in self._facts:
            return self._facts[name]
        out = None
        src_facts = (self.src or {}).get("facts") or {}
        if name in self.member_attrs:
            out = self._mapped_call_fact(name, src_facts)
            self._facts[name] = out
            return out
        if name in src_facts:
            out = normalize_source_fact(self.engine, name, src_facts[name])
        if out is None:
            out = self._own_fact(name)
        if out is None:
            out = self._family_fact(name)
        if out is None:
            out = _fact("UNDECIDABLE", "no source answers %s" % name)
        self._facts[name] = out
        return out

    def bind_members(self, vocab):
        """Bind the MAPPED_CALL member lines of a facts file's vocabulary: a member's attributes come only from its own
        line.  Clears the cached facts of the members (a model is joined against several files)."""
        members = dict(getattr(vocab, "members", {}) or {})
        if members != self.member_attrs:
            for name in set(self.member_attrs) | set(members):
                self._facts.pop(name, None)
            self.member_attrs = members

    def _mapped_call_fact(self, name, src_facts):
        """The fact of one MAPPED_CALL member (v7, a DEVICE predicate).  The lane side first: the lane model must list
        the member (HOLDS: the lane maps this part); an unlisted member is the v6 answer (ABSENT when the model carries
        the family, UNDECIDABLE when it carries no member) and a listed non-HOLDS member passes through.  Then the
        device side: the member holds on a profile P iff P.hasApi(api, revision) && !P.lacks(caps), over
        coverageDeviceProfiles(engine), aggregated like the census (any profile admits: the best verdict wins)."""
        if name in src_facts:
            lane = normalize_source_fact(self.engine, name, src_facts[name])
        else:
            # v10: coverage_source.read_mapped_calls answers whether the lane maps the part (HOLDS / ABSENT; UNDECIDABLE
            # when it reports a problem or a conflict or cannot read a site); a lane it has no record of keeps the v9 rule
            lane = self._reader_lane_side(name)
            if (lane is None or lane["verdict"] == "UNDECIDABLE") and name in self.assumed_maps:
                lane = _fact("HOLDS", "assumed: the lane maps %s (--assume-lane-maps, an experiment: %s)" % (
                    name, "no lane reader lists the member yet" if lane is None else
                    "the mapped-call reader leaves it undecided: " + lane["detail"]))
            elif lane is None:
                lane = self._family_fact(name)
        if lane is not None and lane["verdict"] == "UNDECIDABLE":
            # The member is a conjunction (lane maps the part AND profile.hasApi(api, rev) && !lacks(caps)): when the
            # device side is ABSENT on every coverage profile of the engine, the member is ABSENT whatever the lane
            # maps (false AND unknown).  A lane that owns no profile naming the member's api (cpu_mlir, hexagon, mlx
            # against `acl.neon.negemm`) is therefore not conditional on it.
            absent = self._member_device_absent(name)
            if absent is not None:
                return absent
        if lane is None or lane["verdict"] != "HOLDS":
            return lane
        declared = (self.cap_raw or {}).get("profiles")
        if declared is None:
            return _fact("UNDECIDABLE", "the lane maps %s; the device profiles are not read" % name, lane["where"])
        member = self.member_attrs[name]
        verdicts = member_profile_verdicts(declared, member, self.engine, self.chip)
        best = aggregate_profile_verdicts(verdicts)
        shown = "; ".join("%s: %s" % (v["profile"], v["verdict"]) for v in verdicts) or "no coverage device profile"
        detail = "the lane maps %s; per profile %s" % (name, shown)
        where = list(lane["where"])
        if best == PV_HOLDS:
            out = _fact("HOLDS", detail, where, answered_by=lane["answeredBy"])
        elif best == PV_ABSENT:
            out = _fact("ABSENT", detail, where, answered_by=lane["answeredBy"])
        else:
            out = _fact("PER_DEVICE", detail, where, answered_by=lane["answeredBy"])
            if best == PV_NUMERICS:
                out["atom"] = NUMERICS_ATOM
            elif best == PV_STRUCTURAL:
                out["atom"] = STRUCTURAL_ATOM
        out["profiles"] = verdicts
        out["best"] = best
        return out

    def _reader_lane_side(self, name):
        """The lane side of one MAPPED_CALL member from coverage_source.read_mapped_calls (mapped_call_lane_side), as a
        normalized fact answered by coverage_source; None when the reader gave this engine no record (no
        read_mapped_calls, a failure, or an engine without a KernelLane): the v9 rule then decides."""
        if self.mc is None:
            return None
        verdict, detail, where = mapped_call_lane_side(self.engine, name, self.member_attrs[name], self.mc,
                                                       (self.src or {}).get("admission_type"))
        return _fact(verdict, detail, where, answered_by=ANSWERED_BY_SOURCE)

    def _member_device_absent(self, name):
        """The ABSENT fact of a MAPPED_CALL member no coverage device profile of this engine can hold (best profile
        verdict ABSENT, which includes an engine with no profile), None when the profiles are not read or any profile
        can hold it (or hold it conditionally)."""
        declared = (self.cap_raw or {}).get("profiles")
        if declared is None:
            return None
        verdicts = member_profile_verdicts(declared, self.member_attrs[name], self.engine, self.chip)
        if aggregate_profile_verdicts(verdicts) != PV_ABSENT:
            return None
        shown = "; ".join("%s: %s" % (v["profile"], v["verdict"]) for v in verdicts) or "no coverage device profile"
        out = _fact("ABSENT", "no device profile of %s can hold %s (the member holds iff the lane maps the part AND "
                              "hasApi(api, rev) && !lacks(caps)); per profile %s" % (self.engine, name, shown))
        out["profiles"] = verdicts
        out["best"] = PV_ABSENT
        return out

    def carries_family(self, family):
        """True when the lane model's facts (coverage_source.read_lane_admission) carry at least one member of the
        parameterised family (`<family>:<member>`)."""
        prefix = family + ":"
        return any(k.startswith(prefix) for k in ((self.src or {}).get("facts") or {})) or any(
            k.startswith(prefix) for k in self.assumed_maps)

    def _family_fact(self, name):
        """The fact of a `<FAMILY>:<member>` condition the lane model does not list.  When the model carries the
        family a member it does not list is ABSENT; when it carries no member of the family every member is
        UNDECIDABLE (a named condition: never HOLDS, never ABSENT).  None for a name that is not a family member."""
        family = LaneVocabulary.family_of(name)
        if family is None:
            return None
        if self.carries_family(family):
            return _fact("ABSENT", "the lane model carries the %s family and does not list %s" % (family, name),
                         answered_by=ANSWERED_BY_SOURCE)
        return _fact("UNDECIDABLE", "the lane model carries no %s member: %s is not decided" % (family, name))

    @staticmethod
    def _expanded_fact(op, atoms, mode_fn, where=(), via=None):
        """The fact `<op>_EXPANDED`: the lane's token mode of `op` is expand (read by REDUCE: _reduce_mode, by
        OFFSET: _tensor_op_mode; `where` / `via` cite the tensor-table cell)."""
        if not atoms:
            mode = mode_fn({})
            if mode is None:
                return _fact("UNDECIDABLE", "the %s token mode is not read" % op)
            return _fact("HOLDS" if mode == "expand" else "ABSENT",
                         "%s token mode %s%s" % (op, mode, " (%s)" % via if via else ""), where)
        return _fact("CONDITIONAL", "the %s token mode depends on %s" % (op, ", ".join(atoms)), where,
                     atoms=atoms, fn=lambda assign: mode_fn(assign) == "expand")

    def _ordered_reduce_fact(self, fact):
        """REDUCE_EXPANDED of an EMIT-mode REDUCE lane once the lane type's kExpandsOrderedReduce is read (KernelTemplates.h
        reduceExpands): a lane that declares it expands a call whose resolved ReduceOrder is not trivial, so the fact is
        decided per call (PER_CALL); an undecided declaration is UNDECIDABLE, never the plain token-mode ABSENT.  Without a
        read declaration (a model built from a tensor table alone) the token-mode answer stands."""
        eor = (self.cap_raw or {}).get("expandsOrderedReduce")
        if eor is None or eor["value"] is False:
            return fact
        if self.reduce_atoms:
            if eor["value"] is None:
                return fact
            return _fact("UNDECIDABLE", "the REDUCE token mode depends on %s and the lane declares kExpandsOrderedReduce "
                                        "(%s): an emitted REDUCE expands per call" % (", ".join(self.reduce_atoms),
                                                                                       "; ".join(eor["where"])),
                         eor["where"])
        if self.reduce_fn({}) != "emit":
            return fact
        if eor["value"] is None:
            return _fact("UNDECIDABLE", "REDUCE token mode emit; whether the lane declares kExpandsOrderedReduce is "
                                        "undecided: %s" % eor["reason"], eor["where"])
        return _fact("PER_CALL", "REDUCE is emitted (lane.emit) but the lane declares kExpandsOrderedReduce=true: "
                                 "reduceExpands() (KernelTemplates.h) expands it whenever the dispatcher resolves a "
                                 "non-trivial ReduceOrder", eor["where"])

    def _own_fact(self, name):
        if name == REDUCE_EXPANDED:
            return self._ordered_reduce_fact(self._expanded_fact("REDUCE", self.reduce_atoms, self.reduce_fn))
        if name == OFFSET_EXPANDED:
            return self._expanded_fact("OFFSET", self.offset_atoms, self.offset_fn, self.offset_where, self.offset_via)
        if name == BELOW_EXPANDED:
            return self._expanded_fact("BELOW", self.below_atoms, self.below_fn, self.below_where, self.below_via)
        if self.cap_raw is None:
            return None
        if name in CALL_FACT_NAMES:
            return own_call_fact(self.cap_raw, name, self.whole_space, self.contract_mode_text)
        return own_capability_fact(self.cap_raw, name)

    def token_state(self, token):
        """IMPLEMENTED, CONDITIONAL or NOT: whether this lane implements the TensorOp `token` in every, some or no assignment of the
        conditions its cell depends on; NOT_IN_UNIVERSE when its table has no cell for it."""
        prim = self.tensor.get(token)
        if prim is None:
            return "NOT_IN_UNIVERSE"
        atoms = sorted(prim.atoms)
        seen = set(prim.fn(dict(zip(atoms, bits)))[0] == IMPL for bits in itertools.product((False, True), repeat=len(atoms)))
        return IMPLEMENTED if seen == {True} else (CONDITIONAL if True in seen else "NOT")

    def shape_gate_facts(self):
        """T8: {"status": READ | NOT_READ | NOT_APPLIED, "file", "reason", "gates": [...]}: the SHAPE-gated entries of the program-primitive
        table in this lane's presentation whose tokens the lane does not implement everywhere (a gate whose tokens it implements asks
        the lane nothing it lacks).  Each: kind, presentation, shape / row / lane conditions, token -> state, companions, where.
        NOT_READ: the table did not read (reason); NOT_APPLIED: the lane model was handed no table (a lanes payload without one)."""
        table = self.shape_gates
        if table is None:
            return {"status": "NOT_APPLIED", "reason": "no program-primitive table was handed to the lane model", "gates": []}
        if table.get("error"):
            return {"status": "NOT_READ", "reason": table["error"], "gates": []}
        gates = []
        for g in table["gates"]:
            if g["presentation"] != self.presentation:
                continue
            states = dict((t, self.token_state(t)) for t in g["tokens"])
            if all(s == IMPLEMENTED for s in states.values()):
                continue
            gates.append({"kind": g["kind"], "presentation": g["presentation"], "shape": list(g["shape"]), "row": list(g["row"]),
                          "lane": list(g["lane"]), "tokens": states, "companions": [list(c) for c in g["companions"]],
                          "where": g["where"]})
        return {"status": "READ", "file": table["file"], "gates": gates}

    def admission_type(self):
        if self.src and self.src.get("admission_type"):
            return self.src["admission_type"]
        return (self.cap_raw or {}).get("laneType")

    def emitting_type(self):
        if self.src and self.src.get("emitting_type"):
            return self.src["emitting_type"]
        return (self.cap_raw or {}).get("emittingType")

    def facts(self, vocab=None):
        out = {"kind": self.kind, "wholeSpace": self.whole_space, "presentation": self.presentation,
               "presentationSource": self.presentation_source,
               "wholeSpaceWhere": self.whole_space_where, "reduceMode": self.reduce_mode_text,
               "contractMode": self.contract_mode_text, "offsetMode": self.offset_mode_text,
               "belowMode": self.below_mode_text,
               "tensorPrimitives": len(self.tensor),
               "exprPrimitives": len(self.expr), "monoids": len(self.monoid_raw.get("verdicts") or {}),
               "expandedPositionTokens": sorted(self.expanded),
               "laneFactsSource": ANSWERED_BY_SOURCE if self.src else ANSWERED_BY_JOIN,
               "admissionType": self.admission_type(), "emittingType": self.emitting_type(),
               "registeredAt": (self.cap_raw or {}).get("registeredAt"),
               # W12: the cells whose table states a require(): the capabilities, the require() statements and the
               # verdict of each coverage device profile (the engine cell takes the best)
               "requirements": [dict(table=table, op=op, capabilities=list(r["capabilities"]), unread=list(r["unread"]),
                                     where=list(r["where"]), guarded=list(r["guarded"]), best=r["best"], why=r["why"],
                                     legalized=list(r["legalized"]), profiles=[dict(p) for p in r["profiles"]])
                                for (table, op), r in sorted(self.requirements.items())],
               # T8: the SHAPE-gated tokens of the program-primitive table this lane does not implement everywhere
               "shapeGates": self.shape_gate_facts()}
        if vocab is not None:
            self.bind_members(vocab)
            conds = {}
            for name in vocab.names:
                if vocab.mode[name] == "PER_CALL":
                    conds[name] = {"type": "PER_CALL", "group": vocab.group[name], "verdict": "PER_CALL",
                                   "answeredBy": "ROWFACTS_LANE", "detail": "decided per call: evaluated both ways"}
                    continue
                f = self.fact(name)
                value = fact_value(f, name, self.chip)
                entry = {"type": vocab.mode[name], "group": vocab.group[name], "verdict": f["verdict"],
                         "detail": f["detail"],
                         "where": f["where"], "answeredBy": f["answeredBy"],
                         "resolved": "HOLDS" if value is True else ("ABSENT" if value is False else "NAMED")}
                if "emittingVerdict" in f:
                    entry["emittingVerdict"] = f["emittingVerdict"]
                if name in self.member_attrs:
                    m = self.member_attrs[name]
                    entry["member"] = {"api": m["api"], "revision": m["revision"], "caps": list(m["caps"]),
                                       "numerics": m["numerics"], "regionKey": m["regionKey"], "entry": m["entry"]}
                    entry["profileVerdicts"] = list(f.get("profiles") or [])
                    entry["best"] = f.get("best")
                conds[name] = entry
            out["conditions"] = conds
        return out


_CONTRACT_BY_VERB = {"emit": "EMIT", "expand": "EXPAND", "supply": "SUPPLY", "reject": "REJECT"}
_CONTRACT_BY_VERDICT = {cs.TRANSLATED: "EMIT", cs.LIBM: "EMIT", cs.TRANSLATED_OR_SUPPLIED: "EMIT",
                        cs.COMPOSED: "EXPAND", cs.SUPPLIED: "SUPPLY", cs.REJECTED: "REJECT"}


def _contract_mode(lane_tensor):
    """(atoms, fn, text) of the lane's CONTRACT token mode: EMIT, EXPAND, SUPPLY, REJECT or UNKNOWN."""
    cell = lane_tensor.get("CONTRACT")
    if cell is None:
        return (), (lambda assign: "UNKNOWN"), "UNKNOWN"
    if cell.get("verdict") == cs.CONDITIONAL and cell.get("branches"):
        parsed = [(parse_when(b.get("when")), _CONTRACT_BY_VERDICT.get(b.get("verdict"), "UNKNOWN"))
                  for b in cell["branches"]]
        atoms = set(a for parts, _m in parsed for a, _p in parts)

        def fn(assign):
            for parts, mode in parsed:
                if all(assign[a] == pos for a, pos in parts):
                    return mode
            return "UNKNOWN"

        return tuple(sorted(atoms)), fn, "CONDITIONAL"
    mode = _CONTRACT_BY_VERB.get(cell.get("verb")) or _CONTRACT_BY_VERDICT.get(cell.get("verdict"), "UNKNOWN")
    return (), (lambda assign, _m=mode: _m), mode


_MODE_BY_VERB = {"emit": "emit", "expand": "expand", "supply": "supply", "reject": "reject"}
_MODE_BY_VERDICT = {cs.TRANSLATED: "emit", cs.LIBM: "emit", cs.TRANSLATED_OR_SUPPLIED: "emit", cs.COMPOSED: "expand",
                    cs.SUPPLIED: "supply", cs.REJECTED: "reject"}


def _tensor_op_mode(lane_tensor, op):
    """(atoms, fn, text, where, via) of one TensorOp's mode in the lane's tensor table (TensorLaneTable
    mode(TensorOp::<op>)): fn(assign) -> emit | expand | supply | reject | None (the table has no cell for the op).
    'expand' makes `<op>_EXPANDED` hold.  where: the cell's file:line (the `expand(TensorOp::<op>)` declaration or
    the macro entry); via: how the table states it (`lane.expand`, `EMIT entry of SD_*_TENSOR_TRANSLATIONS`, ...).
    A cell that is CONDITIONAL with branches gives the mode per world (atoms = the conditions' atoms)."""
    cell = lane_tensor.get(op)
    if cell is None:
        return (), (lambda assign: None), "NONE", [], None
    where = [cell["line"]] if cell.get("line") else []
    via = cell.get("via")
    if cell.get("verdict") == cs.CONDITIONAL and cell.get("branches"):
        parsed = [(parse_when(b.get("when")), _MODE_BY_VERDICT.get(b.get("verdict"))) for b in cell["branches"]]
        atoms = set(a for parts, _m in parsed for a, _p in parts)

        def fn(assign):
            for parts, mode in parsed:
                if all(assign[a] == pos for a, pos in parts):
                    return mode
            return None

        return tuple(sorted(atoms)), fn, "CONDITIONAL", where, via
    mode = _MODE_BY_VERB.get(cell.get("verb")) or _MODE_BY_VERDICT.get(cell.get("verdict"))
    return (), (lambda assign, _m=mode: _m), (mode.upper() if mode else "NONE"), where, via


def _reduce_mode(lane):
    """(atoms, fn, text) of the lane's REDUCE token mode ('expand' makes REDUCE_EXPANDED hold)."""
    mon = lane.get("monoids") or {}
    worlds = mon.get("reduce") or []
    atoms = list(mon.get("atoms", []))
    modes = set(w.get("mode") for w in worlds)
    if len(worlds) > 1 and len(modes) > 1:
        by_text = dict((w["when"], w.get("mode")) for w in worlds)

        def fn(assign):
            return by_text.get(world_text(atoms, assign))

        return tuple(atoms), fn, "CONDITIONAL"
    if worlds:
        mode = worlds[0].get("mode")
    else:
        cell = (lane.get("tensor") or {}).get("REDUCE") or {}
        mode = {"emit": "emit", "expand": "expand", "supply": "supply", "reject": "reject"}.get(cell.get("verb"))
        if mode is None:
            mode = {cs.TRANSLATED: "emit", cs.COMPOSED: "expand", cs.SUPPLIED: "supply",
                    cs.REJECTED: "reject"}.get(cell.get("verdict"))
    return (), (lambda assign, _m=mode: _m), (mode.upper() if mode else "NONE")


def build_lane_model(engine, lane, whole_space, whole_space_where=None, capabilities=None, chip=None,
                     lane_facts=None, flush_composition=None, mapped_calls=None, shape_gates=None):
    """The lane facts of one coverage_source lane dict; None when the lane was not read.  capabilities: the
    read_lane_capabilities result (None: every capability the readers know is undecided).  lane_facts: the
    coverage_source.read_lane_admission record of the engine; its presentation and facts win, the readers answer only
    what it leaves out.  mapped_calls: the engine's coverage_source.read_mapped_calls records (source_mapped_calls), the
    lane side of its MAPPED_CALL members; None: the v9 rule.  shape_gates: coverage_source.read_shape_gates (the SHAPE-gated
    tokens of the program-primitive table, chip- and lane-independent) or {"error": why}; None: no gate is applied (T8)."""
    if lane.get("status") != "READ":
        return None
    model = LaneModel(engine, chip)
    model.mc = mapped_calls
    model.shape_gates = shape_gates
    if flush_composition is not None:
        model.flush_composition = dict(flush_composition)
    model.kind = lane.get("kind")
    model.whole_space = bool(whole_space)
    model.whole_space_where = list(whole_space_where or [])
    if lane_facts is not None:
        model.src = lane_facts
        pres = lane_facts.get("presentation")
        if pres not in ("WHOLE", "POSITION"):
            raise JoinError("lane facts of %s: presentation must be WHOLE or POSITION, got %r" % (engine, pres))
        model.whole_space = pres == "WHOLE"
        model.whole_space_where = []
        model.presentation_source = ANSWERED_BY_SOURCE
    # W12: a cell that carries a require() (TensorLaneTable::require / ExprLaneTable::require) is limited by the device
    # profiles of the engine (cell_requirement / requirement_prim); the profiles are the read capabilities' own
    declared = (capabilities or {}).get("profiles")
    for table, store in (("tensor", model.tensor), ("expr", model.expr)):
        for op, cell in (lane.get(table) or {}).items():
            prim = prim_from_cell(cell)
            req = cell_requirement(cell, declared, engine, chip)
            if req is not None:
                model.requirements[(table, op)] = req
                prim = requirement_prim(prim, req)
            store[op] = prim
    model.monoid_raw = lane.get("monoids") or {}
    model.reduce_atoms, model.reduce_fn, model.reduce_mode_text = _reduce_mode(lane)
    _atoms, _fn, model.contract_mode_text = _contract_mode(lane.get("tensor") or {})
    (model.offset_atoms, model.offset_fn, model.offset_mode_text, model.offset_where,
     model.offset_via) = _tensor_op_mode(lane.get("tensor") or {}, "OFFSET")
    (model.below_atoms, model.below_fn, model.below_mode_text, model.below_where,
     model.below_via) = _tensor_op_mode(lane.get("tensor") or {}, "BELOW")
    model.expanded = frozenset(op for op in SPAN_TOKENS if ((lane.get("tensor") or {}).get(op) or {}).get("verdict")
                               == cs.COMPOSED)
    if capabilities is None:
        capabilities = {"laneType": None, "capabilities": dict(
            (c, _undecided("capabilities not read")) for c in CAPABILITY_CONDITIONS)}
        capabilities["capabilities"]["foldOrder"] = _undecided("capabilities not read")
    model.cap_raw = capabilities
    return model


def source_lane_facts(repo, payload=None):
    """({engine: read_lane_admission record}, status) from coverage_source.read_all_lane_admission (or the payload's
    `laneFacts`).  coverage_source without the function, or failing, gives {} and a status that says why: the
    fallback readers of this module then answer every fact."""
    if payload is not None and "laneFacts" in payload:
        return dict(payload["laneFacts"]), "payload"
    fn = getattr(cs, "read_all_lane_admission", None)
    if fn is None:
        return {}, "absent: coverage_source has no read_all_lane_admission"
    try:
        got = fn(repo)
    except (cs.LocatorError, OSError, ValueError, KeyError) as exc:
        return {}, "error: %s" % exc
    if not isinstance(got, dict):
        raise JoinError("coverage_source.read_all_lane_admission must return {engine: dict}, got %s" % type(got).__name__)
    return got, ANSWERED_BY_SOURCE


MAPPED_CALLS_ABSENT = ("absent: coverage_source has no read_mapped_calls (the lane side of a MAPPED_CALL member keeps the "
                       "v9 rule: the lane facts list it, else the family rule)")


def source_mapped_calls(repo, payload=None):
    """({engine: {"lanes": [lane record], "problems": [...], "conflicts": [...]}}, status) from
    coverage_source.read_mapped_calls (or the payload's `mappedCalls`, the fixture form): the lane records grouped by
    engine, each engine carrying the reader's problem and conflict lists (the reader states them for the whole tree).
    coverage_source without the function, or failing, gives {} and a status that says why: the lane side of a MAPPED_CALL
    member then keeps the v9 rule."""
    if payload is not None and "mappedCalls" in payload:
        got, status = payload["mappedCalls"], "payload"
    else:
        fn = getattr(cs, "read_mapped_calls", None)
        if fn is None:
            return {}, MAPPED_CALLS_ABSENT
        try:
            got = fn(repo)
        except (cs.LocatorError, OSError, ValueError, KeyError) as exc:
            return {}, "error: %s" % exc
        status = ANSWERED_BY_SOURCE
    if not isinstance(got, dict) or not isinstance(got.get("lanes"), list):
        raise JoinError("coverage_source.read_mapped_calls must return {\"lanes\": [...], ...}, got %s" % (
            type(got).__name__))
    out = {}
    for rec in got["lanes"]:
        entry = out.setdefault(rec["engine"], {"lanes": [], "problems": list(got.get("problems") or ()),
                                               "conflicts": list(got.get("conflicts") or ())})
        entry["lanes"].append(rec)
    return out, status


def source_shape_gates(repo, payload=None):
    """coverage_source.read_shape_gates(repo): the SHAPE-gated token entries of the program-primitive table (T8).  A tree whose table
    that reader does not verify gives {"error": why}: the join then applies no gate and every lane's facts say so.  A lanes payload
    (the fixture form) carries its own `shapeGates` (None when it has none: no gate is applied)."""
    if payload is not None:
        return payload.get("shapeGates")
    fn = getattr(cs, "read_shape_gates", None)
    if fn is None:
        return {"error": "coverage_source has no read_shape_gates"}
    try:
        return fn(repo)
    except (cs.LocatorError, IOError, OSError) as exc:
        return {"error": str(exc)}


def load_lane_data(repo, lanes_payload=None):
    """({engine: {"lane", "whole", "caps", "src", "mc", "shapeGates"}}, {engine: reason not read}, universe): everything
    chip-independent.  universe["laneFactsSource"] is the status of coverage_source's lane facts,
    universe["mappedCallsSource"] that of its mapped calls, universe["dtypeVocabulary"] that of the census dtype codes
    (check_dtype_vocabulary, which also binds the DTYPE_<ordinal> spellings the rest of the join resolves)."""
    if lanes_payload is None:
        facts = cs.read_facts(repo)
        lanes = {}
        errors = {}
        for engine in facts.engines:
            try:
                lanes[engine] = cs.read_lane(repo, engine)
            except cs.LocatorError as exc:
                errors[engine] = str(exc)
        universe = {"expr": facts.expr, "tensor": facts.tensor, "monoid": facts.monoid}
    else:
        lanes = lanes_payload["lanes"]
        errors = {}
        universe = lanes_payload.get("universe") or {}
    src, status = source_lane_facts(repo, lanes_payload)
    mapped, mapped_status = source_mapped_calls(repo, lanes_payload)
    gates = source_shape_gates(repo, lanes_payload)
    universe = dict(universe)
    universe["laneFactsSource"] = status
    universe["mappedCallsSource"] = mapped_status
    universe["dtypeVocabulary"] = check_dtype_vocabulary(repo, lanes_payload)
    # a lanes payload (the fixture form) may carry its own "flushComposition"; the real run reads the source
    composition = read_flush_composition(repo) if lanes_payload is None else lanes_payload.get("flushComposition")
    data = {}
    graph = GraphSources(repo)   # one read of the graph sources, shared by every engine's base-class chain
    for engine, lane in lanes.items():
        if lane.get("status") != "READ":
            data[engine] = {"lane": lane, "whole": (False, []), "caps": None, "src": src.get(engine),
                            "flushComposition": composition, "mc": mapped.get(engine), "shapeGates": gates}
            continue
        try:
            whole = read_whole_space(repo, engine)
            caps = read_lane_capabilities(repo, engine, graph)
        except (JoinError, IOError, OSError) as exc:
            if engine not in src:
                errors[engine] = str(exc)
                continue
            whole, caps = (False, []), None
        data[engine] = {"lane": lane, "whole": whole, "caps": caps, "src": src.get(engine),
                        "flushComposition": composition, "mc": mapped.get(engine), "shapeGates": gates}
    return data, errors, universe


def models_for_chip(data, errors, chip):
    """({engine: LaneModel}, {engine: reason not read}) of the lane data for one chip."""
    models = {}
    errs = dict(errors)
    for engine, d in data.items():
        model = build_lane_model(engine, d["lane"], d["whole"][0], d["whole"][1], d["caps"], chip, d.get("src"),
                                 d.get("flushComposition"), d.get("mc"), d.get("shapeGates"))
        if model is None:
            errs[engine] = "lane not read: %s" % "; ".join(d["lane"].get("notes", [])[:1])
        else:
            models[engine] = model
    return models, errs


def load_lane_models(repo, lanes_payload=None, chip="cpu"):
    data, errors, universe = load_lane_data(repo, lanes_payload)
    models, errs = models_for_chip(data, errors, chip)
    return models, errs, universe


# ---------------------------------------------------------------------------
# the join of one dtype of one row on one lane
# ---------------------------------------------------------------------------
class DEval(object):
    """Outcomes of one dtype over every assignment of its conditions."""

    def __init__(self, atoms, outcomes):
        self.atoms = tuple(atoms)
        self.outcomes = outcomes  # {tuple(bool per atom): outcome dict}

    def at(self, assign):
        return self.outcomes[tuple(assign[a] for a in self.atoms)]


def _outcome(status, blockers=None, answer="", lane_set="-", closure=None, missing=None, flush_expanded=()):
    """flush_expanded: the MONOID@ACC pairs of a flushing world whose lookup holds REDUCE_EXPANDED (claimed implemented
    by the join; today's admission asks the 3-argument legality for an EXPANDed call too: see defect_reading)."""
    return {"status": status, "blockers": blockers or [], "answer": answer, "laneSet": lane_set,
            "closure": closure or {}, "missing": list(missing or []), "flushExpanded": list(flush_expanded)}


def _compares_floats(accumulator):
    """True when a fold over this ACC compares floats: an accumulator DataType name (or dtype label) that is a float
    type, or UNKNOWN (a lane that reports no accumulator cannot show its fold compares integers)."""
    name = dtype_name(accumulator) or accumulator
    return name == "UNKNOWN" or name in FLOAT_ACCUMULATORS


def _member_atom(lane, vocab, name):
    """The atom of an undecided LANE condition: PER_CALL:<NAME> (decided per call), PER_DEVICE:<NAME> (a fact of the
    admission device decided per device at run time) or LANE_CAPABILITY:<NAME> (UNDECIDABLE)."""
    if vocab.mode[name] == "PER_CALL":
        return PER_CALL_PREFIX + name
    fact = lane.fact(name)
    if fact.get("atom"):
        return fact["atom"]   # v7: a MAPPED_CALL member whose best profile verdict is a numerics condition
    if fact["verdict"] == "PER_DEVICE":
        return PER_DEVICE_PREFIX + name
    return "LANE_CAPABILITY:" + name


def _member_value(lane, vocab, name):
    """True / False / None of one LANE condition on one lane (a PER_CALL condition is never decided)."""
    if vocab.mode[name] == "PER_CALL":
        return None
    return fact_value(lane.fact(name), name, lane.chip)


def _group_choice(lane, vocab, group, members):
    """The exclusive group `members` of the vocabulary on one lane: ("const", member) when the lane's facts decide
    which member holds, else ("pick", [atoms], [candidates]): a one-hot choice over the candidates, where the first
    candidate whose atom is true holds and the last holds when none is -- exactly one member in every case, never
    both and never neither.  Two members share one atom (LANE_CAPABILITY:<first member>)."""
    values = [(m, _member_value(lane, vocab, m)) for m in members]
    holders = [m for m, v in values if v is True]
    candidates = [m for m, v in values if v is not False]
    if len(holders) == 1:
        return "const", holders[0]
    if len(candidates) == 1:
        return "const", candidates[0]
    choices = holders if len(holders) > 1 else (candidates or list(members))
    return "pick", [_member_atom(lane, vocab, m) for m in choices[:-1]], choices


def condition_plan(lane, vocab, universe):
    """(atoms, held(assign) -> frozenset of the universe's conditions that hold) for the LANE conditions of one
    lookup universe on one lane.  Every condition comes from the file's own vocabulary: a PER_CALL condition is the
    named condition `PER_CALL:<NAME>` evaluated both ways; a TYPE condition takes the lane's fact (HOLDS / ABSENT,
    PER_ARTIFACT resolved by the facts file's chip) and is the named condition `LANE_CAPABILITY:<NAME>` evaluated
    both ways when the fact is PER_CALL or UNDECIDABLE; the members of a group are decided together (exactly one
    holds) wherever the universe names the group."""
    atoms = set()
    steps = []
    groups = vocab.groups()
    for g, members in sorted(groups.items()):
        if not any(m in universe for m in members):
            continue
        kind = _group_choice(lane, vocab, g, members)
        if kind[0] == "const":
            steps.append(("group_const", members, kind[1]))
        else:
            atoms |= set(kind[1])
            steps.append(("group_pick", members, kind[1], kind[2]))
    for cond in sorted(universe, key=lambda n: vocab.order[n]):
        if vocab.group[cond]:
            continue
        if vocab.mode[cond] == "PER_CALL":
            atom = PER_CALL_PREFIX + cond
            atoms.add(atom)
            steps.append(("atom", cond, atom))
            continue
        fact = lane.fact(cond)
        if fact["fn"] is not None:
            atoms |= set(fact["atoms"])
            steps.append(("fn", cond, fact["fn"]))
            continue
        value = fact_value(fact, cond, lane.chip)
        if value is None:
            atom = _member_atom(lane, vocab, cond)
            atoms.add(atom)
            steps.append(("atom", cond, atom))
        else:
            steps.append(("const", cond, value))

    def held(assign):
        out = set()
        for step in steps:
            kind = step[0]
            if kind == "const":
                if step[2]:
                    out.add(step[1])
            elif kind == "atom":
                if assign[step[2]]:
                    out.add(step[1])
            elif kind == "fn":
                if step[2](assign):
                    out.add(step[1])
            elif kind == "group_const":
                out.add(step[2])
            else:
                _k, members, pick_atoms, choices = step
                chosen = choices[-1]
                for member, atom in zip(choices, pick_atoms):
                    if assign[atom]:
                        chosen = member
                        break
                out.add(chosen)
        return frozenset(c for c in out if c in universe)

    return atoms, held


# The ROW condition of a group whose dispatch admission declines on every lane (ProgramCondition::DISPATCH_DECLINED): its ROWTOKENS
# answer is DECLINED:DISPATCH, so no token of any gate is asked.
DISPATCH_DECLINED = "DISPATCH_DECLINED"


def shape_gates_for(lane, rec, d):
    """The SHAPE-gated token requirements of the program-primitive table (coverage_source.read_shape_gates) that apply to dtype d of
    row `rec` on `lane` (h-join-tooling T8).

    The facts file lists the tokens of ONE canonical dispatch per row and dtype.  A table entry whose `allOf` names a SHAPE condition
    (REDUCE_EXTENT_NOT_POWER_OF_TWO, PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO, REDUCE_EXTENT_PADDED, ...) adds its tokens to a dispatch of
    that shape only, so a canonical dispatch that does not hold the condition never lists them (a power-of-two extent never lists PAD)
    although another dispatch of the same row needs them.  Each SHAPE condition the group does not hold is the named condition
    `PER_CALL:<NAME>`, decided from the dispatch's extents and evaluated both ways, and the gate's tokens are asked of the lane in the
    world where it holds.  A gate applies when
      - the row's program kind and the lane's presentation are the gate's block;
      - the group's conditions hold every ROW / DTYPE condition of the gate and every ROW / DTYPE condition of one of its companions
        (a SHAPE condition is set only in the branch that holds a companion's conditions: the fold output of a REDUCE or MAP, the
        passes of a LOSS or MATMUL), and are not DISPATCH_DECLINED;
      - every LANE condition of the gate is in the file's vocabulary (the lane's own facts then decide it);
      - the file's vocabulary does not name the SHAPE condition itself (its own ROWTOKENS lines then carry the dependence), and the
        group does not hold every SHAPE condition of the gate (its ROWTOKENS lines then already hold the tokens).
    Returns [{"atoms": [...], "lane": [...], "tokens": [...], "gate": gate}]; [] when the lane model was handed no table or the
    table did not read."""
    table = lane.shape_gates
    fact = rec.fact_of(d)
    if not table or table.get("error") or fact is None or DISPATCH_DECLINED in fact["conditions"]:
        return []
    held = set(fact["conditions"])
    vocab = rec.vocab
    out = []
    for g in table["gates"]:
        if g["kind"] != fact["kind"] or g["presentation"] != lane.presentation:
            continue
        if any(s in vocab.order for s in g["shape"]):
            continue
        unheld = [s for s in g["shape"] if s not in held]
        if not unheld:
            continue
        if not set(g["row"]) <= held or not any(set(c) <= held for c in g["companions"]):
            continue
        if any(c not in vocab.order for c in g["lane"]):
            continue
        out.append({"atoms": [PER_CALL_PREFIX + s for s in unheld], "lane": list(g["lane"]), "tokens": list(g["tokens"]),
                    "gate": g})
    return out


def eval_dtype(lane, rec, d, platform_engines_of_row=None):
    """The outcomes of dtype d of row `rec` on one lane.  Status IMPL: every primitive is implemented and the
    row's expression, monoid and expression-template columns are all declared; COLS: the tokens fit but a column is
    missing (outcome["missing"] names which: expr = no ROWEXPR line, monoid = no ROWMONOID line or UNDECIDED answer,
    exprTemplate = no ROWEXPR_TEMPLATE line or an UNDECLARED answer); KIND: the tokens answer is UNDECLARED:*;
    FACTS: the facts lack a lookup; NOT: declined or blocked.  A declined or undeclared ROWTOKENS answer wins over
    ROWMONOID.  Each lookup (ROWTOKENS, ROWMONOID, ROWEXPR_TEMPLATE) takes the lane's held conditions intersected
    with the conditions that appear in THAT line type's lines for (dtype, presentation).
    platform_engines_of_row: the eager delegation backends with a platform helper for this dtype when its group
    reaches the platform-helper decline."""
    fact = rec.fact_of(d)
    present = lane.presentation
    vocab = rec.vocab
    tok = rec.token_map(d, present)
    if fact is None or not tok:
        why = "dtype has no ROWFACT" if fact is None else "no ROWTOKENS line for presentation %s" % present
        return DEval((), {(): _outcome("FACTS", [{"primitive": "-", "cause": why}])})
    mon = rec.monoid_map(d, present)
    tpl = rec.template_map(d, present)
    six = rec.expr_six
    exp = rec.expr_map(d, present) if six else {}
    u_tok = rec.universe_of(tok)
    u_mon = rec.universe_of(mon)
    u_tpl = rec.universe_of(tpl)
    u_exp = rec.universe_of(exp)
    legacy = None if six else rec.column_of(rec.exprs, d)
    expr_lists = [e["items"] for e in exp.values()] if six else ([legacy] if legacy is not None else [])
    # The FLUSH rules (a) and (b) need the lane's own value of DEVICE_COMPARISONS_FLUSH (and, for (b), of
    # REDUCE_EXPANDED) in the lookups they act on; the file's vocabulary must declare the device condition.
    asked_ops = set(op for lst in expr_lists for op in lst)
    for entry in tpl.values():
        asked_ops |= set(entry["answer"]["items"])
    min_max = [op for op in FLUSH_MIN_MAX if op in asked_ops] if FLUSH in vocab.order else []
    flush_pairs = set()
    if FLUSH in vocab.order:
        for entry in mon.values():
            for m, acc in entry["answer"]["pairs"]:
                if m in FLUSH_MONOIDS and _compares_floats(acc):
                    flush_pairs.add((m, acc))
    extras = set()
    if min_max or flush_pairs:
        extras.add(FLUSH)
    if flush_pairs and REDUCE_EXPANDED in vocab.order:
        extras.add(REDUCE_EXPANDED)
    # T8: the SHAPE-gated tokens a dispatch of another shape needs (the lane conditions of a gate are held in the same world)
    gates = shape_gates_for(lane, rec, d)
    for g in gates:
        extras.update(g["lane"])
    composition_ops = []
    for op in min_max:
        for c in lane.flush_composition.get(op, ()):
            if c not in composition_ops:
                composition_ops.append(c)
    atoms, held_fn = condition_plan(lane, vocab, u_tok | u_mon | u_tpl | u_exp | extras)
    for g in gates:
        atoms |= set(g["atoms"])
        for t in g["tokens"]:
            if t in lane.tensor:
                atoms |= lane.tensor[t].atoms
    span = False
    for entry in tok.values():
        for t in entry["answer"]["tokens"]:
            if t in lane.tensor:
                atoms |= lane.tensor[t].atoms
            if t in SPAN_TOKENS and t in lane.expanded and span_needs_atom(lane):
                span = True
    if span:
        atoms.add(SPAN_ATOM)
    for e in asked_ops | set(composition_ops):
        if e in lane.expr:
            atoms |= lane.expr[e].atoms
    for entry in mon.values():
        for m, acc in entry["answer"]["pairs"]:
            atoms |= lane.monoid_pair(m, acc).atoms
    helper = None
    if platform_engines_of_row:
        helper = "PLATFORM_HELPER:%s" % ",".join(platform_engines_of_row)
        atoms.add(helper)
    atoms = sorted(atoms)
    if len(atoms) > MAX_ATOMS:
        raise JoinError("row %s dtype %s on %s depends on %d conditions (limit %d)" % (
            rec.name, d, lane.engine, len(atoms), MAX_ATOMS))
    outcomes = {}
    for bits in itertools.product((False, True), repeat=len(atoms)):
        assign = dict(zip(atoms, bits))
        held = held_fn(assign)
        set_tok = held & u_tok
        text = _set_text(set_tok, vocab)
        entry = tok.get(set_tok)
        if entry is None:
            outcomes[bits] = _outcome("FACTS", [{"primitive": "-", "cause": "no ROWTOKENS line for laneSet %s" % text}],
                                      lane_set=text)
            continue
        answer = entry["answer"]
        missing = []
        mon_entry = None
        mon_state = None
        if not rec.monoids or not mon:
            missing.append("monoid")
        else:
            mon_entry = mon.get(held & u_mon)
            if mon_entry is None:
                outcomes[bits] = _outcome("FACTS", [{"primitive": "-", "cause": "no ROWMONOID line for laneSet %s" % (
                    _set_text(held & u_mon, vocab))}], lane_set=text)
                continue
            mon_state = mon_entry["answer"]["state"]
            if mon_state == "UNDECLARED":
                missing.append("monoid")
        tpl_entry = None
        if not rec.templates or not tpl:
            missing.append("exprTemplate")
        else:
            tpl_entry = tpl.get(held & u_tpl)
            if tpl_entry is None:
                outcomes[bits] = _outcome("FACTS", [{"primitive": "-", "cause": "no ROWEXPR_TEMPLATE line for laneSet "
                                                                                 "%s" % _set_text(held & u_tpl, vocab)}],
                                          lane_set=text)
                continue
            if tpl_entry["answer"]["state"] == "UNDECLARED":
                missing.append("exprTemplate")
        exprs = legacy
        if six:
            exprs = None
            if exp:
                exp_entry = exp.get(held & u_exp)
                if exp_entry is None:
                    outcomes[bits] = _outcome("FACTS", [{"primitive": "-", "cause": "no ROWEXPR line for laneSet %s" % (
                        _set_text(held & u_exp, vocab))}], lane_set=text)
                    continue
                # v15 (FMT2): an UNDECLARED answer is unknown facts, never an empty list (ROWEXPR_UNDECLARED names why)
                exprs = None if exp_entry.get("undeclared") else exp_entry["items"]
        if exprs is None:
            missing.append("expr")
        flush_holds = FLUSH in held
        pairs = mon_entry["answer"]["pairs"] if mon_state == "PAIRS" else []
        template_ops = tpl_entry["answer"]["items"] if tpl_entry is not None else []
        closure = {"tokens": len(answer["tokens"]), "exprs": None if exprs is None else len(exprs),
                   "monoids": None if mon_state in (None, "UNDECLARED") else len(pairs),
                   "exprTemplate": None if "exprTemplate" in missing else len(template_ops)}
        if answer["state"] == "UNDECLARED":
            outcomes[bits] = _outcome("KIND", [{"primitive": "-", "cause": answer["text"]}], answer["text"], text,
                                      closure)
            continue
        if answer["state"] == "DECLINED":
            outcomes[bits] = _outcome("NOT", [{"primitive": "-", "cause": answer["text"], "seal": False}],
                                      answer["text"], text, closure)
            continue
        if mon_state == "DECLINED":
            outcomes[bits] = _outcome("NOT", [{"primitive": "-", "cause": mon_entry["answer"]["text"], "seal": False}],
                                      answer["text"], text, closure)
            continue
        blockers = []
        checks = [("TENSOR", name, lane.tensor.get(name)) for name in answer["tokens"]]
        # T8: the tokens of a SHAPE gate whose condition holds in this world; a blocker among them exists only under that
        # named condition (blocker["when"]), so it is never what blocks the dtype in every world
        gated = {}
        for g in gates:
            if all(assign[a] for a in g["atoms"]) and all(c in held for c in g["lane"]):
                for t in g["tokens"]:
                    if t not in answer["tokens"] and t not in gated:
                        gated[t] = sorted(condition_text(a) for a in g["atoms"])
        checks += [("TENSOR", name, lane.tensor.get(name)) for name in gated]
        checks += [("EXPR", name, lane.expr.get(name)) for name in (exprs or ())]
        checks += [("EXPR", name, lane.expr.get(name)) for name in template_ops]
        checks += [("MONOID", "%s@%s" % (m, acc), lane.monoid_pair(m, acc)) for m, acc in pairs]
        # FLUSH rule (a): on a device whose comparisons flush, a lane-mapped MIN / MAX of the looked-up expression
        # ops is expanded (KernelExprEmitter.h composedBody), so the composition's ops are asked of the lane too.
        if flush_holds:
            asked_now = set(exprs or ()) | set(template_ops)
            for op in FLUSH_MIN_MAX:
                if op in asked_now:
                    for c in lane.flush_composition.get(op, ()):
                        if ("EXPR", c) not in [(lb, nm) for lb, nm, _p in checks]:
                            checks.append(("EXPR", c, lane.expr.get(c)))
        for label, name, prim in checks:
            when = gated.get(name) if label == "TENSOR" else None
            if prim is None:
                blocker = {"primitive": "%s:%s" % (label, name), "cause": "NOT_IN_UNIVERSE", "seal": False}
                if when:
                    blocker["when"] = when
                blockers.append(blocker)
                continue
            status, cause = prim.fn(assign)
            if status != IMPL:
                blocker = {"primitive": "%s:%s" % (label, name), "cause": cause, "seal": status == SEAL}
                if when:
                    blocker["when"] = when
                blockers.append(blocker)
        # FLUSH rule (b): a MAX / MIN / ARGMAX / ARGMIN pair whose accumulator is float or UNKNOWN is declined by the
        # lane's emitted fold on a flushing device (KernelTemplates.h legality(op, monoid, accumulator)) unless the
        # lookup's held set has REDUCE_EXPANDED (the walk's own combine / pick graphs decide on bit patterns).
        expanded_pairs = []
        if flush_holds:
            for m, acc in pairs:
                if m in FLUSH_MONOIDS and _compares_floats(acc):
                    if REDUCE_EXPANDED in held:
                        expanded_pairs.append("%s@%s" % (m, acc))
                    else:
                        blockers.append({"primitive": "MONOID:%s@%s" % (m, acc), "cause": FLUSH, "seal": False})
        if span and not assign[SPAN_ATOM]:
            for t in answer["tokens"]:
                if t in SPAN_TOKENS and t in lane.expanded:
                    blockers.append({"primitive": "TENSOR:%s" % t, "cause": SPAN_ATOM, "seal": False})
        if blockers:
            outcomes[bits] = _outcome("NOT", blockers, answer["text"], text, closure, flush_expanded=expanded_pairs)
        elif helper is not None and assign[helper]:
            outcomes[bits] = _outcome("NOT", [{"primitive": "-", "cause": helper, "seal": False}], answer["text"], text,
                                      closure, flush_expanded=expanded_pairs)
        elif missing:
            outcomes[bits] = _outcome("COLS", [], answer["text"], text, closure, missing, expanded_pairs)
        else:
            outcomes[bits] = _outcome("IMPL", [], answer["text"], text, closure, flush_expanded=expanded_pairs)
    return DEval(atoms, outcomes)


_STATUS_VERDICT = {"IMPL": IMPLEMENTED, "COLS": COLUMNS_UNDECLARED, "KIND": KIND_NOT_DECLARED,
                   "FACTS": FACTS_MISSING, "NOT": NATIVE}
_POSITIVE = ("IMPL", "COLS")
_ROW_PRECEDENCE = ("IMPL", "COLS", "KIND", "FACTS", "NOT")


def _relevant_atoms(atoms, outcome_of_bits, positive_of):
    """Atoms whose value changes whether the verdict is positive (IMPLEMENTED or COLUMNS_UNDECLARED)."""
    out = []
    keys = list(outcome_of_bits)
    for i, a in enumerate(atoms):
        for bits in keys:
            if not bits[i]:
                flipped = bits[:i] + (True,) + bits[i + 1:]
                if positive_of(outcome_of_bits[bits]) != positive_of(outcome_of_bits[flipped]):
                    out.append(a)
                    break
    return out


def _is_positive(outcome):
    return outcome["status"] in _POSITIVE


def _summarize(statuses):
    """The verdict of a set of outcome statuses: one status is its verdict; a mix that includes a positive status
    is decided by named conditions; otherwise KIND, FACTS, NOT in that order."""
    s = set(statuses)
    if s & set(_POSITIVE):
        return _STATUS_VERDICT[next(iter(s))] if len(s) == 1 else CONDITIONAL
    for st in ("KIND", "FACTS"):
        if st in s:
            return _STATUS_VERDICT[st]
    return NATIVE


def _conditions_text(atoms):
    return sorted(set(condition_text(a) for a in atoms))


def dtype_record(deval):
    """The verdict record of one DEval."""
    outcomes = deval.outcomes
    statuses = [o["status"] for o in outcomes.values()]
    verdict = _summarize(statuses)
    first = outcomes[next(iter(outcomes))]
    rec = {"verdict": verdict, "conditions": [], "cases": [], "blockedBy": [],
           "answers": sorted(set(o["answer"] for o in outcomes.values() if o["answer"])),
           "laneSet": first["laneSet"], "emptyClosure": False,
           "flushExpanded": sorted(set(p for o in outcomes.values() for p in o["flushExpanded"])),
           "missingColumns": sorted(set(m for o in outcomes.values() if o["status"] == "COLS" for m in o["missing"]))}
    if verdict == IMPLEMENTED:
        c = first["closure"]
        rec["emptyClosure"] = bool(c) and c.get("tokens") == 0 and not c.get("exprs") and not c.get("monoids") \
            and not c.get("exprTemplate")
    elif verdict == CONDITIONAL:
        relevant = _relevant_atoms(deval.atoms, outcomes, _is_positive)
        rec["conditions"] = _conditions_text(relevant)
        for bits, o in outcomes.items():
            rec["cases"].append({"when": dict(zip(deval.atoms, bits)), "verdict": _STATUS_VERDICT[o["status"]],
                                 "answer": o["answer"], "laneSet": o["laneSet"], "blockedBy": o["blockers"],
                                 "missingColumns": o["missing"]})
    else:
        seen = []
        for o in outcomes.values():
            for b in o["blockers"]:
                if b not in seen:
                    seen.append(b)
        # a blocker that exists only under a named condition is not what blocks the dtype in every world
        firm = [b for b in seen if not _condition_blocker(b)]
        rec["blockedBy"] = firm or seen
    return rec


def _condition_blocker(blocker):
    cause = blocker.get("cause", "")
    # DEVICE_CAPABILITY:<names>: a cell whose require() only some device profiles satisfy (requirement_prim); "when": a token a
    # SHAPE gate asks only in the worlds where its shape condition holds (shape_gates_for)
    return bool(blocker.get("when")) or cause in (SPAN_ATOM, FLUSH) or cause.startswith(
        ("PLATFORM_HELPER:", "DEVICE_CAPABILITY:"))


def _row_status(devals, assign):
    statuses = set(de.at(assign)["status"] for de in devals.values())
    for st in _ROW_PRECEDENCE:
        if st in statuses:
            return st
    return "NOT"


def lane_row_record(devals, no_program=()):
    """Row-level lane verdict from per-dtype evaluations: IMPLEMENTED when some dtype is, under every assignment
    of the conditions; CONDITIONAL when it depends on them.  no_program: the descriptor dtypes with no central
    program, NATIVE with cause NO_PROGRAM."""
    atoms = sorted(set(a for de in devals.values() for a in de.atoms))
    statuses = {}
    for bits in itertools.product((False, True), repeat=len(atoms)):
        statuses[bits] = _row_status(devals, dict(zip(atoms, bits)))
    verdict = _summarize(list(statuses.values())) if devals else NATIVE
    dtypes = {}
    groups = []
    for d, de in devals.items():
        r = dtype_record(de)
        dtypes[d] = r["verdict"]
        key = json.dumps([r["verdict"], r["conditions"], r["blockedBy"], r["answers"], r["missingColumns"],
                          r["flushExpanded"]], sort_keys=True)
        for g in groups:
            if g["key"] == key:
                g["dtypes"].append(d)
                break
        else:
            r["key"] = key
            r["dtypes"] = [d]
            groups.append(r)
    for g in groups:
        del g["key"]
    for d in no_program:
        dtypes[d] = NATIVE
    row = {"verdict": verdict, "conditions": [], "cases": [], "blockedBy": [], "sealBlocked": False,
           "emptyClosure": False, "dtypeVerdicts": dtypes, "groups": groups, "noProgramDtypes": list(no_program),
           "expandedFlushPairs": sorted(set(p for g in groups for p in g["flushExpanded"])),
           "missingColumns": sorted(set(m for g in groups if g["verdict"] in (COLUMNS_UNDECLARED, CONDITIONAL)
                                        for m in g["missingColumns"])) if verdict in (
                                            COLUMNS_UNDECLARED, CONDITIONAL) else []}
    if verdict == IMPLEMENTED:
        impl_groups = [g for g in groups if g["verdict"] == IMPLEMENTED]
        row["emptyClosure"] = bool(impl_groups) and all(g["emptyClosure"] for g in impl_groups)
    elif verdict == CONDITIONAL:
        relevant = _relevant_atoms(atoms, statuses, lambda s: s in _POSITIVE)
        row["conditions"] = _conditions_text(relevant)
        for bits, s in statuses.items():
            row["cases"].append({"when": dict(zip(atoms, bits)), "verdict": _STATUS_VERDICT[s]})
    else:
        seen = []
        for g in groups:
            for b in g["blockedBy"]:
                if b not in seen:
                    seen.append(b)
        row["blockedBy"] = seen
        for g in groups:
            if g["verdict"] == NATIVE and g["blockedBy"] and all(b.get("seal") for b in g["blockedBy"]):
                row["sealBlocked"] = True
    return row


# ---------------------------------------------------------------------------
# delegation
# ---------------------------------------------------------------------------
def load_delegation(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return check_delegation(data)


def check_delegation(data):
    if not isinstance(data, dict) or data.get("format") != DELEGATION_FORMAT:
        raise JoinError("delegation input: format must be %r" % DELEGATION_FORMAT)
    backends = data.get("backends")
    if not isinstance(backends, dict):
        raise JoinError("delegation input: 'backends' must be an object")
    for name, b in backends.items():
        if not isinstance(b.get("mappings"), list):
            raise JoinError("delegation input: backend %s has no 'mappings' list" % name)
        for m in b["mappings"]:
            if not isinstance(m.get("semantic"), str):
                raise JoinError("delegation input: backend %s has a mapping without a 'semantic'" % name)
    return data


_CONDITION_PREFIXES = ("BUILD:", "HOST_ISA:", "DEVICE_CAPABILITY:", "DEVICE_PROFILE:", "NOT:", "CONSTRAINT:",
                       "ATTRIBUTE_NAMES:")


def _type_condition(text):
    """The named condition of one mapping typeCondition: the delegation reader's prefixed conditions keep their
    prefix, any other is a TYPE_CONDITION:<name>."""
    return text if text.startswith(_CONDITION_PREFIXES) else "TYPE_CONDITION:%s" % text


def dispatch_types(rec, d, part=None):
    """(compute, storage) DataType names of dtype d's dispatch (or of one staged part), from ROWTYPES /
    ROWTYPES_PART; without them the compute type is unknown (None) and the storage type is the dtype label."""
    types = rec.type_of(d) if part is None else rec.part_type_of(d, part)
    if types is not None:
        return dtype_name(types[0]), dtype_name(types[1])
    return None, dtype_name(d)


# ---------------------------------------------------------------------------
# v12 (D1): what a region's central describer states, against what a mapping consumes
# ---------------------------------------------------------------------------
# A mapping resolves a region only when it consumes every attribute the region states (RowDispatch.cpp
# resolveProgramRegionMapping :2136 `API mapping omits semantic attribute`): constrained by name (:2032), or projected from
# it (:2053), or one of the facts the call itself holds (programCallCarriesAttribute :848 and the five forwarded value-read
# facts :2092).  The region's attribute names come from its describer: a function that assigns `result.semantic = "<key>"`
# and pushes `result.attributes.push_back(<builder>("<name>", ...))`.
DESCRIBER_DIR = "libnd4j/include/graph/kernelspec/impl"
_SEMANTIC_SITE = re.compile(r"\b(result|region)\s*\.\s*semantic\s*=(?!=)\s*([^;]+);")
_ATTRIBUTE_PUSH = re.compile(r"\b(result|region)\s*\.\s*attributes\s*\.\s*(?:push_back|emplace_back|insert|assign|swap)\s*\(")
_ATTRIBUTE_ASSIGN = re.compile(r"\b(result|region)\s*\.\s*attributes\s*(=(?!=)|\+=)\s*")
_PUSH_FIRST = re.compile(r"\s*(?:std::move\s*\(\s*)?([A-Za-z_][\w:]*)\s*\(\s*(\"(?:[^\"\\]|\\.)*\"|[^,()]+)")
_STRING_LITERAL = re.compile(r"\"((?:[^\"\\]|\\.)*)\"")
_CASE_TAIL = re.compile(r"(?:^|[\s;{}])(?:case\b[^;{}]*|default)\s*:\s*$")
_FORWARDED_FACTS = ("clamp_bound_inputs", "value_baked_inputs", "value_stable_inputs", "materialized_scalar_inputs",
                    "materialized_scalar_values")
_TAIL_FACT = re.compile(r"^(?:compute_type|storage_type|(?:input|output)_(?:shape|strides|order|storage)_\d+)$")


def _block_kind(head):
    """The kind of the statement block a `{` opens, from the text since the last statement boundary: function | lambda | cond
    (if / else / for / while / switch / do / try / catch) | case | scope (namespace, struct ...) | plain | None (an
    initializer list, which is expression text, not a block)."""
    s = head.strip()
    if s == "":
        return "plain"
    if re.search(r"\b(?:namespace|struct|class|enum|union)\b[^()]*$", s):
        return "scope"
    if _CASE_TAIL.search(" " + s):
        return "case"
    last = re.search(r"([A-Za-z_]\w*)\s*$", s)
    if last and last.group(1) in ("else", "do", "try"):
        return "cond"
    if re.search(r"\]\s*(?:\([^()]*\))?\s*(?:mutable\s*)?(?:->[^{]*)?$", s):
        return "lambda"
    if s.endswith(")") or re.search(r"\)\s*(?:const|noexcept|override|final|mutable)\s*$", s):
        if re.match(r"(?:else\s+)?(?:if|for|while|switch|catch)\b", s):
            return "cond"
        return "function"
    return None


def _cpp_blocks(code):
    """[{"kind", "open", "close", "parent", "head"}] of the statement blocks of comment-stripped `code`; an initializer list
    is part of its statement.  A `;` inside parentheses (a `for` header) is not a statement boundary."""
    blocks, stack, init = [], [], []
    boundary, paren = 0, 0
    i, n = 0, len(code)
    while i < n:
        ch = code[i]
        if ch in "\"'":
            i = cs._skip_literal(code, i)
            continue
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "{":
            kind = None if init else _block_kind(code[boundary:i])
            if kind is None:
                init.append(i)
            else:
                block = {"kind": kind, "open": i, "close": None, "parent": stack[-1] if stack else None,
                         "head": code[boundary:i].strip()}
                blocks.append(block)
                stack.append(block)
                boundary = i + 1
                paren = 0
        elif ch == "}":
            if init:
                init.pop()
            elif stack:
                stack[-1]["close"] = i
                stack.pop()
                boundary = i + 1
        elif ch == ";" and paren == 0 and not init:
            boundary = i + 1
        i += 1
    for block in blocks:
        if block["close"] is None:
            block["close"] = n
    return blocks


def _innermost(blocks, offset):
    best = None
    for b in blocks:
        if b["open"] < offset < b["close"] and (best is None or b["open"] > best["open"]):
            best = b
    return best


def _chain(block):
    """The blocks from `block` outwards, up to and including the first function or lambda."""
    out = []
    while block is not None:
        out.append(block)
        if block["kind"] in ("function", "lambda"):
            break
        block = block["parent"]
    return out


def _line_of(code, offset):
    return code.count("\n", 0, offset) + 1


_EXIT_WORD = re.compile(r"\b(?:break|return|continue|goto|throw)\b")
_UNBRACED_HEAD = re.compile(r"\s*(?:else\b|(?:else\s+)?(?:if|for|while)\b\s*(?:constexpr\s*)?\()")


def _braceless_conditional(code, offset):
    """True when the statement at `offset` is the body of a braceless `if` / `else` / `for` / `while` (its own text starts
    with that head): the statement may not run, though no block says so."""
    depth, i = 0, offset - 1
    while i >= 0:
        ch = code[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
        elif ch in ";{}" and depth <= 0:
            break
        i -= 1
    return _UNBRACED_HEAD.match(code, i + 1, offset) is not None


def read_region_describers_v14(sources):
    """The v14 reader (kept for the v14 / v15 comparison and as the reader of a function the path model does not follow):
    {semantic: {"always": {name: "file:line"}, "sometimes": {name: "file:line"}, "blocking": [("file:line", why)],
    "sites": ["file:line"]}} of the central describers in `sources` ({relative path: text}).  A name is `always` when a
    describer pushes it as a direct statement of a block that contains the site assigning the key (so it is stated whenever
    the key is); `sometimes` when it pushes it on another path of the same function; a push whose name is not a literal, a
    push through a lambda, an assignment of the vector and a helper handed the region are `blocking`: they may state more
    names than the reader sees.  A key assigned at several sites keeps only the names every site always states."""
    found = {}
    for rel in sorted(sources):
        code = cs.strip_comments(sources[rel])
        sites = list(_SEMANTIC_SITE.finditer(code))
        if not sites:
            continue
        blocks = _cpp_blocks(code)
        pushes = []
        for m in _ATTRIBUTE_PUSH.finditer(code):
            first = _PUSH_FIRST.match(code, m.end())
            literal = _STRING_LITERAL.fullmatch(first.group(2).strip()) if first is not None else None
            pushes.append({"obj": m.group(1), "offset": m.start(), "line": _line_of(code, m.start()),
                           "name": literal.group(1) if literal is not None else None,
                           "block": _innermost(blocks, m.start()),
                           "braceless": _braceless_conditional(code, m.start())})
        for m in _ATTRIBUTE_ASSIGN.finditer(code):
            at, block = m.start(), _innermost(blocks, m.start())
            braceless = _braceless_conditional(code, at)
            if code.startswith("{", m.end()):
                # `result.attributes = {ints("a", ...), text("b", ...)};` states each element as a push at this place
                close = _match_brace(code, m.end())
                for element in _split_top(code[m.end() + 1:close]):
                    first = _PUSH_FIRST.match(element)
                    literal = _STRING_LITERAL.fullmatch(first.group(2).strip()) if first is not None else None
                    pushes.append({"obj": m.group(1), "offset": at, "line": _line_of(code, at),
                                   "name": literal.group(1) if literal is not None else None, "block": block,
                                   "braceless": braceless})
                continue
            pushes.append({"obj": m.group(1), "offset": at, "line": _line_of(code, at), "name": None, "block": block,
                           "assign": True, "braceless": braceless})
        for site in sites:
            expr = site.group(2)
            if "+" in expr or "std::string" in expr:
                continue  # the key is built at run time (VIEW/<name>/1): no describer states a fixed set for it
            keys = _STRING_LITERAL.findall(expr)
            if not keys:
                continue
            obj = site.group(1)
            here = _innermost(blocks, site.start())
            chain = _chain(here)
            function = chain[-1] if chain and chain[-1]["kind"] == "function" else None
            if function is None:
                continue
            case_root = next((b for b in chain if b["kind"] == "case"), None)
            always, sometimes, blocking = {}, {}, []
            for p in pushes:
                if p["obj"] != obj or p["block"] is None or not (function["open"] < p["offset"] < function["close"]):
                    continue
                where = "%s:%d" % (rel, p["line"])
                pb = p["block"]
                owner = next((b for b in _chain(pb) if b["kind"] in ("case", "function", "lambda")), None)
                pcase = next((b for b in _chain(pb) if b["kind"] == "case"), None)
                if pcase is not None and pcase is not case_root:
                    continue  # another case of the same switch describes another key
                if p.get("assign") or p["name"] is None:
                    blocking.append((where, "attributes are %s" % (
                        "assigned as a whole" if p.get("assign") else "pushed under a name that is not a literal")))
                    continue
                if pb["kind"] == "lambda" or any(b["kind"] == "lambda" for b in _chain(pb)[:-1]):
                    blocking.append((where, "an attribute is pushed from a lambda"))
                    continue
                # a statement after the site is reached only if nothing between them leaves the path (break / return /
                # continue / goto / throw): the conservative test, any such word in the text between the two
                exits = p["offset"] > site.start() and _EXIT_WORD.search(code, site.start(), p["offset"]) is not None
                if pb in chain and not p.get("braceless") and not exits and \
                        not (pb["kind"] == "cond" and re.match(r"switch\b", pb["head"])):
                    always.setdefault(p["name"], where)
                elif owner is None or owner["kind"] == "function" or owner is case_root or \
                        (case_root is None and owner["kind"] == "function"):
                    sometimes.setdefault(p["name"], where)
            scope = case_root if case_root is not None else function
            body = code[scope["open"]:scope["close"]]
            for call in re.finditer(r"\b(?!std\b)([A-Za-z_][\w:]*)\s*\(([^;{}]*)\)", body):
                if call.group(1) in ("if", "for", "while", "switch", "sizeof", "static_cast", "move"):
                    continue
                if re.search(r"(?<![\w.])%s\b(?!\s*\.)" % re.escape(obj), call.group(2)):
                    at = _line_of(code, scope["open"] + call.start())
                    blocking.append(("%s:%d" % (rel, at), "the region is handed to %s, which may state attributes" %
                                     call.group(1)))
            for key in keys:
                entry = found.setdefault(key, {"always": None, "sometimes": {}, "blocking": [], "sites": []})
                entry["sites"].append("%s:%d" % (rel, _line_of(code, site.start())))
                if entry["always"] is None:
                    entry["always"] = dict(always)
                else:
                    for name in list(entry["always"]):
                        if name not in always:
                            entry["sometimes"].setdefault(name, entry["always"].pop(name))
                for name, where in sometimes.items():
                    entry["sometimes"].setdefault(name, where)
                for name, where in always.items():
                    if name not in entry["always"]:
                        entry["sometimes"].setdefault(name, where)
                for b in blocking:
                    if b not in entry["blocking"]:
                        entry["blocking"].append(b)
    for entry in found.values():
        for name in list(entry["sometimes"]):
            if name in entry["always"]:
                del entry["sometimes"][name]
    return found


def load_describer_sources(repo):
    """{relative path: text} of the kernelspec impl sources a describer lives in (`.cpp`: the describers themselves) and of the
    kernelspec headers beside them (`.h`: the enumerations and string constants a describer's values and names are written in:
    OrderKind, RowProgramKind, ...; they are read for those only, never for describers)."""
    out = {}
    for directory, suffix in ((DESCRIBER_DIR, ".cpp"), (DESCRIBER_DIR.rsplit("/", 1)[0], ".h")):
        base = os.path.join(repo, directory)
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                if name.endswith(suffix):
                    with open(os.path.join(base, name), "r", encoding="utf-8", errors="replace") as f:
                        out["%s/%s" % (directory, name)] = f.read()
    return out


# ---------------------------------------------------------------------------
# v15 R1: the path model of the region describers
# ---------------------------------------------------------------------------
# A describer is a function that builds a region: it assigns `<region>.semantic = "<key>"` and states attribute names with
# `<region>.attributes.push_back(<builder>("<name>", {<value>...}))`.  v14 read, per region KEY, the names stated on every
# path of the functions that assign the key (`always`) and on some path (`sometimes`), merged over every site.  That merge made
# a mapping answer for paths that can never produce the region it is for: another key's path of the same function, a path
# whose own guard contradicts a constraint the mapping pins, the other producer of the key.  v15 reads PATHS.  One record per
# distinct state in which a region is OBSERVED (returned, or handed to a read-only consumer) with the key it assigns, the names
# it states (and the value when it folds), the restriction its guards put on expressions, and every push the reader cannot
# follow.  attribute_resolution evaluates a mapping only against the paths that can produce a region the mapping matches
# (RowDispatch.cpp resolveProgramRegionMapping: the mapping's constraints are checked against the region's attributes, every
# projection source must be stated, and every attribute the region states must be consumed).
#
# Switches exist so a fixture can emulate the reading of one rule being absent: R1_SEMANTIC_FILTER (a mapping is read against
# the paths of its own key, not against every path of the function that assigns the key), R1_PRUNE_CONSTRAINTS (a path the
# mapping's constraints or projections contradict is dropped), R1_PRODUCER_SPLIT (one verdict per region producer: the producers
# that return the region, SLOT, and the producers that take the lane's mapping table, PER_TOKEN; off: the producers of a key are
# one describer) and R1_SLOT_LEVEL (below).  All are True; a switch that is False is a test double, never a configuration.
R1_SEMANTIC_FILTER = True
R1_PRUNE_CONSTRAINTS = True
R1_PRODUCER_SPLIT = True
R1_PRUNE_DEAD_RESTRICTIONS = True  # a restriction no later guard reads is dropped: without it, independent guards multiply the states
R1_PATH_BUDGET = 4096
# Two producers build a region a mapping can match, and each answers a different question.  The SLOT producer
# (dispatchProgramMetadata and the functions it calls, RowDispatch.cpp) builds the region of the whole dispatch: it is what the
# census route is made of (KernelLaneCoverage.cpp centralLaneCoverage: lane.resolveMapping -> row_dispatch::mappedCall,
# RowDispatchTemplates.h -> resolveProgramMapping, RowDispatch.cpp), for every lane.  Cited by symbol, not line: these files move
# daily.  The PER_TOKEN producer (resolveContractRegions, RowDispatch.cpp: one CONTRACT/1 region per right operand, with the
# lane's own mapping table) runs inside a lane's
# TRANSLATED emission: a mapped token inside a TRANSLATED cell, never a route of the cell.  attribute_resolution states both, labelled
# by producer; `state` (what the delegation half reads) is the SLOT one.  R1_SLOT_LEVEL False emulates the reading that let the better
# of the two decide for a graph lane (a test double, never a configuration).
R1_SLOT_LEVEL = True


class PathModelUnsupported(Exception):
    """A construct the path model does not follow.  The function it appears in is reported as not read, and the v14 reader
    answers for the keys that function assigns."""


_IDENT_AT = re.compile(r"[A-Za-z_]\w*")
_NUM_TOKEN = re.compile(r"\s*(?:(0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)[uUlL]*|([A-Za-z_][\w:]*)|(<<|>>|[|&^~+\-*/%()]))")
_ENUM_HEAD = re.compile(r"\benum\b(?:\s+(class|struct)\b)?\s*([A-Za-z_]\w*)?\s*(?::\s*[A-Za-z_][\w:\s]*?)?\s*\{")
_STRING_CONST = re.compile(r"\b(?:constexpr|static|const)\b[^;={}()]*?\b([A-Za-z_]\w*)\s*=\s*(\"(?:[^\"\\]|\\.)*\")\s*;")
_STRING_ARRAY = re.compile(r"\b(?:constexpr|static|const)\b[^;={}()]*?\b([A-Za-z_]\w*)\s*\[\s*[\w:]*\s*\]\s*=\s*\{([^{}]*)\}\s*;")
_QUALIFIED = re.compile(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)+")
_SIMPLE_EXPR = re.compile(r"[A-Za-z_][\w]*(?:(?:\.|->|::)[A-Za-z_]\w*|\[[^\[\]]*\]|\([^()]*\))*")
_CALL_NOT = frozenset(("if", "for", "while", "switch", "return", "sizeof", "static_cast", "reinterpret_cast", "const_cast",
                       "dynamic_cast", "decltype", "alignof", "catch", "throw", "new", "delete", "defined", "operator",
                       "assert", "THROW_EXCEPTION"))
_MUTATION = (r"(?:push_back|emplace_back|insert|assign|swap|clear|resize|pop_back|erase|emplace|splice)")


def _fold_int(text, lookup):
    """The integer `text` spells (decimal, hex and binary literals, shifts, bit and arithmetic operators, enumerators through
    `lookup`), or None when any part does not fold."""
    text = re.sub(r"static_cast\s*<[^<>]*>", "", text.strip())
    pieces = []
    i = 0
    while i < len(text):
        if text[i:].strip() == "":
            break
        m = _NUM_TOKEN.match(text, i)
        if m is None or m.end() == i:
            return None
        if m.group(1) is not None:
            token = m.group(1)
            pieces.append(str(int(token, 8) if re.fullmatch(r"0\d+", token) else int(token, 0)))
        elif m.group(2) is not None:
            value = lookup(m.group(2))
            if value is None:
                return None
            pieces.append(str(value))
        else:
            pieces.append("//" if m.group(3) == "/" else m.group(3))
        i = m.end()
    expr = " ".join(pieces)
    if not expr or re.search(r"[A-Za-z_]", expr):
        return None
    try:
        value = eval(expr, {"__builtins__": {}}, {})
    except Exception:  # an expression of numbers and operators that Python refuses (division by zero, a stray operator)
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _enum_tables(sources):
    """{"byEnum": {enum name: {enumerator: ordinal}}, "flat": {enumerator: ordinal}} of every enum definition in `sources`
    ({relative path: text}); an unscoped enumeration's enumerators are also plain names (`flat`).  An enumerator whose
    initialiser does not fold has no ordinal (nor do the implicit ones after it)."""
    by_enum, flat = {}, {}
    for rel in sorted(sources):
        code = cs.strip_comments(sources[rel])
        for m in _ENUM_HEAD.finditer(code):
            try:
                close = _match_brace(code, m.end() - 1)
            except JoinError:
                continue
            members = {}
            following = 0

            def lookup(ident, members=members):
                last = ident.split("::")[-1]
                return members.get(last, flat.get(last))

            for item in _split_top(code[m.end():close]):
                if not item:
                    continue
                name, eq, init = item.partition("=")
                name = name.strip()
                if not re.fullmatch(r"[A-Za-z_]\w*", name):
                    following = None
                    continue
                if eq:
                    following = _fold_int(init, lookup)
                if following is None:
                    continue
                members[name] = following
                following += 1
            by_enum.setdefault(m.group(2) or "", {}).update(members)
            if m.group(1) is None:
                flat.update(members)
    return {"byEnum": by_enum, "flat": flat}


def _string_constants(sources):
    """({identifier: string} of the `constexpr const char* X = "..."` constants, {identifier: [string]} of the string arrays)."""
    consts, arrays = {}, {}
    for rel in sorted(sources):
        code = cs.strip_comments(sources[rel])
        for m in _STRING_CONST.finditer(code):
            consts.setdefault(m.group(1), _STRING_LITERAL.fullmatch(m.group(2)).group(1))
        for m in _STRING_ARRAY.finditer(code):
            items = _split_top(m.group(2))
            literals = [_STRING_LITERAL.fullmatch(x) for x in items]
            if items and all(literals):
                arrays.setdefault(m.group(1), [x.group(1) for x in literals])
    return consts, arrays


def _mask_literals(text):
    """`text` with every character inside a string or character literal replaced by `_` (same length, quotes kept)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            j = cs._skip_literal(text, i)
            out.append(ch + "_" * max(0, j - i - 2) + (text[j - 1] if j - i >= 2 else ""))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _close_of(text, i, hi=None):
    """Offset of the bracket closing the `(` / `[` / `{` at text[i] (literals skipped)."""
    hi = len(text) if hi is None else hi
    depth = 0
    j = i
    while j < hi:
        ch = text[j]
        if ch == '"' or ch == "'":
            j = cs._skip_literal(text, j)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise PathModelUnsupported("unbalanced bracket from offset %d" % i)


def _split_params(text):
    """The parameters of a function head, split at the top-level commas (template angle brackets respected)."""
    out, cur, depth, angle = [], [], 0, 0
    for ch in text:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == "<" and depth == 0:
            angle += 1
        elif ch == ">" and depth == 0 and angle > 0:
            angle -= 1
        if ch == "," and depth == 0 and angle == 0:
            out.append(" ".join("".join(cur).split()))
            cur = []
        else:
            cur.append(ch)
    tail = " ".join("".join(cur).split())
    if tail:
        out.append(tail)
    return out


def _strip_casts(text):
    """`text` without whitespace-insensitive static_cast<T>( ... ) / (T) wrappers and redundant outer parentheses."""
    t = text.strip()
    while True:
        m = re.match(r"static_cast\s*<[^<>]*>\s*\(", t)
        if m is not None and _close_of(t, m.end() - 1) == len(t) - 1:
            t = t[m.end():-1].strip()
            continue
        m = re.match(r"\(\s*(?:const\s+)?(?:Long|Int|u?int(?:8|16|32|64)_t|size_t|int|long|double|float|bool)\w*\s*\)\s*", t)
        if m is not None and m.end() < len(t):
            t = t[m.end():].strip()
            continue
        if t.startswith("(") and t.endswith(")") and _close_of(t, 0) == len(t) - 1:
            t = t[1:-1].strip()
            continue
        return t


def _norm_expr(text):
    return "".join(_strip_casts(text).split())


def _const_value(text, enums):
    """The integer a constant expression spells (a literal, true / false, `Enum::NAME`, an unscoped enumerator), or None."""
    t = _strip_casts(text)
    if t == "true":
        return 1
    if t == "false":
        return 0
    value = _fold_int(t, lambda ident: (enums["byEnum"].get(ident.split("::")[-2], {}).get(ident.split("::")[-1])
                                        if "::" in ident else enums["flat"].get(ident)))
    return value


def _const_or_symbol(text, enums):
    """An integer, or the text itself when it names an enumerator the tables do not number (`Ns::Kind::NAME`), or None."""
    value = _const_value(text, enums)
    if value is not None:
        return value
    t = _strip_casts(text)
    return t if _QUALIFIED.fullmatch(t) else None


class _Lines(object):
    def __init__(self, code):
        self.starts = [0] + [m.end() for m in re.finditer("\n", code)]

    def line(self, offset):
        return bisect.bisect_right(self.starts, offset)


# --- guards: a necessary condition of a branch, as a restriction on expressions ---------------------------------------
# A restriction is {expression: ("in", {values}) | ("notin", {values})}.  `a == K` restricts `a` to {K}; `a != K` excludes K; a
# bare condition `c` restricts the expression `c` to {1} (taken) or {0} (not taken); `&&` / `||` / `!` combine them (a
# restriction survives a disjunction only for an expression both sides restrict).  Only necessary conditions are derived, so a
# branch is dropped only when its own guards contradict each other.
def _spec_meet(a, b):
    if a[0] == "in" and b[0] == "in":
        return ("in", a[1] & b[1])
    if a[0] == "in":
        return ("in", a[1] - b[1])
    if b[0] == "in":
        return ("in", b[1] - a[1])
    return ("notin", a[1] | b[1])


def _spec_join(a, b):
    if a[0] == "in" and b[0] == "in":
        return ("in", a[1] | b[1])
    if a[0] == "in":
        return ("notin", b[1] - a[1])
    if b[0] == "in":
        return ("notin", a[1] - b[1])
    return ("notin", a[1] & b[1])


def _map_meet(a, b):
    out = dict(a)
    for key, spec in b.items():
        out[key] = _spec_meet(out[key], spec) if key in out else spec
    return out


def _map_join(a, b):
    out = {}
    for key in a:
        if key in b:
            spec = _spec_join(a[key], b[key])
            if not (spec[0] == "notin" and not spec[1]):
                out[key] = spec
    return out


_COND_TREES = {}


def _top_split(text, op):
    """`text` split at the top-level occurrences of the operator `op` (brackets and literals respected)."""
    parts, cur, depth = [], 0, 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            i = cs._skip_literal(text, i)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith(op, i):
            before = text[i - 1] if i > 0 else ""
            after = text[i + len(op)] if i + len(op) < n else ""
            if op in ("==", "!=") and (before in "<>!=" or after == "=") and not (op == "!=" and before == ""):
                i += 1
                continue
            if op == "!=" and after == "=":
                i += 1
                continue
            if op in ("||", "&&") and (after == op[0] or before == op[0]):
                i += 1
                continue
            parts.append(text[cur:i])
            cur = i + len(op)
            i += len(op)
            continue
        i += 1
    parts.append(text[cur:])
    return parts


def _cond_tree(text):
    t = text.strip()
    cached = _COND_TREES.get(t)
    if cached is not None:
        return cached
    inner = t
    while inner.startswith("(") and inner.endswith(")") and _close_of(inner, 0) == len(inner) - 1:
        inner = inner[1:-1].strip()
    tree = None
    for op, kind in (("||", "or"), ("&&", "and")):
        parts = _top_split(inner, op)
        if len(parts) > 1:
            tree = (kind, [_cond_tree(p) for p in parts])
            break
    if tree is None:
        if inner.startswith("!") and not inner.startswith("!="):
            tree = ("not", _cond_tree(inner[1:]))
        else:
            for op in ("==", "!="):
                parts = _top_split(inner, op)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    tree = ("cmp", op, parts[0].strip(), parts[1].strip())
                    break
    if tree is None:
        tree = ("atom", inner)
    _COND_TREES[t] = tree
    return tree


def _cond_map(tree, local_defs, enums, positive, depth=0):
    """The restriction a branch guarded by `tree` (taken when `positive`, else not taken) puts on expressions; `local_defs`
    maps a local name to the text of its definition (a bare local is replaced by it)."""
    kind = tree[0]
    if kind == "not":
        return _cond_map(tree[1], local_defs, enums, not positive, depth)
    if kind == "atom":
        text = tree[1]
        if depth < 6 and re.fullmatch(r"[A-Za-z_]\w*", text) and local_defs.get(text):
            return _cond_map(_cond_tree(local_defs[text]), local_defs, enums, positive, depth + 1)
        key = _norm_expr(text)
        return {key: ("in", frozenset((1 if positive else 0,)))} if key else {}
    if kind == "cmp":
        _k, op, lhs, rhs = tree
        eq = (op == "==") == positive
        right, left = _const_or_symbol(rhs, enums), _const_or_symbol(lhs, enums)
        if right is not None:
            expr, value = _norm_expr(lhs), right
        elif left is not None:
            expr, value = _norm_expr(rhs), left
        else:
            return {_norm_expr(lhs + op + rhs): ("in", frozenset((1 if positive else 0,)))}
        if not expr:
            return {}
        return {expr: ("in", frozenset((value,))) if eq else ("notin", frozenset((value,)))}
    maps = [_cond_map(t, local_defs, enums, positive, depth) for t in tree[1]]
    conjunction = (kind == "and") == positive
    out = maps[0]
    for m in maps[1:]:
        out = _map_meet(out, m) if conjunction else _map_join(out, m)
    return out


def _cond_keys(tree, defs, enums, depth=0):
    """Every expression key a guard `tree` can put a restriction on (a superset of what _cond_map returns for any state): the
    keys of the atoms and comparisons, and, through `defs` ({local name: [definition texts]}, every definition the function
    gives it), the keys of the definition of a bare local."""
    kind = tree[0]
    if kind == "not":
        return _cond_keys(tree[1], defs, enums, depth)
    if kind == "atom":
        text = tree[1]
        keys = set()
        key = _norm_expr(text)
        if key:
            keys.add(key)
        if depth < 6 and re.fullmatch(r"[A-Za-z_]\w*", text):
            for definition in defs.get(text, ()):
                keys |= _cond_keys(_cond_tree(definition), defs, enums, depth + 1)
        return keys
    if kind == "cmp":
        _k, op, lhs, rhs = tree
        keys = set()
        for text in (lhs, rhs, lhs + op + rhs):
            key = _norm_expr(text)
            if key:
                keys.add(key)
        return keys
    keys = set()
    for t in tree[1]:
        keys |= _cond_keys(t, defs, enums, depth)
    return keys


def _restrict_meet(restrict, delta):
    """The restriction `restrict` strengthened by `delta`, or None when some expression is left with no value."""
    if not delta:
        return restrict
    out = dict(restrict)
    for key, spec in delta.items():
        merged = _spec_meet(out[key], spec) if key in out else spec
        if merged[0] == "in" and not merged[1]:
            return None
        out[key] = merged
    return out


def _short(text, limit=88):
    t = " ".join(text.split())
    return t if len(t) <= limit else t[:limit - 3] + "..."


def _find_calls(text):
    """[{"name", "start", "open", "end", "args"}] of every `name(...)` call of `text` (keywords and casts excluded); `end` is one
    past the `)`; `args` are the top-level arguments."""
    masked = _mask_literals(text)
    out = []
    for m in re.finditer(r"([A-Za-z_][\w:]*)\s*\(", masked):
        name = m.group(1)
        if name in _CALL_NOT or name.split("::")[-1] in _CALL_NOT:
            continue
        try:
            close = _close_of(masked, m.end() - 1)
        except PathModelUnsupported:
            continue
        out.append({"name": name, "start": m.start(), "open": m.end() - 1, "end": close + 1,
                    "args": _split_top(text[m.end():close])})
    return out


def _unwrap_arg(arg):
    a = arg.strip()
    while True:
        if a.startswith("&") or a.startswith("*"):
            a = a[1:].strip()
            continue
        m = re.match(r"std::(?:move|ref|cref)\s*\(", a)
        if m is not None and _close_of(a, m.end() - 1) == len(a) - 1:
            a = a[m.end():-1].strip()
            continue
        return a


def _builder_kind(name):
    low = name.lower()
    if "real" in low or "double" in low:
        return "REALS"
    if "text" in low or "string" in low:
        return "TEXT"
    if "int" in low:
        return "INTEGERS"
    return None


def _value_descriptor(arg, enums, consts):
    """The value a pushed attribute states as a tuple of element descriptors -- ("c", int) a constant, ("s", text) a string,
    ("e", expression) an expression a guard may restrict, ("?",) one that does not fold -- or None when its length is not
    known (a vector built at run time)."""
    t = arg.strip()
    if t.startswith("{") and t.endswith("}") and _close_of(t, 0) == len(t) - 1:
        out = []
        for element in _split_top(t[1:-1]):
            e = _strip_casts(element)
            literal = _STRING_LITERAL.fullmatch(e)
            value = _const_value(e, enums)
            if value is not None:
                out.append(("c", value))
            elif literal is not None:
                out.append(("s", literal.group(1)))
            elif e in consts:
                out.append(("s", consts[e]))
            elif _SIMPLE_EXPR.fullmatch(e):
                out.append(("e", _norm_expr(e)))
            else:
                out.append(("?",))
        return tuple(out)
    literal = _STRING_LITERAL.fullmatch(t)
    if literal is not None:
        return (("s", literal.group(1)),)
    if t in consts:
        return (("s", consts[t]),)
    return None


# --- function index ---------------------------------------------------------------------------------------------------
_FN_HEAD = re.compile(r"(?s)^(?P<pre>.*?)(?P<name>~?[A-Za-z_][\w:]*)\s*\(")


def _function_index(sources):
    """[{"rel", "name", "line", "params", "ret", "open", "close", "code", "lines", "boolReturn", "takesMappings"}] of every
    function definition (a body directly in a namespace, class or at file scope) of `sources`; each parameter is {"text",
    "name", "region": "mutable" | "readonly" | None} (a DispatchProgramMetadata taken by non-const reference / otherwise)."""
    funcs = []
    for rel in sorted(sources):
        code = cs.strip_comments(sources[rel])
        lines = _Lines(code)
        for block in _cpp_blocks(code):
            if block["kind"] != "function":
                continue
            parent = block["parent"]
            if parent is not None and parent["kind"] != "scope":
                continue
            m = _FN_HEAD.match(block["head"])
            if m is None:
                continue
            head = block["head"]
            try:
                close_paren = _close_of(head, m.end() - 1)
            except PathModelUnsupported:
                continue
            params = []
            for text in _split_params(head[m.end():close_paren]):
                words = re.findall(r"[A-Za-z_]\w*", re.sub(r"=.*$", "", text))
                name = words[-1] if len(words) >= 2 and words[-1] not in ("const", "volatile") else None
                region = None
                if "DispatchProgramMetadata" in text:
                    region = "mutable" if "&" in text and not text.lstrip().startswith("const") else "readonly"
                params.append({"text": text, "name": name, "region": region})
            funcs.append({"rel": rel, "name": m.group("name"), "line": lines.line(block["open"]), "params": params,
                          "ret": m.group("pre").strip(), "open": block["open"], "close": block["close"], "code": code,
                          "lines": lines, "boolReturn": m.group("pre").split()[-1:] == ["bool"],
                          "takesMappings": any("ProgramApiMapping" in p["text"] for p in params)})
    return funcs


def _region_vars(fn):
    """The names of the DispatchProgramMetadata objects `fn` assigns a semantic to: a parameter or a local of that type, or
    (type not stated in the function) a variable called `result` / `region`."""
    body = fn["code"][fn["open"]:fn["close"]]
    typed = [p["name"] for p in fn["params"] if p["region"] and p["name"]]
    typed += re.findall(r"\bDispatchProgramMetadata\s*&?\s*([A-Za-z_]\w*)\s*(?=[;=({])", body)
    other = set(re.findall(r"\b(?:ProgramApiMapping|[A-Z]\w*Mapping)\s*&?\s*([A-Za-z_]\w*)\s*(?=[;=({])", body))
    out = []
    for var in typed + [v for v in ("result", "region") if v not in other]:
        if var not in out and re.search(r"\b%s\s*\.\s*semantic\s*=(?!=)" % re.escape(var), body):
            out.append(var)
    return out


# --- statements -------------------------------------------------------------------------------------------------------
class _StmtReader(object):
    """The statement tree of a comment-free C++ function body.  Nodes are tuples, the second element the start offset:
    ("block", i, [nodes]); ("if", i, cond, cond_offset, then, else); ("loop", i, kind, head, body); ("switch", i, expr,
    [([label nodes], [nodes])]); ("return", i, expr, expr_offset); ("break", i); ("continue", i); ("throw", i);
    ("try", i, body, [catch bodies]); ("label", i, "case" | "default", text); ("simple", i, text)."""

    def __init__(self, code):
        self.code = code

    def ws(self, i, hi):
        code = self.code
        while i < hi:
            ch = code[i]
            if ch in " \t\r\n":
                i += 1
            elif ch == "#":
                while True:
                    nl = code.find("\n", i, hi)
                    if nl < 0:
                        return hi
                    continued = code[nl - 1] == "\\"
                    i = nl + 1
                    if not continued:
                        break
            else:
                break
        return i

    def seq(self, i, hi):
        out = []
        i = self.ws(i, hi)
        while i < hi:
            node, i = self.stmt(i, hi)
            if node is not None:
                out.append(node)
            i = self.ws(i, hi)
        return out

    def simple_end(self, i, hi):
        code = self.code
        depth = 0
        j = i
        while j < hi:
            ch = code[j]
            if ch == '"' or ch == "'":
                j = cs._skip_literal(code, j)
                continue
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth < 0:
                    return j
            elif ch == ";" and depth == 0:
                return j
            j += 1
        return hi

    def label_end(self, i, hi):
        code = self.code
        depth = 0
        j = i
        while j < hi:
            ch = code[j]
            if ch == '"' or ch == "'":
                j = cs._skip_literal(code, j)
                continue
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                if code.startswith("::", j):
                    j += 2
                    continue
                return j
            j += 1
        raise PathModelUnsupported("a case label has no colon")

    def paren(self, i, hi, what):
        j = self.ws(i, hi)
        if j >= hi or self.code[j] != "(":
            raise PathModelUnsupported("`%s` is not followed by a parenthesis" % what)
        return j, _close_of(self.code, j, hi)

    def stmt(self, i, hi):
        code = self.code
        ch = code[i]
        if ch == "{":
            close = _close_of(code, i, hi)
            return ("block", i, self.seq(i + 1, close)), close + 1
        if ch == ";":
            return None, i + 1
        m = _IDENT_AT.match(code, i)
        word = m.group(0) if m else ""
        if word == "if":
            j = self.ws(m.end(), hi)
            if code.startswith("constexpr", j):
                j = self.ws(j + 9, hi)
            open_idx, close = self.paren(j, hi, "if")
            then, k = self.stmt(self.ws(close + 1, hi), hi)
            other = None
            k2 = self.ws(k, hi)
            if code.startswith("else", k2) and not (k2 + 4 < len(code) and (code[k2 + 4].isalnum() or code[k2 + 4] == "_")):
                other, k = self.stmt(self.ws(k2 + 4, hi), hi)
            return ("if", i, code[open_idx + 1:close], open_idx + 1, then, other), k
        if word in ("for", "while"):
            open_idx, close = self.paren(m.end(), hi, word)
            body, k = self.stmt(self.ws(close + 1, hi), hi)
            return ("loop", i, word, code[open_idx + 1:close], body), k
        if word == "do":
            body, k = self.stmt(self.ws(m.end(), hi), hi)
            k = self.ws(k, hi)
            if not code.startswith("while", k):
                raise PathModelUnsupported("`do` without `while`")
            open_idx, close = self.paren(k + 5, hi, "while")
            end = self.simple_end(close + 1, hi)
            return ("loop", i, "do", code[open_idx + 1:close], body), end + 1
        if word == "switch":
            open_idx, close = self.paren(m.end(), hi, "switch")
            k = self.ws(close + 1, hi)
            if k >= hi or code[k] != "{":
                raise PathModelUnsupported("`switch` without a block")
            end = _close_of(code, k, hi)
            sections, current = [], None
            for node in self.seq(k + 1, end):
                if node[0] == "label":
                    if current is None or current[1]:
                        current = ([], [])
                        sections.append(current)
                    current[0].append(node)
                elif current is not None:
                    current[1].append(node)
            return ("switch", i, code[open_idx + 1:close], [(labels, body) for labels, body in sections]), end + 1
        if word == "return":
            end = self.simple_end(m.end(), hi)
            return ("return", i, code[m.end():end], m.end()), end + 1
        if word in ("break", "continue"):
            return (word, i), self.simple_end(m.end(), hi) + 1
        if word == "goto":
            raise PathModelUnsupported("goto")
        if word == "throw":
            return ("throw", i), self.simple_end(m.end(), hi) + 1
        if word == "try":
            body, k = self.stmt(self.ws(m.end(), hi), hi)
            catches = []
            k2 = self.ws(k, hi)
            while code.startswith("catch", k2):
                open_idx, close = self.paren(k2 + 5, hi, "catch")
                handler, k = self.stmt(self.ws(close + 1, hi), hi)
                catches.append(handler)
                k2 = self.ws(k, hi)
            return ("try", i, body, catches), k
        if word in ("case", "default"):
            colon = self.label_end(m.end(), hi)
            return ("label", i, word, code[m.end():colon].strip()), colon + 1
        if word in ("else", "catch"):
            raise PathModelUnsupported("a stray `%s`" % word)
        end = self.simple_end(i, hi)
        return ("simple", i, code[i:end]), end + 1


def _ternary_split(text):
    """(condition, then, else) of a top-level `c ? a : b`, or None."""
    masked = _mask_literals(text)
    depth, q = 0, None
    nested = 0
    for i, ch in enumerate(masked):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and ch == "?":
            if q is None:
                q = i
            else:
                nested += 1
        elif depth == 0 and ch == ":" and q is not None:
            if masked.startswith("::", i) or (i > 0 and masked[i - 1] == ":"):
                continue
            if nested:
                nested -= 1
                continue
            return text[:q].strip(), text[q + 1:i].strip(), text[i + 1:].strip()
    return None


_KEY_PIECE = re.compile(r"(?:std::string\s*\(\s*)?(\"(?:[^\"\\]|\\.)*\")\s*\)?")


def _key_pattern(text):
    """`VIEW/*/1` for `std::string("VIEW/") + name + "/1"`: the region keys a describer builds from literal pieces and run-time
    pieces, as one pattern (`*` for a run of run-time pieces); None when `text` is not a concatenation with a literal piece."""
    pieces = _top_split(text, "+")
    if len(pieces) < 2:
        return None
    out, literal = [], False
    for piece in pieces:
        m = _KEY_PIECE.fullmatch(_strip_casts(piece))
        if m is not None:
            out.append(_STRING_LITERAL.fullmatch(m.group(1)).group(1))
            literal = True
        else:
            out.append("*")
    key = re.sub(r"\*+", "*", "".join(out))
    return key if literal and "*" in key else None


def _describer_entry(describers, semantic):
    """The describer entry of the region key `semantic`: its own, else that of the key family (`VIEW/*/1`) it belongs to."""
    entry = describers.get(semantic)
    if entry is not None:
        return entry
    for key, found in describers.items():
        if "*" in key:
            head, _star, tail = key.partition("*")
            if len(semantic) >= len(head) + len(tail) and semantic.startswith(head) and semantic.endswith(tail):
                return found
    return None


def _ternary_conds(text):
    """The condition of every (nested) `c ? a : b` of `text`, outermost first."""
    split = _ternary_split(text)
    if split is None:
        return []
    return [split[0]] + _ternary_conds(split[1]) + _ternary_conds(split[2])


def _value_keys(s):
    """The expression keys the values pushed on state `s` refer to (an ("e", expression) element of a pushed value)."""
    keys = set()
    for value in s["values"].values():
        for element in value or ():
            if element[0] == "e":
                keys.add(element[1])
    return keys


def _declaration_of(s):
    """(name, definition text) when the statement `s` (whitespace-normalized) declares a local with an initializer
    (`<type words> name = rhs`), else None.  A compound assignment is not a declaration."""
    eq = _top_assign(s)
    if eq < 0 or (eq > 0 and s[eq - 1] in "+-*/%|&^<>"):
        return None
    lhs = re.sub(r"<[^<>]*(?:<[^<>]*>[^<>]*)*>", "", s[:eq])
    words = lhs.replace("&", " ").replace("*", " ").split()
    if len(words) >= 2 and all(re.fullmatch(r"[A-Za-z_][\w:]*", w) for w in words):
        return words[-1], s[eq + 1:].strip()
    return None


def _top_assign(text):
    """Offset of the top-level assignment operator `=` of `text` (not `==`, `<=`, `>=`, `!=`, not inside brackets), or -1."""
    masked = _mask_literals(text)
    depth = 0
    for i, ch in enumerate(masked):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0:
            nxt = masked[i + 1] if i + 1 < len(masked) else ""
            prev = masked[i - 1] if i > 0 else ""
            if nxt == "=" or prev in "=!":
                continue
            if prev in "<>" and not (i >= 2 and masked[i - 2] == prev):
                continue
            return i
    return -1


def _lambda_pusher(body, var, params):
    """(index of the lambda parameter every attribute push of `body` names, None) | (None, reason): a lambda whose only change to
    the region is `<region>.attributes.push_back(<builder>(<parameter>, ...))` states the name its caller passes."""
    pre = re.escape(var)
    if re.search(r"\b%s\s*\.\s*attributes\s*(?:=(?!=)|\+=)|\b%s\s*\.\s*semantic\s*(?:=(?!=)|\.\s*\w+\s*\()" % (pre, pre), body):
        return None, "the lambda assigns the region as a whole"
    index = None
    for m in re.finditer(r"\b%s\s*\.\s*attributes\s*\.\s*(\w+)\s*\(" % pre, body):
        if m.group(1) not in ("push_back", "emplace_back"):
            return None, "the lambda changes the attributes by %s" % m.group(1)
        close = _close_of(body, m.end() - 1)
        calls = _find_calls(body[m.end():close])
        if not calls or calls[0]["start"] != 0 or not calls[0]["args"] or calls[0]["args"][0].strip() not in params:
            return None, "the lambda pushes under a name that is not one of its parameters"
        found = params.index(calls[0]["args"][0].strip())
        if index is not None and index != found:
            return None, "the lambda pushes under two different parameters"
        index = found
    return index, None


def _new_state():
    return {"sem": None, "names": {}, "values": {}, "kinds": {}, "opaque": (), "restrict": {}, "locals": {}, "guards": ()}


def _copy_state(s):
    t = dict(s)
    t["names"] = dict(s["names"])
    t["values"] = dict(s["values"])
    t["kinds"] = dict(s["kinds"])
    t["restrict"] = dict(s["restrict"])
    t["locals"] = dict(s["locals"])
    return t


def _state_sig(s):
    sem = s["sem"]
    return (None if sem is None else sem[:2], tuple(sorted(s["names"])), tuple(sorted(s["values"].items())),
            tuple(sorted(s["kinds"].items())), s["opaque"],
            tuple(sorted((k, v[0], tuple(sorted(v[1], key=str))) for k, v in s["restrict"].items())),
            tuple(sorted(s["locals"].items())))


def _root_of(expr):
    m = _IDENT_AT.match(expr.strip().lstrip("*&("))
    return m.group(0) if m else None


def _drop_root(s, root):
    """`s` with every restriction on an expression rooted at `root` removed (the variable was rebound or assigned)."""
    if root is None:
        return s
    keys = [k for k in s["restrict"] if re.match(r"\W*%s\b" % re.escape(root), k)]
    if not keys:
        return s
    t = dict(s)
    t["restrict"] = dict((k, v) for k, v in s["restrict"].items() if k not in keys)
    return t


class _Out(object):
    __slots__ = ("next", "brk", "cont")

    def __init__(self, nxt=None, brk=None, cont=None):
        self.next = nxt if nxt is not None else []
        self.brk = brk if brk is not None else []
        self.cont = cont if cont is not None else []


class _PathRun(object):
    """One symbolic run of one function for one region variable: every distinct state in which the region is observed."""

    def __init__(self, engine, fn, var, mode="region"):
        self.engine, self.fn, self.var, self.mode = engine, fn, var, mode
        self.enums, self.consts, self.arrays = engine.enums, engine.consts, engine.arrays
        self.rel, self.code, self.lines = fn["rel"], fn["code"], fn["lines"]
        self.paths = {}
        self.notes = []
        self.dirty = False
        self.scopes = []
        self.pushers = {}
        self.at_offset = fn["open"]
        self.future = []  # per statement being run: the offset where the statement that follows it starts
        self.use = {}
        self.loops = []  # the loops (kind, head) the statement being read is inside, outermost first
        pre = re.escape(var)
        self.re_decl = re.compile(r"^(?:const\s+)?DispatchProgramMetadata\s*(&?)\s*%s\b\s*(.*)$" % pre)
        self.re_sem = re.compile(r"^%s\s*\.\s*semantic\s*=(?!=)\s*(.*)$" % pre)
        self.re_clear = re.compile(r"^%s\s*\.\s*semantic\s*\.\s*(?:clear|erase)\s*\(\s*\)$" % pre)
        self.re_attr_assign = re.compile(r"^%s\s*\.\s*attributes\s*(=(?!=)|\+=)\s*(.*)$" % pre)
        self.re_attr_call = re.compile(r"^%s\s*\.\s*attributes\s*\.\s*(\w+)\s*\(" % pre)
        self.re_mutation = re.compile(r"\b%s\s*\.\s*attributes\s*\.\s*%s\s*\(|\b%s\s*\.\s*attributes\s*(?:=(?!=)|\+=)|"
                                      r"\b%s\s*\.\s*semantic\s*(?:=(?!=)|\.\s*(?:clear|assign|swap|append|erase)\b)"
                                      % (pre, _MUTATION, pre, pre))
        if mode == "vector":
            # a function that returns the attribute vector a describer assigns (`std::vector<ProgramAttribute> f(...)`): its
            # local vector is the region, `return` observes it and has no semantic
            never = re.compile(r"(?!)")
            self.re_decl = re.compile(r"^(?:const\s+)?std::vector\s*<\s*ProgramAttribute\s*>\s*(&?)\s*%s\b\s*(.*)$" % pre)
            self.re_sem, self.re_clear = never, never
            self.re_attr_assign = re.compile(r"^%s\s*(=(?!=)|\+=)\s*(.*)$" % pre)
            self.re_attr_call = re.compile(r"^%s\s*\.\s*(\w+)\s*\(" % pre)
            self.re_mutation = re.compile(r"\b%s\s*\.\s*%s\s*\(|\b%s\s*(?:=(?!=)|\+=)" % (pre, _MUTATION, pre))

    # -- helpers
    def where(self, offset):
        return "%s:%d" % (self.rel, self.lines.line(offset))

    def guard_uses(self, nodes):
        """{expression key: the greatest offset of a guard of the function that can restrict it}: a restriction on a key that no
        guard at or after the current statement can read is dead (see prune)."""
        defs, guards = {}, []

        def walk(node):
            if node is None:
                return
            kind = node[0]
            if kind == "block":
                for n in node[2]:
                    walk(n)
            elif kind == "if":
                guards.append((node[3], node[2]))
                walk(node[4])
                walk(node[5])
            elif kind == "loop":
                walk(node[4])
            elif kind == "switch":
                guards.append((node[1], None, _norm_expr(node[2])))
                for _labels, body in node[3]:
                    for n in body:
                        walk(n)
            elif kind == "try":
                walk(node[2])
                for handler in node[3]:
                    walk(handler)
            elif kind == "simple":
                text = " ".join(node[2].split())
                declared = _declaration_of(text)
                if declared is not None:
                    defs.setdefault(declared[0], []).append(declared[1])
                m = self.re_sem.match(text)
                if m is not None:
                    for cond in _ternary_conds(m.group(1).strip()):
                        guards.append((node[1], cond))

        for n in nodes:
            walk(n)
        use = {}
        for guard in guards:
            if len(guard) == 3:
                keys = {guard[2]} if guard[2] else set()
            else:
                keys = _cond_keys(_cond_tree(" ".join(guard[1].split())), defs, self.enums)
            for key in keys:
                use[key] = max(use.get(key, -1), guard[0])
        return use

    def prune(self, s, at):
        """`s` without the restrictions no guard at or after offset `at` can read (and no pushed value refers to): they cannot
        change what any later statement does, so two states that differ only in them are one state."""
        restrict = s["restrict"]
        if not restrict or not R1_PRUNE_DEAD_RESTRICTIONS:
            return s
        needed = _value_keys(s)
        dead = [k for k in restrict if self.use.get(k, -1) < at and k not in needed]
        if not dead:
            return s
        t = dict(s)
        t["restrict"] = dict((k, v) for k, v in restrict.items() if k not in dead)
        return t

    def merge(self, states, at=None):
        """The distinct states of `states`.  `at` is the offset of the next statement to run: the restrictions nothing from there
        on can read are dropped first (without it, independent guards multiply the states)."""
        if at is not None:
            states = [self.prune(s, at) for s in states]
        seen, out = set(), []
        for s in states:
            sig = _state_sig(s)
            if sig not in seen:
                seen.add(sig)
                out.append(s)
        if len(out) > R1_PATH_BUDGET:
            # which part of the state multiplies: the number of distinct values of each part of it
            parts = [("names", lambda s: tuple(sorted(s["names"]))), ("values", lambda s: tuple(sorted(s["values"].items()))),
                     ("restrictions", lambda s: tuple(sorted((k, v[0], tuple(sorted(v[1], key=str)))
                                                             for k, v in s["restrict"].items()))),
                     ("locals", lambda s: tuple(sorted(s["locals"].items()))), ("opaque", lambda s: s["opaque"])]
            raise PathModelUnsupported("more than %d distinct states at %s (distinct %s)" % (
                R1_PATH_BUDGET, self.where(self.at_offset), ", ".join("%s %d" % (n, len(set(f(s) for s in out)))
                                                                     for n, f in parts)))
        return out

    def refine(self, s, delta, text, where, negated):
        restrict = _restrict_meet(s["restrict"], delta)
        if restrict is None:
            return None
        t = _copy_state(s)
        t["restrict"] = restrict
        t["guards"] = s["guards"] + ((_short(text), where, negated),)
        return t

    def with_opaque(self, s, where, why, family=None):
        t = _copy_state(s)
        entry = (where, why, family)
        if entry not in t["opaque"]:
            t["opaque"] = t["opaque"] + (entry,)
        return t

    def observe(self, s, where):
        sem = s["sem"]
        if sem is None:
            if s["names"] or s["opaque"]:
                self.dirty = True  # a decline that leaves attributes on the region: the caller that goes on carries them
            return
        if sem[0] == "dyn":
            return
        if sem[0] == "callee":
            extra = sorted(n for n in s["names"] if not _auto_name(n))
            if extra or s["opaque"]:
                self.notes.append({"callee": sem[1], "names": extra, "where": where,
                                   "opaque": [list(o) for o in s["opaque"]]})
            return
        # a path is its key, the names it states (with their values and kinds), what it cannot follow, and the restrictions on the
        # expressions its values name: no other restriction can tell two observations of the region apart
        needed = _value_keys(s)
        restrict = dict((k, v) for k, v in s["restrict"].items() if k in needed)
        for key in sem[1]:
            sig = (key, tuple(sorted(s["names"])), tuple(sorted(s["values"].items())), tuple(sorted(s["kinds"].items())),
                   s["opaque"], tuple(sorted((k, v[0], tuple(sorted(v[1], key=str))) for k, v in restrict.items())))
            if sig in self.paths:
                continue
            self.paths[sig] = {
                "key": key, "where": where, "semanticAt": "%s:%d" % (self.rel, sem[2]),
                "names": dict(s["names"]),
                "values": dict((n, [list(d) for d in v] if v is not None else None) for n, v in s["values"].items()),
                "kinds": dict(s["kinds"]),
                "restrict": dict((k, [v[0], sorted(v[1], key=str)]) for k, v in restrict.items()),
                "opaque": [{"where": w, "why": why, "family": fam} for w, why, fam in s["opaque"]],
                "guards": [{"text": t, "where": w, "negated": neg} for t, w, neg in s["guards"]]}

    # -- hand-offs of the region to other functions
    def take_calls(self, text, base, states):
        """(text with every hand-off call replaced by a token, states after them).  A producer that takes the region by
        reference becomes `("callee", name)`: the region is then the callee's own, whose paths are read in its own right; a
        read-only consumer observes the region at the call; any other callee may state attributes the reader cannot see."""
        chosen = []
        for c in _find_calls(text):
            index = next((n for n, a in enumerate(c["args"]) if _unwrap_arg(a) == self.var), None)
            if index is None:
                continue
            if chosen and c["start"] < chosen[-1][0]["end"]:
                continue
            chosen.append((c, index))
        for c, index in chosen:
            if c["name"] in self.pushers:
                continue  # a lambda that states a name: handled as a statement
            token = "__call_%d__" % (base + c["start"])
            where = self.where(base + c["start"])
            kind, callee = self.engine.callee_info(c["name"], index)
            if kind == "readonly":
                for s in states:
                    self.observe(s, where)
            elif kind == "producer":
                dirty = self.engine.declines_dirty(callee)
                nxt = []
                for s in states:
                    ok = _copy_state(s)
                    ok["sem"] = ("callee", callee["name"], self.lines.line(base + c["start"]))
                    ok["restrict"][token] = ("in", frozenset((1,)))
                    nxt.append(ok)
                    if callee["boolReturn"]:
                        no = _copy_state(s)
                        no["restrict"][token] = ("in", frozenset((0,)))
                        if dirty:
                            no = self.with_opaque(no, where, "the region was handed to %s, whose declined calls leave "
                                                  "attributes on it" % callee["name"])
                        nxt.append(no)
                states = nxt
            else:
                states = [self.with_opaque(s, where, "the region is handed to %s, which may state attributes" % c["name"])
                          for s in states]
        for c, _index in reversed(chosen):
            if c["name"] in self.pushers:
                continue
            text = text[:c["start"]] + "__call_%d__" % (base + c["start"]) + text[c["end"]:]
        return text, self.merge(states)

    # -- the tree
    def go(self):
        fn = self.fn
        nodes = _StmtReader(self.code).seq(fn["open"] + 1, fn["close"])
        self.use = self.guard_uses(nodes)
        out = self.x_seq(nodes, [_new_state()])
        for s in out.next:
            self.observe(s, self.where(fn["close"]))
        return {"paths": list(self.paths.values()), "failed": None, "declineDirty": self.dirty, "notes": self.notes}

    def x_seq(self, nodes, states):
        cur = self.merge(states)
        brk, cont = [], []
        outer = self.future[-1] if self.future else self.fn["close"]
        for index, node in enumerate(nodes):
            if not cur:
                break
            following = nodes[index + 1][1] if index + 1 < len(nodes) else outer
            self.future.append(following)
            try:
                out = self.x_node(node, cur)
            finally:
                self.future.pop()
            cur = self.merge(out.next, following)
            brk += out.brk
            cont += out.cont
        return _Out(cur, self.merge(brk), self.merge(cont))

    def x_node(self, node, states):
        if node is None:
            return _Out(list(states))
        if len(node) > 1 and isinstance(node[1], int):
            self.at_offset = node[1]
        return getattr(self, "x_" + node[0])(node, states)

    def x_scoped(self, nodes, states):
        self.scopes.append({"declared": set(), "region": False})
        try:
            out = self.x_seq(nodes, states)
        finally:
            scope = self.scopes.pop()
        if not scope["declared"] and not scope["region"]:
            return out

        def leave(s):
            # the block's locals end with it (an outer local it shadowed is read as an unresolved name afterwards); a region
            # declared in it is dead
            t = _copy_state(s)
            for name in scope["declared"]:
                t["locals"].pop(name, None)
            if scope["region"]:
                t.update(sem=None, names={}, values={}, kinds={}, opaque=())
            return t

        return _Out([leave(s) for s in out.next], [leave(s) for s in out.brk], [leave(s) for s in out.cont])

    def x_block(self, node, states):
        return self.x_scoped(node[2], states)

    def x_label(self, node, states):
        raise PathModelUnsupported("a case label outside a switch")

    def x_if(self, node, states):
        _k, start, cond, cond_off, then, other = node
        text, states = self.take_calls(cond, cond_off, states)
        tree = _cond_tree(" ".join(text.split()))
        where = self.where(start)
        yes, no = [], []
        for s in states:
            a = self.refine(s, _cond_map(tree, s["locals"], self.enums, True), cond, where, False)
            if a is not None:
                yes.append(a)
            b = self.refine(s, _cond_map(tree, s["locals"], self.enums, False), cond, where, True)
            if b is not None:
                no.append(b)
        out_yes = self.x_node(then, self.merge(yes)) if then is not None else _Out(self.merge(yes))
        out_no = self.x_node(other, self.merge(no)) if other is not None else _Out(self.merge(no))
        return _Out(out_yes.next + out_no.next, out_yes.brk + out_no.brk, out_yes.cont + out_no.cont)

    def counted_loop(self, kind, head):
        """(variable, count) of `for (T v = 0; v < N; ++v)` with a constant N of at most 32: the loop runs once per value."""
        if kind != "for":
            return None
        m = re.fullmatch(r"\s*(?:(?:const\s+)?[A-Za-z_][\w:]*\s+)?([A-Za-z_]\w*)\s*=\s*0\s*;\s*\1\s*<\s*([^;]+?)\s*;\s*"
                         r"(?:\+\+\s*\1|\1\s*\+\+|\1\s*\+=\s*1)\s*", " ".join(head.split()))
        if m is None:
            return None
        count = _const_value(m.group(2), self.enums)
        return (m.group(1), count) if count is not None and 0 < count <= 32 else None

    def x_counted_loop(self, body, states, var, count):
        """The body run once for each of the values 0 .. count-1 of `var` (a `break` leaves the loop, a `continue` goes on)."""
        after, cur = [], list(states)
        for i in range(count):
            entering = []
            for s in cur:
                t = _copy_state(_drop_root(s, var))
                t["locals"][var] = str(i)
                entering.append(t)
            run = self.x_node(body, entering)
            after += run.brk
            cur = self.merge(run.next + run.cont)
            if not cur:
                break
        after += cur
        done = []
        for s in after:
            t = _copy_state(_drop_root(s, var))
            t["locals"].pop(var, None)
            done.append(t)
        return _Out(self.merge(done))

    def appends_vector(self, kind, head, body):
        """The call text `F(...)` of `for (auto& x : F(...)) <region>.attributes.push_back(std::move(x));` -- every attribute F
        returns is pushed -- or None."""
        if kind != "for":
            return None
        m = re.fullmatch(r"(?:const\s+)?auto\s*&{0,2}\s*([A-Za-z_]\w*)\s*:\s*(.+)", " ".join(head.split()), re.S)
        if m is None:
            return None
        node = body
        while node is not None and node[0] == "block" and len(node[2]) == 1:
            node = node[2][0]
        if node is None or node[0] != "simple":
            return None
        text = " ".join(node[2].split())
        a = self.re_attr_call.match(text)
        if a is None or a.group(1) not in ("push_back", "emplace_back"):
            return None
        close = _close_of(text, a.end() - 1)
        pushed = re.sub(r"\s+", "", text[a.end():close])
        if close != len(text) - 1 or pushed not in (m.group(1), "std::move(%s)" % m.group(1)):
            return None
        return m.group(2).strip()

    def x_loop(self, node, states):
        _k, start, kind, head, body = node
        call = self.appends_vector(kind, head, body)
        if call is not None:
            got = self.vector_call(states, call, self.where(start), False)
            if got is not None:
                return _Out(self.merge(got))
        counted = self.counted_loop(kind, head)
        if counted is not None:
            return self.x_counted_loop(body, states, counted[0], counted[1])
        names = set(re.findall(r"(?:^|[(;,\s&*])([A-Za-z_]\w*)\s*(?:=|:(?!:))", head)) if kind == "for" else set()
        entering = []
        for s in states:
            t = s
            for name in names:
                t = _drop_root(t, name)
                if name in t["locals"]:
                    t = _copy_state(t)
                    t["locals"].pop(name, None)
            entering.append(t)
        self.loops.append((kind, head))
        try:
            run = self.x_node(body, entering)
        finally:
            self.loops.pop()
        after = (run.next + run.brk + run.cont) if kind == "do" else (list(states) + run.next + run.brk + run.cont)
        return _Out(self.merge(after))

    def x_switch(self, node, states):
        _k, start, expr, sections = node
        key = _norm_expr(expr)
        labels_of, has_default, all_known = [], [], True
        for labels, _body in sections:
            values, default = [], False
            for label in labels:
                if label[2] == "default":
                    default = True
                    continue
                value = _const_or_symbol(label[3], self.enums)
                if value is None:
                    all_known = False
                values.append(value)
            labels_of.append(values)
            has_default.append(default)
        known = frozenset(v for values in labels_of for v in values if v is not None)
        after, carry, cont = [], [], []
        for index, (labels, body) in enumerate(sections):
            values, default = labels_of[index], has_default[index]
            if default and not values and all_known and known:
                delta = {key: ("notin", known)}
            elif not default and values and all(v is not None for v in values):
                delta = {key: ("in", frozenset(values))}
            else:
                delta = {}
            entering = list(carry)
            for s in states:
                t = self.refine(s, delta, "case " + ", ".join(l[3] or "default" for l in labels),
                                self.where(labels[0][1]), False) if delta else s
                if t is not None:
                    entering.append(t)
            # a section that does not end the switch falls into the next one: what follows its last statement starts there
            following = sections[index + 1][0][0][1] if index + 1 < len(sections) else None
            self.future.append(following if following is not None else (self.future[-1] if self.future else self.fn["close"]))
            try:
                out = self.x_scoped(body, self.merge(entering))
            finally:
                self.future.pop()
            carry = out.next
            after += out.brk
            cont += out.cont
        after += carry
        if not any(has_default):
            if all_known and known:
                for s in states:
                    t = self.refine(s, {key: ("notin", known)}, "no case of %s" % _short(expr), self.where(start), False)
                    if t is not None:
                        after.append(t)
            else:
                after += list(states)
        return _Out(self.merge(after), [], cont)

    def x_return(self, node, states):
        _k, start, expr, expr_off = node
        if self.mode == "vector":
            return self.x_return_vector(expr, self.where(start), states)
        _text, states = self.take_calls(expr, expr_off, states)
        where = self.where(start)
        for s in states:
            self.observe(s, where)
        return _Out()

    def x_return_vector(self, expr, where, states):
        """`return <vector>;`, `return {<attributes>};` and `return <builder>(...);` of a function that returns an attribute vector:
        the vector is observed in each state it can be returned in."""
        e = expr.strip()
        moved = re.fullmatch(r"std::move\s*\((.*)\)", e, re.S)
        e = moved.group(1).strip() if moved is not None else e
        if e == self.var:
            returned = states
        elif e.startswith("{") and e.endswith("}") and _close_of(e, 0) == len(e) - 1:
            returned = self.map_states(states, lambda t: t.update(sem=_VECTOR_SEM, names={}, values={}, kinds={}, opaque=()))
            for element in _split_top(e[1:-1]):
                if element.strip():
                    returned = self.merge(self.push_one(returned, element, where))
        else:
            returned = self.map_states(states, lambda t: t.update(sem=_VECTOR_SEM, names={}, values={}, kinds={}, opaque=()))
            called = self.vector_call(returned, e, where, True)
            returned = called if called is not None else [
                self.with_opaque(t, where, "the vector is returned from an expression the reader cannot follow") for t in returned]
        for s in returned:
            self.observe(s, where)
        return _Out()

    def vector_call(self, states, text, where, replace):
        """The states after the attribute vector `text` (a call of a builder function whose paths are known, optionally wrapped in
        std::move) is assigned (`replace`) or appended to the region's attributes; None when `text` is not such a call."""
        t = text.strip()
        moved = re.fullmatch(r"std::move\s*\((.*)\)", t, re.S)
        t = moved.group(1).strip() if moved is not None else t
        calls = _find_calls(t)
        if not calls or calls[0]["start"] != 0 or calls[0]["end"] != len(t):
            return None
        paths = self.engine.vector_paths(calls[0]["name"])
        if not paths:
            return None
        out = []
        for s in states:
            for path in paths:
                u = _copy_state(s)
                if replace:
                    u.update(names={}, values={}, kinds={}, opaque=())
                for name, at in path["names"].items():
                    if name in u["names"]:
                        u["values"][name] = None
                        continue
                    u["names"][name] = at
                    value = path["values"].get(name)
                    # an expression in the builder is not one of the caller's: its value is not known here
                    u["values"][name] = None if value is None else tuple(
                        ("?",) if el[0] == "e" else tuple(el) for el in value)
                    u["kinds"][name] = path["kinds"].get(name)
                for o in path["opaque"]:
                    entry = (o["where"], o["why"], o["family"])
                    if entry not in u["opaque"]:
                        u["opaque"] = u["opaque"] + (entry,)
                out.append(u)
        return self.merge(out)

    def x_throw(self, node, states):
        return _Out()

    def x_break(self, node, states):
        return _Out([], list(states), [])

    def x_continue(self, node, states):
        return _Out([], [], list(states))

    def x_try(self, node, states):
        _k, start, body, catches = node
        out = self.x_node(body, states)
        nxt, brk, cont = list(out.next), list(out.brk), list(out.cont)
        for handler in catches:
            more = self.x_node(handler, states)
            nxt += more.next
            brk += more.brk
            cont += more.cont
        return _Out(nxt, brk, cont)

    # -- simple statements
    def x_simple(self, node, states):
        _k, start, text = node
        if not text.strip():
            return _Out(list(states))
        text, states = self.take_calls(text, start, states)
        s = " ".join(text.split())
        where = self.where(start)
        line = self.lines.line(start)
        m = self.re_decl.match(s)
        if m is not None:
            return _Out(self.region_decl(states, m, where))
        if self.re_clear.match(s):
            return _Out(self.map_states(states, lambda t: t.update(sem=None)))
        m = self.re_sem.match(s)
        if m is not None:
            return _Out(self.merge(self.assign_semantic(states, m.group(1), line)))
        m = self.re_attr_assign.match(s)
        if m is not None:
            return _Out(self.merge(self.assign_attributes(states, m, where)))
        m = self.re_attr_call.match(s)
        if m is not None:
            return _Out(self.merge(self.push_attribute(states, s, m, where)))
        pusher = re.match(r"^([A-Za-z_]\w*)\s*\(", s)
        if pusher is not None and pusher.group(1) in self.pushers:
            return _Out(self.merge(self.call_pusher(states, s, pusher.group(1), where)))
        lam = re.match(r"^(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)\s*(?:->\s*[\w:<>]+\s*)?\{(.*)\}$", s)
        if lam is not None:
            params = [p.split()[-1].lstrip("&*") for p in _split_top(lam.group(2)) if p.split()]
            index, why = _lambda_pusher(lam.group(3), self.var, params)
            if why is None and index is not None:
                self.pushers[lam.group(1)] = index
                return _Out(self.bookkeeping(states, s))
            if self.re_mutation.search(lam.group(3)):
                return _Out(self.merge([self.with_opaque(t, where, "an attribute is pushed from a lambda: %s" % why)
                                        for t in states]))
        elif self.re_mutation.search(s):
            return _Out(self.merge([self.with_opaque(t, where, "the region is changed from inside another statement (a lambda "
                                                     "or a nested expression)") for t in states]))
        return _Out(self.bookkeeping(states, s))

    def map_states(self, states, fn):
        out = []
        for s in states:
            t = _copy_state(s)
            fn(t)
            out.append(t)
        return self.merge(out)

    def region_decl(self, states, m, where=None):
        if self.scopes:
            self.scopes[-1]["region"] = True
        if self.mode == "vector":
            states = self.map_states(states, lambda t: t.update(sem=_VECTOR_SEM, names={}, values={}, kinds={}, opaque=()))
            init = self.re_attr_assign.match("%s %s" % (self.var, m.group(2).strip())) if m.group(2).strip() else None
            return self.merge(self.assign_attributes(states, init, where)) if init is not None else states
        fresh = m.group(1) == "&" or m.group(2).startswith("=")
        return self.map_states(states, lambda t: t.update(sem=("dyn",) if fresh else None, names={}, values={}, kinds={},
                                                          opaque=()))

    def assign_semantic(self, states, rhs, line):
        rhs = rhs.strip()
        split = _ternary_split(rhs)
        if split is not None:
            cond, a, b = split
            tree = _cond_tree(cond)
            yes, no = [], []
            for s in states:
                t = self.refine(s, _cond_map(tree, s["locals"], self.enums, True), cond, "%s:%d" % (self.rel, line), False)
                if t is not None:
                    yes.append(t)
                u = self.refine(s, _cond_map(tree, s["locals"], self.enums, False), cond, "%s:%d" % (self.rel, line), True)
                if u is not None:
                    no.append(u)
            return self.assign_semantic(yes, a, line) + self.assign_semantic(no, b, line)
        literals = _STRING_LITERAL.findall(rhs)
        if literals and "+" not in rhs and "std::string" not in rhs:
            sem = ("keys", tuple(dict.fromkeys(literals)), line)
        else:
            pattern = _key_pattern(rhs)  # `std::string("VIEW/") + name + "/1"`: the keys of one family, `VIEW/*/1`
            sem = ("keys", (pattern,), line) if pattern else ("dyn",)
        return self.map_states(states, lambda t: t.update(sem=sem))

    def push_name(self, arg, s):
        """("name", n) | ("auto", None) | ("family", prefix | None) of the name expression `arg` of a pushed attribute."""
        a = _strip_casts(arg)
        literal = _STRING_LITERAL.fullmatch(a)
        if literal is not None:
            return ("name", literal.group(1))
        if a in self.consts:
            return ("name", self.consts[a])
        m = re.match(r"^([A-Za-z_]\w*)\s*\[[^\[\]]*\]\s*(?:\+.*)?$", a)
        if m is not None and m.group(1) in self.arrays:
            stems = self.arrays[m.group(1)]
            if all(_TAIL_FACT.match(stem + "0") for stem in stems):
                return ("auto", None)
            return ("family", None)
        m = re.fullmatch(r"(\"(?:[^\"\\]|\\.)*\")\s*\+\s*std::to_string\s*\(\s*([A-Za-z_]\w*)\s*\)", a)
        if m is not None and re.fullmatch(r"\d+", s["locals"].get(m.group(2)) or ""):
            # a counted loop that is run once per value of its variable: the name is that iteration's own
            return ("name", _STRING_LITERAL.fullmatch(m.group(1)).group(1) + s["locals"][m.group(2)])
        m = re.match(r"^(\"(?:[^\"\\]|\\.)*\")\s*\+", a)
        if m is not None:
            return ("family", _STRING_LITERAL.fullmatch(m.group(1)).group(1))
        m = re.match(r"^([A-Za-z_]\w*)\s*\+", a)
        if m is not None:
            definition = s["locals"].get(m.group(1)) or ""
            lead = re.match(r"^\s*(\"(?:[^\"\\]|\\.)*\")", definition)
            return ("family", _STRING_LITERAL.fullmatch(lead.group(1)).group(1) if lead else None)
        return ("family", None)

    def name_alternatives(self, s, expr, where, depth=0):
        """[(state, what, name)]: the name expression `expr` of one push on state `s` (push_name's answer, once per alternative).
        A local string defined as a ternary of names (`const std::string n = cond ? "a" : "b";`), or a ternary written in place,
        forks the state on the condition, with the same restriction the other statements guarded by that condition carry."""
        a = _strip_casts(expr)
        definition = None
        if depth < 4:
            definition = s["locals"].get(a) if re.fullmatch(r"[A-Za-z_]\w*", a) else a
        split = _ternary_split(definition) if definition else None
        if split is None:
            if definition and definition != a and _STRING_LITERAL.fullmatch(_strip_casts(definition)):
                return [(s,) + self.push_name(definition, s)]  # a local that is one literal
            return [(s,) + self.push_name(a, s)]
        cond, then, other = split
        tree = _cond_tree(" ".join(cond.split()))
        out = []
        for branch, positive in ((then, True), (other, False)):
            t = self.refine(s, _cond_map(tree, s["locals"], self.enums, positive), cond, where, not positive)
            if t is not None:
                out += self.name_alternatives(t, branch, where, depth + 1)
        return out

    def state_name(self, states, name, kind, value, where):
        out = []
        for s in states:
            t = _copy_state(s)
            if name in t["names"]:
                t["values"][name] = None
            else:
                t["names"][name] = where
                t["values"][name] = value
                t["kinds"][name] = kind
            out.append(t)
        return out

    def push_one(self, states, element, where, method=None, args=None):
        """The states after one element of the attribute list: `<builder>("name", {value})`, an aggregate `{"name", ...}`, a
        string literal first argument (`emplace_back("name", ...)`) or something whose name is not a literal."""
        e = element.strip()
        name_expr, value_arg, kind = None, None, None
        calls = _find_calls(e)
        if calls and calls[0]["start"] == 0 and calls[0]["end"] == len(e) and calls[0]["args"] and \
                not e.startswith("std::move"):
            name_expr = calls[0]["args"][0]
            value_arg = calls[0]["args"][1] if len(calls[0]["args"]) > 1 else None
            kind = _builder_kind(calls[0]["name"])
        elif e.startswith("{") and e.endswith("}"):
            parts = _split_top(e[1:-1])
            name_expr = parts[0] if parts else None
        elif args and len(args) > 1 and _STRING_LITERAL.fullmatch(args[0].strip()):
            name_expr, value_arg = args[0], args[1]
        if name_expr is None:
            return [self.with_opaque(s, where, "attributes are pushed under a name that is not a literal") for s in states]
        out = []
        for s0 in states:
            for s, what, name in self.name_alternatives(s0, name_expr, where):
                if what == "auto":
                    out.append(s)
                elif what == "name":
                    value = _value_descriptor(value_arg, self.enums, self.consts) if value_arg is not None else None
                    out += self.state_name([s], name, kind, value, where)
                else:
                    out.append(self.with_opaque(s, where, "attributes are pushed under a name built at run time"
                                                + (" (%s...)" % name if name else "") + self.loop_phrase(), name))
        return out

    def loop_phrase(self):
        """` once per iteration of `<loop head>`` when the push being read is inside a loop the reader does not unroll."""
        if not self.loops:
            return ""
        kind, head = self.loops[-1]
        return " once per iteration of `%s (%s)`" % (kind, _short(" ".join(head.split()), 60))

    def push_attribute(self, states, s, m, where):
        method = m.group(1)
        close = _close_of(s, m.end() - 1)
        inner = s[m.end():close]
        if method in ("push_back", "emplace_back"):
            return self.push_one(states, inner, where, method, _split_top(inner))
        if method == "clear":
            return self.map_states(states, lambda t: t.update(names={}, values={}, kinds={}, opaque=()))
        return [self.with_opaque(t, where, "the attributes are changed by %s" % method) for t in states]

    def assign_attributes(self, states, m, where):
        rhs = m.group(2).strip()
        if m.group(1) == "=" and rhs.startswith("{") and rhs.endswith("}") and _close_of(rhs, 0) == len(rhs) - 1:
            cleared = self.map_states(states, lambda t: t.update(names={}, values={}, kinds={}, opaque=()))
            for element in _split_top(rhs[1:-1]):
                if element.strip():
                    cleared = self.merge(self.push_one(cleared, element, where))
            return cleared
        called = self.vector_call(states, rhs, where, m.group(1) == "=")
        if called is not None:
            return called
        return [self.with_opaque(t, where, "the attributes are assigned as a whole from an expression") for t in states]

    def call_pusher(self, states, s, name, where):
        call = _find_calls(s)[0]
        index = self.pushers[name]
        if index >= len(call["args"]):
            return [self.with_opaque(t, where, "%s is called without its name" % name) for t in states]
        out = []
        for t0 in states:
            for t, what, value in self.name_alternatives(t0, call["args"][index], where):
                if what == "name":
                    out += self.state_name([t], value, None, None, where)
                elif what == "auto":
                    out.append(t)
                else:
                    out.append(self.with_opaque(t, where, "%s pushes under a name built at run time%s" % (
                        name, self.loop_phrase()), value))
        return out

    def bookkeeping(self, states, s):
        """Local definitions (they resolve a guard) and the variables a statement assigns (a restriction on them ends)."""
        out = states
        eq = _top_assign(s)
        declared, roots = _declaration_of(s), set()
        if eq >= 0 and declared is None:
            roots.add(_root_of(s))  # an assignment (or a compound one) to something that is not a declaration
        for m in re.finditer(r"(?:\+\+|--)\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*(?:\+\+|--)", s):
            roots.add(m.group(1) or m.group(2))
        if declared is not None:
            name, rhs = declared
            if self.scopes:
                self.scopes[-1]["declared"].add(name)
            nxt = []
            for t in out:
                u = _copy_state(_drop_root(t, name))
                u["locals"][name] = rhs if len(rhs) <= 400 else None
                nxt.append(u)
            out = nxt
        for root in roots:
            if root is None:
                continue
            nxt = []
            for t in out:
                u = _drop_root(t, root)
                if root in u["locals"]:
                    u = _copy_state(u)
                    u["locals"][root] = None
                nxt.append(u)
            out = nxt
        return self.merge(out)


_VECTOR_SEM = ("keys", ("<vector>",), 0)  # the "region key" of the attribute vector a builder function returns
_AUTO_FORWARDED = _FORWARDED_FACTS


def _auto_name(name):
    return name in _AUTO_FORWARDED or _TAIL_FACT.match(name) is not None


class _PathEngine(object):
    """The describer paths of every region producer in `sources` ({relative path: text})."""

    def __init__(self, sources):
        self.sources = sources
        self.enums = _enum_tables(sources)
        self.consts, self.arrays = _string_constants(sources)
        # a source is searched for describers when it assigns a region's semantic (a header such as IndexReadRegionMapping.h holds
        # one inline) or, for a `.cpp`, merely mentions the region type (a describer of a key built at run time is found by it)
        relevant = dict((rel, text) for rel, text in sources.items()
                        if re.search(r"\b(?:result|region)\s*\.\s*semantic\s*=", text) or
                        (not rel.endswith(".h") and "DispatchProgramMetadata" in text))
        self.funcs = _function_index(relevant)
        self.by_name = {}
        for fn in self.funcs:
            self.by_name.setdefault(fn["name"].split("::")[-1], []).append(fn)
        self.memo = {}
        self._region_vars = {}
        self._vector_functions = None
        self.vector_memo = {}

    def vector_functions(self):
        """The functions of the sources that return a std::vector<ProgramAttribute> (attribute-vector builders)."""
        if self._vector_functions is None:
            text = dict((rel, t) for rel, t in self.sources.items() if not rel.endswith(".h") and "ProgramAttribute" in t)
            self._vector_functions = [fn for fn in _function_index(text) if "ProgramAttribute" in fn["ret"]
                                      and "vector" in fn["ret"]]
        return self._vector_functions

    def vector_paths(self, name):
        """[{"names", "values", "kinds", "opaque"}]: every attribute set the one function `name` that returns an attribute vector
        can return (each name with the file:line of its push), or None when `name` is not exactly one such function or its body
        is not followed."""
        simple = name.split("::")[-1]
        if simple in self.vector_memo:
            return self.vector_memo[simple]
        self.vector_memo[simple] = None
        found = [fn for fn in self.vector_functions() if fn["name"].split("::")[-1] == simple]
        if len(found) != 1:
            return None
        fn = found[0]
        body = fn["code"][fn["open"]:fn["close"]]
        local = re.search(r"std::vector\s*<\s*ProgramAttribute\s*>\s*&?\s*([A-Za-z_]\w*)\b", body)
        try:
            run = _PathRun(self, fn, local.group(1) if local is not None else "__no_vector__", "vector").go()
        except (PathModelUnsupported, JoinError, RecursionError):
            return None
        self.vector_memo[simple] = run["paths"] or None
        return self.vector_memo[simple]

    def region_vars(self, fn):
        key = (fn["rel"], fn["open"])
        if key not in self._region_vars:
            self._region_vars[key] = _region_vars(fn)
        return self._region_vars[key]

    def analyze(self, fn, var):
        key = (fn["rel"], fn["open"], var)
        if key in self.memo:
            got = self.memo[key]
            if got is None:  # a hand-off cycle
                return {"paths": [], "failed": "a hand-off cycle", "declineDirty": True, "notes": []}
            return got
        self.memo[key] = None
        try:
            result = _PathRun(self, fn, var).go()
        except (PathModelUnsupported, JoinError, RecursionError) as exc:
            result = {"paths": [], "failed": str(exc) or type(exc).__name__, "declineDirty": True, "notes": []}
        self.memo[key] = result
        return result

    def callee_info(self, name, index):
        """("readonly" | "producer" | "other", the callee) of a function `name` that is handed the region as argument `index`."""
        candidates = self.by_name.get(name.split("::")[-1], [])
        if not candidates:
            return "other", None
        kinds, producers = set(), []
        for fn in candidates:
            if index >= len(fn["params"]):
                kinds.add("other")
                continue
            param = fn["params"][index]
            if param["region"] == "mutable":
                kinds.add("mutable")
                if param["name"] in self.region_vars(fn):
                    producers.append(fn)
            elif param["region"] == "readonly":
                kinds.add("readonly")
            else:
                kinds.add("other")
        if kinds == {"readonly"}:
            return "readonly", None
        if kinds == {"mutable"} and len(producers) == len(candidates):
            return "producer", producers[0]
        return "other", None

    def declines_dirty(self, fn):
        for var in self.region_vars(fn):
            if self.analyze(fn, var)["declineDirty"]:
                return True
        return False

    def producers(self):
        """[{"id", "file", "function", "line", "var", "laneResolved", "failed", "keys", "paths"}] of every region producer."""
        out, ids = [], {}
        for fn in self.funcs:
            for var in self.region_vars(fn):
                result = self.analyze(fn, var)
                base = "%s::%s" % (fn["rel"], fn["name"])
                ids[base] = ids.get(base, 0) + 1
                pid = base if ids[base] == 1 else "%s@%d" % (base, fn["line"])
                body = fn["code"][fn["open"]:fn["close"]]
                keys = sorted(set(p["key"] for p in result["paths"]) if result["failed"] is None else set(
                    k for m in re.finditer(r"\b%s\s*\.\s*semantic\s*=(?!=)\s*([^;]+);" % re.escape(var), body)
                    if "+" not in m.group(1) and "std::string" not in m.group(1) for k in _STRING_LITERAL.findall(m.group(1))))
                out.append({"id": pid, "file": fn["rel"], "function": fn["name"], "line": fn["line"], "var": var,
                            "laneResolved": fn["takesMappings"], "failed": result["failed"], "keys": keys,
                            "paths": result["paths"], "notes": result["notes"]})
        for p in out:
            for note in p["notes"]:
                for q in out:
                    if q["function"].split("::")[-1] == note["callee"].split("::")[-1] and q["failed"] is None:
                        for path in q["paths"]:
                            path["opaque"].append({"where": note["where"], "family": None, "why":
                                                   "%s states %s around the hand-off of the region to %s" % (
                                                       p["function"], ", ".join(note["names"]) or "attributes",
                                                       note["callee"])})
        return out


def _consumed_names(mapping):
    """(set of names the mapping constrains or projects from, why | None): why when a name is not a literal (the mapping's
    own consumption is then not known)."""
    names = set()
    why = None
    constraints = mapping.get("constraints")
    if isinstance(constraints, dict):
        why = constraints.get("unread") or "constraints are not a list"
    else:
        for c in constraints or []:
            if c.get("name"):
                names.add(c["name"])
            else:
                why = c.get("unread") or "a constraint has no literal name"
    attributes = mapping.get("attributes")
    if isinstance(attributes, dict):
        why = why or attributes.get("unread") or "attributes are not a list"
    else:
        for a in attributes or []:
            if a.get("source"):
                names.add(a["source"])
            elif a.get("source") is None:
                why = why or a.get("unread") or "a projection has no literal source"
    return names, why


# v13: the origin a delegation reader (coverage_delegation.py) states for each mapping it read.  `source` is the registration
# push site of THAT mapping (a copy of a listed mapping is listed again at its own push, never at the original's), `registrar`
# / `registrarFunction` the function that listed it, `builder` / `builderFunction` the outermost function that built and
# returned it, `builderChain` every returning function inner to outer, `builtAt` the statement that created it.
_ORIGIN_FIELDS = ("source", "registrar", "registrarFunction", "builder", "builderFunction", "builderChain", "builtAt")


def mapping_origin(mapping):
    """The origin fields one mapping record carries (an inventory read before v13 carries `source` only)."""
    out = {}
    for key in _ORIGIN_FIELDS:
        value = mapping.get(key)
        if value:
            out[key] = list(value) if isinstance(value, (list, tuple)) else value
    return out


def _resolution(mapping, state, attribute=None, describer=None, blocking=None, **extra):
    """One attribute_resolution record: the verdict and its lines, and the mapping's OWN origin (mapping_origin; `mapping`
    is its registration push site, the same value as `source`)."""
    out = {"state": state, "attribute": attribute, "describer": describer, "mapping": mapping.get("source"),
           "blocking": blocking}
    out.update(mapping_origin(mapping))
    out.update(extra)
    return out


def attribute_resolution_v14(mapping, describers):
    """The v14 reading of one mapping against the merged describer of its region key (kept for the v14 / v15 comparison).
    {"state": "RESOLVES" | "NEVER_RESOLVES" | "UNDECIDABLE", "attribute", "describer", "mapping", "blocking", + the
    mapping's origin (mapping_origin)} of one mapping against the central describer of its region key.  NEVER_RESOLVES: the
    describer always states an attribute the mapping neither constrains nor projects (both file:lines).  UNDECIDABLE: a
    name the describer states on some paths only, or a describer part the reader cannot follow, is not consumed (the
    blocking line).  RESOLVES: every name the describer states is consumed and nothing hides another.  Every record
    carries ITS mapping's registration push site and builder, never another mapping's."""
    entry = describers.get(mapping["semantic"])
    if entry is None:
        return _resolution(mapping, "UNDECIDABLE", blocking="no central describer assigns the region key %s a fixed "
                                                             "attribute set" % mapping["semantic"])
    consumed, why = _consumed_names(mapping)

    def auto(name):
        return name in _FORWARDED_FACTS or _TAIL_FACT.match(name) is not None

    missing = [(name, at) for name, at in sorted(entry["always"].items()) if name not in consumed and not auto(name)]
    if missing:
        return _resolution(mapping, "NEVER_RESOLVES", missing[0][0], missing[0][1],
                           unconsumed=["%s (%s)" % m for m in missing])
    if why is not None:
        return _resolution(mapping, "UNDECIDABLE",
                           blocking="the mapping's own constraints or projections are not all read: %s" % why)
    for name, at in sorted(entry["sometimes"].items()):
        if name not in consumed and not auto(name):
            return _resolution(mapping, "UNDECIDABLE", name, at,
                               "%s is stated only on some paths of the describer (%s)" % (name, at))
    if entry["blocking"]:
        at, reason = entry["blocking"][0]
        return _resolution(mapping, "UNDECIDABLE", describer=at, blocking="%s: %s" % (at, reason))
    return _resolution(mapping, "RESOLVES")


def read_region_describers(sources):
    """{semantic: entry} of the central describers in `sources` ({relative path: text}): the v14 fields of every entry
    (`always`, `sometimes`, `blocking`, `sites`: read_region_describers_v14, merged over every site of the key) and, v15, the
    region PRODUCERS of the key: `producers` = [{"id", "file", "function", "line", "var", "laneResolved", "failed", "paths",
    "allPaths"}], one per function that assigns the key, each with its paths (the paths whose region carries this key; `allPaths`
    every path of the function) -- see the path model above.  A producer the path model could not follow carries `failed`
    (the reason): attribute_resolution reads such a key with the v14 fields."""
    found = read_region_describers_v14(dict((rel, text) for rel, text in sources.items() if not rel.endswith(".h")))
    for entry in found.values():
        entry["producers"] = []
    for p in _PathEngine(sources).producers():
        for key in p["keys"]:
            entry = found.get(key)
            if entry is None:
                names = [set(path["names"]) for path in p["paths"] if path["key"] == key]
                always = set.intersection(*names) if names else set()
                entry = found.setdefault(key, {
                    "always": dict((n, next(path["names"][n] for path in p["paths"] if path["key"] == key and n in path["names"]))
                                   for n in sorted(always)),
                    "sometimes": dict((n, next(path["names"][n] for path in p["paths"] if path["key"] == key and n in path["names"]))
                                      for n in sorted(set().union(*names) - always)) if names else {},
                    "blocking": [(o["where"], o["why"]) for path in p["paths"] if path["key"] == key for o in path["opaque"]][:1]
                    if p["failed"] is None else [(p["file"] + ":%d" % p["line"], "the path model did not follow %s: %s" % (
                        p["function"], p["failed"]))],
                    "sites": sorted(set(path["semanticAt"] for path in p["paths"] if path["key"] == key)),
                    "producers": []})
            entry["producers"].append({
                "id": p["id"], "file": p["file"], "function": p["function"], "line": p["line"], "var": p["var"],
                "laneResolved": p["laneResolved"], "failed": p["failed"],
                "paths": [path for path in p["paths"] if path["key"] == key], "allPaths": p["paths"]})
    return found


def _may_state(opaque, name):
    """Whether a push the reader cannot follow (`opaque`) may state `name`."""
    return any(o["family"] is None or name.startswith(o["family"]) for o in opaque)


def _value_conflict(path, name, constraint):
    """Why the value `path` states for `name` can never equal the constraint's value, or None (equal, or it does not fold).
    sameAttribute compares the whole vector: its length, then each element."""
    values = constraint.get("values")
    described = path["values"].get(name)
    if values is None or described is None:
        return None
    kind, stated = constraint.get("kind"), path["kinds"].get(name)
    if kind is not None and stated is not None and kind != stated:
        return None
    if kind == "REALS":
        return None
    if len(described) != len(values):
        return "the path states %d value(s) for `%s`, the mapping constrains %d" % (len(described), name, len(values))
    for element, value in zip(described, values):
        if element[0] == "c" and isinstance(value, int) and not isinstance(value, bool) and element[1] != value:
            return "the path states `%s` = %s, the mapping constrains it to %s" % (name, element[1], value)
        if element[0] == "s" and isinstance(value, str) and element[1] != value:
            return "the path states `%s` = %s, the mapping constrains it to %s" % (name, element[1], value)
        if element[0] == "e" and isinstance(value, int) and not isinstance(value, bool):
            spec = path["restrict"].get(element[1])
            if spec and all(isinstance(x, int) for x in spec[1]) and ((spec[0] == "in" and value not in spec[1]) or
                                                                         (spec[0] == "notin" and value in spec[1])):
                return "the path restricts `%s` (%s) to %s %s, the mapping constrains it to %s" % (
                    name, element[1], "only" if spec[0] == "in" else "anything but", ",".join(str(x) for x in spec[1]), value)
    return None


def _classify_path(path, mapping, consumed):
    """("dead", (name, reason)) | ("blocked", [names]) | ("open", None) | ("clean", None): what one path of a describer means for
    one mapping.  dead: the region this path builds cannot match the mapping (a constraint names an attribute it does not state or
    states with another value; a projection source it does not state: RowDispatch.cpp resolveProgramRegionMapping :2032-2073).
    blocked: it states an attribute the mapping neither constrains nor projects (:2136 `omits semantic attribute`).  open: it
    states nothing unconsumed that the reader can see, but pushes something it cannot follow.  clean: it resolves."""
    names, opaque = path["names"], path["opaque"]
    if R1_PRUNE_CONSTRAINTS:
        constraints = mapping.get("constraints")
        for c in constraints if isinstance(constraints, list) else []:
            name = c.get("name")
            if not name or _auto_name(name):
                continue
            if name not in names:
                if _may_state(opaque, name):
                    continue
                return "dead", (name, "the mapping constrains `%s`, which the path never states" % name)
            conflict = _value_conflict(path, name, c)
            if conflict:
                return "dead", (name, conflict)
        attributes = mapping.get("attributes")
        for a in attributes if isinstance(attributes, list) else []:
            source = a.get("source")
            if source and not _auto_name(source) and source not in names and not _may_state(opaque, source):
                return "dead", (source, "the mapping projects `%s`, which the path never states" % source)
    missing = [n for n in names if n not in consumed and not _auto_name(n)]
    families = sorted(set(o["family"] + "*" for o in opaque if o["family"] and not any(c.startswith(o["family"])
                                                                                          for c in consumed)))
    if missing or families:
        return "blocked", missing + families
    if opaque:
        return "open", None
    return "clean", None


def _name_site(path, name):
    """The file:line where `path` states `name` (a family `prefix*`: where it pushes a name of that family)."""
    if name in path["names"]:
        return path["names"][name]
    if name.endswith("*"):
        for o in path["opaque"]:
            if o["family"] and o["family"] + "*" == name:
                return o["where"]
    return path["where"]


def _guard_phrase(path, at=None):
    """The innermost guards the path went through before the statement `at` ("file:line") states the name: those say when it
    does (a guard after it, in the tail every region goes through, does not)."""
    guards = path["guards"]
    if at and ":" in str(at):
        rel, _sep, line = str(at).rpartition(":")
        if line.isdigit():
            before = [g for g in guards if g["where"].rpartition(":")[0] == rel and
                      g["where"].rpartition(":")[2].isdigit() and int(g["where"].rpartition(":")[2]) <= int(line)]
            guards = before or guards
    shown = ["%s`%s` (%s)" % ("not " if g["negated"] else "", g["text"], g["where"]) for g in guards[-2:]]
    return "; reached only when " + " and ".join(shown) if shown else ""


def _judge(mapping, consumed, why, paths):
    """The verdict of one mapping against a set of describer paths: {"state", "attribute", "describer", "blocking", "cause",
    "unconsumed"?, "condition"?}.  NEVER_RESOLVES: every path the mapping's constraints allow states an attribute the mapping
    does not consume (or every path contradicts the mapping).  RESOLVES: every such path is consumed whole.  UNDECIDABLE: some
    do and some do not -- the condition says which names tell them apart -- or a push cannot be followed."""
    classes = {"dead": [], "blocked": [], "open": [], "clean": []}
    for path in paths:
        kind, info = _classify_path(path, mapping, consumed)
        classes[kind].append((path, info))
    dead, blocked, opened, clean = classes["dead"], classes["blocked"], classes["open"], classes["clean"]
    if not paths:
        return {"state": "UNDECIDABLE", "attribute": None, "describer": None, "cause": "NO_PATH",
                "blocking": "no path of the describers builds a region of this key"}
    if dead and not (blocked or opened or clean):
        path, (name, reason) = dead[0]
        return {"state": "NEVER_RESOLVES", "attribute": name, "describer": path["where"], "cause": "CONSTRAINT",
                "blocking": "%s (%s)%s" % (reason, path["where"], "" if len(dead) == 1 else "; so does each of the other %d "
                                           "paths of the describers" % (len(dead) - 1)), "unconsumed": []}
    if blocked and not (opened or clean):
        common = set(blocked[0][1])
        for _path, names in blocked[1:]:
            common &= set(names)
        path, names = blocked[0]
        pick = sorted(common)[0] if common else sorted(names)[0]
        at = _name_site(path, pick)
        listed = [n for n in names if n in common] if common else list(names)
        return {"state": "NEVER_RESOLVES", "attribute": pick, "describer": at, "cause": "OMITS",
                "unconsumed": ["%s (%s)" % (n, _name_site(path, n)) for n in sorted(listed)],
                "blocking": None}
    if why is not None:
        return {"state": "UNDECIDABLE", "attribute": None, "describer": None, "cause": "OWN_UNREAD",
                "blocking": "the mapping's own constraints or projections are not all read: %s" % why}
    if not blocked and not opened:
        return {"state": "RESOLVES", "attribute": None, "describer": None, "cause": None, "blocking": None}
    if blocked:
        names = sorted(set(n for _path, listed in blocked for n in listed))
        first = names[0]
        path = next(p for p, listed in blocked if first in listed)
        at = _name_site(path, first)
        shown = ", ".join("`%s`" % n for n in names[:6]) + (" (+%d more)" % (len(names) - 6) if len(names) > 6 else "")
        when = _guard_phrase(path, at)
        if first.endswith("*"):
            # a family of names pushed by a loop: what decides is how often the loop runs, not the guards around it
            member = next((o for o in path["opaque"] if o["family"] and o["family"] + "*" == first), None)
            loop = re.search(r" once per iteration of (`.*`)$", member["why"]) if member is not None else None
            when = "; pushed once per iteration of %s" % loop.group(1) if loop is not None else when
        return {"state": "UNDECIDABLE", "attribute": first, "describer": at, "cause": "PATH_NAMES",
                "condition": "resolves iff the region states %s" % (
                    "no `%s`" % first if len(names) == 1 else "none of %s" % shown),
                "blocking": "%s is stated only on some paths of the describer (%s): resolves iff the region states no %s%s" % (
                    first, at, shown if len(names) > 1 else "`%s`" % first, when)}
    path, _info = opened[0]
    o = path["opaque"][0]
    if o["family"]:
        # the names of one family (`pass_0`, `pass_1`, ...) are pushed by a loop whose count the row decides
        have = sorted(n for n in consumed if n.startswith(o["family"]))
        condition = "resolves iff the `%s*` names the region states are among the mapping's %s" % (
            o["family"], ", ".join("`%s`" % n for n in have))
    else:
        condition = "resolves iff the region states nothing the reader cannot see (%s)" % o["why"]
    return {"state": "UNDECIDABLE", "attribute": None, "describer": o["where"], "cause": "OPAQUE", "condition": condition,
            "blocking": "%s: %s" % (o["where"], o["why"])}


_STATE_RANK = {"RESOLVES": 2, "UNDECIDABLE": 1, "NEVER_RESOLVES": 0}

# What one mapping constraint is, against the paths of the slot-level producer (RowDispatch.cpp resolveAgainstMapping :2032-2051):
#   SLOT_NEVER    no path states the attribute (CONSTRAINT_NOT_PROJECTED): the mapping never resolves the slot's region
#   STATIC_FALSE  every path that states it states a value the constraint's value differs from (CONSTRAINT_DIFFERS)
#   STATIC_TRUE   every path states it with the constraint's constant value
#   PER_SAMPLE    the value the path states is a function of the sample (an expression), or paths state it differently
CONSTRAINT_STATES = ("SLOT_NEVER", "STATIC_FALSE", "STATIC_TRUE", "PER_SAMPLE")


def _constraint_states(mapping, paths):
    """{constraint name: {"state": one of CONSTRAINT_STATES, "where": the file:line that states it (or the first path that does
    not), "why": text}} of the constraints of `mapping` the type twins and the call's own tail facts do not decide, read against
    `paths` (the paths of the producer the census route is made of).  A path whose opaque pushes may state the name never makes
    it SLOT_NEVER."""
    out = {}
    constraints = mapping.get("constraints")
    for c in constraints if isinstance(constraints, list) else []:
        name = c.get("name")
        if not name:
            continue
        if _auto_name(name):
            # a fact the call itself carries (compute_type, storage_type, input_storage_<i>, ...): its value is the sample's
            out[name] = {"state": "PER_SAMPLE", "where": None,
                         "why": "the call itself states `%s`: its value is the sample's" % name}
            continue
        seen = []
        for path in paths:
            if name not in path["names"]:
                seen.append(("MAYBE" if _may_state(path["opaque"], name) else "NEVER", path["where"], None))
                continue
            conflict = _value_conflict(path, name, c)
            described, values = path["values"].get(name), c.get("values")
            if conflict:
                seen.append(("FALSE", path["names"][name], conflict))
            elif described is not None and values is not None and len(described) == len(values) and all(
                    element[0] in ("c", "s") for element in described):
                seen.append(("TRUE", path["names"][name], None))
            else:
                seen.append(("SAMPLE", path["names"][name], None))
        live = [s for s in seen if s[0] not in ("NEVER", "FALSE")]
        if not seen:
            state, at, why = "SLOT_NEVER", None, "no path of the slot-level producer builds a region of this key"
        elif not live:
            hit = next((s for s in seen if s[0] == "FALSE"), seen[0])
            state = "STATIC_FALSE" if hit[0] == "FALSE" else "SLOT_NEVER"
            at, why = hit[1], hit[2] or "the slot-level region never states `%s` (CONSTRAINT_NOT_PROJECTED)" % name
        elif all(s[0] == "TRUE" for s in live) and len(live) == len(seen):
            state, at, why = "STATIC_TRUE", live[0][1], "every path of the slot-level producer states the constraint's value"
        else:
            state = "PER_SAMPLE"
            hit = next((s for s in live if s[0] != "TRUE"), live[0])
            at, why = hit[1], "the slot-level region states `%s` as a function of the sample" % name
        out[name] = {"state": state, "where": at, "why": why}
    return out


def _routes(producers, family):
    """The groups of producers whose paths are ONE alternative set for a mapping of a backend of `family`.  A producer that
    takes the lane's mapping table (resolveContractRegions: the per-token CONTRACT region of a graph lane) is a different
    route from the producers that return the region (dispatchProgramMetadata and the functions it calls).  An eager helper
    resolves through the region producers only; a graph lane's table is walked by both routes (contractRegions for the CONTRACT
    tokens, mappedCall for the whole region), so the lane takes the better of the two verdicts."""
    if not R1_PRODUCER_SPLIT:
        return [producers]
    lane = [p for p in producers if p["laneResolved"]]
    region = [p for p in producers if not p["laneResolved"]]
    if family == "eager":
        return [region or producers]
    return [g for g in (region, lane) if g]


def per_token_conditions(mapping):
    """The named conditions a PER_TOKEN resolution of `mapping` holds under: every constraint's value, the device capability the
    mapping requires, the contract tuple and the API enumeration (resolveAgainstMapping :1910-1942)."""
    _verdict, conds, _why = _constraint_conditions(mapping, None, None, None)
    names = (mapping.get("capabilities") or {}).get("names") if isinstance(mapping.get("capabilities"), dict) else None
    if names:
        conds.append("DEVICE_CAPABILITY:%s" % ",".join(names))
    if mapping.get("contracts"):
        conds.append("CONTRACT_TUPLE")
    conds.append("API_ENUMERATED:%s" % (mapping.get("api") or "?"))
    return list(dict.fromkeys(conds))


def _producer_verdict(group, verdict, conditions=None):
    """One producer route's reading of a mapping, labelled by the producers it is of: {"state", "cause", "attribute", "describer",
    "blocking", "producer", "unconsumed"?, "condition"?, "conditions"?}."""
    out = {"state": verdict["state"], "cause": verdict.get("cause"), "attribute": verdict.get("attribute"),
           "describer": verdict.get("describer"), "blocking": verdict.get("blocking"),
           "producer": ", ".join(p["id"] for p in group)}
    if verdict.get("unconsumed"):
        out["unconsumed"] = list(verdict["unconsumed"])
    if verdict.get("condition"):
        out["condition"] = verdict["condition"]
    if conditions and verdict["state"] != "NEVER_RESOLVES":
        out["conditions"] = list(conditions)
    return out


def attribute_resolution(mapping, describers, family=None):
    """{"state": "RESOLVES" | "NEVER_RESOLVES" | "UNDECIDABLE", "attribute", "describer", "mapping", "blocking", "cause",
    "condition"?, "producer", "perProducer", "slot", "perToken", "constraintStates", + the mapping's origin} of one mapping
    against the describers of its region key (the path model: see above).  `state` is the SLOT reading: the producer the census
    route is made of (R1_SLOT_LEVEL), for every family.  `slot` and `perToken` are the readings of the two producers, each
    labelled by its producer ids (`perToken` is None when no producer takes the lane's mapping table); a mapping that resolves
    only PER_TOKEN is a mapped token inside a TRANSLATED cell, never a delegation route.  `constraintStates` states each of the
    mapping's constraints against the slot-level paths (CONSTRAINT_STATES).  `family` ("eager" | "graph") only matters with
    R1_SLOT_LEVEL off.  NEVER_RESOLVES: every path that can build a region the mapping matches states an attribute it neither
    constrains nor projects (or no path can match its constraints).  UNDECIDABLE: some do and some do not (the condition names
    the attributes that tell them apart), or a part of the describer cannot be followed.  RESOLVES: every such path is consumed
    whole.  A key whose producers the path model could not follow is read with the v14 fields (cause LEGACY).  Every record
    carries ITS mapping's registration push site and builder, never another mapping's."""
    entry = _describer_entry(describers, mapping["semantic"])
    producers = entry.get("producers") if entry is not None else None
    if entry is None or not producers or any(p["failed"] for p in producers):
        got = attribute_resolution_v14(mapping, describers)
        if entry is None:
            got["cause"] = "NO_DESCRIBER"
        else:
            got["cause"] = "LEGACY"
            got["blocking"] = got["blocking"] if got["state"] != "UNDECIDABLE" else "%s (v14 reading: %s)" % (
                got["blocking"], "no producer was read" if not producers else "the path model did not follow %s" % ", ".join(
                    "%s: %s" % (p["function"], p["failed"]) for p in producers if p["failed"]))
        return got
    consumed, why = _consumed_names(mapping)
    key = mapping["semantic"]

    def paths_of(group):
        if R1_SEMANTIC_FILTER:
            return [path for p in group for path in p["paths"]]
        return [path for p in group for path in p["allPaths"]]

    if R1_PRODUCER_SPLIT:
        slot_group = [p for p in producers if not p["laneResolved"]]
        token_group = [p for p in producers if p["laneResolved"]]
    else:
        slot_group, token_group = list(producers), []
    slot_best = _judge(mapping, consumed, why, paths_of(slot_group)) if slot_group else {
        "state": "UNDECIDABLE", "attribute": None, "describer": None, "cause": "NO_SLOT_PRODUCER",
        "blocking": "no slot-level producer of the key %s was read (only a producer that takes the lane's mapping table builds a "
                    "region of it)" % key}
    token_best = _judge(mapping, consumed, why, paths_of(token_group)) if token_group else None
    if R1_SLOT_LEVEL:
        group, best = slot_group, slot_best
    else:
        verdicts = [(g, _judge(mapping, consumed, why, paths_of(g))) for g in _routes(producers, family)]
        group, best = max(verdicts, key=lambda gv: _STATE_RANK[gv[1]["state"]])
    out = _resolution(mapping, best["state"], best.get("attribute"), best.get("describer"), best.get("blocking"),
                      cause=best.get("cause"), producer=", ".join(p["id"] for p in group))
    if best.get("unconsumed") is not None and best["state"] == "NEVER_RESOLVES":
        out["unconsumed"] = best["unconsumed"]
    if best.get("condition"):
        out["condition"] = best["condition"]
    out["slot"] = _producer_verdict(slot_group, slot_best)
    out["perToken"] = _producer_verdict(token_group, token_best, per_token_conditions(mapping)) if token_best is not None else None
    out["constraintStates"] = _constraint_states(mapping, paths_of(slot_group)) if slot_group else {}
    out["perProducer"] = []
    for p in producers:
        one = _judge(mapping, consumed, why, paths_of([p]))
        out["perProducer"].append({"producer": p["id"], "state": one["state"], "attribute": one.get("attribute"),
                                   "describer": one.get("describer"), "cause": one.get("cause"),
                                   "blocking": one.get("blocking") if one["state"] != "NEVER_RESOLVES" or one.get("blocking")
                                   else "states %s, which the mapping neither constrains nor projects" % ", ".join(
                                       one.get("unconsumed") or [])})
    return out


def resolution_record(mapping, resolution):
    """The record of one NEVER_RESOLVES / UNDECIDABLE mapping as the join states it (`neverResolves` of a delegation record,
    `attributeResolution` of an UNDECIDABLE match, the backend inventory): which mapping it is (region key, api, entry,
    types), the describer line and attribute or the blocking line, and the mapping's OWN origin: its registration push site
    (`source`, also `mapping`) and its builder (`builder`, `builderFunction`, `builderChain`, `builtAt`), with the function
    that listed it (`registrar`, `registrarFunction`)."""
    out = {"state": resolution["state"], "semantic": mapping.get("semantic"), "api": mapping.get("api"),
           "entry": mapping.get("entry"), "computeTypes": list(mapping.get("computeTypes") or []),
           "storageTypes": list(mapping.get("storageTypes") or []), "mapping": resolution.get("mapping"),
           "attribute": resolution.get("attribute"), "describer": resolution.get("describer"),
           "blocking": resolution.get("blocking")}
    if resolution.get("unconsumed") is not None:
        out["unconsumed"] = list(resolution["unconsumed"])
    # v15: why (`cause`: OMITS | CONSTRAINT | PATH_NAMES | OPAQUE | OWN_UNREAD | NO_PATH | LEGACY | NO_DESCRIBER), the row-level
    # condition an UNDECIDABLE reading resolves under, the producer(s) the reading is of and the verdict of every producer of the
    # region key (one string each: "<file>::<function>: STATE (cause)")
    for field in ("cause", "condition", "producer"):
        if resolution.get(field):
            out[field] = resolution[field]
    # the two producers' own readings (SLOT: the census route's producer; PER_TOKEN: a mapped token inside a TRANSLATED cell)
    for field in ("slot", "perToken"):
        if resolution.get(field):
            out[field] = resolution[field]
    if resolution.get("perProducer"):
        out["producerVerdicts"] = ["%s: %s%s" % (p["producer"], p["state"], " (%s)" % p["cause"] if p.get("cause") else "")
                                   for p in resolution["perProducer"]]
    out.update(mapping_origin(mapping))
    return out


_GROUP_DROPS = ("api", "entry", "computeTypes", "storageTypes", "slot", "perToken")


def attribute_resolution_inventory(mappings):
    """{"counts": {state: n}, "neverResolves": [one record per mapping], "undecidable": [one record per (region key, origin,
    describer line, blocking line) with `mappings` (how many) and `apis`]} of the mappings whose attributeResolution was
    read, in the inventory's order; None when none of them carries one (a join that was not given the central describers
    reads none).  A NEVER_RESOLVES record is one mapping's own; an UNDECIDABLE group is every mapping that shares the same
    registration push site AND builder, so the origin it states is each member's own."""
    counts = {}
    causes = {}
    never = []
    groups = {}
    per_token = {}
    for m in mappings:
        resolution = m.get("attributeResolution")
        if resolution is None:
            continue
        counts[resolution["state"]] = counts.get(resolution["state"], 0) + 1
        if resolution.get("perToken"):
            state = resolution["perToken"]["state"]
            per_token[state] = per_token.get(state, 0) + 1
        if resolution.get("cause"):
            by_cause = causes.setdefault(resolution["state"], {})
            by_cause[resolution["cause"]] = by_cause.get(resolution["cause"], 0) + 1
        if resolution["state"] == "NEVER_RESOLVES":
            never.append(resolution_record(m, resolution))
        elif resolution["state"] == "UNDECIDABLE":
            record = resolution_record(m, resolution)
            base = dict((k, v) for k, v in record.items() if k not in _GROUP_DROPS)
            key = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in base.items()))
            group = groups.setdefault(key, dict(base, mappings=0, apis=[]))
            group["mappings"] += 1
            if record["api"] not in group["apis"]:
                group["apis"].append(record["api"])
    if not counts:
        return None
    for group in groups.values():
        group["apis"].sort(key=lambda a: a or "")
    return {"counts": dict(sorted(counts.items())), "neverResolves": never, "undecidable": list(groups.values()),
            "causes": dict((s, dict(sorted(c.items()))) for s, c in sorted(causes.items())),
            "perToken": dict(sorted(per_token.items()))}


def prepare_delegation(delegation, describers=None, declared=None):
    """Attach what the v12 mapping readings need to a loaded delegation inventory: each mapping's attributeResolution
    (when `describers` are given), and `joinContext` = {"profiles": {backend: [declared profile]}, "declared"} (when the
    declared profiles are).  Without either, a mapping is read as before: types and type conditions only."""
    for bname, backend in (delegation or {}).get("backends", {}).items():
        if describers is not None:
            for m in backend["mappings"]:
                if "constraints" in m and "attributes" in m:  # an inventory read before v12 does not carry them
                    m["attributeResolution"] = attribute_resolution(m, describers, backend.get("family"))
        if declared is not None and backend.get("engine"):
            profiles = engine_profiles(declared, backend["engine"])
            if profiles:
                delegation.setdefault("joinContext", {"profiles": {}, "declared": declared})["profiles"][bname] = profiles
    if declared is not None:
        delegation.setdefault("joinContext", {"profiles": {}, "declared": declared})["declared"] = declared
    return delegation


_CONTRACT_SEMANTICS = ("CONTRACT/1", "CONTRACT_EPILOGUE/1", "CONTRACT_LIST/1", "CALIBRATED_CONTRACT/1")


def _values_text(values):
    return ",".join(str(v) for v in values)


def _constraint_conditions(mapping, compute, storage, data_types):
    """(verdict, [conditions], why): the constraints of one mapping against one dispatch.  A constraint is the region's own
    per-call attribute value, so it is a named condition CONSTRAINT:<name>=<values> -- never decided here -- except
    compute_type / storage_type, the twins of computeTypes / storageTypes, which the dispatch's own types decide."""
    constraints = mapping.get("constraints")
    if not constraints:
        return "FIT", [], None
    if isinstance(constraints, dict):
        return "FIT", ["CONSTRAINT:unread (%s)" % (constraints.get("unread") or "?")], None
    conds = []
    for c in constraints:
        name = c.get("name")
        if name is None:
            conds.append("CONSTRAINT:unread (%s)" % (c.get("unread") or "?"))
            continue
        for extra in c.get("conditions") or []:
            conds.append(_type_condition(extra))
        values = c.get("values")
        twin = {"compute_type": compute, "storage_type": storage}.get(name)
        if name in ("compute_type", "storage_type") and values is not None and data_types:
            if twin is None:
                conds.append("COMPUTE_TYPE")
            elif data_types.get(twin) in values:
                pass  # the dispatch's own type is one the constraint admits: decided
            else:
                return "NO", [], "constraint %s = %s, the dispatch states %s" % (name, _values_text(values), twin)
            continue
        if values is not None:
            conds.append("CONSTRAINT:%s=%s" % (name, _values_text(values)))
        elif c.get("opaque"):
            conds.append("CONSTRAINT:%s=<text built at run time>" % name)
        else:
            conds.append("CONSTRAINT:%s=<unread: %s>" % (name, c.get("unread") or "?"))
    return "FIT", conds, None


def _capability_conditions(mapping, backend_name, ctx):
    """(verdict, [conditions], why) of a mapping's DeviceCapabilityMask.  Per declared device profile of the backend's engine
    (DeviceProfile::lacks, resolveProgramRegionMapping :1934), the engine cell taking the best profile; a backend with no
    declared profile gets the named condition DEVICE_CAPABILITY:<names>."""
    cap = mapping.get("capabilities")
    if not cap:
        return "FIT", [], None
    if cap.get("unread"):
        return "FIT", ["DEVICE_CAPABILITY:unread (%s)" % cap["unread"]], None
    names = cap.get("names") or []
    if not names:
        return "FIT", [], None
    profiles = ((ctx or {}).get("profiles") or {}).get(backend_name)
    declared = (ctx or {}).get("declared")
    if not profiles or declared is None:
        return "FIT", ["DEVICE_CAPABILITY:%s" % ",".join(names)], None
    best = None
    for p in profiles:
        state = "HOLDS"
        for name in names:
            if name not in declared["capabilityFields"]:
                state = "CONDITIONAL" if state == "HOLDS" else state
                continue
            s, _text = _cap_state(declared, p, name)
            if s == "ABSENT":
                state = "ABSENT"
                break
            if s == "CONDITIONAL":
                state = "CONDITIONAL"
        if best is None or PROFILE_VERDICT_RANK[state] > PROFILE_VERDICT_RANK[best]:
            best = state
    if best == "ABSENT":
        return "NO", [], "no declared profile of the engine has %s" % ",".join(names)
    if best == "CONDITIONAL":
        return "FIT", ["DEVICE_CAPABILITY:%s" % ",".join(names)], None
    return "FIT", [], None


def _contract_conditions(mapping, dtype, compute, storage):
    """(verdict, [conditions], why): a CONTRACT-family region carries one boundary tuple and a mapping resolves it only when
    one of its offered tuples is that tuple (contractSatisfies, RowDispatch.cpp :1914).  A dense row of dtype d has operands
    (d, d); the tuple's accumulator is the dispatch's compute type and its result the storage type.  A tuple of a quantized
    operand format is not a dense row's tuple."""
    if mapping.get("semantic") not in _CONTRACT_SEMANTICS or "contracts" not in mapping:
        return "FIT", [], None  # (a record without the field is an inventory read before v12: not read)
    tuples = mapping.get("contracts")
    if isinstance(tuples, dict):
        return "FIT", ["TYPE_CONDITION:contract tuples unread (%s)" % (tuples.get("unread") or "?")], None
    if not tuples:
        return "NO", [], "a CONTRACT region carries a boundary tuple and the mapping offers none"
    operand = dtype_name(dtype)
    if operand is None:
        return "FIT", ["TYPE_CONDITION:contract tuple of an undeclared operand type"], None
    unread = False
    dense = False
    for t in tuples:
        if t.get("left") is None or t.get("right") is None or t.get("accumulator") is None or t.get("result") is None:
            unread = True
            continue
        if t.get("leftQuant") not in (None, "NONE") or t.get("rightQuant") not in (None, "NONE"):
            continue
        dense = True
        if t["left"] != operand or t["right"] != operand:
            continue
        if compute is not None and t["accumulator"] != compute:
            continue
        if storage is not None and t["result"] != storage:
            continue
        return "FIT", ([] if compute is not None else ["COMPUTE_TYPE"]), None
    if unread:
        return "FIT", ["TYPE_CONDITION:contract tuples unread"], None
    if not dense:
        return "FIT", ["TYPE_CONDITION:quantized contract tuple"], None
    return "NO", [], "no offered tuple has operands (%s, %s) with accumulator %s and result %s" % (
        operand, operand, compute, storage)


def mapping_fit_detail(mapping, compute, storage, dtype=None, backend_name=None, ctx=None):
    """(verdict, [conditions], why) of one dispatch against one ProgramApiMapping.

    The mapping matches only when the compute type is in computeTypes AND the storage type is in storageTypes; an
    empty or missing list is unrestricted (RowDispatch.cpp resolveProgramRegionMapping).  An unknown compute type
    against a non-empty computeTypes is the named condition COMPUTE_TYPE; typeConditions are named conditions
    that make the mapping conditional.

    v12: the rest of what the resolver reads.  capabilities are evaluated per declared profile (DEVICE_CAPABILITY:<names>
    without one); a CONTRACT-family region must be one of the offered tuples; constraints are named per-call conditions
    CONSTRAINT:<name>=<values>; a mapping whose attributeResolution is NEVER_RESOLVES does not fit at all and an
    UNDECIDABLE one carries ATTRIBUTE_NAMES:<blocking line>.  Fields a mapping record does not carry (an inventory read
    before v12) are not read.  operands / results / variadicOperands / variadicResults only bind the region's operand and
    result positions to the API's order, a count of the region, which no per-dtype fact states: they are not read here."""
    ctypes = mapping.get("computeTypes") or []
    stypes = mapping.get("storageTypes") or []
    conds = []
    if stypes and storage not in stypes:
        return "NO", [], "storage type"
    if ctypes:
        if compute is None:
            conds.append("COMPUTE_TYPE")
        elif compute not in ctypes:
            return "NO", [], "compute type"
    for c in mapping.get("typeConditions") or []:
        conds.append(_type_condition(c))
    for step in (lambda: _capability_conditions(mapping, backend_name, ctx),
                 lambda: _contract_conditions(mapping, dtype, compute, storage),
                 lambda: _constraint_conditions(mapping, compute, storage, (ctx or {}).get("dataTypes"))):
        verdict, more, why = step()
        if verdict != "FIT":
            return verdict, [], why
        conds.extend(more)
    resolution = mapping.get("attributeResolution")
    if resolution is not None:
        if resolution["state"] == "NEVER_RESOLVES":
            return "NEVER", [], resolution
        if resolution["state"] == "UNDECIDABLE":
            # v15: the condition names what the row must (not) state for the mapping to resolve its region
            conds.append("ATTRIBUTE_NAMES:%s%s" % (resolution.get("describer") or resolution.get("mapping") or "?",
                                                   " (%s)" % resolution["condition"] if resolution.get("condition") else ""))
    return "FIT", list(dict.fromkeys(conds)), None


def mapping_fit(mapping, compute, storage):
    """('FIT', [conditions]) or ('NO', []) of one dispatch against one ProgramApiMapping on its types and type
    conditions alone (mapping_fit_detail reads the rest)."""
    verdict, conds, _why = mapping_fit_detail(mapping, compute, storage)
    return ("FIT", conds) if verdict == "FIT" else ("NO", [])


# The delegation half's census comparison (_crosscheck_delegation).  Five switches exist so a fixture can emulate the reading of one
# rule being absent: D1_ROUTE_AWARE (a resolved mapping is compared with the census route its own ProgramRoute names: DELEGATE ->
# DELEGATED, TRANSLATE -> MAPPED_TRANSLATE; off: only a census DELEGATED counts as a mapped route), D1_ATOMS (each condition atom of
# a CONDITIONAL verdict is decided: mapping_atoms; off: the verdict is borne out only by a census DELEGATED), D2_MAPPED_SPLIT_ONLY
# (identities of one row split only between a mapped route and an unmapped one; off: any difference of routes is a split),
# N3_PRIMARY_IDENTITY (an identity-only census states a row's route through its primary declarable identity; off: every identity
# that names the row decides) and R1_GROUP_SLOT_REGION (a graph backend reads a staged group, a ROWREGION group with ROWREGION_PART
# lines, at the group's own region, the region of the whole dispatch, never through its parts; off: every part resolves through its
# own mapping, as for an eager helper).  All five are True; a switch that is False is a test double, never a configuration.
D1_ROUTE_AWARE = True
D1_ATOMS = True
D2_MAPPED_SPLIT_ONLY = True
N3_PRIMARY_IDENTITY = True
R1_GROUP_SLOT_REGION = True

ATOM_HOLDS, ATOM_FALSE, ATOM_UNDECIDABLE = "HOLDS", "FALSE", "UNDECIDABLE"
READING_SLOT_NEVER = "SLOT_NEVER"
READING_CONDITION_FALSE = "CONDITION_FALSE_FOR_SAMPLE"


def mapping_atoms(mapping, conds):
    """[{"text", "name", "state": HOLDS | FALSE | UNDECIDABLE, "reading"?, "why"}], one per named condition `conds` of one mapping
    that fits a dispatch.  A CONSTRAINT:<attribute>=<values> atom is decided against the slot-level producer (the one the census
    route is made of) through the mapping's constraintStates: STATIC_TRUE holds; SLOT_NEVER (the slot never states the attribute)
    and STATIC_FALSE (it states another value) are false, read as SLOT_NEVER and CONDITION_FALSE_FOR_SAMPLE; PER_SAMPLE (the value
    is a function of the sample) is undecidable, as is an atom whose attribute the slot-level paths were not read for.  Every
    other atom (COMPUTE_TYPE where the facts state no compute type for the dtype, ATTRIBUTE_NAMES, BUILD, HOST_ISA, DEVICE_*,
    TYPE_CONDITION, NOT) depends on the sample, the build or the host: undecidable, never guessed.  The census states none of these
    per cell, so no atom is read from it."""
    states = (mapping.get("attributeResolution") or {}).get("constraintStates") or {}
    out = []
    for text in conds:
        head, _sep, rest = text.partition(":")
        atom = {"text": text, "name": text}
        state = states.get(rest.split("=", 1)[0]) if head == "CONSTRAINT" else None
        if head == "CONSTRAINT":
            atom["name"] = rest.split("=", 1)[0]
        if state is not None and D1_ATOMS:
            atom["why"] = state.get("why")
            if state["state"] == "STATIC_TRUE":
                atom["state"] = ATOM_HOLDS
            elif state["state"] in ("SLOT_NEVER", "STATIC_FALSE"):
                atom["state"] = ATOM_FALSE
                atom["reading"] = READING_SLOT_NEVER if state["state"] == "SLOT_NEVER" else READING_CONDITION_FALSE
            else:
                atom["state"] = ATOM_UNDECIDABLE
            if state.get("where"):
                atom["where"] = state["where"]
        else:
            atom["state"] = ATOM_UNDECIDABLE
            atom["why"] = ("the slot-level producer's paths were not read for this constraint" if head == "CONSTRAINT"
                           else "the atom depends on the sample, the build or the host")
        out.append(atom)
    return out


def resolve_region(backend, semantic, compute, storage, dtype=None, backend_name=None, ctx=None):
    """{"verdict": DELEGATED|CONDITIONAL|NATIVE, "conditions", "matches"} of one region key on one backend; "neverResolves"
    lists the mappings that fit the types but never resolve the region (resolution_record: the describer line and the
    mapping's own registration push site and builder).  A match whose mapping is UNDECIDABLE carries the same record as
    `attributeResolution`.  Every match carries its mapping's `route` (ProgramRoute: TRANSLATE | DELEGATE), its `order` in the
    backend's table (resolveProgramRegionMapping takes the first mapping that resolves) and, when conditional, its `atoms`
    (mapping_atoms)."""
    fit = []
    cond = []
    never = []
    type_misses = []
    for order, m in enumerate(backend["mappings"]):
        if m["semantic"] != semantic:
            continue
        verdict, conds, why = mapping_fit_detail(m, compute, storage, dtype, backend_name, ctx)
        if verdict == "NEVER":
            never.append(resolution_record(m, why))
            continue
        if verdict == "NO" and why in ("storage type", "compute type"):
            # the slot's types are not the mapping's declared ones (RowDispatch.cpp:1945, the stage before the constraints): a
            # mapping that would never resolve the slot's region either fails here first
            resolution = m.get("attributeResolution")
            if resolution is not None and resolution["state"] == "NEVER_RESOLVES":
                type_misses.append({"semantic": m["semantic"], "api": m.get("api"), "entry": m.get("entry"),
                                    "mapping": m.get("source"), "attribute": None, "cause": "TYPES",
                                    "blocking": "the slot's %s is not one the mapping declares (:1944); its region is "
                                                "NEVER_RESOLVES at %s" % (why, resolution.get("attribute") or resolution.get("cause"))})
        if verdict != "FIT":
            continue
        ref = {"semantic": m["semantic"], "route": m.get("route"), "api": m.get("api"), "source": m.get("source"),
               "order": order}
        if conds:
            ref["conditions"] = conds
            ref["atoms"] = mapping_atoms(m, conds)
            resolution = m.get("attributeResolution")
            if resolution is not None and resolution["state"] == "UNDECIDABLE":
                ref["attributeResolution"] = resolution_record(m, resolution)
            cond.append(ref)
        else:
            fit.append(ref)
    out = {"verdict": NATIVE, "conditions": [], "matches": []}
    if fit:
        out = {"verdict": DELEGATED, "conditions": [], "matches": fit}
    elif cond:
        out = {"verdict": CONDITIONAL, "conditions": sorted(set(c for r in cond for c in r["conditions"])),
               "matches": cond}
    if never:
        out["neverResolves"] = never
    if type_misses:
        out["slotTypeMisses"] = type_misses
    return out


def _native(cause, column=None, reason=None):
    out = {"verdict": NATIVE, "conditions": [], "matches": [], "cause": cause}
    if column:
        out["regionColumn"] = column
    if reason:
        out["reason"] = reason
    return out


def _no_mapping_cause(resolved):
    """NO_MAPPING, or NEVER_RESOLVES when the types fit a mapping that never resolves the region."""
    return "NEVER_RESOLVES" if resolved.get("neverResolves") else "NO_MAPPING"


def eval_delegation_dtype(backend, rec, has_regions, d, backend_name=None, ctx=None):
    """Delegation record of one dtype on one backend.  A facts file with no ROWREGION line at all gives
    REGION_UNKNOWN; a group whose region is NONE:<reason> has no region, so delegation is impossible; a staged
    group resolves every part through its own mapping and is DELEGATED only when every part maps."""
    if not has_regions:
        return _native("REGION_UNKNOWN", "UNDECLARED")
    region = rec.region_of(d)
    if region is None or (region["semantic"] is None and region["reason"] == EXPERIMENT_REGION_REASON):
        return _native("REGION_UNKNOWN", "UNDECLARED")
    parts = rec.parts_of(d)
    if parts and R1_GROUP_SLOT_REGION and backend.get("family") != EAGER_FAMILY:
        # a graph lane's route is made of the region of the whole dispatch (the group's own ROWREGION): a part is a token of the
        # lane's emission (one forward GEMM of a backward pair), a mapped call inside a TRANSLATED cell, never a route of the row
        parts = []
    if not parts:
        if region["semantic"] is None:
            return _native("NONE:" + region["reason"], "NONE", region["reason"])
        compute, storage = dispatch_types(rec, d)
        out = resolve_region(backend, region["semantic"], compute, storage, d, backend_name, ctx)
        out["cause"] = None if out["verdict"] != NATIVE else _no_mapping_cause(out)
        return out
    results = []
    for p in parts:
        if p["semantic"] is None:
            results.append(_native("NONE:" + p["reason"], "NONE", p["reason"]))
            continue
        compute, storage = dispatch_types(rec, d, p["part"])
        results.append(resolve_region(backend, p["semantic"], compute, storage, d, backend_name, ctx))
    verdicts = [r["verdict"] for r in results]
    conds = sorted(set(c for r in results for c in r["conditions"]))
    matches = [m for r in results for m in r["matches"]]
    never = [n for r in results for n in r.get("neverResolves", [])]
    if all(v == DELEGATED for v in verdicts):
        return {"verdict": DELEGATED, "conditions": [], "matches": matches, "cause": None, "parts": len(parts)}
    if any(v == NATIVE for v in verdicts):
        bad = [r for r in results if r["verdict"] == NATIVE][0]
        out = {"verdict": NATIVE, "conditions": [], "matches": [], "parts": len(parts),
               "cause": bad.get("cause") or _no_mapping_cause(bad)}
        if bad.get("regionColumn"):
            out["regionColumn"] = bad["regionColumn"]
        if never:
            out["neverResolves"] = never
        return out
    out = {"verdict": CONDITIONAL, "conditions": conds, "matches": matches, "cause": None, "parts": len(parts)}
    if never:
        out["neverResolves"] = never
    return out


def delegation_row_record(backend, rec, has_regions, no_program=(), backend_name=None, ctx=None):
    per = dict((d, eval_delegation_dtype(backend, rec, has_regions, d, backend_name, ctx)) for d in rec.dtypes())
    guard = backend.get("sdkGuard")
    if guard:
        for r in per.values():
            if r["verdict"] in (DELEGATED, CONDITIONAL):
                r["verdict"] = CONDITIONAL
                r["conditions"] = sorted(set(r["conditions"]) | {"BUILD:%s" % guard})
                for ref in r["matches"]:
                    ref["atoms"] = list(ref.get("atoms") or []) + [{
                        "text": "BUILD:%s" % guard, "name": "BUILD:%s" % guard, "state": ATOM_UNDECIDABLE,
                        "why": "the atom depends on the sample, the build or the host"}]
    verdicts = [r["verdict"] for r in per.values()]
    if DELEGATED in verdicts:
        verdict = DELEGATED
    elif CONDITIONAL in verdicts:
        verdict = CONDITIONAL
    else:
        verdict = NATIVE
    out = {"verdict": verdict, "conditions": sorted(set(c for r in per.values() for c in r["conditions"])),
           "dtypeVerdicts": dict((d, r["verdict"]) for d, r in per.items()), "matches": [],
           "causes": sorted(set(r["cause"] for r in per.values() if r.get("cause"))),
           "noProgramDtypes": list(no_program)}
    # v15 (F8): what the census crosscheck names per dtype: the verdict, the conditions it is conditional on, the cause of a
    # NATIVE one, and the mappings (api, push site) that resolve it
    # `refs` are the matched mappings as the crosscheck reads them (route, table order, atoms), `neverRecords` the mappings that never
    # resolve the slot's region: at the constraints or the projection (they fit the types; resolution_record) or at the types (cause
    # TYPES)
    out["dtypeDetail"] = dict((d, {
        "verdict": r["verdict"], "conditions": list(r["conditions"]), "cause": r.get("cause"),
        "matches": ["%s [%s]" % (m.get("api") or m.get("semantic") or "?", m.get("source") or m.get("route") or "?")
                    for m in r["matches"]],
        "refs": [dict((k, v) for k, v in m.items() if k != "attributeResolution") for m in r["matches"]],
        "neverResolves": [n.get("mapping") or n.get("source") or "?" for n in r.get("neverResolves", [])],
        "neverRecords": [dict((k, n.get(k)) for k in ("semantic", "api", "entry", "mapping", "attribute", "cause", "blocking",
                                                     "describer") if n.get(k) is not None)
                         for n in list(r.get("neverResolves", [])) + list(r.get("slotTypeMisses", []))]})
        for d, r in per.items())
    for d in no_program:
        out["dtypeVerdicts"][d] = NATIVE
        out["dtypeDetail"][d] = {"verdict": NATIVE, "conditions": [], "cause": "NO_PROGRAM", "matches": [], "refs": [],
                                 "neverResolves": [], "neverRecords": []}
    if no_program:
        out["causes"] = sorted(set(out["causes"]) | {"NO_PROGRAM"})
    for r in per.values():
        for m in r["matches"]:
            if m not in out["matches"]:
                out["matches"].append(m)
    never = []
    for r in per.values():
        for n in r.get("neverResolves", []):
            if n not in never:
                never.append(n)
    if never:
        out["neverResolves"] = never
    if not has_regions:
        out["regionColumn"] = "UNDECLARED"
    return out


def combine_backend(lane_rec, deleg_rec):
    """The backend verdict from its lane record (when the backend has an engine) and its delegation record:
    IMPLEMENTED > DELEGATED > CONDITIONAL > COLUMNS_UNDECLARED > KIND_NOT_DECLARED > FACTS_MISSING > NATIVE."""
    lv = lane_rec["verdict"] if lane_rec else None
    dv = deleg_rec["verdict"] if deleg_rec else None
    present = [v for v in (lv, dv) if v is not None]
    verdict = max(present, key=lambda v: VERDICT_RANK[v]) if present else NATIVE
    conds = []
    if verdict == CONDITIONAL:
        for rec in (lane_rec, deleg_rec):
            if rec and rec["verdict"] == CONDITIONAL:
                conds += rec.get("conditions", [])
    missing = []
    if verdict == COLUMNS_UNDECLARED and lane_rec:
        missing = list(lane_rec.get("missingColumns", []))
    return {"verdict": verdict, "lane": lv, "delegation": dv, "conditions": sorted(set(conds)),
            "missingColumns": missing}


# ---------------------------------------------------------------------------
# the join
# ---------------------------------------------------------------------------
def eager_backends(delegation):
    """The delegation backends of the eager family: each registers one DerivedDelegationHelper per canonical row its
    mapping resolves (registerDelegationBackend, DelegationBackend.h), i.e. a platform helper."""
    return sorted(name for name, b in (delegation or {}).get("backends", {}).items()
                  if b.get("family") == EAGER_FAMILY)


def _add_helper_builds(record, guards):
    """The build guard of every eager backend a PLATFORM_HELPER:<names> condition of the record names becomes a
    BUILD:<guard> condition (whether the helper is enabled also depends on helpersAllowed, isUseONEDNN / MPS /
    Accelerate and a disabled engine at run time)."""
    extra = set()
    for c in record["conditions"]:
        if c.startswith("PLATFORM_HELPER:"):
            for b in c[len("PLATFORM_HELPER:"):].split(","):
                if guards.get(b):
                    extra.add("BUILD:%s" % guards[b])
    if extra:
        record["conditions"] = sorted(set(record["conditions"]) | extra)


HELPER_STATE = {IMPLEMENTED: "HOLDS", CONDITIONAL: "CONDITIONAL", COLUMNS_UNDECLARED: "UNDECLARED"}


def derived_providers(engine_map, models):
    """The LANE_COVERAGE deferred providers (engine map `lanePhaseProviders`: CPU-MLIR eager helpers, ACL derived
    eager helpers) as one record per helper engine: {label: ENGINE_X, provider, laneEngine: the join lane whose
    registered tables the provider enumerates (eagerRowsAdmittedOnLane(kEngine<X>, ...)) or None, guard, where,
    centrallySkipped}.  centrallySkipped: "file:line" of the statement with which platformHelperRejection skips this
    engine unasked (read_centrally_skipped_engines), or None: a skipped engine's helper never declines a row on any lane."""
    keys = dict((_engine_key(e), e) for e in models)
    skipped = dict((s["engine"], s["where"]) for s in (engine_map or {}).get("centrallySkippedEngines", []))
    out = []
    for p in (engine_map or {}).get("lanePhaseProviders", []):
        lane = next((keys[_engine_key(le)] for le in p["laneEngines"] if _engine_key(le) in keys), None)
        for engine in p["engines"]:
            out.append({"label": engine, "provider": p["provider"], "laneEngine": lane, "where": p["where"],
                        "guard": (p.get("guard") or {}).get("macro"), "guardWhere": (p.get("guard") or {}).get("where"),
                        "filters": p.get("filters"), "centrallySkipped": skipped.get(engine)})
    return out


# The three ACL derived-helper conditions.  A file with ROWSTATIC lines decides them per row: ACL_ROW_HAS_BODY = BODY,
# ACL_BODY_SINGLE_TENSOR = (BODY_INPUTS == 1), ACL_ROW_MULTI_OUTPUT = (OUTPUTS != 1).  A file without ROWSTATIC does
# not state the body's INPUT indices or the op descriptor's output count (ROWFACT format 1 carries neither), so they
# stay named conditions, never a guess.  A condition is an EXCLUSION cause: the helper exists when it is false.
ACL_ROW_HAS_BODY = "ACL_ROW_HAS_BODY"
ACL_BODY_SINGLE_TENSOR = "ACL_BODY_SINGLE_TENSOR"
ACL_ROW_MULTI_OUTPUT = "ACL_ROW_MULTI_OUTPUT"
ACL_PRIMITIVE_TRANSLATION = "ACL_PRIMITIVE_TRANSLATION"
# Kinds whose KernelSpec body presence the kind itself states: RowDispatch.h:311 MAP = body rows (planKernelExprMap),
# :312 CAST = "body-less IDENTITY / CAST rows"; every other kind is a contract describer, and a row of such a kind can
# still carry a body (an indexed reduction: KernelSpec.cpp:546), so its body presence is the named condition.
ACL_BODY_BY_KIND = {"MAP": True, "CAST": False}
# A row without a body is excluded exactly when its KernelCategory is NORMALIZATION (ADR-0184: layer_norm and
# l2_normalize expand to multi-pass chains of ACL functions, not one vendor primitive).  Neither ROWFACT nor ROWSTATIC
# carries the category, so it is this named condition unless the kind states it: a CAST row (RowDispatch.h:312) is an
# IDENTITY or CAST row, never NORMALIZATION.
ACL_BODYLESS_NORMALIZATION = "ACL_BODYLESS_NORMALIZATION"
ACL_NORMALIZATION_BY_KIND = {"CAST": False}


def acl_derived_filter(rec, model, filters):
    """The ACL derived eager provider's exclusions for one row (armDerivedEagerHelpers.cpp, `filters` =
    read_acl_filters).  Returns {"excluded": True | False | None, "conditions": [named condition], "trace":
    [{"filter", "where", "outcome"}]}: excluded True: the provider registers no helper for the row; False: no
    filter excludes it; None: it depends on the named conditions (each an exclusion cause: the helper exists when it
    is false); "decidedBy": {filter: what decided it} (the ROWSTATIC field and line, the row kind, the lane's cells or a
    named condition), also on every trace entry.  The filters, in the order the source applies them:
      BODYLESS (rowExcludedFromAclDerivedEager): a row without a KernelSpec body is not asked the two body filters
        and is excluded exactly when its KernelCategory is NORMALIZATION; ROWSTATIC BODY states body presence, else
        the kind does (ACL_BODY_BY_KIND), else the named condition ACL_ROW_HAS_BODY; the category of a row that has or
        may have no body is stated by the kind (ACL_NORMALIZATION_BY_KIND), else the named condition
        ACL_BODYLESS_NORMALIZATION ("decidedBy" key BODYLESS_CATEGORY, outcome on the BODYLESS trace entry);
      UNTRANSLATED_OR_SUPPLIED: a body op whose lane translation is NOT_TRANSLATED or SUPPLIED excludes the row; the
        body ops are the row's ROWEXPR ops, their translations the lane's expr cells (TRANSLATED, COMPOSED and a
        seal-derived composite are translated; SUPPLIED, REJECTED and an op the table lacks are not; an op whose cell
        depends on named conditions is the named condition ACL_PRIMITIVE_TRANSLATION:<OP>);
      SINGLE_TENSOR: a body over one distinct INPUT index is excluded: ROWSTATIC BODY_INPUTS == 1, else the named
        condition ACL_BODY_SINGLE_TENSOR;
      MULTI_OUTPUT (registerDerivedAclHelpers): an op declaring other than one output is excluded: ROWSTATIC
        OUTPUTS != 1, else the named condition ACL_ROW_MULTI_OUTPUT;
      ALREADY_CLAIMED: a row a hand-written or mapped-delegation helper already owns is skipped (it has a helper
        either way): no effect on `excluded`;
      RUNTIME_USABLE (isUsable): armKernelExprUsable runs per call: the PLATFORM_HELPER named condition."""
    trace = []
    conditions = []
    decided_by = {}
    static = getattr(rec, "static", None)
    kinds = sorted(set(f["kind"] for f in rec.facts))
    f = filters["BODYLESS"]
    if static is not None:
        # ROWSTATIC states the body presence: ACL_ROW_HAS_BODY = BODY (a row kind never overrides it)
        body = static["body"]
        decided_by["BODYLESS"] = "ROWSTATIC BODY=%s (line %d)" % ("yes" if body else "no", static["line"])
        trace.append({"filter": "BODYLESS", "where": f["where"], "decidedBy": decided_by["BODYLESS"],
                      "outcome": "row has %s body (%s)" % ("a" if body else "no", decided_by["BODYLESS"])})
    else:
        bodies = set(ACL_BODY_BY_KIND.get(k) for k in kinds)
        body = bodies.pop() if len(bodies) == 1 else None
        if body is None:
            conditions.append(ACL_ROW_HAS_BODY)
            decided_by["BODYLESS"] = "named condition %s" % ACL_ROW_HAS_BODY
            trace.append({"filter": "BODYLESS", "where": f["where"], "decidedBy": decided_by["BODYLESS"],
                          "outcome": "kind %s does not state body presence: named condition %s" % (
                              "/".join(kinds) or "-", ACL_ROW_HAS_BODY)})
        else:
            decided_by["BODYLESS"] = "row kind %s" % "/".join(kinds)
            trace.append({"filter": "BODYLESS", "where": f["where"], "decidedBy": decided_by["BODYLESS"],
                          "outcome": "row has %s body (kind %s)" % ("a" if body else "no", "/".join(kinds))})
    bodyless_excluded = False
    if body is not True:
        # a bodyless row is excluded exactly when its KernelCategory is NORMALIZATION (ACL_BODYLESS_NORMALIZATION)
        categories = set(ACL_NORMALIZATION_BY_KIND.get(k) for k in kinds)
        normalization = categories.pop() if len(categories) == 1 else None
        when = "" if body is False else " when the row has no body"
        if normalization is None:
            conditions.append(ACL_BODYLESS_NORMALIZATION)
            decided_by["BODYLESS_CATEGORY"] = "named condition %s" % ACL_BODYLESS_NORMALIZATION
            category = "the row's KernelCategory is not in the row facts: named condition %s%s" % (
                ACL_BODYLESS_NORMALIZATION, when)
        else:
            decided_by["BODYLESS_CATEGORY"] = "row kind %s" % "/".join(kinds)
            bodyless_excluded = normalization and body is False
            category = "kind %s is %sa NORMALIZATION row: %s%s" % (
                "/".join(kinds), "" if normalization else "never ", "excluded" if normalization else "not excluded",
                when)
        trace[-1]["outcome"] += "; a bodyless NORMALIZATION row is excluded, and " + category
    untranslated = []
    conditional = []
    for op in sorted(rec.expr_ops()):
        prim = model.expr.get(op)
        if prim is None:
            untranslated.append((op, "NOT_TRANSLATED: the lane's expression table has no cell"))
        elif prim.atoms:
            conditional.append(op)
        else:
            status, cause = prim.fn({})
            if status == NOT:
                untranslated.append((op, "%s: %s" % ("SUPPLIED" if cause in (cs.SUPPLIED, "SUPPLIED") else
                                                    "NOT_TRANSLATED", cause)))
    f = filters["UNTRANSLATED_OR_SUPPLIED"]
    excluded = True if bodyless_excluded else None
    by_cells = "the lane's expression cells against the row's ROWEXPR ops"
    if body is False:
        decided_by["UNTRANSLATED_OR_SUPPLIED"] = decided_by["SINGLE_TENSOR"] = decided_by["BODYLESS"]
        trace.append({"filter": "UNTRANSLATED_OR_SUPPLIED", "where": f["where"],
                      "decidedBy": decided_by["BODYLESS"], "outcome": "bodyless: not asked"})
        trace.append({"filter": "SINGLE_TENSOR", "where": filters["SINGLE_TENSOR"]["where"],
                      "decidedBy": decided_by["BODYLESS"], "outcome": "bodyless: not asked"})
    else:
        decided_by["UNTRANSLATED_OR_SUPPLIED"] = by_cells
        if untranslated:
            if body:
                excluded = True
            trace.append({"filter": "UNTRANSLATED_OR_SUPPLIED", "where": f["where"], "decidedBy": by_cells,
                          "outcome": "excluded by %s%s" % (", ".join("%s (%s)" % x for x in untranslated),
                                                           "" if body else " when the row has a body")})
        else:
            trace.append({"filter": "UNTRANSLATED_OR_SUPPLIED", "where": f["where"], "decidedBy": by_cells,
                          "outcome": "every ROWEXPR op is translated" if not conditional else
                          "translation of %s depends on named conditions" % ", ".join(conditional)})
        for op in conditional:
            conditions.append("%s:%s" % (ACL_PRIMITIVE_TRANSLATION, op))
        if excluded is not True:
            where = filters["SINGLE_TENSOR"]["where"]
            if static is not None:
                # ACL_BODY_SINGLE_TENSOR = (BODY_INPUTS == 1): a body over one distinct INPUT index is excluded
                single = static["bodyInputs"] == 1
                decided_by["SINGLE_TENSOR"] = "ROWSTATIC BODY_INPUTS=%d (line %d)" % (static["bodyInputs"],
                                                                                    static["line"])
                if single:
                    excluded = True
                trace.append({"filter": "SINGLE_TENSOR", "where": where, "decidedBy": decided_by["SINGLE_TENSOR"],
                              "outcome": "%s: the body has %s distinct INPUT index%s" % (
                                  decided_by["SINGLE_TENSOR"], "one" if single else static["bodyInputs"],
                                  "" if single else "es") + ("; excluded" if single else "; not excluded")})
            else:
                conditions.append(ACL_BODY_SINGLE_TENSOR)
                decided_by["SINGLE_TENSOR"] = "named condition %s" % ACL_BODY_SINGLE_TENSOR
                trace.append({"filter": "SINGLE_TENSOR", "where": where, "decidedBy": decided_by["SINGLE_TENSOR"],
                              "outcome": "the body's INPUT indices are not in the row facts: named condition %s" %
                                         ACL_BODY_SINGLE_TENSOR})
    if excluded is not True:
        where = filters["MULTI_OUTPUT"]["where"]
        if static is not None:
            # ACL_ROW_MULTI_OUTPUT = (OUTPUTS != 1): an op declaring other than one output is excluded
            multi = static["outputs"] != 1
            decided_by["MULTI_OUTPUT"] = "ROWSTATIC OUTPUTS=%d (line %d)" % (static["outputs"], static["line"])
            if multi:
                excluded = True
            trace.append({"filter": "MULTI_OUTPUT", "where": where, "decidedBy": decided_by["MULTI_OUTPUT"],
                          "outcome": "%s: the descriptor declares %s output%s" % (
                              decided_by["MULTI_OUTPUT"], static["outputs"], "" if static["outputs"] == 1 else "s") +
                                     ("; excluded" if multi else "; not excluded")})
        else:
            conditions.append(ACL_ROW_MULTI_OUTPUT)
            decided_by["MULTI_OUTPUT"] = "named condition %s" % ACL_ROW_MULTI_OUTPUT
            trace.append({"filter": "MULTI_OUTPUT", "where": where, "decidedBy": decided_by["MULTI_OUTPUT"],
                          "outcome": "the op descriptor's output count is not in the row facts: named condition %s" %
                                     ACL_ROW_MULTI_OUTPUT})
    trace.append({"filter": "ALREADY_CLAIMED", "where": filters["ALREADY_CLAIMED"]["where"],
                  "decidedBy": "no effect on exclusion",
                  "outcome": "a row another helper owns is skipped: it has a helper either way"})
    trace.append({"filter": "RUNTIME_USABLE", "where": filters["RUNTIME_USABLE"]["where"],
                  "decidedBy": "named condition PLATFORM_HELPER",
                  "outcome": "armKernelExprUsable decides per call: the PLATFORM_HELPER condition"})
    if excluded is True:
        conditions = []
    if excluded is not True and not conditions:
        excluded = False
    return {"excluded": excluded, "conditions": sorted(set(conditions)), "trace": trace, "decidedBy": decided_by}


def join_rows(rf, models, delegation=None, expected=None, engine_map=None):
    """The declared join of every row on every lane and delegation backend (facts of one chip).  expected:
    {row: [descriptor dtype]}; a descriptor dtype without a ROWFACT group has no program: NATIVE, cause
    NO_PROGRAM, on every lane and backend.

    A platform helper is registered by one of three deferred providers: (i) a delegation backend
    (registerDelegationBackend: DELEGATED / CONDITIONAL on an eager backend, MAPPED_DELEGATION phase); (ii) the
    CPU-MLIR eager helpers (ENGINE_MLIR) and (iii) the ACL derived eager helpers (ENGINE_ARM), LANE_COVERAGE phase:
    one helper per row that eagerRowsAdmittedOnLane(kEngine<lane>, ...) returns, i.e. a row the provider's lane
    admits for at least one declared dtype (central typed admission, not a native supply).  The lane's verdict is
    computed first with the delegation helpers only (the LANE_COVERAGE phase runs after MAPPED_DELEGATION and the
    helpers of its own providers do not exist while the lane's admission is asked): IMPLEMENTED holds,
    CONDITIONAL is conditional, COLUMNS_UNDECLARED is undeclared, anything else registers no helper.  A provider's
    own lane is not made conditional on its own helper, and the ACL provider skips a row an ACL delegation backend
    already claims (registerHelper throws on a duplicate (hash, engine)).  A derived provider whose engine
    platformHelperRejection skips unasked (ENGINE_MLIR: read_centrally_skipped_engines) is no source at all: its helper is
    never the platform helper native picks, so it preempts no lane, the provider's own lane included."""
    backends = (delegation or {}).get("backends", {})
    eager = eager_backends(delegation)
    for model in models.values():
        model.bind_members(rf.vocab)
    guards = dict((n, b.get("sdkGuard")) for n, b in backends.items())
    derived = derived_providers(engine_map, models)
    for dp in derived:
        guards[dp["label"]] = dp["guard"]
    # samediff::Engine of each delegation backend (registerDelegationBackend(Provider) rows of the engine map)
    backend_engine = dict((r["backend"].lower(), r["engine"]) for r in (engine_map or {}).get("registrations", [])
                          if r.get("backend"))
    rows = {}
    cache = {}
    # v12: what the mapping readings (capabilities per profile, constraint twins of the types) need beyond a mapping record
    mapping_ctx = None
    if delegation and (delegation.get("joinContext") or delegation.get("dataTypes")):
        mapping_ctx = {"dataTypes": delegation.get("dataTypes"),
                       "profiles": (delegation.get("joinContext") or {}).get("profiles"),
                       "declared": (delegation.get("joinContext") or {}).get("declared")}

    def lane_record(model, rec, helper_of, no_program):
        devals = {}
        for d in rec.dtypes():
            fact = rec.fact_of(d)
            helper = helper_of.get(d)

            def lines(records, _d=d):
                return tuple(sorted(t["line"] for t in records if _d in t["dtypes"]))

            key = (model.engine, id(rec), fact["line"], lines(rec.exprs), lines(rec.expr_sets), lines(rec.monoids),
                   lines(rec.templates), lines(rec.tokens), tuple(helper or ()))
            if key not in cache:
                cache[key] = eval_dtype(model, rec, d, helper)
            devals[d] = cache[key]
        record = lane_row_record(devals, no_program)
        _add_helper_builds(record, guards)
        for g in record["groups"]:
            _add_helper_builds(g, guards)
        return record

    for name in rf.order:
        rec = rf.rows[name]
        if not rec.facts:
            continue
        have = set(rec.dtypes())
        no_program = [d for d in (expected or {}).get(name, ()) if d not in have]
        entry = {"kinds": sorted(set(f["kind"] for f in rec.facts)), "lanes": {}, "backends": {},
                 "noProgramDtypes": no_program, "platformHelper": {}, "platformHelperSources": {}}
        deleg = dict((bname, delegation_row_record(backend, rec, rf.has_regions, no_program, bname, mapping_ctx))
                     for bname, backend in backends.items())
        sources = {}
        platform_rejection_active = (engine_map or {}).get("platformHelperRejectionActive", True)
        if platform_rejection_active:
            for d in rec.dtypes():
                if not _reaches_platform(rec, d, rf.has_regions):
                    continue
                sources[d] = [{"label": b, "provider": "registerDelegationBackend", "laneEngine": backends[b].get("engine"),
                               "engine": backend_engine.get(b.lower()),
                               "state": "HOLDS" if deleg[b]["dtypeVerdicts"].get(d) == DELEGATED else "CONDITIONAL"}
                              for b in eager if deleg[b]["dtypeVerdicts"].get(d) in (DELEGATED, CONDITIONAL)]
        if derived and sources:
            first = {}
            excl = {}
            for dp in derived:
                if dp.get("centrallySkipped"):
                    # platformHelperRejection skips this engine unasked (read_centrally_skipped_engines): its helper is never
                    # the platform helper native picks, so it preempts no lane and is no source of this row
                    continue
                model = models.get(dp["laneEngine"]) if dp["laneEngine"] else None
                if model is None:
                    continue
                delegation_only = dict((d, [s["label"] for s in lst] or None) for d, lst in sources.items())
                state = HELPER_STATE.get(lane_record(model, rec, delegation_only, no_program)["verdict"])
                if state is not None and dp.get("filters"):
                    # the provider's own exclusions (armDerivedEagerHelpers.cpp), applied after the lane admits the row
                    excl[dp["label"]] = acl_derived_filter(rec, model, dp["filters"])
                    if excl[dp["label"]]["excluded"] is True:
                        state = None
                    elif excl[dp["label"]]["conditions"] and state == "HOLDS":
                        state = "CONDITIONAL"
                first[dp["label"]] = state
            excluded_by = dict((label, {"decidedBy": e["decidedBy"], "trace": e["trace"]})
                               for label, e in excl.items() if e["excluded"] is True)
            if excluded_by:
                entry["helperExclusions"] = excluded_by
            for d, lst in sources.items():
                claimed = set(s["engine"] for s in lst if s.get("engine"))
                for dp in derived:
                    state = first.get(dp["label"])
                    if state is not None and dp["label"] not in claimed:
                        src = {"label": dp["label"], "provider": dp["provider"], "laneEngine": dp["laneEngine"],
                               "state": state}
                        if dp["label"] in excl:
                            src["exclusionConditions"] = excl[dp["label"]]["conditions"]
                            src["exclusionTrace"] = excl[dp["label"]]["trace"]
                            src["exclusionDecidedBy"] = excl[dp["label"]]["decidedBy"]
                        lst.append(src)
        for d, lst in sources.items():
            if lst:
                entry["platformHelper"][d] = [s["label"] for s in lst]
                entry["platformHelperSources"][d] = [dict(s) for s in lst]
        for engine, model in models.items():
            helper_of = {}
            for d, lst in sources.items():
                labels = [s["label"] for s in lst if not (s["provider"] != "registerDelegationBackend" and
                                                          s["laneEngine"] == engine)]
                helper_of[d] = labels or None
            entry["lanes"][engine] = lane_record(model, rec, helper_of, no_program)
        for bname, backend in backends.items():
            lane_rec = entry["lanes"].get(backend.get("engine")) if backend.get("engine") else None
            entry["backends"][bname] = combine_backend(lane_rec, deleg[bname])
            entry["backends"][bname]["delegationRecord"] = deleg[bname]
        rows[name] = entry
    return rows


def _reaches_platform(rec, d, has_regions):
    """Whether dtype d's group reaches platformHelperRejection: kind WINDOW, or a non-projected ATTENTION row."""
    fact = rec.fact_of(d)
    if fact is None or fact["kind"] not in PLATFORM_KINDS:
        return False
    if fact["kind"] == "ATTENTION" and has_regions:
        region = rec.region_of(d)
        return region is None or region["semantic"] is None
    return True


def platform_summary(rows, rf, eager):
    """The platform-helper section of a join result: the eager backends, the rows whose lanes became
    conditional on a helper (per backend), and the rows that reach the decline with no eager backend resolving them."""
    per_backend = dict((b, 0) for b in eager)
    with_helper = []
    reaching_without = []
    for name in rf.order:
        rec = rf.rows.get(name)
        if rec is None or not rec.facts:
            continue
        reaches = [d for d in rec.dtypes() if _reaches_platform(rec, d, rf.has_regions)]
        if not reaches:
            continue
        helper = rows.get(name, {}).get("platformHelper", {})
        if helper:
            with_helper.append(name)
            for b in sorted(set(x for names in helper.values() for x in names)):
                per_backend[b] += 1
        else:
            reaching_without.append(name)
    return {"source": "three deferred providers: (i) the DELEGATED / CONDITIONAL verdict of an eager delegation backend "
                      "(registerDelegationBackend registers one DerivedDelegationHelper per resolved row); (ii) the "
                      "CPU-MLIR eager helpers (ENGINE_MLIR) and (iii) the ACL derived eager helpers (ENGINE_ARM): one "
                      "helper per row the provider's lane admits for at least one dtype "
                      "(eagerRowsAdmittedOnLane), IMPLEMENTED holds / CONDITIONAL conditional / "
                      "COLUMNS_UNDECLARED undeclared; an engine platformHelperRejection skips unasked "
                      "(derivedProviders[].centrallySkipped) is no source: its helper declines no row on any lane",
            "eagerBackends": eager, "rowsWithHelperPerBackend": per_backend, "rowsWithHelper": len(with_helper),
            "rowsReachingWithoutHelper": reaching_without}


def summarize(rows, models, delegation):
    out = {"rows": len(rows), "lanes": {}, "backends": {}}
    for engine in models:
        counts = dict((v, 0) for v in VERDICTS)
        empty = 0
        for entry in rows.values():
            r = entry["lanes"][engine]
            counts[r["verdict"]] += 1
            if r["verdict"] == IMPLEMENTED and r["emptyClosure"]:
                empty += 1
        out["lanes"][engine] = dict(counts, emptyClosureRows=empty)
    for bname in (delegation or {}).get("backends", {}):
        counts = dict((v, 0) for v in VERDICTS)
        for entry in rows.values():
            counts[entry["backends"][bname]["verdict"]] += 1
        out["backends"][bname] = counts
    return out


def _backend_summary(backend):
    """The delegation backend as a join result states it: family, engine, build guard, mapping count and -- when the
    central describers were read (prepare_delegation) -- `attributeResolution`, the inventory of the mappings that never
    resolve their region or whose attribute names cannot be decided, each with its own registration push site and builder."""
    out = {"family": backend.get("family"), "engine": backend.get("engine"), "sdkGuard": backend.get("sdkGuard"),
           "mappings": len(backend["mappings"])}
    inventory = attribute_resolution_inventory(backend["mappings"])
    if inventory is not None:
        out["attributeResolution"] = inventory
    return out


def dtype_vocabulary_record(rf, expected=None):
    """The dtype keys of one chip's join: the status of the census dtype codes (DTYPE_VOCABULARY, bound by check_dtype_vocabulary),
    how many joined rows state each code (a row states the dtypes of its ROWFACT groups and its descriptor dtypes,
    COVERAGE_EXPECTED), the codes no row states, and the labels a row states that the table does not hold.  A storage type with no
    KDT mask bit (nativeCoverageDtypes: FP8, UTF*) is never swept by the lane census, so no row states it; the record says so
    where a verdict key would otherwise be missing without a word."""
    states = dict((code, 0) for code in DTYPE_LABELS)
    other = {}
    keyed = {}
    for name in rf.order:
        rec = rf.rows[name]
        if not rec.facts:
            continue
        # A keyed row's cell ("F32>I64") states its swept dtype once, however many targets it has; the pairs are listed apart.
        stated = set()
        for d in set(rec.dtypes()) | set((expected or {}).get(name, ())):
            base, target = split_cell_label(d)
            if target is not None:
                keyed[d] = keyed.get(d, 0) + 1
            stated.add(base)
        for d in stated:
            if d in states:
                states[d] += 1
            else:
                other[d] = other.get(d, 0) + 1
    vocab = DTYPE_VOCABULARY
    out = {"status": vocab["status"], "rowsStating": states, "otherLabels": other, "keyedCells": keyed,
           "unstated": [code for code, n in states.items() if n == 0]}
    if vocab["status"] in ("READ", "MISMATCH"):
        out.update(file=vocab["file"], nativeOnly=list(vocab["nativeOnly"]), unboundBits=list(vocab["unboundBits"]),
                   opaque=dict(vocab["opaque"]))
        if vocab.get("problems"):
            out["problems"] = dict(vocab["problems"])
    else:
        out["reason"] = vocab.get("reason")
    return out


def run_join(rf, models, errors, delegation=None, expected=None, engine_map=None, facts_path=None,
             lane_facts_source=None, mapped_calls_source=None):
    """The join of one chip's facts."""
    rows = join_rows(rf, models, delegation, expected, engine_map)
    derived = derived_providers(engine_map, models)
    return {"format": FORMAT, "chip": rf.chip, "factsFile": facts_path, "artifactDeclared": rf.artifact_declared,
            "hasRegions": rf.has_regions, "lanesNotRead": errors, "laneVocabulary": rf.vocab.describe(),
            "dtypeVocabulary": dtype_vocabulary_record(rf, expected),
            "laneFactsSource": lane_facts_source, "mappedCallsSource": mapped_calls_source,
            "laneFacts": dict((e, m.facts(rf.vocab)) for e, m in models.items()),
            "backends": dict((b, _backend_summary(v)) for b, v in (delegation or {}).get("backends", {}).items()),
            "unresolvedDelegation": (delegation or {}).get("unresolved", []),
            "platformHelper": dict(platform_summary(rows, rf, eager_backends(delegation) + [
                dp["label"] for dp in derived]), engineMap=engine_map, derivedProviders=derived),
            "violations": rf.violations, "rows": rows, "summary": summarize(rows, models, delegation)}


# ---------------------------------------------------------------------------
# census
# ---------------------------------------------------------------------------
class Census(object):
    def __init__(self):
        self.chip = None      # from the report's own ROWFACTS_ARTIFACT line
        self.row_state = {}   # engine -> row -> {"state", "compiled", "nativeRegion", "dtypes"}
        self.cells = {}       # engine -> row -> dtype -> (verdict, cause, detail)
        self.expected = {}    # row -> [dtype]
        self.lanes = []
        self.checkable = []
        self.derived_states = []  # engines whose row states were derived from cells
        self.profile_evidence = {}  # engine -> row -> {"named": {condition}, "probe": bool} from COVERAGE_PROFILE
        self.helper_engines = {}    # N of `registered engine N platform helper whenever ...` -> number of cells
        self.helper_lanes = {}      # N -> {lane: cells} of the same decline cells
        self.lane_profiles = {}     # lane -> [profile id] of its COVERAGE_LANE_PROFILES line (coverageDeviceProfiles ids)
        self.checkable_profiles = {}  # lane -> n of its `COVERAGE_CHECKABLE_LANE <lane> <kind> profiles=<n>` line
        # v12: COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE <vendor> <engine> <row> <dtype> <reason> of the eager vendors
        self.eager_declines = []
        # v15 (F8): COVERAGE_LANE_ROUTES <engine> <kind> translated=N mapped_translate=N delegated=N native=N declined=N
        # (KernelLaneCoverage.cpp:2721), the aggregate of the row sweep's per-cell route; a count the line does not state as
        # an integer is None, never a guess
        self.lane_routes = {}       # engine -> {"kind", "translated", "mappedTranslate", "delegated", "native", "declined"}
        # v15 (F8): the cells.json the census writes beside its report (KernelLaneCoverage.cpp:3041); None when there is none
        self.cells_json = None      # the path that was read
        self.cell_routes = None     # lane -> row -> dtype -> {identity: route} (rows that identities[].row names)
        self.cell_detail = {}       # (lane, identity, dtype) -> {"route", "verdict", "cause", "reason", "routePolicy"}
        self.identity_rows = {}     # identity -> row ("-" when no row names the identity)
        self.identity_kinds = {}    # identity -> "DECLARABLE" | "LEGACY" (identities[].kind)
        # the rowCells array: one object per COVERAGE line, keyed by the line's own (lane, row, dtype); None when cells.json
        # carries none (a census of identity cells only)
        self.row_cells = None       # lane -> row -> dtype -> {"verdict", "route", "cause", "reason", "productionAdmitted", ...}


_HELPER_ENGINE = re.compile(r"registered engine (\d+) platform helper whenever the helper accepts the call")

# v15 (F8): the routes of a census cell (LaneKind.h LaneRouteClass; laneRouteClassName) and the schema of cells.json
LANE_ROUTES = ("TRANSLATED", "MAPPED_TRANSLATE", "DELEGATED", "NATIVE_SUPPLY", "NONE")
MAPPED_ROUTES = frozenset(("DELEGATED", "MAPPED_TRANSLATE"))  # a resolved ProgramApiMapping ran (LaneKind.h)
CELLS_JSON_SUFFIX = ".cells.json"
CELLS_JSON_SCHEMA = 1
IDENTITY_KINDS = ("DECLARABLE", "LEGACY")  # identities[].kind (KernelLaneCoverage.cpp: identity.legacy ? "LEGACY" : "DECLARABLE")
LANE_VERDICTS = ("CENTRAL_TYPED_ADMISSION", "SUPPLY", "DECLINE", "NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED")  # LaneCoverageVerdict
# The keys and types of one rowCells object: the COVERAGE line's own tokens (`verdict`, `cause`), the cell's route and decline
# reason, the production flag, the call form of the admitted sample (COVERAGE_CALL_FORM: `callForm` and `callFormIArgs`, the
# "idx=val idx=val" spelling, "" when none) and whether the cell was probed with the operand dtypes it names.
ROW_CELL_KEYS = (("lane", str), ("row", str), ("dtype", str), ("verdict", str), ("route", str), ("cause", str),
                 ("reason", str), ("productionAdmitted", bool), ("callForm", str), ("callFormIArgs", str), ("probed", bool),
                 ("probeInputTypes", str), ("probeOutputTypes", str))


def _route_count(text):
    """A COVERAGE_LANE_ROUTES count: a non-negative integer, else None (the line does not state it)."""
    return int(text) if text is not None and re.match(r"^[0-9]+$", text) else None


def parse_lane_routes(raw):
    """`COVERAGE_LANE_ROUTES <engine> <kind> translated=N mapped_translate=N delegated=N native=N declined=N` ->
    (engine, record) or None."""
    p = raw.rstrip("\n").split(" ")
    if len(p) < 3:
        return None
    kv = dict(x.split("=", 1) for x in p[3:] if "=" in x)
    return p[1], {"kind": p[2], "translated": _route_count(kv.get("translated")),
                  "mappedTranslate": _route_count(kv.get("mapped_translate")),
                  "delegated": _route_count(kv.get("delegated")), "native": _route_count(kv.get("native")),
                  "declined": _route_count(kv.get("declined"))}


def read_cells_json(path, census):
    """Load the cells.json beside a census report into `census` (cell_routes, cell_detail, identity_rows).  The schema is
    KernelLaneCoverage.cpp:3041 (schemaVersion 1; identities[] {identity, row, ...}; cells[] {lane, identity, dtype, route,
    verdict, cause, reason, routePolicy, ...}).  A file that is not that schema is an error, never a partial read: a route
    the join cannot trust is evidence it must not use."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise JoinError("census cells.json %s cannot be read: %s" % (path, exc))
    if not isinstance(doc, dict) or doc.get("schemaVersion") != CELLS_JSON_SCHEMA:
        raise JoinError("census cells.json %s: schemaVersion %r is not %d (the reader only knows schema %d)" % (
            path, doc.get("schemaVersion") if isinstance(doc, dict) else None, CELLS_JSON_SCHEMA, CELLS_JSON_SCHEMA))
    identities, cells = doc.get("identities"), doc.get("cells")
    if not isinstance(identities, list) or not isinstance(cells, list):
        raise JoinError("census cells.json %s has no identities[] / cells[] arrays" % path)
    rows = {}
    kinds = {}
    for i, ident in enumerate(identities):
        if not isinstance(ident, dict) or not isinstance(ident.get("identity"), str) or not isinstance(
                ident.get("row"), str):
            raise JoinError("census cells.json %s: identities[%d] has no string `identity` and `row`" % (path, i))
        if ident.get("kind") not in IDENTITY_KINDS:
            raise JoinError("census cells.json %s: identities[%d] (%s) has kind %r, not one of %s" % (
                path, i, ident["identity"], ident.get("kind"), ", ".join(IDENTITY_KINDS)))
        if ident["identity"] in rows:
            raise JoinError("census cells.json %s: identity %s is listed twice" % (path, ident["identity"]))
        rows[ident["identity"]] = ident["row"]
        kinds[ident["identity"]] = ident["kind"]
    routes = {}
    detail = {}
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict) or not all(isinstance(cell.get(k), str) for k in ("lane", "identity", "dtype", "route")):
            raise JoinError("census cells.json %s: cells[%d] has no string lane / identity / dtype / route" % (path, i))
        if "probed" in cell and type(cell["probed"]) is not bool:
            raise JoinError("census cells.json %s: cells[%d] (%s %s %s) has a `probed` that is not a boolean" % (
                path, i, cell["lane"], cell["identity"], cell["dtype"]))
        if cell["route"] not in LANE_ROUTES:
            raise JoinError("census cells.json %s: cells[%d] (%s %s %s) has route %r, not one of %s" % (
                path, i, cell["lane"], cell["identity"], cell["dtype"], cell["route"], ", ".join(LANE_ROUTES)))
        if cell["identity"] not in rows:
            raise JoinError("census cells.json %s: cells[%d] names identity %s, which identities[] does not list" % (
                path, i, cell["identity"]))
        key = (cell["lane"], cell["identity"], cell["dtype"])
        if key in detail:
            raise JoinError("census cells.json %s: cells[%d] repeats the cell %s %s %s" % (path, i, *key))
        detail[key] = {"route": cell["route"], "verdict": cell.get("verdict"), "cause": cell.get("cause") or "",
                       "reason": cell.get("reason") or "", "routePolicy": cell.get("routePolicy") or "DEFAULT"}
        row = rows[cell["identity"]]
        if row != "-":
            routes.setdefault(cell["lane"], {}).setdefault(row, {}).setdefault(cell["dtype"], {})[cell["identity"]] = cell["route"]
    census.cells_json = path
    census.cell_routes = routes
    census.cell_detail = detail
    census.identity_rows = rows
    census.identity_kinds = kinds
    if "rowCells" in doc:
        census.row_cells = read_row_cells(path, doc["rowCells"])


def read_row_cells(path, raw):
    """{lane: {row: {dtype: object}}} of the `rowCells` array of a cells.json: one object per COVERAGE line (KernelLaneCoverage's
    row sweep), each with exactly the keys of ROW_CELL_KEYS and their types.  A missing key, a value of the wrong type, a route
    that is not one of LANE_ROUTES, a verdict that is not one of LANE_VERDICTS, or a cell listed twice is an error, never a
    partial read."""
    if not isinstance(raw, list):
        raise JoinError("census cells.json %s: rowCells is not an array" % path)
    out = {}
    for i, cell in enumerate(raw):
        if not isinstance(cell, dict):
            raise JoinError("census cells.json %s: rowCells[%d] is not an object" % (path, i))
        for key, kind in ROW_CELL_KEYS:
            if key not in cell:
                raise JoinError("census cells.json %s: rowCells[%d] has no `%s`" % (path, i, key))
            value = cell[key]
            if (kind is bool and type(value) is not bool) or (kind is str and not isinstance(value, str)):
                raise JoinError("census cells.json %s: rowCells[%d] has a `%s` that is not a %s (%r)" % (
                    path, i, key, "boolean" if kind is bool else "string", value))
        where = "%s %s %s" % (cell["lane"], cell["row"], cell["dtype"])
        if cell["route"] not in LANE_ROUTES:
            raise JoinError("census cells.json %s: rowCells[%d] (%s) has route %r, not one of %s" % (
                path, i, where, cell["route"], ", ".join(LANE_ROUTES)))
        if cell["verdict"] not in LANE_VERDICTS:
            raise JoinError("census cells.json %s: rowCells[%d] (%s) has verdict %r, not one of %s" % (
                path, i, where, cell["verdict"], ", ".join(LANE_VERDICTS)))
        slot = out.setdefault(cell["lane"], {}).setdefault(cell["row"], {})
        if cell["dtype"] in slot:
            raise JoinError("census cells.json %s: rowCells[%d] repeats the cell %s" % (path, i, where))
        slot[cell["dtype"]] = dict(cell)
    return out


def parse_census(lines):
    """ROWFACTS_ARTIFACT / COVERAGE / COVERAGE_ROW / COVERAGE_EXPECTED / COVERAGE_LANES / COVERAGE_CHECKABLE_LANE
    lines (KernelLaneCoverage.cpp: appendKernelLaneCoverageCellLine 1995, appendRowCoverageLine 2072, COVERAGE_CHECKABLE_LANE 2139,
    COVERAGE_EXPECTED 2593, COVERAGE_LANES 2748) and the profile sets of the lanes (COVERAGE_LANE_PROFILES
    <lane> <id>...; the `profiles=<n>` of a COVERAGE_CHECKABLE_LANE line); every other line is ignored."""
    census = Census()
    for raw in lines:
        raw = raw.rstrip("\n")
        if raw.startswith("COVERAGE_ROW "):
            p = raw.split(" ")
            if len(p) < 7:
                continue
            kv = dict(x.split("=", 1) for x in p[4:] if "=" in x)
            census.row_state.setdefault(p[1], {})[p[2]] = {
                "state": p[3], "compiled": int(kv.get("compiled", 0)), "nativeRegion": int(kv.get("nativeRegion", 0)),
                "dtypes": int(kv.get("dtypes", 0))}
        elif raw.startswith("COVERAGE_EXPECTED "):
            p = raw.split(" ")
            if len(p) == 3:
                census.expected.setdefault(p[1], []).append(p[2])
        elif raw.startswith("COVERAGE_LANES "):
            census.lanes = [x for x in raw[len("COVERAGE_LANES "):].split(",") if x]
        elif raw.startswith("COVERAGE_CHECKABLE_LANE "):
            parts = raw.split(" ")
            census.checkable.append(parts[1])
            for token in parts[2:]:
                pm = re.match(r"^profiles=(\d+)$", token)
                if pm is not None:
                    census.checkable_profiles[parts[1]] = int(pm.group(1))
        elif raw.startswith("COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE "):
            p = raw.split(" ", 5)
            if len(p) == 6:
                census.eager_declines.append({"vendor": p[1], "engine": p[2], "row": p[3], "dtype": p[4], "reason": p[5]})
        elif raw.startswith("COVERAGE_LANE_PROFILES "):
            parts = raw.split(" ")
            census.lane_profiles[parts[1]] = [x for x in parts[2:] if x]
        elif raw.startswith("COVERAGE_LANE_ROUTES "):
            routes = parse_lane_routes(raw)
            if routes is not None:
                census.lane_routes[routes[0]] = routes[1]
        elif raw.startswith(ARTIFACT_PREFIX):
            census.chip = raw[len(ARTIFACT_PREFIX):].strip()
        elif raw.startswith("COVERAGE_PROFILE "):
            p = raw.split(" ", 7)
            if len(p) < 7:
                continue
            ev = _cell_evidence(p[5], p[6], p[7] if len(p) > 7 else "")
            if ev is not None:
                slot = census.profile_evidence.setdefault(p[1], {}).setdefault(p[3], {"named": set(), "probe": False})
                if ev[0] == "PROBE":
                    slot["probe"] = True
                else:
                    slot["named"].add(ev[1])
        elif raw.startswith("COVERAGE "):
            p = raw.split(" ", 5)
            if len(p) < 5:
                continue
            detail = p[5].split(" ", 1)[1] if len(p) > 5 and " " in p[5] else ""
            census.cells.setdefault(p[1], {}).setdefault(p[2], {})[p[3]] = (
                p[4], p[5].split(" ", 1)[0] if len(p) > 5 else "", detail)
            he = _HELPER_ENGINE.search(detail)
            if he:
                n = int(he.group(1))
                census.helper_engines[n] = census.helper_engines.get(n, 0) + 1
                lane_cells = census.helper_lanes.setdefault(n, {})
                lane_cells[p[1]] = lane_cells.get(p[1], 0) + 1
    for engine, rows in census.cells.items():
        if engine in census.row_state:
            continue
        census.derived_states.append(engine)
        states = census.row_state.setdefault(engine, {})
        for row, cells in rows.items():
            compiled = sum(1 for c in cells.values() if c[0] == "CENTRAL_TYPED_ADMISSION")
            region = sum(1 for c in cells.values() if c[0] == "SUPPLY")
            unverified = sum(1 for c in cells.values() if c[0] == "DEVICE_BUILD_UNVERIFIED")
            deferred = sum(1 for c in cells.values() if c[0] == "NATIVE_DEFERRED")
            if compiled:
                state = "IMPLEMENTED"
            elif region:
                state = "NATIVE_REGION"
            elif unverified:
                state = "DEVICE_UNVERIFIED"
            elif deferred == len(cells):
                state = "NATIVE_DEFERRED"
            else:
                state = "NATIVE"
            states[row] = {"state": state, "compiled": compiled, "nativeRegion": region, "dtypes": len(cells)}
    return census


def load_census(path, chip=None):
    """The census of one report.  The chip is the report's own ROWFACTS_ARTIFACT line, or `chip`; both present
    and different is an error; neither is an error."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        census = parse_census(f)
    if census.chip is not None and chip is not None and census.chip != chip:
        raise JoinError("census %s: ROWFACTS_ARTIFACT %s disagrees with the requested chip %s" % (
            path, census.chip, chip))
    census.chip = census.chip if census.chip is not None else chip
    if census.chip is None:
        raise JoinError("census %s has no ROWFACTS_ARTIFACT line and no :CHIP was given" % path)
    if census.chip not in CHIPS:
        raise JoinError("census %s: chip %r is not one of %s" % (path, census.chip, ", ".join(CHIPS)))
    # v15 (F8): the per-cell route the census writes beside its report (`<report>.cells.json`); a census without it keeps
    # only the COVERAGE_LANE_ROUTES aggregate, which decides only the lanes whose `delegated` count is 0
    cells_path = path + CELLS_JSON_SUFFIX
    if os.path.isfile(cells_path):
        read_cells_json(cells_path, census)
        if census.row_cells is not None:
            check_row_cells(cells_path, census)
            # every row-keyed reading goes through the rowCells object of the cell: the lane half's (verdict, cause, text) too
            for lane, rows in census.cells.items():
                for row, dtypes in rows.items():
                    for dtype, (verdict, cause, detail) in list(dtypes.items()):
                        reason = census.row_cells[lane][row][dtype]["reason"]
                        dtypes[dtype] = (verdict, cause, reason if verdict != "CENTRAL_TYPED_ADMISSION" and reason else detail)
    return census


def check_row_cells(path, census):
    """rowCells holds exactly one object per COVERAGE line (KernelLaneCoverageTest asserts the two counts are equal): a (lane, row,
    dtype) with a COVERAGE line and no rowCells object, a rowCells object no COVERAGE line states, or a pair that disagrees on the
    verdict or the cause token is an error.  A row the census has lines for must not fall back to any other reading of its route."""
    problems = []
    for lane, rows in sorted(census.cells.items()):
        for row, dtypes in sorted(rows.items()):
            for dtype, (verdict, cause, _detail) in sorted(dtypes.items()):
                cell = census.row_cells.get(lane, {}).get(row, {}).get(dtype)
                if cell is None:
                    problems.append("COVERAGE %s %s %s has no rowCells object" % (lane, row, dtype))
                elif cell["verdict"] != verdict or re.sub(r"\s", "_", cell["cause"]) != cause:
                    problems.append("COVERAGE %s %s %s is %s %s, its rowCells object %s %s" % (
                        lane, row, dtype, verdict, cause or "-", cell["verdict"], cell["cause"] or "-"))
    for lane, rows in sorted(census.row_cells.items()):
        for row, dtypes in sorted(rows.items()):
            for dtype in sorted(dtypes):
                if dtype not in census.cells.get(lane, {}).get(row, {}):
                    problems.append("rowCells %s %s %s has no COVERAGE line" % (lane, row, dtype))
    if problems:
        raise JoinError("census cells.json %s: rowCells does not hold one object per COVERAGE line (%d problem%s): %s%s" % (
            path, len(problems), "" if len(problems) == 1 else "s", "; ".join(problems[:5]),
            "; ..." if len(problems) > 5 else ""))


def parse_declaration(lines, expr_enum=None):
    """PRIMITIVE_DECL <engine> <EXPR|TENSOR> <name> <verdict> and PRIMITIVE_CLOSURE ROW <row> EXPR <list> TENSOR
    <list> lines of the primitive declaration report.  expr_enum: {exprOpName: ExprOp enumerator}."""
    expr_enum = expr_enum or {}
    decl = {"prims": {}, "closure": {}}
    for raw in lines:
        if raw.startswith("PRIMITIVE_DECL "):
            p = raw.rstrip("\n").split(" ")
            if len(p) >= 5:
                name = expr_enum.get(p[3], p[3].upper()) if p[2] == "EXPR" else p[3]
                decl["prims"].setdefault(p[1], {})[(p[2], name)] = p[4]
        elif raw.startswith("PRIMITIVE_CLOSURE ROW "):
            p = raw.rstrip("\n").split(" ")
            if len(p) >= 7 and p[3] == "EXPR" and p[5] == "TENSOR":
                exprs = [] if p[4] == "-" else [expr_enum.get(x, x.upper()) for x in p[4].split(",")]
                tensors = [] if p[6] == "-" else p[6].split(",")
                # v15 (F6): the markers at the end of the line (KernelPrimitiveConformance.cpp:3880-3908): `UNDERIVED:<reason>`
                # (no path admits the row: it has no derivable central program) and `EXPR_UNDERIVED:<reason>` (the EXPR list is
                # not known to be complete)
                markers = dict((m.split(":", 1)[0], m.split(":", 1)[1]) for m in p[7:] if m.startswith(
                    ("UNDERIVED:", "EXPR_UNDERIVED:")))
                decl["closure"][p[2]] = {"exprs": exprs, "tensors": tensors, "underived": markers.get("UNDERIVED"),
                                         "exprUnderived": markers.get("EXPR_UNDERIVED")}
    return decl


def load_declaration(path, expr_enum=None):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_declaration(f, expr_enum)


# Census evidence for a named condition: the cause token or the decline text of a cell that the join cannot see.
_CENSUS_CONDITIONS = [
    ("detail", re.compile(r"approximate-transcendental permission"), "APPROX_TRANSCENDENTAL"),
    ("detail", re.compile(r"routing policy rule"), "ROUTING_POLICY"),
    ("detail", re.compile(r"exact only to "), "FOLD_ELEMENT_COUNT"),
    ("detail", re.compile(r"float comparisons are not IEEE-exact"), "DEVICE_PROFILE"),
    ("detail", re.compile(r"platform helper whenever the helper accepts the call"), "PLATFORM_HELPER"),
    ("cause", re.compile(r"^DEVICE_BUILD_UNVERIFIED"), "DEVICE_PROFILE"),
]
_PROBE_DETAIL = re.compile(r"ADR-0141 probe: ")


def _cell_evidence(verdict, cause, detail):
    """('NAMED', condition) | ('PROBE', None) | None for one non-admitted census cell."""
    if _PROBE_DETAIL.search(detail) or cause == "EMISSION_DEFECT":
        return "PROBE", None
    for field, pat, name in _CENSUS_CONDITIONS:
        if pat.search(detail if field == "detail" else cause):
            return "NAMED", name
    return None


def _census_evidence(cells):
    """({condition: [dtype]}, [probe dtype], [unexplained 'dtype:cause']) of the non-admitted cells."""
    named = {}
    probe = []
    unexplained = []
    for dtype, (verdict, cause, detail) in sorted(cells.items()):
        if verdict == "CENTRAL_TYPED_ADMISSION" or cause == "CENTRAL_NO_PROGRAM":
            continue
        ev = _cell_evidence(verdict, cause, detail)
        if ev is None:
            unexplained.append("%s:%s" % (dtype, cause or verdict))
        elif ev[0] == "PROBE":
            probe.append(dtype)
        else:
            named.setdefault(ev[1], []).append(dtype)
    return named, probe, unexplained


def _live_status(prim):
    """True / False / None (conditional) of a primitive under no assumption."""
    if prim.atoms:
        return None
    return prim.fn({})[0] == IMPL


def lane_drift(model, decl):
    """[(type, name, census verdict, live verdict)] of the primitives the census's PRIMITIVE_DECL lines for this
    lane declare differently from the live source (an implementing verdict against a declining one)."""
    out = []
    for (kind, name), cv in sorted((decl["prims"].get(model.engine) or {}).items()):
        table = model.expr if kind == "EXPR" else model.tensor
        prim = table.get(name)
        if prim is None:
            continue
        live = _live_status(prim)
        if live is None:
            continue
        if (cv in IMPL_VERDICTS) != live:
            out.append((kind, name, cv, "IMPL" if live else "NOT"))
    return out


def row_needs(rec, model, decl):
    """The (type, name) primitives a row needs on a lane: its tokens at the lane's presentation, its ROWEXPR ops
    (or the census closure's EXPR list)."""
    needs = set()
    for t in rec.tokens:
        if t["presentation"] == model.presentation:
            for tok in t["answer"]["tokens"]:
                needs.add(("TENSOR", tok))
    exprs = rec.expr_ops()
    for t in rec.templates:
        if t["presentation"] == model.presentation:
            exprs |= set(t["answer"]["items"])
    if not exprs and decl is not None and rec.name in decl["closure"]:
        exprs = set(decl["closure"][rec.name]["exprs"])
    for e in exprs:
        needs.add(("EXPR", e))
    return needs


def classify(engine, row, jrec, cstate, cells, rec=None, model=None, decl=None, drift=None, profile=None):
    """(class, detail) of one disagreement between the join and the census of (engine, row).  Over-claim: the join
    says IMPLEMENTED or conditional-implemented and the census declines; under-claim: the census says IMPLEMENTED
    and the join does not.  The class is exactly one of CROSSCHECK_CLASSES (or NAMED_CONDITION:<names>).
    profile: the COVERAGE_PROFILE evidence of the row ({"named": {...}, "probe": bool}), which explains a decline
    whose aggregate cell carries only a template cause."""
    census_impl = cstate["state"] == "IMPLEMENTED"
    jv = jrec["verdict"]
    named, probe, unexplained = _census_evidence(cells)
    if profile and not census_impl and unexplained:
        for c in profile["named"]:
            named.setdefault(c, []).append("profile")
        if profile["probe"]:
            probe.append("profile")
        unexplained = []
    if jv == KIND_NOT_DECLARED:
        return C_KIND, "join KIND_NOT_DECLARED (%s)" % ", ".join(sorted(set(b["cause"] for b in jrec["blockedBy"])))
    if jv == FACTS_MISSING:
        return C_DEFECT, "row facts incomplete: %s" % ", ".join(sorted(set(b["cause"] for b in jrec["blockedBy"])))
    over = not census_impl
    # v15 (F6): a row whose PRIMITIVE_CLOSURE is UNDERIVED because no path admits it even with every token emitted (lrn's empty
    # epilogue, linear_copy's byte copy) has no derivable central program.  The census admits none either (no
    # CENTRAL_TYPED_ADMISSION cell: `over`), whether it lists a decline per dtype (cpu_mlir, hexagon, triton), a native supply
    # for a dtype (openvino's F64 NATIVE_SLOT: the lane runs the native op, which is not a central program) or no per-dtype
    # cell at all (a checkable lane: acl, nnapi).  The join's IMPLEMENTED comes from the row's rendered tokens, a program that
    # does not exist: the closed class NO_PROGRAM, the same answer a ROWUNDERIVED row gets (the FORMAT 2 form of the same fact)
    underived = ((decl or {}).get("closure", {}).get(row) or {}).get("underived")
    if over and F6_NO_PROGRAM_CLOSURE and underived is not None and underived.startswith(UNDERIVED_DECLINED):
        return C_NO_PROGRAM, ("the row's PRIMITIVE_CLOSURE is UNDERIVED (%s), so it has no central program, and the census "
                              "admits none on this lane (row state %s: %d decline, %d native-supply cell(s))" % (
                                  underived, cstate["state"], sum(1 for c in cells.values() if c[0] == "DECLINE"),
                                  sum(1 for c in cells.values() if c[0] == "SUPPLY")))
    if over and (named or probe) and not unexplained:
        if probe:
            return C_PROBE, "census declines %s at the emission probe%s" % (
                ",".join(probe), "; named evidence %s" % ",".join(sorted(named)) if named else "")
        return C_NAMED + ":" + ",".join(sorted(named)), "census declines every dtype through the named condition"
    if drift is not None and rec is not None and model is not None:
        needs = row_needs(rec, model, decl)
        hit = [d for d in drift if (d[0], d[1]) in needs and ((d[2] in IMPL_VERDICTS) == (not over))]
        if hit:
            return C_DRIFT, "census PRIMITIVE_DECL differs from the live source on %s" % ", ".join(
                "%s:%s(census %s, source %s)" % h for h in hit[:6])
    if over:
        return C_DEFECT, "join %s, census %s; unexplained census cells: %s" % (
            jv, cstate["state"], ", ".join(unexplained[:6]) or "none")
    if jrec.get("sealBlocked"):
        return C_SEAL, "blocked only by composites the lane derives at table seal: %s" % ", ".join(
            sorted(set(b["primitive"] for b in jrec["blockedBy"] if b.get("seal"))))
    return C_DEFECT, "join %s, census IMPLEMENTED; blocked by %s" % (
        jv, ", ".join("%s(%s)" % (b["primitive"], b["cause"]) for b in jrec["blockedBy"][:6]) or "nothing")


def defect_reading(direction, jrec, causes):
    """Why a DEFECT exists, from what the join and the census each state."""
    if direction == "overClaims":
        if jrec.get("expandedFlushPairs"):
            return ("EXPANDED_REDUCE_FLUSH_LEGALITY: in the worlds where the device flushes (DEVICE_COMPARISONS_FLUSH "
                    "HOLDS, or the flushing branch of a PER_DEVICE lane) the join holds REDUCE_EXPANDED for %s, so "
                    "the flush rule leaves the pair(s) alone; today's admission asks the 3-argument legality(op, "
                    "monoid, accumulator) for an EXPANDED call too (KernelTemplates.h ~3541 and ~3797; a separate "
                    "worker is fixing it) and declines them -- expected evidence, not a join bug" %
                    ", ".join(jrec["expandedFlushPairs"][:4]))
        if causes and all(c.startswith("TEMPLATE:") or c == "CENTRAL_NO_PROGRAM" for c in causes):
            return ("TEMPLATE_VARIANT: the census declines at a template variant (%s); the row facts name the "
                    "program kind and its tokens, not the template variant" % ", ".join(
                        c for c in causes if c.startswith("TEMPLATE:")))
        if any(c.startswith("NATIVE_SLOT:") for c in causes):
            return ("NATIVE_SLOT: the census runs the row as a native slot on this lane; the compiled admission that "
                    "declines it is not a program fact of the row")
        if not causes:
            return ("NO_CENSUS_CAUSE: the census declines the row on this lane but lists no per-dtype COVERAGE cell "
                    "with a cause, so no census statement explains the join's implemented verdict")
        return "UNCLASSIFIED: the census causes %s are not a named condition or an emission-probe decline" % (
            ", ".join(causes))
    blockers = jrec.get("blockedBy", [])
    kinds = sorted(set(b["primitive"].split(":")[0] for b in blockers))
    if kinds == ["EXPR"]:
        return ("ROWEXPR_SUPERSET: ROWEXPR is the row-level closure, the union over every program of the row; the "
                "census admits dtype groups whose program needs a subset, and %s is blocked on this lane" %
                ", ".join(b["primitive"] for b in blockers[:4]))
    return "PRIMITIVE_BLOCKED: the join's blockers %s decline a row the census admits" % (
        ", ".join("%s(%s)" % (b["primitive"], b["cause"]) for b in blockers[:4]) or "none")


# exprOpIsFloatPredicate (KernelExprEmitter.h:540-551): on a flushing device a float walk's comparison or truth test
# is emitted through the central bit-pattern predicate (routesPredicateOnBits, :556-559), so the lane's own CMP_*
# statement is never asked; a lane-mapped MIN / MAX is expanded (composedBody, :1410-1432).
FLOAT_PREDICATES = ("CMP_LT", "CMP_LE", "CMP_GT", "CMP_GE", "CMP_EQ", "CMP_NE", "TRUTH")


def claim_cause(claim):
    """(cause, flush) of one over- / under-claim row of a lane.  cause: what the join states (its verdict and what
    blocks it, or the census causes of an over-claim); flush: whether DEVICE_COMPARISONS_FLUSH explains the
    disagreement -- FLUSH_EXPLAINS when a blocker is a float predicate, a MIN / MAX or a MAX / MIN / ARGMAX / ARGMIN
    monoid pair (the primitives the flush stops asking of the lane or expands), FLUSH_LATENT when the join's blockers
    are other but the row's expression closure holds one of those ops, else FLUSH_NOT_INVOLVED."""
    blockers = claim.get("blockedBy", [])
    prims = [b.split("(", 1)[0] for b in blockers]
    causes = [b[b.index("(") + 1:-1] for b in blockers if "(" in b]
    if claim["direction"] == "underClaims":
        if claim["join"] in (KIND_NOT_DECLARED, FACTS_MISSING):
            cause = "%s:%s" % (claim["join"], ",".join(sorted(set(causes))) or "-")
        elif claim["join"] == COLUMNS_UNDECLARED:
            cause = "COLUMNS_UNDECLARED:%s" % (",".join(claim.get("missingColumns", [])) or "-")
        else:
            cause = "%s:%s" % (claim["join"], ",".join(sorted(set(p.split(":")[0] for p in prims))) or claim["class"])
    else:
        cause = "census:%s" % (",".join(sorted(set(x.split(":")[0] for x in claim.get("censusCauses", [])))) or
                               "no cause cell")
    direct = [p for p in prims if p.startswith("EXPR:") and (p[5:] in FLOAT_PREDICATES or p[5:] in FLUSH_MIN_MAX)]
    direct += [p for p in prims if p.startswith("MONOID:") and p[7:].split("@")[0] in FLUSH_MONOIDS]
    if FLUSH in causes:
        direct.append(FLUSH)
    if direct:
        return cause, "FLUSH_EXPLAINS:" + ",".join(sorted(set(direct))[:3])
    ops = set(claim.get("closureExprs", ())) | set(claim.get("rowExprs", ()))
    predicates = sorted(ops & set(FLOAT_PREDICATES))
    min_max = sorted(ops & set(FLUSH_MIN_MAX))
    if predicates or min_max:
        kind = "PREDICATE_AND_MIN_MAX" if predicates and min_max else ("PREDICATE" if predicates else "MIN_MAX")
        return cause, "FLUSH_LATENT_%s:%s" % (kind, ",".join(predicates + min_max))
    return cause, "FLUSH_NOT_INVOLVED"


def claim_cause_table(claims):
    """{direction: {"cause | flush class": count}, "underClaimsByKind": {kinds: count}} of the over- and
    under-claim rows of one lane."""
    out = {"overClaims": {}, "underClaims": {}, "underClaimsByKind": {}}
    for c in claims:
        cause, flush = claim_cause(c)
        key = "%s | %s" % (cause, flush.split(":")[0])
        out[c["direction"]][key] = out[c["direction"]].get(key, 0) + 1
        if c["direction"] == "underClaims":
            kinds = ",".join(c.get("kinds", [])) or "-"
            out["underClaimsByKind"][kinds] = out["underClaimsByKind"].get(kinds, 0) + 1
    return out


# The lanes whose MAPPED_CALL cells stay out of the comparison while the lane model lists no member of the part (the
# coverage_source lane facts have no MAPPED_CALL member yet: every such member is an undecided named condition).  v7:
# a member the lane model lists is decided by its profile evaluation and is no longer in this class.
MAPPED_CALL_LANES = ("nnapi", "acl")
_MEMBER_ATOM_PREFIXES = ("LANE_CAPABILITY:", PER_CALL_PREFIX, PER_DEVICE_PREFIX)


def mapped_call_members(engine, model, jrec):
    """["MAPPED_CALL:<regionKey>:<api>:<entry>"] a cell's row record is conditional on, for a MAPPED_CALL_LANES lane
    whose model lists no such member (the lane-side fact is UNDECIDABLE); [] otherwise (a member the lane model lists
    is decided by its profile evaluation, a lane model that carries the family decides its members itself)."""
    if engine not in MAPPED_CALL_LANES:
        return []
    out = set()
    for cond in jrec.get("conditions", ()):
        for prefix in _MEMBER_ATOM_PREFIXES:
            if cond.startswith(prefix):
                cond = cond[len(prefix):]
                break
        if cond.startswith(MAPPED_CALL + ":") and model.fact(cond)["verdict"] == "UNDECIDABLE":
            out.add(cond)
    return sorted(out)


def _new_stats(engine, census):
    return {"rows": 0, "classes": {}, "agree": 0, "agreeUnderCondition": 0, "overClaims": 0, "underClaims": 0,
            "overClaimsByClass": {}, "underClaimsByClass": {}, "defects": 0,
            "columnsUndeclaredVsCensusImplemented": 0, "columnsUndeclaredVsCensusDeclines": 0,
            "dtypeJoinImplementedCensusDeclines": 0, "dtypeJoinDeclinesCensusAdmits": 0,
            "dtypeNoProgramDeclined": 0, "emptyClosureRows": 0, "probeEmission": [], "laneSourceDrift": {},
            "claimRows": [], "mappedCall": [], "namedConditionCells": {},
            "censusRowStatesDerived": engine in census.derived_states}


def _count(stats, cls):
    check_class(cls)
    stats["classes"][cls] = stats["classes"].get(cls, 0) + 1


def declared_profile_set(declared, lane, chip):
    """The profiles coverageDeviceProfiles(lane) can hold on the chip's native artifact, from the declared sources:
    {"canonical": [{"id", "where"}], "registered": [{"id", "pattern" (compiled regex of the ids it registers, None when
    its id is not read), "where", "scope"}], "notBuilt": [{"id", "where", "why"}]}; None when the engine names no profile
    source.  A registration whose scope on the chip is unknown (registration_scope) is in `registered`."""
    entry = declared["engines"].get(_engine_key(lane))
    if entry is None:
        return None
    registered, not_built = [], []
    for p in entry["registered"]:
        state, why = registration_scope(declared, p, chip)
        if state == "not-built":
            not_built.append({"id": p["id"], "where": p["where"], "why": why})
        else:
            registered.append({"id": p["id"], "pattern": id_pattern(p.get("idAlts")), "where": p["where"],
                               "scope": state})
    return {"canonical": [{"id": p["id"], "where": p["where"]} for p in entry["canonical"]], "registered": registered,
            "notBuilt": not_built}


def _crosscheck_profile_sets(report, census, declared):
    """PROFILE_SET_DRIFT: per lane the census lists profiles for (a COVERAGE_LANE_PROFILES line, or the `profiles=<n>`
    of a COVERAGE_CHECKABLE_LANE line), the declared set must be what it lists.  Every declared canonical sample is in
    the census; every census id is a canonical sample or matches the id of a registration the chip compiles (a
    registration only adds a profile when a device registers, so none is required); a count is at least the canonical
    count, and exactly it when no registration is compiled on the chip.  A registration whose id the reader did not
    read could be any census id, so extra ids are then not drift.  Each problem is a DEFECT of class PROFILE_SET_DRIFT."""
    report["profileSets"] = {}
    for lane in sorted(set(census.lane_profiles) | set(census.checkable_profiles)):
        ids = census.lane_profiles.get(lane)
        count = census.checkable_profiles.get(lane)
        decl = declared_profile_set(declared, lane, census.chip)
        problems = []
        entry = {"census": ids, "censusCount": count if count is not None else (len(ids) if ids is not None else None),
                 "declared": None if decl is None else {
                     "canonical": decl["canonical"], "notBuilt": decl["notBuilt"],
                     "registered": [{k: v for k, v in r.items() if k != "pattern"} for r in decl["registered"]]}}
        if decl is None:
            problems.append("the census lists profiles for %s but no declared source (canonicalProfiles branch or "
                            "registration) names that engine" % lane)
        else:
            canon = [c["id"] for c in decl["canonical"]]
            unread_id = any(r["pattern"] is None for r in decl["registered"])
            if ids is not None:
                missing = [c for c in canon if c not in ids]
                extra = [i for i in ids if i not in canon and not any(
                    r["pattern"] is not None and r["pattern"].match(i) for r in decl["registered"])]
                if missing:
                    problems.append("declared canonical samples the census does not list: %s" % ", ".join(missing))
                if extra and not unread_id:
                    problems.append("census profiles that no declared canonical sample or compiled registration "
                                    "produces: %s" % ", ".join(extra))
                if count is not None and count != len(ids):
                    problems.append("the census counts %d profiles but lists %d" % (count, len(ids)))
            if count is not None:
                if count < len(canon):
                    problems.append("the census counts %d profiles, fewer than the %d declared canonical samples" % (
                        count, len(canon)))
                elif count > len(canon) and not decl["registered"]:
                    problems.append("the census counts %d profiles; the declared set is the %d canonical samples (no "
                                    "registration is compiled on chip %s: %s)" % (
                                        count, len(canon), census.chip,
                                        "; ".join("%s %s" % (n["where"], n["why"]) for n in decl["notBuilt"]) or "none"))
        entry["problems"] = problems
        entry["class"] = check_class(C_PROFILE_SET) if problems else C_AGREE
        report["profileSets"][lane] = entry
        for text in problems:
            report["defects"].append({
                "lane": lane, "row": "-", "direction": "profileSet", "class": C_PROFILE_SET,
                "census": ",".join(ids) if ids is not None else "profiles=%s" % count,
                "join": ",".join(c["id"] for c in decl["canonical"]) if decl is not None else "no declared profiles",
                "detail": text, "censusCauses": [],
                "reading": "PROFILE_SET_DRIFT: the declared profile reader and the registry disagree on which "
                           "profiles %s has on chip %s" % (lane, census.chip)})


def _crosscheck_sample_contradictions(report, declared, lane_names):
    """SAMPLE_CONTRADICTS_REGISTERED: every canonical sample that no single registration path of its engine can be, over the
    whole profileKey vector (sample_contradictions), is a DEFECT of that class, row `-`.  Profile-level and chip-independent (it reads
    every registration on any chip).  lane_names: the census lane names, so a defect is filed under the lane its engine
    is (the engine key otherwise)."""
    by_key = dict((_engine_key(n), n) for n in lane_names)
    found = sample_contradictions(declared)
    report["sampleContradictions"] = found
    for c in found:
        report["defects"].append({
            "lane": by_key.get(c["engine"], c["engine"]), "row": "-", "direction": "sampleContradiction",
            "class": C_SAMPLE_CONTRADICTS, "census": "-", "join": "-",
            "detail": "canonical sample %s (%s) contradicts the registered profiles: %s" % (
                c["sample"], c["sampleWhere"], c["text"]), "censusCauses": [],
            "reading": "SAMPLE_CONTRADICTS_REGISTERED: no device of engine %s can be the sample %s, so a census row the "
                       "sample admits is admitted for a profile that cannot exist" % (c["engine"], c["sample"])})


def crosscheck(rows, models, census, rf, decl=None, delegation=None, engine_map=None, profiles=None, samples=True):
    """The census versus the join for one chip.  Every (lane, row) gets a class; every dtype the census admits
    that has no central program is a DEFECT.  engine_map (read_engine_map): names the `engine N` of the census's
    platform-helper declines.  profiles (read_declared_profiles): also checks the profile set the census lists per
    lane against the declared one (PROFILE_SET_DRIFT) and, when `samples`, every canonical sample against the
    registrations of its engine (SAMPLE_CONTRADICTS_REGISTERED; chip-independent, so a run over several chips asks it
    of one)."""
    report = {"format": FORMAT, "chip": census.chip, "lanes": {}, "defects": [], "enginesNotJoined": [],
              "rowsWithoutFacts": {}, "delegation": {}, "platformHelperEngines": {}, "profileSets": {},
              "rowsUnderived": {}}
    if engine_map is not None:
        for n, cells in sorted(census.helper_engines.items()):
            name, backends = engine_backends(engine_map, n)
            entry = next((e for e in engine_map.get("engines", []) if e["engine"] == name), None)
            report["platformHelperEngines"][str(n)] = {
                "engine": name, "label": entry["label"] if entry else None, "backends": backends, "cells": cells,
                "providers": [p["provider"] for p in entry["providers"]] if entry else [],
                "lanes": dict(sorted(census.helper_lanes.get(n, {}).items()))}
    engines = [e for e in census.row_state if e in models]
    report["enginesNotJoined"] = sorted(e for e in census.row_state if e not in models)
    for engine in engines:
        model = models[engine]
        model.bind_members(rf.vocab)
        stats = _new_stats(engine, census)
        drift = lane_drift(model, decl) if decl is not None else None
        if drift is not None:
            stats["laneSourceDrift"] = {"primitives": len(drift),
                                        "list": ["%s:%s census %s source %s" % d for d in drift]}
        missing = []
        for row, cstate in sorted(census.row_state[engine].items()):
            cells = census.cells.get(engine, {}).get(row, {})
            census_impl = cstate["state"] == "IMPLEMENTED"
            entry = rows.get(row)
            if entry is None:
                missing.append(row)
                stats["rows"] += 1
                underived = rf.underived.get(row)
                if underived is not None:
                    # v15 (FMT2): a row the renderer prints as ROWUNDERIVED <row> <reason> is a NO_PROGRAM row with a stated reason
                    report["rowsUnderived"].setdefault(engine, []).append({"row": row, "reason": underived["reason"]})
                if census_impl:
                    stats["defects"] += 1
                    _count(stats, C_DEFECT)
                    report["defects"].append({"lane": engine, "row": row, "direction": "noProgram",
                                              "census": cstate["state"], "join": "NO_PROGRAM",
                                              "detail": "census IMPLEMENTED a row with no central program%s" % (
                                                  " (ROWUNDERIVED: %s)" % underived["reason"] if underived else "")})
                else:
                    _count(stats, C_NO_PROGRAM)
                continue
            jrec = entry["lanes"][engine]
            rec = rf.rows.get(row)
            stats["rows"] += 1
            if jrec["verdict"] == IMPLEMENTED and jrec["emptyClosure"]:
                stats["emptyClosureRows"] += 1
            for d in entry.get("noProgramDtypes", ()):
                cell = cells.get(d)
                if cell is None:
                    continue
                if cell[0] == "CENTRAL_TYPED_ADMISSION":
                    stats["defects"] += 1
                    _count(stats, C_DEFECT)
                    report["defects"].append({"lane": engine, "row": row, "direction": "noProgram",
                                              "census": cell[0], "join": "NATIVE:NO_PROGRAM",
                                              "detail": "census admits dtype %s, which has no central program" % d})
                else:
                    stats["dtypeNoProgramDeclined"] += 1
            jv = jrec["verdict"]
            apis = mapped_call_members(engine, model, jrec) if jv == CONDITIONAL else []
            if apis:
                # decided by a MAPPED_CALL member the lane model does not carry yet: the closed class names it and
                # the cell stays out of the comparison (no DEFECT is invented from missing lane data)
                cls = check_class("%s:%s" % (C_NAMED, ",".join(apis)))
                stats["mappedCall"].append({"row": row, "class": cls, "join": jv, "census": cstate["state"],
                                            "conditions": list(jrec["conditions"])})
                stats["namedConditionCells"][cls] = stats["namedConditionCells"].get(cls, 0) + 1
                _count(stats, C_NAMED)
                continue
            if jv == CONDITIONAL and any(
                    (c["verdict"] in (IMPLEMENTED, COLUMNS_UNDECLARED)) == census_impl for c in jrec["cases"]):
                stats["agreeUnderCondition"] += 1
                _count(stats, C_AGREE_COND)
                continue
            if jv == COLUMNS_UNDECLARED:
                stats["columnsUndeclaredVsCensusImplemented" if census_impl else
                      "columnsUndeclaredVsCensusDeclines"] += 1
                _count(stats, C_COLUMNS)
                continue
            if jv != FACTS_MISSING and ((jv == IMPLEMENTED and census_impl) or (
                    jv in (KIND_NOT_DECLARED, NATIVE) and not census_impl)):
                stats["agree"] += 1
                _count(stats, C_AGREE)
                for d, v in jrec["dtypeVerdicts"].items():
                    cell = cells.get(d)
                    if cell is None:
                        continue
                    if v == IMPLEMENTED and cell[0] != "CENTRAL_TYPED_ADMISSION":
                        stats["dtypeJoinImplementedCensusDeclines"] += 1
                    elif v != IMPLEMENTED and cell[0] == "CENTRAL_TYPED_ADMISSION":
                        stats["dtypeJoinDeclinesCensusAdmits"] += 1
                continue
            direction = "overClaims" if not census_impl else "underClaims"
            cls, detail = classify(engine, row, jrec, cstate, cells, rec, model, decl, drift,
                                   census.profile_evidence.get(engine, {}).get(row))
            if jv == CONDITIONAL and cls == C_DEFECT:
                detail = "census %s matches none of the %d cases of CONDITIONAL:%s" % (
                    cstate["state"], len(jrec["cases"]), ",".join(jrec["conditions"]))
            stats[direction] += 1
            stats["claimRows"].append({
                "row": row, "direction": direction, "class": cls, "join": jv, "census": cstate["state"],
                "missingColumns": list(jrec.get("missingColumns", [])),
                "blockedBy": ["%s(%s)" % (b["primitive"], b["cause"]) for b in jrec.get("blockedBy", [])],
                "censusCauses": sorted(set(c[1] for c in cells.values() if c[0] != "CENTRAL_TYPED_ADMISSION")),
                "kinds": sorted(set(f["kind"] for f in rec.facts)) if rec is not None else [],
                "closureExprs": list(((decl or {}).get("closure", {}).get(row) or {}).get("exprs", ())),
                "rowExprs": sorted(rec.expr_ops()) if rec is not None else []})
            bucket = stats["overClaimsByClass" if direction == "overClaims" else "underClaimsByClass"]
            bucket[cls] = bucket.get(cls, 0) + 1
            _count(stats, cls.split(":")[0] if cls.startswith(C_NAMED) else cls)
            if cls == C_PROBE:
                stats["probeEmission"].append({"row": row, "dtypes": sorted(_census_evidence(cells)[1]),
                                               "causes": sorted(set(c[1] for c in cells.values()
                                                                    if c[0] != "CENTRAL_TYPED_ADMISSION"))})
            if cls == C_DEFECT:
                stats["defects"] += 1
                causes = sorted(set(c[1] for c in cells.values() if c[0] != "CENTRAL_TYPED_ADMISSION"))
                report["defects"].append({"lane": engine, "row": row, "direction": direction,
                                          "census": cstate["state"], "join": jv, "detail": detail,
                                          "censusCauses": causes,
                                          "reading": defect_reading(direction, jrec, causes)})
        report["rowsWithoutFacts"][engine] = missing
        stats["claimCauses"] = claim_cause_table(stats["claimRows"])
        report["lanes"][engine] = stats
    _crosscheck_delegation(report, rows, census, rf, delegation)
    _crosscheck_eager_declines(report, rows, census, delegation)
    if profiles is not None:
        _crosscheck_profile_sets(report, census, profiles)
        # v14: the list statements the profile reader does not execute (the member is UNDECIDABLE on their paths), kept with their
        # file:line; chip-independent like the sample check, so a run over several chips states them each time
        report["unexecutedListMutations"] = list(profiles.get("unexecutedListMutations") or [])
        report["sampleContradictions"] = None
        if samples:
            _crosscheck_sample_contradictions(report, profiles, sorted(set(census.row_state) | set(
                census.lane_profiles) | set(census.checkable_profiles)))
    report["defectCount"] = len(report["defects"])
    return report


_CONSTRAINT_DIFFERS = re.compile(
    r"API mapping semantic constraint does not match: mapping (\S+?)/(\S+) requires (\S+) = (.+?); "
    r"the region states (.+)$")
_ATTRIBUTE_MISS = re.compile(
    r"mapping (\S+?)/(\S+) (?:constrains attribute '([^']*)', which this \S+ region does not project|"
    r"projects '[^']*' from attribute '([^']*)', which this \S+ region does not project)|"
    r"API mapping omits semantic attribute (\S+)")


def _constraint_value_text(constraint):
    """A constraint's value as RowDispatch.cpp's attributeValueText states it in a decline: a TEXT in double quotes,
    INTEGERS / REALS as `[a,b]` (REALS through the stream's default float format); None when the reader could not read it."""
    values = constraint.get("values")
    if values is None:
        return None
    if constraint.get("kind") == "TEXT":
        return '"%s"' % (values[0] if values else "")
    return "[%s]" % ",".join("%g" % v if constraint.get("kind") == "REALS" else str(v) for v in values)


def _crosscheck_eager_declines(report, rows, census, delegation):
    """v12 (D1): the census's mapping-miss declines of the eager vendors (`COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE <vendor>
    <engine> <row> <dtype> <reason>`) against the join's per-dtype delegation verdict for that backend and row.
      * The join says DELEGATED while the census declines: DEFECT (an over-claim).
      * The join says NATIVE: AGREE.
      * The join says CONDITIONAL and the reason is `mapping <api>/<entry> requires <name> = <v>; the region states <w>`
        (CONSTRAINT_DIFFERS): the census names the region's value, so the join DECIDES against the constraint.  The
        reader's own value of <name> for that mapping must be <v> (else DEFECT: a misread) and <w> must not be <v>
        (else DEFECT): then AGREE.  A constraint the reader could not read (a text built at run time) stays the named
        condition CONSTRAINT.
      * The join says CONDITIONAL on any other mapping-miss shape (a constraint or projection the region does not
        project, an attribute the mapping omits): AGREE_UNDER_CONDITION, the named condition CONSTRAINT or
        ATTRIBUTE_NAMES the record carries."""
    backends = (delegation or {}).get("backends", {})
    by_vendor = dict((n.lower(), n) for n, b in backends.items() if b.get("family") == EAGER_FAMILY)
    report["eagerDeclines"] = {}
    by_row = dict((r.lower(), e) for r, e in rows.items())
    for d in census.eager_declines:
        bname = by_vendor.get(d["vendor"].lower())
        diff = _CONSTRAINT_DIFFERS.search(d["reason"])
        miss = None if diff else _ATTRIBUTE_MISS.search(d["reason"])
        if bname is None or (diff is None and miss is None):
            continue
        stats = report["eagerDeclines"].setdefault(bname, {"vendor": d["vendor"], "cells": 0, "classes": {},
                                                           "byJoinVerdict": {}})
        stats["cells"] += 1
        row = rows.get(d["row"]) or by_row.get(d["row"].lower())
        rec = row["backends"][bname]["delegationRecord"] if row is not None else None
        verdict = rec["dtypeVerdicts"].get(d["dtype"]) if rec is not None else None
        why = None
        key = "%s/%s" % (verdict or "-", "constraintDiffers" if diff is not None else "attributeMiss")
        stats["byJoinVerdict"][key] = stats["byJoinVerdict"].get(key, 0) + 1
        if rec is None:
            cls = C_NO_PROGRAM
        elif verdict == DELEGATED:
            cls, why = C_DEFECT, "the join delegates %s %s to %s while the census declines it (%s)" % (
                d["row"], d["dtype"], bname, d["reason"])
        elif verdict != CONDITIONAL:
            cls = C_AGREE
        elif diff is not None:
            api, entry, name, required_text, stated_text = diff.groups()
            mapping = next((m for m in backends[bname]["mappings"] if m.get("api") == api and m.get("entry") == entry
                            and any(c.get("name") == name for c in m.get("constraints") or [])), None)
            constraint = next((c for c in mapping["constraints"] if c.get("name") == name), None) if mapping else None
            read = _constraint_value_text(constraint) if constraint else None
            if constraint is None:
                cls, why = C_DEFECT, "the delegation inventory holds no mapping %s/%s constraining %s" % (api, entry, name)
            elif read is None:
                cls = "%s:CONSTRAINT" % C_NAMED
            elif read != required_text:
                cls, why = C_DEFECT, "the reader holds %s = %s for %s/%s, the census says it requires %s" % (
                    name, read, api, entry, required_text)
            elif stated_text == required_text:
                cls, why = C_DEFECT, "the census names the same value %s on both sides of a mismatch" % required_text
            else:
                cls = C_AGREE
        else:
            atoms = sorted(set(c.split(":")[0] for c in rec.get("conditions", [])
                               if c.split(":")[0] in ("CONSTRAINT", "ATTRIBUTE_NAMES")))
            cls = "%s:%s" % (C_NAMED, ",".join(atoms)) if atoms else C_AGREE_COND
        stats["classes"][cls] = stats["classes"].get(cls, 0) + 1
        if cls == C_DEFECT:
            report["defects"].append({
                "lane": "%s(delegation)" % bname, "row": d["row"], "direction": "mappingMiss",
                "census": "DECLINE", "join": verdict or "-", "detail": why, "censusCauses": [],
                "reading": "the census's mapping-miss text and the delegation reader must agree on the mapping's constraint"})


def _is_mapped(route):
    return route in MAPPED_ROUTES


def census_cell_route(census, engine, row, dtype):
    """The census's route of one (lane, row, dtype) cell, as (kind, routes, info); `routes` is a sorted tuple.
      ("ROUTE", routes, info)    one route, or several of one kind (all mapped or all unmapped: D2)
      ("SPLIT", routes, info)    the deciding identities state a mapped route and an unmapped one
      ("NOT_DELEGATED", (), why) no rowCells and no identity names the cell, but the report's COVERAGE_LANE_ROUTES `delegated=0`
                                 proves that no cell of the lane is DELEGATED: it states that no DELEGATE mapping ran, not which
                                 route did (identity-only censuses only)
      ("ABSENT", (), why)        the census states no route for the cell; never guessed
    Where the route comes from (`info["source"]`):
      ROW_CELLS            the cell's own rowCells object (one per COVERAGE line, so the cell has exactly one route)
      DECLARABLE_IDENTITY  an identity-only census: the identities[] entries of kind DECLARABLE that name the row (the row's
                           primary identity).  The routes of its LEGACY identities are informational: `info["legacyDiffers"]`
                           holds those that differ by mapped vs unmapped (LEGACY_ROUTE_DIFFERS)
      LEGACY_IDENTITY_ONLY the row has no declarable identity: its legacy identities decide (a closed class of its own)
    Every identity of the census whose identities[].row is the row is one entry of `info["identities"]` / `info["legacy"]`."""
    if census.row_cells is not None:
        cell = census.row_cells.get(engine, {}).get(row, {}).get(dtype)
        if cell is None:
            raise JoinError("census %s: the COVERAGE cell %s %s %s has no rowCells object" % (
                census.cells_json, engine, row, dtype))
        return "ROUTE", (cell["route"],), {"source": "ROW_CELLS", "identities": {}, "legacy": {}, "legacyDiffers": {}}
    by_identity = ((census.cell_routes or {}).get(engine, {}).get(row, {}).get(dtype))
    if by_identity:
        if N3_PRIMARY_IDENTITY:
            declarable = dict((i, r) for i, r in by_identity.items() if census.identity_kinds.get(i) == "DECLARABLE")
            legacy = dict((i, r) for i, r in by_identity.items() if i not in declarable)
        else:
            declarable, legacy = dict(by_identity), {}
        deciding, source = (declarable, "DECLARABLE_IDENTITY") if declarable else (legacy, "LEGACY_IDENTITY_ONLY")
        routes = tuple(sorted(set(deciding.values())))
        mapped_kinds = set(_is_mapped(r) for r in routes)
        split = len(routes) > 1 and (len(mapped_kinds) > 1 or not D2_MAPPED_SPLIT_ONLY)
        info = {"source": source, "identities": deciding, "legacy": legacy if declarable else {},
                "legacyDiffers": dict((i, r) for i, r in legacy.items() if any(_is_mapped(r) != _is_mapped(x) for x in routes))
                if declarable else {}}
        return ("SPLIT" if split else "ROUTE"), routes, info
    lane = census.lane_routes.get(engine)
    delegated = lane.get("delegated") if lane is not None else None
    beside = "no cells.json" if census.cells_json is None else "cells.json names no identity of the row for the dtype"
    if delegated == 0:
        return "NOT_DELEGATED", (), "%s; COVERAGE_LANE_ROUTES %s delegated=0" % (beside, engine)
    if lane is None:
        return "ABSENT", (), "%s and no COVERAGE_LANE_ROUTES line for %s" % (beside, engine)
    return "ABSENT", (), "%s and COVERAGE_LANE_ROUTES %s delegated=%s" % (
        beside, engine, "?" if delegated is None else delegated)


def _route_label(kind, routes):
    return "/".join(routes) if kind == "ROUTE" else kind


MAPPING_ROUTE_CENSUS = {"DELEGATE": "DELEGATED", "TRANSLATE": "MAPPED_TRANSLATE"}


def mapping_census_route(ref):
    """The census route a resolved mapping predicts, from the mapping's OWN ProgramRoute: DELEGATE -> DELEGATED, TRANSLATE ->
    MAPPED_TRANSLATE (KernelLaneCoverage.cpp:1426-1428: `mapped.route == ProgramRoute::DELEGATE ? DELEGATED : MAPPED_TRANSLATE`).
    A mapping whose route is neither is an error, never a guess."""
    route = ref.get("route")
    if route not in MAPPING_ROUTE_CENSUS:
        raise JoinError("the delegation inventory's mapping %s [%s] has route %r, not TRANSLATE or DELEGATE: the census route "
                        "it predicts cannot be read" % (ref.get("api") or ref.get("semantic") or "?",
                                                        ref.get("source") or "?", route))
    return MAPPING_ROUTE_CENSUS[route]


def _no_refs_stand_in(join_verdict):
    """The matched mappings of a caller that states only the verdict: a DELEGATE mapping that resolves, unconditionally or under
    one atom nothing decides."""
    if join_verdict == DELEGATED:
        return [{"route": "DELEGATE", "order": 0}]
    if join_verdict == CONDITIONAL:
        return [{"route": "DELEGATE", "order": 0, "atoms": [{"text": "?", "name": "?", "state": ATOM_UNDECIDABLE}]}]
    return []


def delegation_cell_verdict(join_verdict, program, kind, routes, refs=None):
    """(outcome, info) of one dtype's join verdict (DELEGATED | CONDITIONAL | NATIVE; `program`: whether the dtype has a central
    program) against the census route evidence (census_cell_route: `kind`, `routes`).  The census route of a cell is the route of
    the FIRST mapping of the lane's table that resolves its slot (resolveProgramRegionMapping), so the matched mappings `refs`
    (resolve_region: route, table order, atoms) are walked in table order:
      - a mapping whose atoms all hold (or that has none) decides: it predicts the census route its own ProgramRoute names
        (mapping_census_route); an earlier mapping whose atoms nothing decides may win instead, so its route is a candidate too
      - a mapping with an atom that is false (SLOT_NEVER / CONDITION_FALSE_FOR_SAMPLE) cannot resolve
      - a mapping with an atom nothing decides is a candidate
    The outcome (a mapped census route is DELEGATED or MAPPED_TRANSLATE, an unmapped one TRANSLATED, NATIVE_SUPPLY or NONE):
      agree        a mapping decides and the census route is the route it names, or no mapping can resolve and the census is unmapped
      agreeCond    the same where the verdict is conditional on atoms that hold (or the census took the candidate's route)
      agreeFalse   no mapping can resolve because an atom is false, and the census is unmapped: AGREE, reading SLOT_NEVER or
                   CONDITION_FALSE_FOR_SAMPLE
      undecidable  CONDITION_UNDECIDABLE_FOR_SAMPLE: only candidates whose atoms nothing decides remain, and the census is unmapped
      over         a mapping decides and the census route is unmapped or another mapped one (MAPPING_RESOLVES_CENSUS_DOES_NOT)
      overCond     the same, for a conditional verdict
      under        no mapping resolves and the census is mapped (CENSUS_DELEGATES_JOIN_DOES_NOT)
      noProgram    the same for a dtype without a central program (the lane half owns that disagreement)
      split        the census states a mapped route and an unmapped one; absent: it states none
    `info` carries the readings: `falseAtoms` {atom: reading}, `undecidableAtoms` [atom names], `candidates` [census routes]."""
    if kind == "SPLIT":
        return "split", {}
    if kind == "ABSENT":
        return "absent", {}
    mapped = _is_mapped if D1_ROUTE_AWARE else (lambda route: route == "DELEGATED")
    census_mapped = any(mapped(r) for r in routes) if kind == "ROUTE" else None  # NOT_DELEGATED: only DELEGATED is excluded
    if refs is None:
        refs = _no_refs_stand_in(join_verdict)

    def predicted(ref):
        return mapping_census_route(ref) if D1_ROUTE_AWARE else "DELEGATED"

    holding, possible, false_refs = None, [], []
    for ref in sorted(refs, key=lambda r: r.get("order", 0)):
        atoms = ref.get("atoms") or []
        states = [a["state"] for a in atoms] if D1_ATOMS else [ATOM_UNDECIDABLE for _a in atoms]
        if ATOM_FALSE in states:
            false_refs.append(ref)
        elif all(s == ATOM_HOLDS for s in states):
            holding = ref
            break
        else:
            possible.append(ref)
    info = {"falseAtoms": dict((a["name"], a.get("reading")) for ref in false_refs for a in ref.get("atoms") or []
                               if a["state"] == ATOM_FALSE),
            "undecidableAtoms": sorted(set(a["name"] for ref in possible for a in ref.get("atoms") or []
                                           if a["state"] != ATOM_HOLDS or not D1_ATOMS)),
            "candidates": []}
    if holding is not None:
        candidates = set(predicted(r) for r in possible) | {predicted(holding)}
        info["candidates"] = sorted(candidates)
        conditional = bool(holding.get("atoms")) or bool(possible)
        if kind == "NOT_DELEGATED":
            # the aggregate excludes only a DELEGATED route: it cannot refute a mapping that translates
            if candidates == {"DELEGATED"}:
                return ("overCond" if conditional else "over"), info
            return "absent", info
        if census_mapped and set(routes) <= candidates:
            return ("agreeCond" if conditional else "agree"), info
        return ("overCond" if conditional else "over"), info
    if possible:
        info["candidates"] = sorted(set(predicted(r) for r in possible))
        if not D1_ATOMS:
            return ("agreeCond" if census_mapped else "overCond"), info
        if kind == "ROUTE" and census_mapped:
            return ("agreeCond" if set(routes) <= set(info["candidates"]) else "under"), info
        return "undecidable", info
    if kind == "NOT_DELEGATED" or not census_mapped:
        return ("agreeFalse" if false_refs else "agree"), info
    return ("under" if program else "noProgram"), info


def _delegation_dtype_outcome(join_verdict, program, kind, routes, refs=None):
    """The outcome string of delegation_cell_verdict (`routes`: a route name, or a tuple of them)."""
    if isinstance(routes, str):
        routes = (routes,)
    return delegation_cell_verdict(join_verdict, program, kind, tuple(routes or ()), refs)[0]


# the per-backend counter an outcome adds to (a plain `agree` is counted by the verdict it agrees with)
_DELEGATION_COUNTERS = {
    "agree": None, "agreeCond": "dtypeJoinConditionalCensusDelegated", "over": "dtypeJoinDelegatedCensusNot",
    "overCond": "dtypeJoinConditionalCensusNot", "under": "dtypeCensusDelegatedJoinNot",
    "noProgram": "dtypeNoProgramCensusDelegated", "split": "dtypeRouteSplit", "absent": "dtypeRouteEvidenceAbsent",
    "agreeFalse": "dtypeConditionFalse", "undecidable": "dtypeConditionUndecidable"}


def _census_route_phrase(census, engine, ev, cell):
    """One census cell as a defect reading names it: the route (per identity when several), its cause and the report's own
    verdict/cause of the cell."""
    kind, routes, info = ev
    verdict, cause, _text = cell["text"]
    if kind == "ROUTE" or kind == "SPLIT":
        label = "/".join(routes) if kind == "ROUTE" else "SPLIT %s" % "/".join(routes)
        if info["source"] == "ROW_CELLS":
            return "route %s [rowCells %s%s]" % (label, verdict, " cause %s" % cause if cause else "")
        parts = []
        for ident, r in sorted(info["identities"].items())[:3]:
            d = census.cell_detail.get((engine, ident, cell["dtype"]), {})
            parts.append("%s:%s%s" % (ident, r, " (cause %s)" % d["cause"] if d.get("cause") else ""))
        more = " +%d identities" % (len(info["identities"]) - 3) if len(info["identities"]) > 3 else ""
        return "route %s [%s%s; %s]" % (label, ", ".join(parts), more, info["source"])
    return "not DELEGATED (%s; census verdict %s%s)" % (info, verdict, " cause %s" % cause if cause else "")


def delegation_defect_reading(deleg, outcomes, evidence, census, engine):
    """v15 (F8): why a delegation DEFECT exists, in the two named readings.
      MAPPING_RESOLVES_CENSUS_DOES_NOT  the join's mapping resolves (or resolves under named conditions) a dtype the census
                                        does not delegate: names the join's mappings and conditions and the census route and cause
      CENSUS_DELEGATES_JOIN_DOES_NOT    the census delegates a dtype the join's mappings do not resolve: names the census identity
                                        and route and the join's causes (and the NEVER_RESOLVES mappings that fit its types)"""
    parts = []
    over = [d for d, o in sorted(outcomes.items()) if o in ("over", "overCond")]
    under = [d for d, o in sorted(outcomes.items()) if o == "under"]
    detail = deleg.get("dtypeDetail", {})
    if over:
        items = []
        for d in over[:4]:
            det = detail.get(d, {})
            predicts = (evidence[d].get("info") or {}).get("candidates")
            join = "%s%s%s%s" % (
                outcomes[d] == "overCond" and "CONDITIONAL" or "DELEGATED",
                " via %s" % ", ".join(det["matches"][:2]) if det.get("matches") else "",
                " if %s" % ", ".join(det["conditions"][:3]) if det.get("conditions") else "",
                " (predicts census route %s)" % "/".join(predicts) if predicts else "")
            items.append("%s: join %s | census %s" % (d, join, _census_route_phrase(census, engine, evidence[d]["ev"],
                                                                                    evidence[d]["cell"])))
        parts.append("MAPPING_RESOLVES_CENSUS_DOES_NOT: the join's mapping resolves the region but the census does not "
                     "delegate it (%s%s)" % ("; ".join(items), "; +%d dtypes" % (len(over) - 4) if len(over) > 4 else ""))
    if under:
        items = []
        for d in under[:4]:
            det = detail.get(d, {})
            join = "NATIVE%s%s" % (
                " cause %s" % det["cause"] if det.get("cause") else "",
                " (fits but never resolves: %s)" % ", ".join(det["neverResolves"][:2]) if det.get("neverResolves") else "")
            items.append("%s: census %s | join %s" % (d, _census_route_phrase(census, engine, evidence[d]["ev"],
                                                                              evidence[d]["cell"]), join))
        parts.append("CENSUS_DELEGATES_JOIN_DOES_NOT: the census delegates the dtype and the join's mappings do not resolve "
                     "it (%s%s; join causes %s)" % ("; ".join(items), "; +%d dtypes" % (len(under) - 4) if len(under) > 4 else "",
                                                    ",".join(deleg.get("causes", [])) or "none"))
    return " || ".join(parts)


def _crosscheck_delegation(report, rows, census, rf, delegation):
    """The delegation half: for a backend whose engine is a census lane, the join's per-dtype DELEGATED / CONDITIONAL / NATIVE
    against the census's per-cell ROUTE (v15, F8).  The census route is `cells.json`'s (every identity whose identities[].row is
    the row); a census without cells.json is decided only where its COVERAGE_LANE_ROUTES `delegated=0` proves that no cell is
    DELEGATED, else the row is ROUTE_EVIDENCE_ABSENT.  SUPPLY is the NATIVE_SUPPLY route, not DELEGATED (LaneKind.h:78-87).
    Per (row, dtype): see _delegation_dtype_outcome.  Row class: DEFECT when any dtype disagrees (the direction from the dtype
    disagreements), else ROUTE_SPLIT, ROUTE_EVIDENCE_ABSENT, NO_PROGRAM, AGREE_UNDER_CONDITION, AGREE."""
    for bname, backend in sorted((delegation or {}).get("backends", {}).items()):
        engine = backend.get("engine")
        if not engine or engine not in census.row_state:
            continue
        lane = census.lane_routes.get(engine)
        stats = {"engine": engine, "rows": 0, "classes": {},
                 "evidence": "cells.json" if census.cells_json is not None else (
                     "COVERAGE_LANE_ROUTES delegated=0" if lane is not None and lane.get("delegated") == 0 else "absent"),
                 "laneRoutes": dict(lane) if lane is not None else None, "routes": {}, "routeSplits": [],
                 "routeEvidenceAbsent": {}, "dtypeCensusOnly": 0, "dtypeJoinNativeCensusNot": 0,
                 "dtypeJoinDelegatedCensusDelegated": 0, "dtypeJoinDelegatedCensusNot": 0,
                 "dtypeJoinConditionalCensusDelegated": 0, "dtypeJoinConditionalCensusNot": 0,
                 "dtypeCensusDelegatedJoinNot": 0, "dtypeNoProgramCensusDelegated": 0, "dtypeRouteSplit": 0,
                 "dtypeRouteEvidenceAbsent": 0, "dtypeRegionUnknown": 0,
                 # where the census route of a cell came from (ROW_CELLS | DECLARABLE_IDENTITY | LEGACY_IDENTITY_ONLY), the
                 # cells of the closed classes LEGACY_IDENTITY_ONLY / LEGACY_ROUTE_DIFFERS (informational), the cells whose
                 # condition atoms are false (AGREE: CONDITION_FALSE_FOR_SAMPLE / SLOT_NEVER) or undecidable
                 # (CONDITION_UNDECIDABLE_FOR_SAMPLE: neither DEFECT nor AGREE, with the atoms nothing states)
                 "routeSources": {}, "dtypeLegacyIdentityOnly": 0, "dtypeLegacyRouteDiffers": 0, "legacyRouteDiffers": [],
                 "dtypeConditionFalse": 0, "conditionFalseReadings": {}, "dtypeConditionUndecidable": 0,
                 "conditionUndecidableAtoms": {}, "conditionUndecidable": [],
                 # rows whose slot-level region no mapping of the lane resolves (SLOT NEVER_RESOLVES: the failing attribute), and
                 # rows with no slot-level region at all (dispatchProgramMetadata's reason)
                 "slotNever": {}, "noSlotRegion": {}}
        for row, entry in sorted(rows.items()):
            cells = census.cells.get(engine, {}).get(row)
            if cells is None:
                continue
            deleg = entry["backends"][bname]["delegationRecord"]
            stats["rows"] += 1
            jv = deleg["verdict"]
            evidence = {}
            outcomes = {}
            for d, c in sorted(cells.items()):
                ev = census_cell_route(census, engine, row, d)
                label = _route_label(ev[0], ev[1])
                stats["routes"][label] = stats["routes"].get(label, 0) + 1
                if ev[0] in ("ROUTE", "SPLIT"):
                    source = ev[2]["source"]
                    stats["routeSources"][source] = stats["routeSources"].get(source, 0) + 1
                    if source == "LEGACY_IDENTITY_ONLY":
                        stats["dtypeLegacyIdentityOnly"] += 1
                    if ev[2]["legacyDiffers"]:
                        stats["dtypeLegacyRouteDiffers"] += 1
                        stats["legacyRouteDiffers"].append({
                            "row": row, "dtype": d, "declarable": sorted(ev[2]["identities"].items()),
                            "legacy": sorted(ev[2]["legacyDiffers"].items())})
                dv = deleg["dtypeVerdicts"].get(d)
                if dv is None:
                    stats["dtypeCensusOnly"] += 1
                    continue
                detail = deleg.get("dtypeDetail", {}).get(d, {})
                evidence[d] = {"ev": ev, "cell": {"dtype": d, "text": c, "row": row}}
                if not rf.has_regions:
                    continue
                if detail.get("cause") == "REGION_UNKNOWN":
                    # the facts state no region for this group (the experiment's `NONE:experiment`): there is nothing to compare
                    stats["dtypeRegionUnknown"] += 1
                    outcomes[d] = "regionUnknown"
                    continue
                outcome, info = delegation_cell_verdict(dv, d not in deleg.get("noProgramDtypes", ()), ev[0], ev[1],
                                                        detail.get("refs"))
                evidence[d]["info"] = info
                outcomes[d] = outcome
                if outcome == "agree":
                    stats["dtypeJoinDelegatedCensusDelegated" if dv == DELEGATED else "dtypeJoinNativeCensusNot"] += 1
                else:
                    stats[_DELEGATION_COUNTERS[outcome]] += 1
                if outcome == "split":
                    stats["routeSplits"].append({"row": row, "dtype": d, "routes": ["%s:%s" % kv for kv in sorted(ev[2]["identities"].items())]})
                elif outcome == "absent":
                    stats["routeEvidenceAbsent"][ev[2]] = stats["routeEvidenceAbsent"].get(ev[2], 0) + 1
                elif outcome == "agreeFalse":
                    for reading in info["falseAtoms"].values():
                        stats["conditionFalseReadings"][reading or "?"] = stats["conditionFalseReadings"].get(reading or "?", 0) + 1
                elif outcome == "undecidable":
                    for name in info["undecidableAtoms"]:
                        stats["conditionUndecidableAtoms"][name] = stats["conditionUndecidableAtoms"].get(name, 0) + 1
                    stats["conditionUndecidable"].append({"row": row, "dtype": d, "atoms": list(info["undecidableAtoms"])})
                if outcome in ("agree", "agreeFalse") and detail.get("neverRecords"):
                    slot = stats["slotNever"].setdefault(row, {"dtypes": [], "failing": []})
                    slot["dtypes"].append(d)
                    for n in detail["neverRecords"]:
                        text = "%s/%s [%s] %s%s" % (n.get("api") or "?", n.get("entry") or "?", n.get("mapping") or "?",
                                                    n.get("attribute") or "-", " (%s)" % n["cause"] if n.get("cause") else "")
                        if text not in slot["failing"]:
                            slot["failing"].append(text)
                if (detail.get("cause") or "").startswith("NONE:") and outcome in ("agree", "agreeFalse"):
                    stats["noSlotRegion"].setdefault(row, detail["cause"][len("NONE:"):])
            kinds = set(outcomes.values())
            defect = kinds & {"over", "overCond", "under"}
            if not rf.has_regions or kinds == {"regionUnknown"}:
                cls = C_REGION
            elif defect:
                cls = C_DEFECT
            elif "split" in kinds:
                cls = C_ROUTE_SPLIT
            elif "absent" in kinds:
                cls = C_ROUTE_ABSENT
            elif "undecidable" in kinds:
                cls = C_CONDITION_UNDECIDABLE
            elif "noProgram" in kinds:
                cls = C_NO_PROGRAM
            elif "agreeCond" in kinds:
                cls = C_AGREE_COND
            else:
                cls = C_AGREE
            if cls == C_DEFECT:
                over = kinds & {"over", "overCond"}
                under = "under" in kinds
                direction = "overClaims" if over and not under else "underClaims" if under and not over else "overAndUnderClaims"
                labels = sorted(set(_route_label(evidence[d]["ev"][0], evidence[d]["ev"][1]) for d, o in outcomes.items()
                                    if o in ("over", "overCond", "under")))
                report["defects"].append({
                    "lane": "%s(delegation)" % bname, "row": row, "direction": direction, "census": ",".join(labels),
                    "join": jv,
                    "detail": "delegation %s, census route %s; dtypes %s; join causes %s" % (
                        jv, ",".join(labels), ",".join(sorted(d for d, o in outcomes.items()
                                                              if o in ("over", "overCond", "under"))),
                        ",".join(deleg.get("causes", [])) or "none"),
                    "censusCauses": sorted(set(c[1] for c in cells.values())),
                    "reading": delegation_defect_reading(deleg, outcomes, evidence, census, engine)})
            _count(stats, cls)
        report["delegation"][bname] = stats


def render_crosscheck(report):
    out = []
    w = out.append
    w("# crosscheck: join vs census, chip %s" % report.get("chip"))
    w("")
    w("Every (lane, row) disagreement has exactly one class: %s." % ", ".join(
        CROSSCHECK_CLASSES[:5] + (C_NAMED + ":<names>",) + CROSSCHECK_CLASSES[6:]))
    w("")
    w("%-14s %6s %6s %6s %6s %6s %6s %6s" % ("lane", "rows", "agree", "cond", "over", "under", "U", "DEFECT"))
    for engine, s in sorted(report["lanes"].items()):
        w("%-14s %6d %6d %6d %6d %6d %6d %6d" % (
            engine, s["rows"], s["agree"], s["agreeUnderCondition"], s["overClaims"], s["underClaims"],
            s["columnsUndeclaredVsCensusImplemented"] + s["columnsUndeclaredVsCensusDeclines"], s["defects"]))
    for engine, s in sorted(report["lanes"].items()):
        w("")
        w("%s classes: %s" % (engine, json.dumps(s["classes"], sort_keys=True)))
        w("%s over-claims by class: %s | under-claims by class: %s" % (
            engine, json.dumps(s["overClaimsByClass"], sort_keys=True), json.dumps(s["underClaimsByClass"],
                                                                                    sort_keys=True)))
        w("%s COLUMNS_UNDECLARED: %d against census IMPLEMENTED, %d against census declines | empty-closure rows: %d "
          "| dtype-level: join impl/census declines %d, join declines/census admits %d, no-program declined %d" % (
              engine, s["columnsUndeclaredVsCensusImplemented"], s["columnsUndeclaredVsCensusDeclines"],
              s["emptyClosureRows"], s["dtypeJoinImplementedCensusDeclines"], s["dtypeJoinDeclinesCensusAdmits"],
              s["dtypeNoProgramDeclined"]))
        for direction in ("overClaims", "underClaims", "underClaimsByKind"):
            for key, n in sorted(s.get("claimCauses", {}).get(direction, {}).items(), key=lambda kv: (-kv[1], kv[0])):
                w("%s %s %s: %s | n=%d" % (engine, direction, "kind" if direction.endswith("Kind") else "cause",
                                           key, n))
        if s["laneSourceDrift"]:
            w("%s LANE_SOURCE_DRIFT: %d primitives differ between the census's PRIMITIVE_DECL and the live source" % (
                engine, s["laneSourceDrift"]["primitives"]))
        if s["probeEmission"]:
            w("%s PROBE_EMISSION rows (%d): %s" % (engine, len(s["probeEmission"]), ", ".join(
                "%s[%s]" % (p["row"], ",".join(p["dtypes"])) for p in s["probeEmission"][:40])))
        if s.get("mappedCall"):
            w("%s MAPPED_CALL cells (%d, the lane model lists no such MAPPED_CALL member: out of the comparison): %s" % (
                engine, len(s["mappedCall"]), json.dumps(s["namedConditionCells"], sort_keys=True)))
    for engine, missing in sorted(report["rowsWithoutFacts"].items()):
        if missing:
            w("%s: %d census rows have no row facts (NO_PROGRAM): %s" % (engine, len(missing), ", ".join(missing[:10])))
        under = report.get("rowsUnderived", {}).get(engine)
        if under:
            w("%s: %d of them are ROWUNDERIVED (NO_PROGRAM with a stated reason): %s" % (engine, len(under), ", ".join(
                "%s (%s)" % (u["row"], u["reason"]) for u in under[:6])))
    if report["enginesNotJoined"]:
        w("census engines without lane facts: %s" % ", ".join(report["enginesNotJoined"]))
    for n, e in sorted(report.get("platformHelperEngines", {}).items(), key=lambda kv: int(kv[0])):
        w("platform-helper decline `engine %s` = %s, delegation backends %s (%d census cells)" % (
            n, e["engine"] or "unknown enumerator", ",".join(e["backends"]) or "none registered", e["cells"]))
    for bname, s in sorted(report["delegation"].items()):
        w("")
        w("delegation %s (engine %s): %d rows, classes %s | census route evidence: %s" % (
            bname, s["engine"], s["rows"], json.dumps(s["classes"], sort_keys=True), s["evidence"]))
        w("delegation %s dtype-level (a mapped census route is DELEGATED or MAPPED_TRANSLATE): join DELEGATED census mapped %d, "
          "join DELEGATED census unmapped %d | join CONDITIONAL census mapped %d, join CONDITIONAL census unmapped %d | "
          "census mapped join not %d (no central program: %d) | join NATIVE census unmapped %d | route split %d, route "
          "evidence absent %d | region unknown (no fact states it) %d | census cells without a join verdict %d" % (
              bname, s["dtypeJoinDelegatedCensusDelegated"], s["dtypeJoinDelegatedCensusNot"],
              s["dtypeJoinConditionalCensusDelegated"], s["dtypeJoinConditionalCensusNot"], s["dtypeCensusDelegatedJoinNot"],
              s["dtypeNoProgramCensusDelegated"], s["dtypeJoinNativeCensusNot"], s["dtypeRouteSplit"],
              s["dtypeRouteEvidenceAbsent"], s["dtypeRegionUnknown"], s["dtypeCensusOnly"]))
        w("delegation %s census routes (cells of the joined rows): %s%s" % (
            bname, json.dumps(s["routes"], sort_keys=True),
            " | COVERAGE_LANE_ROUTES %s" % json.dumps(s["laneRoutes"], sort_keys=True) if s["laneRoutes"] else ""))
        w("delegation %s route sources: %s | LEGACY_IDENTITY_ONLY cells %d | LEGACY_ROUTE_DIFFERS cells %d (informational)" % (
            bname, json.dumps(s["routeSources"], sort_keys=True), s["dtypeLegacyIdentityOnly"], s["dtypeLegacyRouteDiffers"]))
        w("delegation %s conditions: false %d %s | CONDITION_UNDECIDABLE_FOR_SAMPLE %d, unstated atoms %s" % (
            bname, s["dtypeConditionFalse"], json.dumps(s["conditionFalseReadings"], sort_keys=True),
            s["dtypeConditionUndecidable"], json.dumps(s["conditionUndecidableAtoms"], sort_keys=True)))
        if s["slotNever"]:
            w("delegation %s SLOT NEVER_RESOLVES rows (%d; census route unmapped, AGREE):" % (bname, len(s["slotNever"])))
            for row, rec in sorted(s["slotNever"].items()):
                w("delegation %s SLOT NEVER_RESOLVES %s [%s] %s" % (
                    bname, row, ",".join(rec["dtypes"][:4]) + ("..." if len(rec["dtypes"]) > 4 else ""),
                    " | ".join(rec["failing"])))
        if s["noSlotRegion"]:
            w("delegation %s no slot-level region rows (%d, AGREE):" % (bname, len(s["noSlotRegion"])))
            for row, why in sorted(s["noSlotRegion"].items()):
                w("delegation %s no slot region %s: %s" % (bname, row, why))
        for u in s["conditionUndecidable"][:10]:
            w("delegation %s CONDITION_UNDECIDABLE_FOR_SAMPLE %s %s: %s" % (bname, u["row"], u["dtype"], ", ".join(u["atoms"])))
        for r in s["legacyRouteDiffers"][:5]:
            w("delegation %s LEGACY_ROUTE_DIFFERS %s %s: declarable %s, legacy %s" % (
                bname, r["row"], r["dtype"], ",".join("%s:%s" % kv for kv in r["declarable"]),
                ",".join("%s:%s" % kv for kv in r["legacy"])))
        for why, n in sorted(s["routeEvidenceAbsent"].items(), key=lambda kv: (-kv[1], kv[0])):
            w("delegation %s ROUTE_EVIDENCE_ABSENT: %d cells: %s" % (bname, n, why))
        for sp in s["routeSplits"][:10]:
            w("delegation %s ROUTE_SPLIT %s %s: %s" % (bname, sp["row"], sp["dtype"], ", ".join(sp["routes"])))
        if len(s["routeSplits"]) > 10:
            w("delegation %s ROUTE_SPLIT: %d more cells in the JSON report" % (bname, len(s["routeSplits"]) - 10))
    for bname, s in sorted(report.get("eagerDeclines", {}).items()):
        w("eager mapping-miss declines %s (%s): %d cells, classes %s, by join verdict/shape %s" % (
            bname, s["vendor"], s["cells"], json.dumps(s["classes"], sort_keys=True),
            json.dumps(s["byJoinVerdict"], sort_keys=True)))
    if report.get("profileSetsNotChecked"):
        w("")
        w("profile sets: not checked (%s)" % report["profileSetsNotChecked"])
    for lane, s in sorted(report.get("profileSets", {}).items()):
        decl = s["declared"]
        w("")
        w("profile set %s: census %s | declared %s | %s" % (
            lane, "%d listed" % len(s["census"]) if s["census"] is not None else "profiles=%d" % s["censusCount"],
            "no source" if decl is None else "%d canonical + %d compiled registration%s%s" % (
                len(decl["canonical"]), len(decl["registered"]), "" if len(decl["registered"]) == 1 else "s",
                " (%d not built for chip %s)" % (len(decl["notBuilt"]), report.get("chip")) if decl["notBuilt"] else ""),
            s["class"]))
    found = report.get("sampleContradictions")
    if found is not None:
        per = {}
        for c in found:
            per[c["engine"]] = per.get(c["engine"], 0) + 1
        w("")
        w("%s: %d (a canonical sample that no single registered path can be, over the whole profileKey vector; "
          "chip-independent)%s" % (
            C_SAMPLE_CONTRADICTS, len(found),
            ": %s" % ", ".join("%s %d" % (k, n) for k, n in sorted(per.items())) if per else ""))
    unexecuted = report.get("unexecutedListMutations")
    if unexecuted is not None:
        w("")
        w("%s: %d (a statement that changes a DeviceProfile list member in a form the profile reader does not execute: the member "
          "is UNDECIDABLE on its paths)" % (C_LIST_UNEXECUTED, len(unexecuted)))
        for rec in unexecuted:
            w("  %s `%s` (%s)%s: %s" % (rec["field"], rec["text"], rec["where"],
                                         " IF " + rec["guards"] if rec["guards"] else "", rec["reason"]))
    w("")
    for d in report["defects"]:
        w("DEFECT %s %s [%s]: %s | census causes: %s | reading: %s" % (
            d["lane"], d["row"], d["direction"], d["detail"], ",".join(d.get("censusCauses", [])) or "none",
            d.get("reading", "none")))
    w("DEFECT total: %d" % report["defectCount"])
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _site(text):
    return "`%s`" % text if text else "(not stated)"


def _origin_phrase(record):
    """Where one mapping was registered (its own push site) and where it was built (its builder), as one phrase."""
    registered = "registered at %s" % _site(record.get("source") or record.get("mapping"))
    if record.get("registrarFunction"):
        registered += " by `%s` (%s)" % (record["registrarFunction"], _site(record.get("registrar")))
    if record.get("builderFunction") or record.get("builder"):
        built = "built by `%s` (%s)" % (record.get("builderFunction") or "?", _site(record.get("builder")))
        if record.get("builtAt"):
            built += ", statement %s" % _site(record["builtAt"])
        if len(record.get("builderChain") or []) > 1:
            built += ", through %s" % " -> ".join("`%s`" % hop for hop in record["builderChain"])
    else:
        built = "builder not stated"
    return "%s; %s" % (registered, built)


def _types_phrase(record):
    return "compute %s, storage %s" % (",".join(record.get("computeTypes") or []) or "any",
                                       ",".join(record.get("storageTypes") or []) or "any")


def _unconsumed_phrase(record):
    """What a NEVER_RESOLVES mapping omits: every attribute its region's describer always states and the mapping neither
    constrains nor projects, with the describer line(s) that state it."""
    if record.get("cause") == "CONSTRAINT" and record.get("blocking"):
        return "no path of the describers builds a region the mapping matches: %s" % record["blocking"]
    pairs = []
    for item in record.get("unconsumed") or ["%s (%s)" % (record.get("attribute"), record.get("describer"))]:
        name, _sep, at = item.partition(" (")
        pairs.append((name, at[:-1] if at.endswith(")") else at))
    sites = sorted(set(at for _name, at in pairs))
    if len(sites) == 1:
        return "the describer at %s always states %s, which the mapping neither constrains nor projects" % (
            _site(sites[0]), ", ".join("`%s`" % name for name, _at in pairs))
    return "the describer always states %s, which the mapping neither constrains nor projects" % ", ".join(
        "`%s` (%s)" % (name, _site(at)) for name, at in pairs)


def _per_token_phrase(record):
    """The PER_TOKEN reading of a NEVER_RESOLVES (SLOT) mapping: the state of the producer that takes the lane's mapping table
    (resolveContractRegions: one CONTRACT/1 region per right operand inside the lane's TRANSLATED emission), so a mapping the
    whole-dispatch route never selects is not read as dead when it resolves as a mapped token.  Empty when no such producer
    reads the mapping."""
    tok = record.get("perToken")
    if not tok:
        return ""
    if tok["state"] == "NEVER_RESOLVES":
        return " [whole-dispatch (SLOT) route; PER_TOKEN (%s) never resolves either]" % (tok.get("producer") or "?")
    conds = tok.get("conditions") or ([tok["condition"]] if tok.get("condition") else [])
    return " [whole-dispatch (SLOT) route only; PER_TOKEN %s via %s%s: a mapped CONTRACT token inside the lane's TRANSLATED " \
           "emission]" % (tok["state"], tok.get("producer") or "?", (" under " + ", ".join(conds)) if conds else "")


def _render_attribute_resolution(result, backends):
    """The markdown lines of the delegation mappings that never resolve their region (one line per mapping) or whose
    attribute names cannot be decided (one line per registration site and builder), each naming the mapping's own
    registration push site and builder.  Empty when the join was not given the central describers (nothing was read)."""
    inventories = [(b, result["backends"][b]["attributeResolution"]) for b in backends
                   if result["backends"][b].get("attributeResolution")]
    if not inventories:
        return []
    out = ["## Delegation mappings that never resolve their region, or whose attribute names are undecidable", "",
           "Chip-independent: the mappings are read from source. A mapping is NEVER_RESOLVES when its region's central "
           "describer always states an attribute the mapping neither "
           "constrains nor projects (it cannot be selected for that region; one line per mapping); UNDECIDABLE when a "
           "name is stated on some paths only or a describer part cannot be followed (one line per registration site and "
           "builder). Every line names the mapping's OWN registration push site and its builder.", ""]
    for b, inventory in inventories:
        out.append("- backend `%s`: %s" % (b, ", ".join("%s %d" % kv for kv in sorted(inventory["counts"].items()))))
        for r in inventory["neverResolves"]:
            out.append("  - NEVER_RESOLVES %s `%s`/`%s` (%s): %s; %s%s" % (
                r["semantic"], r["api"], r["entry"], _types_phrase(r), _origin_phrase(r), _unconsumed_phrase(r),
                _per_token_phrase(r)))
        for g in inventory["undecidable"]:
            out.append("  - UNDECIDABLE %s: %d mapping%s (%s): %s: %s%s" % (
                g["semantic"], g["mappings"], "" if g["mappings"] == 1 else "s",
                ", ".join("`%s`" % a for a in g["apis"][:4]) + (", ..." if len(g["apis"]) > 4 else ""),
                _origin_phrase(g), g["blocking"],
                " [%s%s]" % (g.get("cause") or "?", "; producer " + g["producer"] if g.get("producer") else "")
                if g.get("cause") else ""))
    out.append("")
    return out


def render_delegation_resolution(delegation):
    """The attribute-resolution section of a delegation prepared by prepare_delegation, as render_matrix states it once after the
    chip sections (the same renderer over the same per-backend inventories), for a caller that has no chip join to render it
    with: the lines, ending in the blank line render_matrix's section ends with.  [] when no mapping carries a reading -- the
    delegation was never given the central describers, or the inventory predates v12: nothing is stated that was not read."""
    backends = dict((b, _backend_summary(v)) for b, v in (delegation or {}).get("backends", {}).items())
    return _render_attribute_resolution({"backends": backends}, sorted(backends))


def render_chip(result):
    """The markdown section of one chip."""
    rows = result["rows"]
    lanes = sorted(result["laneFacts"])
    backends = sorted(result["backends"])
    columns = [("lane", e) for e in lanes] + [("backend", b) for b in backends]
    out = []
    w = out.append
    w("## Chip `%s`" % result["chip"])
    w("")
    w("Facts file: `%s`%s." % (result.get("factsFile"), "" if result["artifactDeclared"] else
                                " (no ROWFACTS_ARTIFACT line: chip given explicitly)"))
    w("")
    w("### Columns")
    w("")
    for i, (kind, name) in enumerate(columns):
        facts = result["laneFacts"].get(name) if kind == "lane" else None
        extra = " (%s, %s presentation, admission type %s)" % (
            facts["kind"], facts["presentation"], facts.get("admissionType") or "unknown") if facts else ""
        w("%d. %s `%s`%s" % (i + 1, kind, name, extra))
    w("")
    w("### Lane facts (verdict [source]; emitting verdict in parentheses when it differs)")
    w("")
    w("Vocabulary (the file's ROWFACTS_LANE lines): %s. Lane facts source: %s. Mapped calls source: %s." % (
        ", ".join("%s %s%s" % (v["name"], v["type"], "/" + v["group"] if v["group"] else "")
                  for v in result.get("laneVocabulary", [])), result.get("laneFactsSource"),
        result.get("mappedCallsSource")))
    w("")
    for lane_name in lanes:
        conds = result["laneFacts"][lane_name].get("conditions", {})
        w("- `%s`: %s" % (lane_name, "; ".join("%s=%s[%s]%s" % (
            c, e["verdict"], e["answeredBy"], "(%s)" % e["emittingVerdict"] if "emittingVerdict" in e else "")
            for c, e in conds.items())))
    mapped = [(lane_name, c, e) for lane_name in lanes
              for c, e in result["laneFacts"][lane_name].get("conditions", {}).items() if "member" in e]
    if mapped:
        w("")
        w("### Mapped calls (v7: a member holds on a profile iff hasApi(api, revision) and not lacks(caps); numerics is "
          "reported, not evaluated)")
        w("")
        for lane_name, c, e in mapped:
            m = e["member"]
            per = e.get("profileVerdicts") or []
            w("- `%s` `%s` (api %s@%d caps %s numerics %s): lane %s, best %s; %s" % (
                lane_name, c, m["api"], m["revision"], ",".join(m["caps"]) or "-", m["numerics"], e["verdict"],
                e.get("best") or "-", "; ".join("%s=%s" % (p["profile"], p["verdict"]) for p in per) or
                "no profile verdicts (" + e["detail"] + ")"))
    required = [(lane_name, r) for lane_name in lanes for r in result["laneFacts"][lane_name].get("requirements", [])]
    if required:
        w("")
        w("### Device requirements (a table's require(): the token is declined on a device lacking the capability; the "
          "engine cell takes the best coverage profile)")
        w("")
        for lane_name, r in required:
            per = r.get("profiles") or []
            w("- `%s` %s `%s` requires %s (%s): best %s; %s%s" % (
                lane_name, r["table"].upper(), r["op"], ",".join(r["capabilities"]) or "-", ", ".join(r["where"]) or "-",
                r["best"], "; ".join("%s=%s" % (p["profile"], p["verdict"]) for p in per) or r["why"],
                "; legalized by the engine: " + "; ".join(r["legalized"]) if r.get("legalized") else ""))
    shape = [(lane_name, result["laneFacts"][lane_name].get("shapeGates") or {}) for lane_name in lanes]
    gated = [(lane_name, g) for lane_name, s in shape for g in s.get("gates", [])]
    shape_unread = sorted(set(s.get("reason") for _n, s in shape if s.get("status") == "NOT_READ"))
    if gated or shape_unread:
        w("")
        w("### Shape-gated tokens (a table entry whose condition is an extent the dispatch fixes asks the lane for more tokens; the "
          "facts file lists one canonical dispatch, so a row is `PER_CALL:<SHAPE condition>` conditional on a lane that lacks them)")
        w("")
        for why in shape_unread:
            w("- shape gates not read: %s" % why)
        for lane_name, g in gated:
            w("- `%s` %s %s (%s): %s%s needs %s; lane: %s; applies to a group that holds %s" % (
                lane_name, g["presentation"], g["kind"], g["where"], " and ".join(g["shape"]),
                "".join(" and " + c for c in g["lane"] + g["row"]), ",".join(g["tokens"]),
                ", ".join("%s=%s" % kv for kv in g["tokens"].items()),
                " | ".join(" & ".join(c) or "any" for c in g["companions"]) or "no companion (never applied)"))
    vocab = result.get("dtypeVocabulary")
    if vocab:
        w("")
        w("### Dtype keys (a row's per-dtype verdicts are keyed by the census dtype codes; a row states the dtypes of its ROWFACT "
          "groups and of its COVERAGE_EXPECTED lines)")
        w("")
        if vocab["status"] == "READ":
            w("- census dtype codes read from `%s`: exactly the join's table (%d codes)" % (vocab["file"], len(vocab["rowsStating"])))
        elif vocab["status"] == "MISMATCH":
            w("- census dtype codes read from `%s` DIFFER from the join's table: %s" % (
                vocab["file"], "; ".join("%s %s" % (k, ",".join(v)) for k, v in sorted(vocab.get("problems", {}).items()))))
        else:
            w("- census dtype codes %s: %s" % (vocab["status"], vocab.get("reason")))
        w("- rows stating each code: %s" % ", ".join("%s %d" % kv for kv in vocab["rowsStating"].items()))
        if vocab["unstated"]:
            w("- no row states: %s" % ", ".join(vocab["unstated"]))
        if vocab.get("nativeOnly"):
            w("- storage types with no mask bit (the lane census sweeps the mask bits only, so no lane row is swept at them): %s" %
              ", ".join(vocab["nativeOnly"]))
        if vocab["otherLabels"]:
            w("- labels a row states that the table does not hold: %s" % ", ".join("%s %d" % kv for kv in sorted(vocab["otherLabels"].items())))
        if vocab.get("keyedCells"):
            w("- keyed (dtype, target) cells of rows whose output type is a call argument: %d distinct" % len(vocab["keyedCells"]))
    if result["lanesNotRead"]:
        w("")
        w("Lanes not read: " + "; ".join("%s: %s" % kv for kv in sorted(result["lanesNotRead"].items())))
    w("")
    w("### Totals (rows per verdict)")
    w("")
    w("| column | I | D | C | U | K | ? | N | empty closure |")
    w("|---|---|---|---|---|---|---|---|---|")
    for kind, name in columns:
        s = result["summary"]["lanes" if kind == "lane" else "backends"][name]
        w("| %s `%s` | %d | %d | %d | %d | %d | %d | %d | %s |" % (
            kind, name, s[IMPLEMENTED], s[DELEGATED], s[CONDITIONAL], s[COLUMNS_UNDECLARED], s[KIND_NOT_DECLARED],
            s[FACTS_MISSING], s[NATIVE], s.get("emptyClosureRows", "-")))
    w("")
    w("Rows with facts violations: %d (see the JSON `violations`)." % len(result["violations"]))
    w("")
    w("### Conditional cells")
    w("")
    any_cond = False
    for kind, col in columns:
        groups = {}
        for name in sorted(rows):
            rec = rows[name]["lanes" if kind == "lane" else "backends"][col]
            if rec["verdict"] == CONDITIONAL:
                groups.setdefault(tuple(rec["conditions"]), []).append(name)
        for conds, names in sorted(groups.items()):
            any_cond = True
            w("- %s `%s`: %s: %d rows (%s%s)" % (kind, col, ", ".join(conds) or "unnamed", len(names),
                                                 ", ".join(names[:6]), ", ..." if len(names) > 6 else ""))
    if not any_cond:
        w("none")
    w("")
    w("### Undeclared columns (why a cell is U)")
    w("")
    any_u = False
    for kind, col in columns:
        groups = {}
        for name in sorted(rows):
            rec = rows[name]["lanes" if kind == "lane" else "backends"][col]
            if rec["verdict"] == COLUMNS_UNDECLARED:
                groups.setdefault(tuple(rec.get("missingColumns", [])), []).append(name)
        for cols, names in sorted(groups.items()):
            any_u = True
            w("- %s `%s`: missing %s: %d rows (%s%s)" % (kind, col, ", ".join(cols) or "unknown", len(names),
                                                         ", ".join(names[:6]), ", ..." if len(names) > 6 else ""))
    if not any_u:
        w("none")
    w("")
    w("### Rows (%d)" % len(rows))
    w("")
    w("```")
    width = max([len(r) for r in rows] + [4])
    w("%s  %s" % ("row".ljust(width), "".join(str((i + 1) % 10) for i in range(len(columns)))))
    for name in sorted(rows):
        entry = rows[name]
        w("%s  %s" % (name.ljust(width), "".join(
            VERDICT_LETTER[entry["lanes" if kind == "lane" else "backends"][col]["verdict"]]
            for kind, col in columns)))
    w("```")
    return out


def render_matrix(results):
    """Markdown coverage matrix: one section per chip, one line per row, one letter per column (lanes first,
    then delegation backends).  results: {chip: run_join result} (a single run_join result is accepted)."""
    if "chip" in results:
        results = {results["chip"]: results}
    out = ["# Declared coverage join", ""]
    out.append("Rendered by `tools/agent-workflow/coverage_join.py` from the per-artifact row facts, the lane tables "
               "read from source (`coverage_source.py`) and the delegation mappings; no artifact was loaded. Facts "
               "of one chip are never applied to another chip.")
    out.append("")
    out.append("Letters: I IMPLEMENTED, D DELEGATED, C CONDITIONAL (named conditions decide), U COLUMNS_UNDECLARED "
               "(the tokens fit but a column is missing; the `Undeclared columns` list of each chip says which: "
               "`exprTemplate` = no ROWEXPR_TEMPLATE line or an UNDECLARED answer, `monoid` = no ROWMONOID line or an "
               "UNDECLARED answer, `expr` = no ROWEXPR line), K KIND_NOT_DECLARED (the answer is UNDECLARED:*), ? "
               "FACTS_MISSING, N NATIVE. A conditional cell on `PLATFORM_HELPER:<backends>` is a WINDOW / "
               "non-projected ATTENTION row that an eager delegation backend's helper can take (whether the helper "
               "is enabled depends on its `BUILD:<guard>`, helpersAllowed, isUseONEDNN / MPS / Accelerate and a "
               "disabled engine).")
    out.append("")
    out.append("Named conditions: %s." % ", ".join(NAMED_CONDITIONS))
    out.append("")
    for chip in sorted(results):
        out.extend(render_chip(results[chip]))
        out.append("")
    # the delegation mappings are read from source, not from a chip: their attribute-resolution inventory is stated once
    inventory = next((r for r in (results[chip] for chip in sorted(results))
                      if any(b.get("attributeResolution") for b in r["backends"].values())), None)
    if inventory is not None:
        out.extend(_render_attribute_resolution(inventory, sorted(inventory["backends"])))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# experiment: a facts file with the ROWFACTS_LANE header and ROWEXPR lines taken from the census closure
# ---------------------------------------------------------------------------
# The LANE vocabulary the renderer (session c658a921) lists today, in canonical (enum) order; the experiment writes
# it as the ROWFACTS_LANE header of a sample that predates the format.  Nothing else in this module names it.
EXPERIMENT_LANE_VOCABULARY = (
    ("REDUCE_EXPANDED", "TYPE", "-"), ("CONTRACT_EXPANDED_FOR_CALL", "PER_CALL", "-"),
    ("LANE_INDEX_BRIDGE", "TYPE", "-"), ("LANE_INPUT_WRITE", "TYPE", "-"), ("LANE_OUTPUT_READ", "TYPE", "-"),
    ("LANE_TENSORIZED_CARRIED_REGION", "TYPE", "-"), ("LANE_NATIVE_SCAN_REGION", "TYPE", "-"),
    ("LANE_FOLD_ORDER_HOST_CHUNKS", "TYPE", "FOLD_ORDER"), ("LANE_FOLD_ORDER_DEVICE_BLOCK", "TYPE", "FOLD_ORDER"),
    ("LANE_CHUNKED_FOLD", "TYPE", "-"),
    # the expression-walk conditions of the renderer's b6 build (scope column TYPE | PER_CALL | DEVICE)
    ("IDIOM_MAX", "TYPE", "-"), ("IDIOM_MIN", "TYPE", "-"), ("IDIOM_MAX_SWAPPED", "TYPE", "-"),
    (FLUSH, "DEVICE", "-"),
    # the v5 renderer's tensor-table condition (REDUCE_EXPANDED's sibling for TensorOp::OFFSET)
    (OFFSET_EXPANDED, "TYPE", "-"),
    # the v6 parameterised family: `MAPPED_CALL:<api>` holds when the lane maps the staged part through that API
    ("MAPPED_CALL:*", "TYPE", "-"))


def rowstatic_of_kinds(kinds, outputs=None):
    """(body, bodyInputs, outputs) of a row the row kinds state completely, else None.  The kind states the body
    presence only where ACL_BODY_BY_KIND says so (MAP: body, CAST: none); a body-less row has no INPUT indices
    (`-`); a row with a body has a count no kind states; the descriptor's output count is no kind's fact, so it
    comes from `outputs` (the caller's count) or the row is not derivable."""
    bodies = set(ACL_BODY_BY_KIND.get(k) for k in kinds)
    if len(bodies) != 1 or None in bodies or outputs is None:
        return None
    body = bodies.pop()
    if body:
        return None
    return body, None, outputs


# v7: the MAPPED_CALL members of the sample's mapped regions (the mappings aclPrimitiveMappings / nnapiApiMappings
# register; caps from their capability masks).  `experiment --mapped-members` writes them as vocabulary lines.
EXPERIMENT_MEMBER_LINES = (
    "ROWFACTS_LANE MAPPED_CALL:CONTRACT/1:acl.neon.negemm:NEGEMM DEVICE api=acl.neon.negemm@2504 caps=MATRIX_UNIT "
    "numerics=EXACT",
    "ROWFACTS_LANE MAPPED_CALL:CONTRACT/1:android.nnapi:BATCH_MATMUL DEVICE api=android.nnapi@6 caps=MATRIX_UNIT "
    "numerics=EXACT",
    "ROWFACTS_LANE MAPPED_CALL:CALIBRATED_CONTRACT/1:acl.neon.negemmlowp:NEGEMMLowpMatrixMultiplyCore DEVICE "
    "api=acl.neon.negemmlowp@2504 caps=MATRIX_UNIT,INT8 numerics=EXACT",
    "ROWFACTS_LANE MAPPED_CALL:CALIBRATED_CONTRACT/1:android.nnapi:CONV_2D DEVICE api=android.nnapi@6 "
    "caps=MATRIX_UNIT,INT8 numerics=EXACT")
# the members a CONTRACT/1 row's laneSets name (canonical order = header order), and the row kind that has the region
EXPERIMENT_CONTRACT_MEMBERS = tuple(l.split(" ")[1] for l in EXPERIMENT_MEMBER_LINES[:2])
EXPERIMENT_CONTRACT_KIND = "MATMUL"
# The reason the experiment writes for a group whose region it does not project (`ROWREGION <row> <dtypes> NONE:experiment`: a file
# with any ROWREGION line needs one per group).  It states no region: the delegation half reads the group as REGION_UNKNOWN, never
# as a group that has no slot-level region.
EXPERIMENT_REGION_REASON = "experiment"
# v15 (F1c): `ROWMONOID ... -` says "the dispatch asks no monoid legality" and `ROWEXPR_TEMPLATE ... -` says "no graph a central
# template builds is asked".  Both are false for a group that folds, so the experiment never synthesizes them for a group whose
# ROWTOKENS name REDUCE or whose kind is one of these (RowDispatch.h:309-342: the kinds whose program a contract describer and a
# program builder make): the fold kinds (their program asks REDUCE legality pairs; the renderer states a MONOID@ACCUMULATOR) and,
# for the template column, the contract kinds whose graphs a central template builds from structure (the kinds the census declines
# at a template variant, TEMPLATE:<category>:UNSPECIFIED).  The group is left COLUMNS_UNDECLARED for that column.
EXPERIMENT_REDUCE_KINDS = ("REDUCE", "NORM", "LOSS_REDUCTION")
EXPERIMENT_TEMPLATE_KINDS = EXPERIMENT_REDUCE_KINDS + (
    "ATTENTION", "ATTENTION_BP", "ORDER", "SCAN", "RECURRENT_SCAN", "TRIANGULAR_SOLVE", "DENSE_RECURRENCE", "EINSUM",
    "CONVOLUTION", "WINDOW")
# Test doubles (the fixtures flip them to prove that each fix matters; production never does): F3 no row-union ROWEXPR on a
# multi-group row, F4 the CONTRACT/1 region per group, F1C no synthesized `-` monoid / template column for a group that asks one,
# F1C_PARTITION the file grammar's all-or-none-per-row rule for that column (a row in which some group says `-` states UNDECLARED
# for the groups that ask, instead of leaving them without a line).
V15_EXPERIMENT_FIXES = {"F3": True, "F4": True, "F1C": True, "F1C_PARTITION": True}


def experiment_columns(facts_text, decl, monoid_empty=False, rowexpr=True, template_empty=False, rowstatic=True,
                       outputs_of=None, mapped_members=False):
    """(text, counts) of a copy of a row-facts file with the ROWFACTS_LANE header (EXPERIMENT_LANE_VOCABULARY,
    unless the file has one), and with rowexpr one ROWEXPR line per ROWFACT group carrying the row's
    PRIMITIVE_CLOSURE ROW EXPR list.  That list is the row-level union over every group, so it is one group's own list only for
    a row of ONE group: a row of several groups gets no ROWEXPR line (v15, F3: its EXPR column stays COLUMNS_UNDECLARED until the
    facts give each group its own list), nor does a row the file already gives a ROWEXPR column.  monoid_empty also writes,
    after the row's last group, ROWMONOID lines in the final shape that ask no monoid: one
    `ROWMONOID <row> <dtypes> <WHOLE|POSITION> - -` per group and presentation; template_empty writes the same shape
    as `ROWEXPR_TEMPLATE ... - -` lines (the template column stays undeclared, COLUMNS_UNDECLARED, without it).  v15 (F1c): a
    group whose ROWTOKENS name REDUCE, or whose kind is a fold kind (monoid) or a template kind (template), asks something, so it
    is never told `-`: a row in which no group may say `-` gets no line of that column, and in a row in which some group does
    each asking group states `UNDECLARED` (the file grammar names every dtype of a row once the row has any line of the type);
    a row the file already gives that column is never doubled.
    Rows with no closure line get no ROWEXPR line.
    rowstatic: one `ROWSTATIC <row> BODY=no BODY_INPUTS=- OUTPUTS=<n>` line per row, where rowstatic_of_kinds derives
    the row completely from its kinds and `outputs_of` ({row: output count}); the file rule (every row needs a
    ROWSTATIC line once any exists) makes the synthesis all-or-none: when any row is not derivable, or the file
    already carries ROWSTATIC lines, none is written (counts["rowStaticNotDerived"] says how many rows lacked).
    mapped_members (v7): the four EXPERIMENT_MEMBER_LINES after the vocabulary, a `ROWREGION` line per group (the
    CONTRACT/1 region and part 0 for a GROUP whose own ROWFACT kind is EXPERIMENT_CONTRACT_KIND (v15, F4: not every group of a
    row one group of which is), `NONE:experiment` for every other group: a
    file with any ROWREGION line needs one per group) and, on each such group, one twin of every laneSet-`-` ROWTOKENS /
    ROWMONOID / ROWEXPR_TEMPLATE line (and of every other ROWTOKENS laneSet, joined with `&`) for each non-empty subset
    of the two CONTRACT/1 members (answer `-`: the lane maps the part, its part sources are empty).  Only with a
    synthesized header.  A ROWFACTS_FORMAT 2 input is refused (JoinError): its renderer states every column this copy synthesizes."""
    lines = facts_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if lines and lines[0] == "ROWFACTS_FORMAT 2":
        raise JoinError("experiment: the input is a ROWFACTS_FORMAT 2 file; its renderer states the ROWEXPR, ROWMONOID and "
                        "ROWEXPR_TEMPLATE columns, which the experiment synthesizes only for a FORMAT 1 sample")
    out = []
    counts = {"groups": 0, "rowsWithoutClosure": 0, "lines": 0, "laneLines": 0, "rowStatic": 0,
              "rowStaticNotDerived": 0, "memberLines": 0, "mappedRows": 0, "memberTwins": 0, "regionLines": 0,
              "mappedGroups": 0, "rowExprMultiGroup": 0, "rowExprCarried": 0, "monoidNotSynthesized": 0,
              "templateNotSynthesized": 0, "columnsCarried": 0, "monoidNotSynthesizedRows": 0,
              "templateNotSynthesizedRows": 0, "columnsNotSynthesizedRows": 0, "rowExprMultiGroupRows": []}
    not_synthesized = {"ROWMONOID": set(), "ROWEXPR_TEMPLATE": set()}   # tag -> the rows with a group left without its `-` line
    kinds_of = {}
    group_kinds = {}      # (row, dtypes) -> the kinds of that group's own ROWFACT line (v15: F4)
    group_folds = set()   # (row, dtypes) whose ROWTOKENS name REDUCE: it folds (v15: F1c)
    carried = {}          # tag -> the rows the file already gives that column (the renderer's own lines: never doubled)
    for raw in lines:
        parts = raw.split(" ")
        if parts[0] == "ROWFACT" and len(parts) > 3:
            kinds_of.setdefault(parts[1], set()).add(parts[3])
            group_kinds.setdefault((parts[1], parts[2]), set()).add(parts[3])
        elif parts[0] == "ROWTOKENS" and len(parts) > 5 and "REDUCE" in parts[5].split(","):
            group_folds.add((parts[1], parts[2]))
        elif parts[0] in ("ROWEXPR", "ROWMONOID", "ROWEXPR_TEMPLATE") and len(parts) > 1:
            carried.setdefault(parts[0], set()).add(parts[1])
    derived = dict((r, rowstatic_of_kinds(k, (outputs_of or {}).get(r))) for r, k in kinds_of.items())
    counts["rowStaticNotDerived"] = sum(1 for v in derived.values() if v is None)
    synthesize = rowstatic and bool(derived) and counts["rowStaticNotDerived"] == 0 and not any(
        l.startswith("ROWSTATIC ") for l in lines)
    header_end = 1
    if len(lines) > 1 and lines[1].startswith(ARTIFACT_PREFIX):
        header_end = 2
    out.extend(lines[:header_end])
    own_header = len(lines) > header_end and lines[header_end].startswith(LANE_PREFIX)
    if not own_header:
        for name, mode, group in EXPERIMENT_LANE_VOCABULARY:
            out.append("ROWFACTS_LANE %s %s %s" % (name, mode, group))
            counts["laneLines"] += 1
        if mapped_members:
            out.extend(EXPERIMENT_MEMBER_LINES)
            counts["memberLines"] = len(EXPERIMENT_MEMBER_LINES)
    mapped_members = mapped_members and not own_header
    subsets = ["&".join(EXPERIMENT_CONTRACT_MEMBERS[i] for i in range(len(EXPERIMENT_CONTRACT_MEMBERS)) if mask >> i & 1)
               for mask in range(1, 1 << len(EXPERIMENT_CONTRACT_MEMBERS))]
    lines = lines[header_end:]
    block = []
    row = None

    def flush():
        nonlocal block
        out.extend(block)
        if row is not None:
            if synthesize and derived.get(row) is not None:
                body, inputs, outputs = derived[row]
                out.append("ROWSTATIC %s BODY=%s BODY_INPUTS=%s OUTPUTS=%d" % (
                    row, "yes" if body else "no", "-" if inputs is None else inputs, outputs))
                counts["rowStatic"] += 1
                counts["lines"] += 1
            closure = decl["closure"].get(row)
            groups = [b.split(" ")[2] for b in block if b.startswith("ROWFACT ")]

            def mapped_group(g, _row=row):
                # v15 (F4): the CONTRACT/1 region belongs to the group whose OWN ROWFACT kind is the contract kind (cholesky: only
                # its integer group is MATMUL; its float groups are LINALG), never to every group of a row one group of which is
                kinds_here = group_kinds.get((_row, g), ()) if V15_EXPERIMENT_FIXES["F4"] else kinds_of.get(_row, ())
                return bool(mapped_members and EXPERIMENT_CONTRACT_KIND in kinds_here)

            if mapped_members:
                for b in block:
                    p = b.split(" ")
                    if p[0] == "ROWFACT":
                        if mapped_group(p[2]):
                            out.append("ROWREGION %s %s CONTRACT/1" % (row, p[2]))
                            out.append("ROWREGION_PART %s %s 0 CONTRACT/1" % (row, p[2]))
                            counts["regionLines"] += 2
                            counts["mappedGroups"] += 1
                        else:
                            out.append("ROWREGION %s %s NONE:%s" % (row, p[2], EXPERIMENT_REGION_REASON))
                            counts["regionLines"] += 1
                    elif p[0] == "ROWTOKENS" and mapped_group(p[2]) and not any(
                            m in p[4] for m in EXPERIMENT_CONTRACT_MEMBERS):
                        for ls in subsets:
                            out.append("ROWTOKENS %s %s %s %s -" % (row, p[2], p[3], ls if p[4] == "-" else p[4] + "&" + ls))
                            counts["memberTwins"] += 1
                if any(mapped_group(g) for g in groups):
                    counts["mappedRows"] += 1
            if rowexpr:
                if row in carried.get("ROWEXPR", ()):
                    counts["rowExprCarried"] += 1
                elif closure is None:
                    counts["rowsWithoutClosure"] += 1
                elif len(groups) != 1 and V15_EXPERIMENT_FIXES["F3"]:
                    # v15 (F3): the closure's EXPR list is the row-level union over every group; it is one group's own list only
                    # where the row has a single group.  A row of several groups gets no ROWEXPR line from the experiment:
                    # its EXPR column stays COLUMNS_UNDECLARED until the facts give each group its own list
                    counts["rowExprMultiGroup"] += 1
                    counts["rowExprMultiGroupRows"].append(row)
                else:
                    for g in groups:
                        out.append("ROWEXPR %s %s %s" % (row, g, ",".join(closure["exprs"]) or "-"))
                        counts["groups"] += 1
                        counts["lines"] += 1
            for tag, wanted in (("ROWMONOID", monoid_empty), ("ROWEXPR_TEMPLATE", template_empty)):
                if not wanted:
                    continue
                if row in carried.get(tag, ()):
                    counts["columnsCarried"] += 1
                    continue
                plan = []   # (group, presentations, asks, mapped)
                for g in groups:
                    pres = []
                    for b in block:
                        p = b.split(" ")
                        if p[0] == "ROWTOKENS" and p[2] == g and p[3] not in pres:
                            pres.append(p[3])
                    # v15 (F1c): `-` is a statement that nothing is asked; a group that folds, or whose kind builds template
                    # graphs, asks something, so it is never told `-` (COLUMNS_UNDECLARED instead) -- a CONTRACT/1 group's base
                    # line is the honest answer UNDECLARED (its mapped twins below state the mapped route)
                    kinds = group_kinds.get((row, g), ())
                    folds = V15_EXPERIMENT_FIXES["F1C"] and (
                        (row, g) in group_folds or any(k in EXPERIMENT_REDUCE_KINDS for k in kinds))
                    templated = V15_EXPERIMENT_FIXES["F1C"] and (
                        (row, g) in group_folds or any(k in EXPERIMENT_TEMPLATE_KINDS for k in kinds))
                    plan.append((g, pres, folds if tag == "ROWMONOID" else templated, mapped_group(g)))
                # the file grammar names every dtype of a row once the row has any line of the type (a column is all or none per
                # row): a row in which no group may say `-` gets no line (its whole column is undeclared), and in a row in which
                # some group does, each asking group states UNDECLARED instead of leaving a gap the file rule rejects
                states_asking = V15_EXPERIMENT_FIXES["F1C_PARTITION"] and any(mapped or not asks for _g, _p, asks, mapped in plan)
                for g, pres, asks, mapped in plan:
                    if asks and not mapped:
                        counts["monoidNotSynthesized" if tag == "ROWMONOID" else "templateNotSynthesized"] += 1
                        not_synthesized[tag].add(row)
                        if not states_asking:
                            continue
                    for p in pres:
                        out.append("%s %s %s %s - %s" % (tag, row, g, p, "UNDECLARED" if asks else "-"))
                        counts["lines"] += 1
                        if mapped:
                            for ls in subsets:
                                out.append("%s %s %s %s %s -" % (tag, row, g, p, ls))
                                counts["memberTwins"] += 1
        block = []

    for raw in lines:
        parts = raw.split(" ")
        if parts[0] in ("ROWFACT", "ROWTOKENS", "ROWREGION", "ROWREGION_PART", "ROWTYPES", "ROWTYPES_PART") and \
                len(parts) > 1:
            if parts[1] != row:
                flush()
                row = parts[1]
            block.append(raw)
        else:
            flush()
            row = None
            out.append(raw)
    flush()
    counts["monoidNotSynthesizedRows"] = len(not_synthesized["ROWMONOID"])
    counts["templateNotSynthesizedRows"] = len(not_synthesized["ROWEXPR_TEMPLATE"])
    counts["columnsNotSynthesizedRows"] = len(not_synthesized["ROWMONOID"] | not_synthesized["ROWEXPR_TEMPLATE"])
    return "\n".join(out) + "\n", counts


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def input_files(repo, facts_paths):
    """Every repo-relative file the join, the crosscheck and the render read."""
    import coverage_delegation as cd
    files = set()

    def rel(path):
        return os.path.relpath(os.path.abspath(path), repo).replace(os.sep, "/")

    for p in facts_paths:
        files.add(rel(p))
    files.update(TOOL_FILES)
    for engine in sorted(cs.LOCATORS):
        files.update(lane_files(engine))
    files.add(SPIRV_TRAITS_FILE)
    files.update((KERNEL_EXPR_ENUM, KERNEL_EXPR_MATH, DEVICE_PROFILE_HEADER))
    files.update(read_engine_map(repo)["files"])
    files.update(read_device_flush(repo)["files"])
    files.update(read_declared_profiles(repo)["files"])
    graph = GraphSources(repo)
    for engine in sorted(cs.LOCATORS):
        try:
            files.update(read_lane_capabilities(repo, engine, graph)["files"])
        except (JoinError, IOError, OSError):
            continue
    files.update(rel(p) for p in cd.collect_files())
    facts = cs.read_facts(repo)
    for engine in facts.engines:
        try:
            cs.read_lane(repo, engine)
        except cs.LocatorError:
            continue
    source_lane_facts(repo)
    files.update(cs._cache(repo).files)
    return sorted(f for f in files if f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _atomic_write(path, text):
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def split_spec(spec):
    """(path, chip|None) of a PATH[:CHIP] argument."""
    head, sep, tail = spec.rpartition(":")
    if sep and tail and "/" not in tail and "\\" not in tail and head:
        if tail not in CHIPS:
            raise JoinError("%s: chip %r is not one of %s" % (spec, tail, ", ".join(CHIPS)))
        return head, tail
    return spec, None


def facts_specs(args, repo):
    """[(path, explicit chip|None, discovered)] of the row-facts files: --row-facts (repeatable) or the files of
    libnd4j/KERNELSPEC_ROW_FACTS.*.txt."""
    specs = []
    if args.row_facts:
        for s in args.row_facts:
            path, chip = split_spec(s)
            specs.append((path, chip, False))
        return specs
    for path in sorted(glob.glob(os.path.join(repo, ROW_FACTS_GLOB))):
        chip = os.path.basename(path)[len("KERNELSPEC_ROW_FACTS."):-len(".txt")]
        if chip not in CHIPS:
            raise JoinError("%s: %r is not one of the chips %s" % (path, chip, ", ".join(CHIPS)))
        specs.append((path, chip, True))
    if not specs:
        raise JoinError("no row facts: pass --row-facts PATH[:CHIP] or render %s" % ROW_FACTS_GLOB)
    return specs


def load_facts(specs, expr_names=None):
    """{chip: (RowFacts, path)}; a malformed file raises RowFactsFileError (path + the malformed lines; the CLI
    prints them and returns 2), two files of one chip raise JoinError.  expr_names: the ExprOp name table the renderer's
    ROWEXPR / ROWEXPR_TEMPLATE lists are resolved through (LiveExprNames of the tree; parse_row_facts)."""
    out = {}
    for path, chip, discovered in specs:
        try:
            with open(path, "r", encoding="utf-8") as f:
                rf = parse_row_facts(f.read(), chip, require_artifact=discovered, expr_names=expr_names)
        except RowFactsFileError:
            raise
        except RowFactsError as exc:
            raise RowFactsFileError(path, exc.errors)
        if rf.chip in out:
            raise JoinError("two row-facts files for chip %s: %s and %s" % (rf.chip, out[rf.chip][1], path))
        out[rf.chip] = (rf, path)
    return out


def facts_for_census(census, facts, path):
    """(RowFacts, path) of the census's chip; a census whose chip has no facts file is refused."""
    if census.chip not in facts:
        raise JoinError("census %s is chip %s but no row-facts file for that chip was given or found" % (
            path, census.chip))
    return facts[census.chip]


def _expr_enum(repo):
    try:
        names = cs.read_facts(repo).expr_names
    except Exception:  # the live names are an optimization of the upper-casing rule
        return {}
    return dict((v, k) for k, v in names.items())


class LiveExprNames:
    """{exprOpName: ExprOp enumerator} of the tree's `exprOpName` switch (KernelExpr.cpp, read by coverage_source), read on the
    first call.  The renderer writes the ROWEXPR / ROWEXPR_TEMPLATE lists of a facts file with exprOpName; parse_row_facts
    resolves them to the enumerators the lane expression tables are keyed by.  A tree whose names cannot be read raises
    JoinError at the first list that needs them: no list is ever matched under the wrong spelling."""

    def __init__(self, repo):
        self.repo = repo
        self._table = None

    def __call__(self):
        if self._table is None:
            try:
                names = cs.read_facts(self.repo).expr_names
            except Exception as exc:
                raise JoinError("the ExprOp names (exprOpName) of %s could not be read: %s" % (self.repo, exc))
            if not names:
                raise JoinError("%s: the exprOpName switch lists no ExprOp name" % self.repo)
            self._table = dict((v, k) for k, v in names.items())
        return self._table


def _context(args):
    repo = os.path.abspath(args.repo or cs.default_repo())
    specs = facts_specs(args, repo)
    facts = load_facts(specs, LiveExprNames(repo))
    payload = None
    if args.lanes:
        with open(args.lanes, "r", encoding="utf-8") as f:
            payload = json.load(f)
    data, errors, universe = load_lane_data(repo, payload)
    delegation = load_delegation(args.delegation) if args.delegation else None
    if delegation is not None:
        # v12 (D1): the central describers (the attribute names a region states) and the declared device profiles
        # (the capability reading), both of this tree
        prepare_delegation(delegation, read_region_describers(load_describer_sources(repo)),
                           read_declared_profiles(repo))
    engine_map = read_engine_map(repo)
    return (repo, facts, data, errors, delegation, engine_map, universe.get("laneFactsSource"),
            universe.get("mappedCallsSource"))


# The lane engine each MAPPED_CALL api belongs to (the lane whose registration passes that api's mapping):
# aclPrimitiveMappings (acl.neon.*) on acl, nnapiApiMappings (android.nnapi) on nnapi.
MEMBER_API_LANES = (("acl.", "acl"), ("android.nnapi", "nnapi"))


def assume_lane_maps(models, rf):
    """Experiment only: take every MAPPED_CALL member of the facts file as listed (HOLDS) by the lane model of the lane
    its api belongs to (MEMBER_API_LANES), until coverage_source's lane facts list the members.  Returns the number of
    (lane, member) pairs assumed."""
    n = 0
    for name, m in rf.vocab.members.items():
        for prefix, engine in MEMBER_API_LANES:
            if m["api"].startswith(prefix) and engine in models:
                models[engine].assumed_maps.add(name)
                models[engine]._facts.pop(name, None)
                n += 1
    return n


def cmd_join(args):
    repo, facts, data, errors, delegation, engine_map, source, mapped_source = _context(args)
    results = {}
    for chip in sorted(facts):
        rf, path = facts[chip]
        models, errs = models_for_chip(data, errors, chip)
        if getattr(args, "assume_lane_maps", False):
            assume_lane_maps(models, rf)
        results[chip] = run_join(rf, models, errs, delegation, None, engine_map, os.path.relpath(path, repo), source,
                                 mapped_source)
    doc = {"format": FORMAT, "chips": results}
    if args.out:
        _atomic_write(args.out, json.dumps(doc, indent=1) + "\n")
    if args.md:
        _atomic_write(args.md, render_matrix(results))
    for chip, r in sorted(results.items()):
        s = r["summary"]
        print("chip %s: %d rows, %d lanes, %d backends, %d row-facts violations, %d lanes not read" % (
            chip, s["rows"], len(s["lanes"]), len(s["backends"]), len(r["violations"]), len(r["lanesNotRead"])))
        for engine, c in sorted(s["lanes"].items()):
            print("  lane %-13s %s | empty closure %d" % (
                engine, " ".join("%s=%d" % (v, c[v]) for v in VERDICTS), c["emptyClosureRows"]))
        for bname, c in sorted(s["backends"].items()):
            print("  backend %-10s %s" % (bname, " ".join("%s=%d" % (v, c[v]) for v in VERDICTS)))
    return 0


def cmd_crosscheck(args):
    repo, facts, data, errors, delegation, engine_map, _source, _mapped_source = _context(args)
    expr_enum = _expr_enum(repo)
    reports = {}
    text = []
    defects = 0
    for spec in args.census:
        path, chip = split_spec(spec)
        census = load_census(path, chip)
        rf, facts_path = facts_for_census(census, facts, path)
        decl_path = args.declaration or os.path.join(os.path.dirname(os.path.abspath(path)), "primitive-declaration.txt")
        decl = load_declaration(decl_path, expr_enum) if os.path.exists(decl_path) else None
        models, errs = models_for_chip(data, errors, census.chip)
        if getattr(args, "assume_lane_maps", False):
            assume_lane_maps(models, rf)
        validate_against_expected(rf, census.expected)
        rows = join_rows(rf, models, delegation, census.expected, engine_map)
        try:
            declared, declared_why = read_declared_profiles(repo), None
        except OSError as exc:
            # a tree without the profile sources (a synthetic one): the profile sets are not checked, and the report says so
            declared, declared_why = None, "%s: %s" % (type(exc).__name__, exc)
        # SAMPLE_CONTRADICTS_REGISTERED does not depend on the chip: the first chip's report carries it
        report = crosscheck(rows, models, census, rf, decl, delegation, engine_map, declared, samples=not reports)
        report["profileSetsNotChecked"] = declared_why
        report["violations"] = rf.violations
        report["lanesNotRead"] = errs
        report["factsFile"] = os.path.relpath(facts_path, repo)
        report["censusFile"] = path
        report["declarationFile"] = decl_path if decl is not None else None
        reports[census.chip] = report
        defects += report["defectCount"]
        text.append(render_crosscheck(report))
        text.append("row-facts violations: %d\n" % len(rf.violations))
    doc = {"format": FORMAT, "chips": reports, "defectCount": defects}
    if args.out:
        _atomic_write(args.out, json.dumps(doc, indent=1) + "\n")
    if args.md:
        _atomic_write(args.md, "\n".join(text))
    sys.stdout.write("\n".join(text))
    return 1 if defects else 0


def cmd_render(args):
    repo, facts, data, errors, delegation, engine_map, source, mapped_source = _context(args)
    results = {}
    for chip in sorted(facts):
        rf, path = facts[chip]
        models, errs = models_for_chip(data, errors, chip)
        results[chip] = run_join(rf, models, errs, delegation, None, engine_map, os.path.relpath(path, repo), source,
                                 mapped_source)
    _atomic_write(args.out, render_matrix(results))
    return 0


def cmd_inputs(args):
    repo = os.path.abspath(args.repo or cs.default_repo())
    specs = facts_specs(args, repo)
    for f in input_files(repo, [p for p, _c, _d in specs]):
        print(f)
    return 0


def cmd_experiment(args):
    repo = os.path.abspath(args.repo or cs.default_repo())
    path, chip = split_spec(args.row_facts[0])
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    decl = load_declaration(args.declaration, _expr_enum(repo))
    out, counts = experiment_columns(text, decl, args.monoid_empty, not args.no_rowexpr, args.template_empty,
                                     mapped_members=getattr(args, "mapped_members", False))
    parse_row_facts(out, chip, expr_names=LiveExprNames(repo))
    _atomic_write(args.out, out)
    print("experiment: %d ROWFACTS_LANE lines, %d ROWEXPR groups, %d lines added, %d rows without a closure line, "
          "%d ROWSTATIC lines (%d rows not derivable from their kinds)" % (
              counts["laneLines"], counts["groups"], counts["lines"], counts["rowsWithoutClosure"],
              counts["rowStatic"], counts["rowStaticNotDerived"]))
    print("experiment: ROWEXPR left undeclared on %d multi-group rows (the closure list is the row-level union)%s, %d rows "
          "already carry ROWEXPR; no `-` ROWMONOID for %d groups (%d rows) and no `-` ROWEXPR_TEMPLATE for %d groups (%d rows) "
          "that fold or build template graphs, %d distinct rows in all; %d rows already carry that column" % (
              counts["rowExprMultiGroup"], (": " + ", ".join(counts["rowExprMultiGroupRows"])) if counts[
                  "rowExprMultiGroupRows"] else "", counts["rowExprCarried"], counts["monoidNotSynthesized"],
              counts["monoidNotSynthesizedRows"], counts["templateNotSynthesized"], counts["templateNotSynthesizedRows"],
              counts["columnsNotSynthesizedRows"], counts["columnsCarried"]))
    if getattr(args, "mapped_members", False):
        print("experiment: %d MAPPED_CALL member lines, %d CONTRACT/1 rows (%d groups), %d member twin lines, "
              "%d ROWREGION lines" % (counts["memberLines"], counts["mappedRows"], counts["mappedGroups"],
                                      counts["memberTwins"], counts["regionLines"]))
    return 0


PRESENTATION_FACT = "LANE_PRESENTATION"
# the lane facts this module's own readers answer (the fallback when coverage_source gives no answer), by name
FALLBACK_FACTS = (REDUCE_EXPANDED, OFFSET_EXPANDED, BELOW_EXPANDED, LANE_INDEX_BRIDGE, LANE_INPUT_WRITE, LANE_OUTPUT_READ,
                  LANE_TENSORIZED_CARRIED_REGION, LANE_NATIVE_SCAN_REGION, LANE_FOLD_ORDER_HOST_CHUNKS,
                  LANE_FOLD_ORDER_DEVICE_BLOCK, LANE_CHUNKED_FOLD, "IDIOM_MAX", "IDIOM_MIN", "IDIOM_MAX_SWAPPED", FLUSH
                  ) + NEW_LANE_FACTS


def _own_verdict(fact):
    """The verdict of a fallback-reader fact as it reads in the table: a CONDITIONAL one names its atoms."""
    return "%s(%s)" % (fact["verdict"], ",".join(fact["atoms"])) if fact["verdict"] == "CONDITIONAL" else fact["verdict"]


def compare_lane_readers(data, chip="cpu"):
    """[{"engine", "fact", "source", "own", "status"}]: for every lane and every lane fact both readers answer, the
    verdict coverage_source's read_all_lane_admission gives (its CONDITIONAL read as the named condition UNDECIDABLE, as
    normalize_source_fact does) against the verdict of this module's own fallback reader called directly (LaneModel
    _own_fact on a model built with no source record, so the source cannot answer for it), each with its detail and
    source line.  status: agree (equal verdicts), disagree, source-only (the source answers, no fallback reader knows
    the fact) or own-only (the fallback answers, the source does not list the fact), none (neither).  The
    presentation (WHOLE / POSITION) is the fact LANE_PRESENTATION: the source's against read_whole_space."""
    out = []
    for engine, d in sorted(data.items()):
        src = d.get("src")
        own_model = build_lane_model(engine, d["lane"], d["whole"][0], d["whole"][1], d["caps"], chip, None,
                                     d.get("flushComposition"))
        if own_model is None or src is None:
            continue
        src_facts = src.get("facts") or {}
        for name in list(FALLBACK_FACTS) + [PRESENTATION_FACT] + sorted(n for n in src_facts if n not in FALLBACK_FACTS):
            if name == PRESENTATION_FACT:
                pres = src.get("presentation")
                s = None if pres is None else {"verdict": {"WHOLE": "HOLDS", "POSITION": "ABSENT"}.get(pres, "UNDECIDABLE"),
                                               "detail": "presentation %s" % pres, "where": []}
                o = {"verdict": "HOLDS" if d["whole"][0] else "ABSENT", "detail": "wholeSpace %s" % bool(d["whole"][0]),
                     "where": list(d["whole"][1] or []), "atoms": ()}
            else:
                s = normalize_source_fact(engine, name, src_facts[name]) if name in src_facts else None
                o = own_model._own_fact(name) if name in FALLBACK_FACTS else None
            if s is None and o is None:
                continue
            ov = None if o is None else _own_verdict(o)
            status = ("own-only" if s is None else "source-only" if o is None else
                      "agree" if s["verdict"] == ov else "disagree")
            out.append({"engine": engine, "fact": name,
                        "source": None if s is None else {"verdict": s["verdict"], "detail": s["detail"],
                                                          "where": list(s["where"])},
                        "own": None if o is None else {"verdict": ov, "detail": o["detail"], "where": list(o["where"])},
                        "status": status})
    return out


def lane_reader_lines(data, chip="cpu", show_all=False, engines=None, facts=None):
    """The reader cross-check (compare_lane_readers) as text: the counts per status, then every disagreement with both
    verdicts, both details and both source lines (every agreeing pair too with show_all), then the facts only one
    reader answers.  engines / facts: only the pairs of these lanes / facts."""
    rows = [r for r in compare_lane_readers(data, chip)
            if (not engines or r["engine"] in engines) and (not facts or r["fact"] in facts)]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    out = ["lane reader cross-check (coverage_source read_all_lane_admission vs this module's fallback readers): %d (lane, "
           "fact) pairs: %s" % (len(rows), ", ".join("%s %d" % (k, counts[k]) for k in sorted(counts)) or "none")]
    for r in rows:
        if r["status"] != "disagree" and not (show_all and r["status"] == "agree"):
            continue
        s, o = r["source"], r["own"]
        out.append("  %s %s %s: coverage_source %s [%s] @ %s | fallback %s [%s] @ %s" % (
            "DISAGREE" if r["status"] == "disagree" else "agree", r["engine"], r["fact"], s["verdict"],
            s["detail"][:300], ",".join(s["where"]) or "-", o["verdict"], o["detail"][:300],
            ",".join(o["where"]) or "-"))
    only = {}
    for r in rows:
        if r["status"] in ("source-only", "own-only"):
            only.setdefault((r["status"], r["fact"]), []).append(r["engine"])
    for (status, fact), lanes in sorted(only.items()):
        out.append("  %s %s: %s" % (status.upper(), fact, ", ".join(lanes)))
    for engine, d in sorted(data.items()):   # informational: emitting-lane traits that differ from the registered ones
        if (engines and engine not in engines) or not d.get("caps"):
            continue
        for line in d["caps"].get("traitsDrift") or ():
            out.append("  DRIFT (informational; admission reads the registered traits) %s: %s" % (engine, line))
    return out


def cmd_lane_readers(args):
    """The lane reader cross-check on its own (no facts file needed): coverage_source's lane facts against this
    module's fallback readers, per lane and fact."""
    repo = os.path.abspath(args.repo or cs.default_repo())
    payload = None
    if getattr(args, "lanes", None):
        with open(args.lanes, "r", encoding="utf-8") as f:
            payload = json.load(f)
    data, _errors, universe = load_lane_data(repo, payload)
    print("lane facts source: %s" % universe.get("laneFactsSource"))
    split = lambda text: [t for t in (text or "").split(",") if t]
    for line in lane_reader_lines(data, getattr(args, "chip", None) or "cpu", getattr(args, "all", False),
                                  split(getattr(args, "engine", None)), split(getattr(args, "fact", None))):
        print(line)
    return 0


def cmd_lane_facts(args):
    """Per lane and vocabulary name: the verdict of the lane fact, which source answered (coverage_source or this
    module's own reader / ROWFACTS_LANE) and the detail; the first lines state whether coverage_source exposes
    read_all_lane_admission and read_mapped_calls; the last lines are the reader cross-check (lane_reader_lines)."""
    repo, facts, data, errors, _delegation, _engine_map, source, mapped_source = _context(args)
    print("lane facts source: %s" % source)
    print("mapped calls source: %s" % mapped_source)
    for chip in sorted(facts):
        rf, _path = facts[chip]
        models, _errs = models_for_chip(data, errors, chip)
        print("chip %s vocabulary: %s" % (chip, ", ".join("%s %s %s" % (n, rf.vocab.mode[n], rf.vocab.group[n] or "-")
                                                          for n in rf.vocab.names)))
        for engine, model in sorted(models.items()):
            conds = model.facts(rf.vocab)["conditions"]
            print("lane %s (admission %s)" % (engine, model.admission_type()))
            for name in rf.vocab.names:
                e = conds[name]
                print("  %-34s %-12s [%s] %s%s" % (name, e["verdict"], e["answeredBy"], e["detail"][:600],
                                                    " @ " + ",".join(e["where"][:2]) if e.get("where") else ""))
    for line in lane_reader_lines(data):
        print(line)
    return 0


def _api_texts(entries):
    """The rendering of a profile's api entries: `name@revision [IF guards] (file:line)`, consecutive revisions of one api
    with the same guards and place as one `name@first..last` range."""
    out = []
    idx = 0
    while idx < len(entries):
        a = entries[idx]
        end = idx
        while (a["revision"] is not None and end + 1 < len(entries) and entries[end + 1]["api"] == a["api"] and
               entries[end + 1]["guards"] == a["guards"] and entries[end + 1]["where"] == a["where"] and
               entries[end + 1]["revision"] == entries[end]["revision"] + 1):
            end += 1
        if a["revision"] is None:
            rev = a["revisionExpr"]
        elif end > idx:
            rev = "%d..%d" % (a["revision"], entries[end]["revision"])
        else:
            rev = "%d" % a["revision"]
        out.append("%s@%s%s (%s)" % (a["api"] or a["apiExpr"], rev, " IF " + a["guards"] if a["guards"] else "", a["where"]))
        idx = end + 1
    return out


def profile_table_lines(declared, chip=None):
    """One block per engine: every declared profile (coverageDeviceProfiles order) with its apis and the capability
    facts DeviceProfile::has reads, each with its guard text and file:line; a runtime-valued fact is shown as the
    named condition `?(<text>)`.  With `chip`, a registered profile the chip's native artifact does not compile is one
    line `not built for chip <c> (<reason>)` and not in the set; one whose scope is unknown stays with the reason as a
    note (registration_scope).  A deduped registration is in no set (it is one of the samples already there) but the
    chip compiles it or not like any other: one the chip does not compile is `not built`, not `deduped`."""
    out = []
    contra = {}
    contradictions = sample_contradictions(declared)
    for c in contradictions:
        contra.setdefault((c["engine"], c["sample"], c["sampleWhere"]), []).append(c)
    for key, entry in sorted(declared["engines"].items()):
        scopes = {}
        dedup = [(d, ("built", "")) for d in entry.get("deduped", [])]
        if chip is not None:
            scopes = {id(p): registration_scope(declared, p, chip) for p in entry["registered"]}
            dedup = [(d, registration_scope(declared, d, chip)) for d in entry.get("deduped", [])]
        absent = [p for p in entry["registered"] if scopes.get(id(p), ("built",))[0] == "not-built"]
        in_set = [p for p in entry["registered"] if scopes.get(id(p), ("built",))[0] != "not-built"]
        dropped = [(d, s) for d, s in dedup if s[0] != "not-built"]
        dedup_absent = [(d, s) for d, s in dedup if s[0] == "not-built"]
        out.append("engine %s: %d canonical, %d registered%s%s" % (
            key, len(entry["canonical"]), len(in_set),
            ", %d not built for chip %s" % (len(absent) + len(dedup_absent), chip) if absent or dedup_absent else "",
            ", %d deduped (profileKey equal to an earlier profile of the set)" % len(dropped) if dropped else ""))
        for p in absent:
            out.append("  %s [registered, %s] not built for chip %s (%s)" % (
                p["id"], p["where"], chip, scopes[id(p)][1]))
        for d, (_state, why) in dedup_absent:
            out.append("  %s [registered, %s] not built for chip %s (%s)" % (
                "the registered profile" if d.get("oneOf") else d["profile"], d["where"], chip, why))
        for p in entry["canonical"] + in_set:
            apis = _api_texts(p["apis"])
            if p.get("apisRuntime"):
                apis.append("apis=?(%s) (%s)" % (p["apisRuntime"]["expr"], p["apisRuntime"]["where"]))
            unknown = [f for f in p["fields"].values() if f["value"] is None]
            guards = set(f["guards"] for f in unknown if f["guards"])
            common = next(iter(guards)) if len(guards) == 1 else None
            reasons = set(f["reason"] for f in unknown)
            same = next(iter(reasons)) if len(reasons) == 1 and len(unknown) > 1 else None
            caps = []
            for cap in declared["capabilities"]:
                _kind, field = declared["capabilityFields"][cap]
                f = p["fields"][field]
                value = {True: "yes", False: "no"}.get(f["value"])
                if value is None:
                    value = "?" if same is not None else "?(%s%s)" % (
                        f["reason"], " IF " + f["guards"] if f["guards"] and f["guards"] != common else "")
                caps.append("%s=%s" % (cap, value))
            runtime = p.get("keyRuntime")
            note = "" if runtime is None else (
                "; profileKey static" if not runtime else
                "; profileKey has runtime-valued %s -> distinct from every other profile, never deduped" %
                ",".join(runtime))
            scope = scopes.get(id(p))
            if scope is not None and scope[0] == "unknown":
                note += "; kept, chip %s scope not decided: %s" % (chip, scope[1])
            out.append("  %s [%s, %s] apis: %s%s" % (p["id"], p["origin"], p["where"], "; ".join(apis) or "none", note))
            out.append("    caps: %s" % " ".join(caps))
            if same is not None:
                out.append("    every ? fact above: %s" % same)
            if common:
                out.append("    every ? / ?(..) fact above is under: %s" % common)
            for contradiction in contra.get((key, p["id"], p["where"]), ()) if p["origin"] == "canonical" else ():
                out.append("    contradicts registered: %s" % contradiction["text"])
        for d, (state, why) in dropped:
            note = "; kept, chip %s scope not decided: %s" % (chip, why) if state == "unknown" else ""
            if d.get("oneOf"):
                out.append("  deduped: the registered profile [registered, %s] is one of %s (the export profiles it copies "
                           "at %s; ordinal is not a profileKey member), so it has the profileKey of the sample it is (%s)%s" % (
                               d["where"], d["sameAs"], d["oneOf"], d["sameAsWhere"], note))
                continue
            out.append("  deduped: %s [registered, %s] has the profileKey of %s (%s)%s" % (
                d["profile"], d["where"], d["sameAs"], d["sameAsWhere"], note))
    for where, why in declared["unread"]:
        out.append("registration not read (%s): %s" % (where, why))
    # v14: every statement that changes a list member in a form the reader does not execute, with its file:line (the member is
    # UNDECIDABLE on the paths it is on); the summary line counts them whether or not there are any
    unexecuted = declared.get("unexecutedListMutations") or []
    for rec in unexecuted:
        builds = sorted(set("%s %s [%s]" % (r["engine"] or "value function", r["profile"] or "-", r["origin"])
                            for r in rec["profiles"]))
        out.append("list mutation not executed (%s): %s `%s` (%s)%s: %s; builds %s" % (
            C_LIST_UNEXECUTED, rec["field"], rec["text"], rec["where"], " IF " + rec["guards"] if rec["guards"] else "",
            rec["reason"], "; ".join(builds)))
    per = {}
    for c in contradictions:
        per[c["engine"]] = per.get(c["engine"], 0) + 1
    out.append("sample contradictions (%s): %d%s; list mutations not executed (%s): %d" % (
        C_SAMPLE_CONTRADICTS, len(contradictions),
        " (%s)" % ", ".join("%s %d" % (k, n) for k, n in sorted(per.items())) if per else "",
        C_LIST_UNEXECUTED, len(unexecuted)))
    if declared.get("unreadAnyEngine") or declared.get("unreadEngines"):
        out.append("sample contradictions are not checked for %s: a registration of it was not read" % (
            "any engine" if declared.get("unreadAnyEngine") else ", ".join(declared["unreadEngines"])))
    return out


def _json_value(x):
    """x as JSON data: tuples and sets are lists (a set sorted), anything that is not a plain value its text."""
    if isinstance(x, dict):
        return dict((str(k), _json_value(v)) for k, v in x.items())
    if isinstance(x, (set, frozenset)):
        return sorted((_json_value(v) for v in x), key=repr)
    if isinstance(x, (list, tuple)):
        return [_json_value(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return str(x)


_PROFILE_JSON_KEYS = ("id", "origin", "where", "fields", "key", "apis", "apisRuntime", "variants", "unexecuted", "keyRuntime",
                      "build")


def profiles_document(declared, chip=None):
    """The `profiles --json` document: every declared profile with its capability facts, profileKey members, the paths
    (`variants`: the profileKey vector of every path through its registration, a set-valued member as its type names, None for
    any), the list statements the reader does not execute (`unexecuted`, with file:line) and, once, `unexecutedListMutations`
    and `sampleContradictions` with the counters the summary line of `profiles` states."""
    def one(p):
        return _json_value(dict((k, p[k]) for k in _PROFILE_JSON_KEYS if k in p))

    engines = {}
    for key, entry in sorted(declared["engines"].items()):
        engines[key] = {"canonical": [one(p) for p in entry["canonical"]], "registered": [one(p) for p in entry["registered"]],
                        "deduped": [dict(_json_value(dict((k, d[k]) for k in ("profile", "where", "sameAs", "sameAsWhere")
                                                          if k in d)), record=one(d["record"]) if d.get("record") else None)
                                    for d in entry.get("deduped", ())]}
    contradictions = sample_contradictions(declared)
    unexecuted = declared.get("unexecutedListMutations") or []
    return {"repo": declared.get("repo"), "chip": chip, "engines": engines, "unread": _json_value(declared["unread"]),
            "unexecutedListMutations": _json_value(unexecuted),
            "sampleContradictions": [_json_value(dict((k, c[k]) for k in ("engine", "sample", "sampleWhere", "fact", "text",
                                                                          "places"))) for c in contradictions],
            "counters": {C_LIST_UNEXECUTED: len(unexecuted), C_SAMPLE_CONTRADICTS: len(contradictions)}}


def cmd_profiles(args):
    """The declared device profiles of the tree (read_declared_profiles), per engine; --api <name>@<rev> [--caps A,B]
    [--engine E] also prints that predicate's verdict on each of the engine's profiles."""
    repo = os.path.abspath(args.repo or cs.default_repo())
    declared = read_declared_profiles(repo)
    chip = getattr(args, "chip", None)
    if chip is not None and chip not in CHIPS:
        raise JoinError("--chip %r is not one of %s" % (chip, ", ".join(CHIPS)))
    for line in profile_table_lines(declared, chip):
        print(line)
    if getattr(args, "json", None):
        _atomic_write(args.json, json.dumps(profiles_document(declared, chip), indent=1) + "\n")
    if getattr(args, "api", None):
        m = _API_REV.match(args.api)
        if m is None:
            raise JoinError("--api must be <name>@<revision>")
        member = {"api": m.group(1), "revision": int(m.group(2)), "numerics": "EXACT",
                  "caps": tuple(c for c in (args.caps or "").split(",") if c)}
        for v in member_profile_verdicts(declared, member, args.engine, chip):
            print("%s %s %s: %s" % (args.engine, v["profile"], v["verdict"], v["detail"]))
    return 0


def cmd_engine_map(args):
    """The complete samediff::Engine -> getEngineName -> helper provider map of libnd4j/include/execution/Engine.h."""
    repo = os.path.abspath(args.repo or cs.default_repo())
    em = read_engine_map(repo)
    for e in em["engines"]:
        print("%-16s %3d  %-12s hand-written PLATFORM_IMPL: %d" % (e["engine"], e["number"], e["label"],
                                                                  e["handWrittenPlatformImpl"]))
        for p in e["providers"]:
            guard = "%s (%s)" % (p["guard"]["macro"], p["guard"]["where"]) if p.get("guard") else "-"
            print("    %-14s %-34s %s lane=%s guard=%s @ %s" % (p["kind"], p["provider"], p["phase"],
                                                                 ",".join(p["laneEngines"]) or "-", guard, p["where"]))
    return 0


def _v14_cause(resolution):
    """The cause label of a v14 reading (the v14 reader stated its reason in prose only)."""
    state = resolution["state"]
    if state == "RESOLVES":
        return "-"
    if state == "NEVER_RESOLVES":
        return "ALWAYS_STATES"
    blocking = resolution.get("blocking") or ""
    if resolution.get("attribute"):
        return "SOME_PATHS"
    if blocking.startswith("no central describer"):
        return "NO_DESCRIBER"
    if blocking.startswith("the mapping's own"):
        return "OWN_UNREAD"
    return "OPAQUE_PUSH"


def _tally(counts, key, n=1):
    counts[key] = counts.get(key, 0) + n


def resolution_comparison(delegation, sources):
    """The v14 and the v15 reading of every mapping of a loaded delegation inventory against the describers in `sources`:
    {"backends": {name: {"family", "mappings", "v14": {state: n}, "v15": {state: n}, "v14Causes": {"STATE/CAUSE": n},
    "v15Causes": {...}, "transitions": {"A -> B": n}, "v14Groups": n, "v15Groups": n}}, "total": the same summed,
    "neverGroups": [one per (backend, region key, registration push site, builder, blocking line) of the v15 NEVER_RESOLVES
    mappings, with `v14` the v14 states of its mappings and the unconsumed names or the blocking line], "undecidable":
    {"<cause>": n groups}}.  Nothing in `delegation` is changed."""
    old_describers = read_region_describers_v14(dict((rel, text) for rel, text in sources.items() if not rel.endswith(".h")))
    new_describers = read_region_describers(sources)
    report = {"backends": {}, "neverGroups": [], "undecidable": {}}
    total = {"mappings": 0, "v14": {}, "v15": {}, "v14Causes": {}, "v15Causes": {}, "transitions": {}, "slot": {}, "perToken": {}}
    never_groups = {}
    for bname, backend in sorted((delegation or {}).get("backends", {}).items()):
        old_maps, new_maps = [], []
        one = {"family": backend.get("family"), "mappings": 0, "v14": {}, "v15": {}, "v14Causes": {}, "v15Causes": {},
               "transitions": {}, "slot": {}, "perToken": {}}
        for m in backend["mappings"]:
            if "constraints" not in m or "attributes" not in m:
                continue
            old = attribute_resolution_v14(m, old_describers)
            new = attribute_resolution(m, new_describers, backend.get("family"))
            old_maps.append(dict(m, attributeResolution=old))
            new_maps.append(dict(m, attributeResolution=new))
            one["mappings"] += 1
            for table, state, cause in (("v14", old["state"], _v14_cause(old)), ("v15", new["state"], new.get("cause") or "-")):
                _tally(one[table], state)
                _tally(one[table + "Causes"], "%s/%s" % (state, cause))
                _tally(total[table], state)
                _tally(total[table + "Causes"], "%s/%s" % (state, cause))
            _tally(one["transitions"], "%s -> %s" % (old["state"], new["state"]))
            _tally(total["transitions"], "%s -> %s" % (old["state"], new["state"]))
            # the two producers' readings: SLOT is the census route's producer (the delegation half reads it), PER_TOKEN a mapped
            # token inside a TRANSLATED cell ("-": no producer takes the lane's mapping table for the key)
            slot_state = (new.get("slot") or {}).get("state", new["state"])
            token_state = (new.get("perToken") or {}).get("state", "-")
            for table in (one, total):
                _tally(table["slot"], slot_state)
                _tally(table["perToken"], token_state)
            if new["state"] == "RESOLVES" and old_describers.get(m["semantic"]):
                # consistency with the v14 reading: a name the v14 reader says the key's describer ALWAYS states, that a RESOLVES
                # mapping neither constrains nor projects, is either a v14 mistake or leniency of the path model
                consumed, _why = _consumed_names(m)
                lost = [n for n in old_describers[m["semantic"]]["always"] if n not in consumed and not _auto_name(n)]
                if lost:
                    report.setdefault("alwaysDisagreements", []).append(
                        {"backend": bname, "semantic": m["semantic"], "api": m.get("api"), "entry": m.get("entry"), "names": lost,
                         "producer": new.get("producer")})
            if new["state"] == "NEVER_RESOLVES":
                record = resolution_record(m, new)
                signature = (bname, m.get("semantic"), m.get("source"), m.get("builder"), m.get("builderFunction"),
                             new.get("cause"), tuple(record.get("unconsumed") or ()), new.get("blocking"))
                group = never_groups.setdefault(signature, {
                    "backend": bname, "semantic": m.get("semantic"), "source": m.get("source"), "builder": m.get("builder"),
                    "builderFunction": m.get("builderFunction"), "registrarFunction": m.get("registrarFunction"),
                    "cause": new.get("cause"), "unconsumed": record.get("unconsumed"), "blocking": new.get("blocking"),
                    "attribute": new.get("attribute"), "describer": new.get("describer"), "mappings": 0, "apis": [],
                    "v14": {}, "producerVerdicts": record.get("producerVerdicts")})
                group["mappings"] += 1
                _tally(group["v14"], old["state"])
                if m.get("api") not in group["apis"]:
                    group["apis"].append(m.get("api"))
        total["mappings"] += one["mappings"]
        inv14, inv15 = attribute_resolution_inventory(old_maps), attribute_resolution_inventory(new_maps)
        one["v14Groups"] = len(inv14["undecidable"]) if inv14 else 0
        one["v15Groups"] = len(inv15["undecidable"]) if inv15 else 0
        one["undecidableGroups"] = list(inv15["undecidable"]) if inv15 else []
        if inv15:
            for g in inv15["undecidable"]:
                _tally(report["undecidable"], g.get("cause") or "?")
        report["backends"][bname] = one
    report["total"] = total
    report["neverGroups"] = sorted(never_groups.values(), key=lambda g: (g["backend"], g["semantic"] or "", g["source"] or ""))
    return report


def _counts_text(counts):
    return " ".join("%s=%d" % (k, v) for k, v in sorted(counts.items())) or "-"


def _brief(text):
    """`text` with the long common path prefixes of this tree shortened (the listing of `resolution` only)."""
    if not text:
        return text
    return (str(text).replace("libnd4j/include/graph/kernelspec/impl/", "impl/").replace(
        "libnd4j/include/ops/declarable/platform/", "platform/").replace("libnd4j/include/graph/", "graph/"))


def cmd_resolution(args):
    """The v14 / v15 reading of the delegation mappings (before / after counts by backend and by cause, every group that is
    NEVER_RESOLVES with its push site, builder and blocking line), and the describer producers and paths behind it."""
    repo = os.path.abspath(args.repo or cs.default_repo())
    sources = load_describer_sources(repo)
    if args.producers or args.key:
        engine = _PathEngine(sources)
        found = engine.producers()
        for p in found:
            if args.key and args.key not in p["keys"]:
                continue
            print("%s @%s:%d var=%s lane=%s keys=%s paths=%d%s" % (
                p["id"], p["file"], p["line"], p["var"], p["laneResolved"], ",".join(p["keys"]) or "-", len(p["paths"]),
                " FAILED: %s" % p["failed"] if p["failed"] else ""))
            if args.key:
                for path in p["paths"]:
                    if path["key"] != args.key:
                        continue
                    print("  path %s at %s" % (path["key"], path["semanticAt"]))
                    print("    names: %s" % ", ".join("%s%s" % (n, "" if path["values"].get(n) is None else "=" + ",".join(
                        "%s" % (x[1] if len(x) > 1 else "?",) for x in path["values"][n])) for n in sorted(path["names"])))
                    if path["restrict"]:
                        print("    restrict: %s" % "; ".join("%s %s {%s}" % (k, v[0], ",".join(str(x) for x in v[1]))
                                                              for k, v in sorted(path["restrict"].items())))
                    for o in path["opaque"]:
                        print("    opaque: %s [%s] %s" % (o["where"], o["family"] or "-", o["why"]))
                    for g in path["guards"]:
                        print("    guard: %s%s (%s)" % ("not " if g["negated"] else "", g["text"], g["where"]))
        if not args.delegation:
            return 0
    if not args.delegation:
        raise JoinError("resolution needs --delegation (or --producers / --key)")
    delegation = load_delegation(args.delegation)
    if args.semantic:
        describers = read_region_describers(sources)
        for bname, backend in sorted(delegation["backends"].items()):
            if args.backend and bname != args.backend:
                continue
            for m in backend["mappings"]:
                if m["semantic"] != args.semantic or "constraints" not in m:
                    continue
                r = attribute_resolution(m, describers, backend.get("family"))
                print("%s %s/%s %s [%s] %s%s" % (
                    bname, m.get("api"), m.get("entry"), r["state"], r.get("cause"), r.get("blocking") or "",
                    " | " + "; ".join(r["unconsumed"]) if r.get("unconsumed") else ""))
                for label in ("slot", "perToken"):
                    one = r.get(label)
                    if one:
                        print("    %s: %s [%s] %s%s" % ("SLOT" if label == "slot" else "PER_TOKEN", one["state"], one.get("cause"),
                                                        (one.get("blocking") or "")[:160],
                                                        " | conditions %s" % ", ".join(one["conditions"]) if one.get("conditions") else ""))
                for p in r.get("perProducer") or []:
                    print("    %s: %s [%s] %s" % (p["producer"].split("::")[-1], p["state"], p.get("cause"),
                                                  (p.get("blocking") or "")[:200]))
                for name, st in sorted((r.get("constraintStates") or {}).items()):
                    print("    constraint %s: %s%s" % (name, st["state"], " (%s)" % st["where"] if st.get("where") else ""))
        return 0
    report = resolution_comparison(delegation, sources)
    for bname, b in sorted(report["backends"].items()):
        if args.backend and bname != args.backend:
            continue
        print("backend %-12s %-5s mappings=%4d | v14 %s | v15 %s | groups %d -> %d | SLOT %s | PER_TOKEN %s" % (
            bname, b["family"], b["mappings"], _counts_text(b["v14"]), _counts_text(b["v15"]), b["v14Groups"], b["v15Groups"],
            _counts_text(b["slot"]), _counts_text(b["perToken"])))
        print("    v14 causes: %s" % _counts_text(b["v14Causes"]))
        print("    v15 causes: %s" % _counts_text(b["v15Causes"]))
        if args.undecidable:
            for g in b["undecidableGroups"]:
                print("    UNDECIDABLE %s x%d [%s] %s" % (g["semantic"], g["mappings"], g.get("cause"), _brief(g.get("blocking"))))
                print("        registered %s; built %s (%s)" % (_brief(g.get("source")), g.get("builderFunction"),
                                                              _brief(g.get("builder"))))
                if g.get("producerVerdicts"):
                    print("        producers: %s" % _brief("; ".join(g["producerVerdicts"])))
    t = report["total"]
    print("TOTAL mappings=%d | v14 %s | v15 %s | SLOT %s | PER_TOKEN %s" % (
        t["mappings"], _counts_text(t["v14"]), _counts_text(t["v15"]), _counts_text(t["slot"]), _counts_text(t["perToken"])))
    print("TOTAL v14 causes: %s" % _counts_text(t["v14Causes"]))
    print("TOTAL v15 causes: %s" % _counts_text(t["v15Causes"]))
    print("TOTAL transitions: %s" % _counts_text(t["transitions"]))
    print("v15 UNDECIDABLE groups by cause: %s" % _counts_text(report["undecidable"]))
    disagreements = report.get("alwaysDisagreements", [])
    print("v15 RESOLVES mappings that omit a name the v14 reader says the key's describer always states: %d" % len(disagreements))
    seen = set()
    for d in disagreements:
        key = (d["backend"], d["semantic"], tuple(d["names"]))
        if key not in seen and len(seen) < 12:
            seen.add(key)
            print("  %s %s %s/%s omits %s (producer %s)" % (d["backend"], d["semantic"], d["api"], d["entry"],
                                                           ",".join(d["names"]), _brief(d["producer"])))
    print("v15 NEVER_RESOLVES groups: %d" % len(report["neverGroups"]))
    for g in report["neverGroups"]:
        print("  NEVER %s %s x%d (%s) v14 %s [%s]: registered %s by %s; built by %s (%s): %s" % (
            g["backend"], g["semantic"], g["mappings"], ",".join(str(a) for a in g["apis"][:3]) +
            (",..." if len(g["apis"]) > 3 else ""), _counts_text(g["v14"]), g["cause"], g["source"], g["registrarFunction"],
            g["builderFunction"], g["builder"],
            "; ".join(g["unconsumed"]) if g.get("unconsumed") else g["blocking"] or "%s (%s)" % (g["attribute"], g["describer"])))
    if args.json:
        _atomic_write(args.json, json.dumps(_json_value(report), indent=1) + "\n")
    return 0


def cmd_selftest(args):
    import coverage_join_fixture
    return coverage_join_fixture.run_selftest(quiet=getattr(args, "quiet", False), only=getattr(args, "only", None))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Declared coverage join and its census cross-check")
    ap.add_argument("--repo", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("join", "crosscheck", "render", "inputs", "experiment", "lane-facts"):
        p = sub.add_parser(name)
        p.add_argument("--row-facts", action="append", default=None, metavar="PATH[:CHIP]")
        if name in ("join", "crosscheck", "render", "lane-facts"):
            p.add_argument("--delegation", default=None)
            p.add_argument("--lanes", default=None,
                           help="coverage_source.py `lanes --json` output (default: read source)")
        if name in ("join", "crosscheck", "render", "experiment"):
            p.add_argument("--out", required=(name in ("render", "experiment")))
        if name in ("join", "crosscheck"):
            p.add_argument("--md", default=None)
            p.add_argument("--assume-lane-maps", action="store_true",
                           help="experiment only: take every MAPPED_CALL member as listed by its lane's model")
        if name == "crosscheck":
            p.add_argument("--census", action="append", required=True, metavar="PATH[:CHIP]")
        if name in ("crosscheck", "experiment"):
            p.add_argument("--declaration", default=None, required=(name == "experiment"))
        if name == "experiment":
            p.add_argument("--monoid-empty", action="store_true")
            p.add_argument("--template-empty", action="store_true")
            p.add_argument("--mapped-members", action="store_true",
                           help="also write the MAPPED_CALL member lines, ROWREGION lines and the member laneSet twins "
                                "of the CONTRACT/1 rows")
            p.add_argument("--no-rowexpr", action="store_true",
                           help="write only the ROWFACTS_LANE header (and --monoid-empty / --template-empty lines), "
                                "no ROWEXPR lines")
    sub.add_parser("engine-map")
    rs = sub.add_parser("resolution", help="the v14 and v15 reading of the delegation mappings against the region describers")
    rs.add_argument("--delegation", default=None, help="a coverage-delegation/1 inventory: before/after counts by backend and cause")
    rs.add_argument("--producers", action="store_true", help="list the region producers the path model read")
    rs.add_argument("--key", default=None, help="a region key (e.g. POOL/1): list its producers and the paths that build it")
    rs.add_argument("--json", default=None, help="also write the comparison as JSON to this file")
    rs.add_argument("--undecidable", action="store_true", help="list every UNDECIDABLE group of the v15 reading")
    rs.add_argument("--backend", default=None, help="print only this backend's lines")
    rs.add_argument("--semantic", default=None, help="list the verdict of every mapping of this region key (needs --delegation)")
    lr = sub.add_parser("lane-readers", help="cross-check coverage_source's lane facts against this module's own readers")
    lr.add_argument("--lanes", default=None, help="coverage_source.py `lanes --json` output (default: read source)")
    lr.add_argument("--chip", default=None, help="the chip the lane models are built for (default: cpu)")
    lr.add_argument("--all", action="store_true", help="also list every pair on which the two readers agree")
    lr.add_argument("--engine", default=None, help="comma-separated lanes to list (default: all)")
    lr.add_argument("--fact", default=None, help="comma-separated lane facts to list (default: all)")
    pp = sub.add_parser("profiles")
    pp.add_argument("--api", default=None, help="<name>@<revision>: also evaluate this predicate on --engine's profiles")
    pp.add_argument("--caps", default=None, help="comma-separated DeviceCapability names the predicate requires")
    pp.add_argument("--engine", default=None)
    pp.add_argument("--chip", default=None, help="the native artifact whose build decides which registrations count "
                                                  "(libnd4j/blasbuild/<chip>: compile database + include/config.h)")
    pp.add_argument("--json", default=None, help="also write the declared profiles as JSON to this file: the paths (variants) "
                                                  "of every profile and each list statement the reader does not execute")
    st = sub.add_parser("selftest")
    st.add_argument("--quiet", action="store_true", help="print only the FAIL lines and the summary")
    st.add_argument("--only", action="append", default=None, metavar="TEXT",
                    help="run only the cases whose function name contains TEXT (repeatable); default: every case")
    args = ap.parse_args(argv)
    handler = {"join": cmd_join, "crosscheck": cmd_crosscheck, "render": cmd_render, "inputs": cmd_inputs,
               "experiment": cmd_experiment, "selftest": cmd_selftest, "lane-facts": cmd_lane_facts,
               "engine-map": cmd_engine_map, "profiles": cmd_profiles, "lane-readers": cmd_lane_readers,
               "resolution": cmd_resolution}[args.cmd]
    try:
        return handler(args)
    except RowFactsFileError as exc:
        exc.report(sys.stderr)
        return 2
    except JoinError as exc:
        sys.stderr.write("coverage_join: %s\n" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())

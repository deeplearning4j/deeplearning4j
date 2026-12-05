#!/usr/bin/env python3
"""Stdlib fixture checks for coverage_matrix: the row-state rule, ROW precedence, rendering, write/check."""
import contextlib
import difflib
import inspect
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import coverage_ledger as ledger
import coverage_matrix as matrix
import coverage_tables as ct

CELLS = """COVERAGE cpu row_impl F32 CENTRAL_TYPED_ADMISSION
COVERAGE cpu row_impl F64 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE cpu row_region F32 SUPPLY
COVERAGE cpu row_region F64 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE cpu row_unver F32 DEVICE_BUILD_UNVERIFIED DEVICE_BUILD_UNVERIFIED:row_unver PROBE_INVALID:SAMPLE no emission
COVERAGE cpu row_unver F64 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE cpu row_defer F32 NATIVE_DEFERRED PLAN:MECHANISM a plan mechanism
COVERAGE cpu row_defer F64 NATIVE_DEFERRED PLAN:MECHANISM a plan mechanism
COVERAGE cpu row_native F32 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE cpu row_native F64 NATIVE_DEFERRED PLAN:MECHANISM a plan mechanism
COVERAGE gpu row_impl F32 DECLINE LANE:gpu no gpu producer
"""
NATIVE_LINES = """COVERAGE_NATIVE native-impl DECLARABLE row_impl REGISTERED UNASSESSED F32 row_impl
COVERAGE_NATIVE native-region DECLARABLE row_region REGISTERED UNASSESSED F32 row_region
COVERAGE_NATIVE native-orphan LEGACY orphan REGISTERED UNASSESSED F32 -
COVERAGE_BUILD row_impl row_impl CANONICAL BINARY_ELEMENTWISE 2 1 READY
COVERAGE_BUILD row_region row_region CANONICAL REDUCE 2 1 READY
COVERAGE_LANE_KIND cpu LOWERING
COVERAGE_LANE_KIND gpu DELEGATION
"""
ROW_LINES = """COVERAGE_ROW cpu row_impl IMPLEMENTED compiled=1 nativeRegion=0 dtypes=2
COVERAGE_ROW cpu row_region IMPLEMENTED compiled=1 nativeRegion=1 dtypes=2
COVERAGE_ROW cpu row_unver DEVICE_UNVERIFIED compiled=0 nativeRegion=0 dtypes=2
COVERAGE_ROW cpu row_defer NATIVE_DEFERRED compiled=0 nativeRegion=0 dtypes=2
COVERAGE_ROW cpu row_ghost NATIVE compiled=0 nativeRegion=0 dtypes=1
COVERAGE_ROW gpu row_impl NATIVE compiled=0 nativeRegion=0 dtypes=1
"""
EAGER_LINES = """COVERAGE_DELEGATION_EAGER oneDNN 6 row_impl HAND_WRITTEN
COVERAGE_DELEGATION_EAGER_DTYPE oneDNN 6 row_impl F32
COVERAGE_DELEGATION_EAGER oneDNN 6 row_region DERIVED
COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE oneDNN 6 row_region F32 TYPE:FLOAT fixture dtype decline
"""
SOURCE = {"kind": "delegation-src", "timestamp": "2026-11-13T10:00:00.000000Z", "tag": "src-fixture",
          "platforms": {
              "onednn": {"providers": [{"call": "registerDelegationBackendProvider", "args": ['"oneDNN"'], "file": "a"}],
                         "mappings": []},
              "acl": {"providers": [{"call": "registerDelegationBackendProvider", "args": ['"acl"'], "file": "b"}],
                      "mappings": [{"call": "delegate", "args": ["x"], "file": "c"}]},
              "empty": {"providers": [], "mappings": []},
              "graph/Foo.cpp": {"providers": [{"call": "registerLaneTables", "args": ['"x"'], "file": "d"}],
                                "mappings": []}}}


def make_entry(text, backend="nd4j-native", timestamp="2026-11-13T12:00:00.000000Z", tag="t", sha="a" * 40, dirty=False):
    return {"kind": "catalog", "backend": backend, "tag": tag, "timestamp": timestamp,
            "git": {"sha": sha, "dirty": dirty}, **ledger.parse_catalog_report(text)}


def table_row(lines, first_cell):
    """Header-keyed cells of the matrix/table line whose first cell is `first_cell`."""
    split = lambda line: [c.strip() for c in line.strip().strip("|").split(" | ")]
    index = next(i for i, line in enumerate(lines) if line.startswith("| " + first_cell + " |"))
    header = next(split(lines[i]) for i in range(index, -1, -1) if lines[i].startswith("| identity |"))
    return dict(zip(header, split(lines[index])))


class RowStateRuleTest(unittest.TestCase):
    def test_all_five_states(self):
        e = make_entry(CELLS)
        states = matrix.row_states(e)
        self.assertEqual({"row_impl": "IMPLEMENTED", "row_region": "NATIVE_REGION", "row_unver": "DEVICE_UNVERIFIED",
                          "row_defer": "NATIVE_DEFERRED", "row_native": "NATIVE"}, states["cpu"])
        self.assertEqual({"row_impl": "NATIVE"}, states["gpu"])
        self.assertFalse(matrix.has_row_records(e))

    def test_rule_priority(self):
        d = matrix.derive_state
        self.assertEqual("IMPLEMENTED", d(["SUPPLY", "CENTRAL_TYPED_ADMISSION", "DEVICE_BUILD_UNVERIFIED"]))
        self.assertEqual("NATIVE_REGION", d(["DEVICE_BUILD_UNVERIFIED", "SUPPLY", "NATIVE_DEFERRED"]))
        self.assertEqual("DEVICE_UNVERIFIED", d(["NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED"]))
        self.assertEqual("NATIVE_DEFERRED", d(["NATIVE_DEFERRED"]))
        self.assertEqual("NATIVE", d(["NATIVE_DEFERRED", "DECLINE"]))
        self.assertEqual("NATIVE", d(["DECLINE"]))

    def test_the_admitted_verdicts_are_the_one_shared_set(self):
        d = matrix.derive_state
        # CENTRAL_TYPED_ADMISSION is the census's admission and EMIT its original spelling; SUPPLY and
        # NATIVE_DEFERRED hand the cell to a native op and are never admitted (ADR-0184 section 6).
        self.assertEqual({"CENTRAL_TYPED_ADMISSION", "EMIT"}, set(ct.ADMIT))
        self.assertEqual("IMPLEMENTED", d(["EMIT"]))
        self.assertEqual("IMPLEMENTED", d(["DECLINE", "EMIT"]))
        for verdict in ("SUPPLY", "NATIVE_DEFERRED", "DECLINE", "DEVICE_BUILD_UNVERIFIED"):
            self.assertNotIn(verdict, ct.ADMIT)
            self.assertNotEqual("IMPLEMENTED", d([verdict]), verdict)

    def test_a_lane_compiles_only_the_cells_it_admits(self):
        e = make_entry(CELLS + "COVERAGE cpu row_emit F32 EMIT\n")
        admitted = matrix.analyse(e)["admitted_cells"]["cpu"]
        # row_region F32 is SUPPLY and row_defer is NATIVE_DEFERRED: native code runs them, the lane compiles neither.
        self.assertEqual({("row_impl", "F32"), ("row_emit", "F32")}, admitted)

    def test_row_records_take_precedence_and_discrepancies_are_reported(self):
        e = make_entry(CELLS + ROW_LINES)
        found = []
        states = matrix.row_states(e, found)
        self.assertTrue(matrix.has_row_records(e))
        # ROW says IMPLEMENTED where the cells derive NATIVE_REGION: the ROW record is the answer.
        self.assertEqual("IMPLEMENTED", states["cpu"]["row_region"])
        # No ROW record for row_native: falls back to the derived state and is reported, not dropped.
        self.assertEqual("NATIVE", states["cpu"]["row_native"])
        # A ROW record for a row that swept no cell is the answer too, and is reported.
        self.assertEqual("NATIVE", states["cpu"]["row_ghost"])
        self.assertEqual([("cpu", "row_ghost", "NATIVE", "NO_CELLS"),
                          ("cpu", "row_native", "ABSENT", "NATIVE"),
                          ("cpu", "row_region", "IMPLEMENTED", "NATIVE_REGION")], [d for d in found if d[0] == "cpu"])
        self.assertEqual("NATIVE", states["gpu"]["row_impl"])
        self.assertNotIn(("gpu", "row_impl", "NATIVE", "NATIVE"), found)  # agreement is not a discrepancy
        self.assertEqual(3, len(found))

    def test_unknown_row_state_is_a_discrepancy_not_an_exception(self):
        e = make_entry("COVERAGE cpu r F32 CENTRAL_TYPED_ADMISSION\nCOVERAGE_ROW cpu r BOGUS compiled=1 nativeRegion=0 dtypes=1\n")
        found = []
        self.assertEqual({"cpu": {"r": "IMPLEMENTED"}}, matrix.row_states(e, found))
        self.assertEqual([("cpu", "r", "BOGUS", "IMPLEMENTED")], found)


class RenderTest(unittest.TestCase):
    def entries(self):
        old_native = make_entry("COVERAGE cpu stale_row F32 DECLINE TYPE:FLOAT x\n", timestamp="2026-11-01T00:00:00.000000Z",
                                tag="old")
        new_native = make_entry(CELLS + NATIVE_LINES + ROW_LINES + EAGER_LINES, tag="new", dirty=True)
        vulkan = make_entry("COVERAGE vulkan row_impl F32 CENTRAL_TYPED_ADMISSION\n" +
                            "COVERAGE_NATIVE native-impl DECLARABLE row_impl REGISTERED UNASSESSED F32 row_impl\n",
                            backend="nd4j-vulkan", timestamp="2026-11-09T11:00:00.000000Z", tag="vk")
        return [old_native, vulkan, new_native, SOURCE]

    def test_sections_in_order_and_latest_per_backend(self):
        text = matrix.render(self.entries())
        order = ["GENERATED by `tools/agent-workflow/coverage_matrix.py`", matrix.OP_SUMMARY_TITLE, "## Census provenance",
                 "## Coverage by backend", "## Lanes declared in source with no census",
                 "## Eager vendor delegation", "## Ops without a KernelSpec row",
                 "## Matrix", "## Discrepancies"]
        positions = [text.index(marker) for marker in order]
        self.assertEqual(sorted(positions), positions)
        self.assertNotIn("stale_row", text)  # superseded by the newer nd4j-native census
        provenance = text.split("## Census provenance")[1].split("## Coverage by backend")[0]
        native = next(l for l in provenance.splitlines() if l.startswith("- `nd4j-native`"))
        self.assertIn("tag `new`", native)
        self.assertIn("aaaaaaaaaaaa dirty", native)
        self.assertIn("row states from ROW records", native)
        self.assertNotIn("STALE", native)
        vulkan = next(l for l in provenance.splitlines() if l.startswith("- `nd4j-vulkan`"))
        self.assertIn("row states from cells (derived; no ROW records)", vulkan)
        self.assertIn("STALE", vulkan)  # 4 days older than the newest census

    def test_coverage_by_backend_counts_rows(self):
        lines = matrix.render(self.entries()).splitlines()
        cpu = next(l for l in lines if l.startswith("| nd4j-native | cpu |"))
        # kind, rows, IMPLEMENTED, NATIVE_REGION, NATIVE, NATIVE_DEFERRED, DEVICE_UNVERIFIED
        # ROW records: impl, region (claimed IMPLEMENTED), unver, defer, ghost (NATIVE) + derived native.
        self.assertEqual("| nd4j-native | cpu | LOWERING | 6 | 2 | 0 | 2 | 1 | 1 |", cpu)
        gpu = next(l for l in lines if l.startswith("| nd4j-native | gpu |"))
        self.assertEqual("| nd4j-native | gpu | DELEGATION | 1 | 0 | 0 | 1 | 0 | 0 |", gpu)

    def test_matrix_lines_no_row_and_eager_letters(self):
        lines = matrix.render(self.entries()).splitlines()
        impl = table_row(lines, "native-impl")
        self.assertEqual("DECLARABLE", impl["kind"])
        self.assertEqual("row_impl", impl["row"])
        self.assertEqual("BINARY_ELEMENTWISE", impl["category"])
        self.assertEqual("I", impl["native:cpu"])
        self.assertEqual("N", impl["native:gpu"])
        self.assertEqual("I", impl["vulkan:vulkan"])
        self.assertEqual("T", impl["eager native:oneDNN (engine 6)"])
        region = table_row(lines, "native-region")
        self.assertEqual("I", region["native:cpu"])  # the ROW record says IMPLEMENTED
        self.assertEqual("", region["native:gpu"])  # gpu swept no cell for row_region
        self.assertEqual("d", region["eager native:oneDNN (engine 6)"])  # mapped, every dtype declines
        orphan = table_row(lines, "native-orphan")
        self.assertEqual("LEGACY", orphan["kind"])
        self.assertEqual("NO_ROW", orphan["row"])
        self.assertEqual("", orphan["native:cpu"])
        self.assertEqual("", orphan["eager native:oneDNN (engine 6)"])
        self.assertIn("- LEGACY (1): native-orphan", lines)
        self.assertIn("- DECLARABLE (0): none", lines)

    def op_summary(self, lanes=None):
        text = matrix.render(self.entries(), lanes)
        section = text.split(matrix.OP_SUMMARY_TITLE)[1].split("## Declared coverage (join)")[0].strip().splitlines()
        return text, [l for l in section if l.startswith("| ") and not l.startswith("| backend |")]

    def test_op_summary_counts_ops_per_backend(self):
        text, rows = self.op_summary({"cpu": "LOWERING", "gpu": "DELEGATION", "stablehlo": "LOWERING"})
        # Before the join and every census section.
        self.assertLess(text.index(matrix.OP_SUMMARY_TITLE), text.index("## Declared coverage (join)"))
        # nd4j-native registers 3 ops, each admitting F32 natively: 3 (op, dtype) pairs (native-impl -> row_impl,
        # native-region -> row_region, native-orphan: no row). cpu compiles (row_impl, F32) only: its
        # (row_region, F32) cell is SUPPLY, handed back to native, so not covered although the row is IMPLEMENTED.
        # A LOWERING lane can lower every pair. gpu is a DELEGATION lane with no CELL_MAPPING record: not recorded.
        # oneDNN maps both rows (2 pairs) and admits (row_impl, F32).
        # vulkan's lane has no LANE_KIND record (UNDECLARED) and its census is 4 days older: STALE.
        # stablehlo is declared in source and carried by no census.
        self.assertEqual([
            "| cpu | LOWERING | 1 | 3 | 3 | native 2026-11-13 |",
            "| stablehlo | LOWERING | - | - | - | no census |",
            "| gpu | DELEGATION | 0 | not recorded | 3 | native 2026-11-13 |",
            "| oneDNN | EAGER DELEGATION | 1 | 2 | 3 | native 2026-11-13 |",
            "| vulkan | UNDECLARED | 1 | 1 | 1 | vulkan 2026-11-09 STALE |"], rows)
        self.assertIn("  covered by any lane: 2 of 3 in native, 1 of 1 in vulkan.", text)
        self.assertIn("| backend | kind | op-dtypes covered | op-dtypes possible | total native op-dtypes | census |",
                      text)

    def test_op_summary_counts_every_dtype_the_native_op_admits(self):
        # native-impl admits F32 and F64 natively; cpu compiles F32 and declines F64, so it covers 1 of the op's 2.
        # A dtype the native op does not admit is never counted, whatever the lane says about it.
        native = NATIVE_LINES.replace("UNASSESSED F32 row_impl", "UNASSESSED F32,F64 row_impl")
        text = matrix.render([make_entry(CELLS + native + ROW_LINES + EAGER_LINES, tag="new"), SOURCE])
        self.assertIn("| cpu | LOWERING | 1 | 4 | 4 | native 2026-11-13 |", text)
        self.assertIn("  covered by any lane: 3 of 4 in native.", text)

    def test_op_summary_names_a_lane_by_artifact_when_several_carry_it(self):
        entries = self.entries() + [make_entry(
            "COVERAGE cpu row_impl F32 CENTRAL_TYPED_ADMISSION\nCOVERAGE_LANE_KIND cpu LOWERING\n"
            "COVERAGE_NATIVE native-impl DECLARABLE row_impl REGISTERED UNASSESSED F32 row_impl\n",
            backend="nd4j-tpu", timestamp="2026-11-13T11:00:00.000000Z", tag="tpu")]
        text = matrix.render(entries)
        self.assertIn("| cpu (native) | LOWERING | 1 | 3 | 3 | native 2026-11-13 |", text)
        self.assertIn("| cpu (tpu) | LOWERING | 1 | 1 | 1 | tpu 2026-11-13 |", text)

    def test_op_summary_reads_a_delegation_lanes_possible_pairs_from_cell_mappings(self):
        mappings = ("COVERAGE_CELL_MAPPING gpu row_impl F32 MAPPED\n"
                    "COVERAGE_CELL_MAPPING gpu row_region F32 UNMAPPED\n"
                    "COVERAGE_CELL_MAPPING gpu row_region F64 UNKNOWN\n")
        entry = make_entry(CELLS + mappings + NATIVE_LINES + ROW_LINES + EAGER_LINES)
        self.assertEqual({"gpu": {("row_impl", "F32")}}, matrix.mapped_cells(entry))
        # gpu maps (row_impl, F32), one pair, and compiles none; row_region has no lane program and is not possible.
        text = matrix.render([entry, SOURCE], {"gpu": "DELEGATION"})
        self.assertIn("| gpu | DELEGATION | 0 | 1 | 3 | native 2026-11-13 |", text)
        # A census with no CELL_MAPPING record for a lane does not say which cells it maps.
        self.assertEqual({}, matrix.mapped_cells(make_entry(CELLS + NATIVE_LINES + ROW_LINES)))

    def test_eager_table_headers_name_vendor_and_engine_id(self):
        lines = matrix.render(self.entries()).splitlines()
        header = next(l for l in lines if l.startswith("| artifact | vendor | engine id |"))
        self.assertEqual("| artifact | vendor | engine id | rows mapped | rows with an admitted dtype | "
                         "rows mapped, every dtype declines | rows mapped, no dtype record |", header)
        self.assertFalse(any(l.startswith("| artifact | device |") for l in lines))
        matrix_header = next(l for l in lines if l.startswith("| identity |"))
        self.assertIn("| eager native:oneDNN (engine 6) |", matrix_header + " ")

    def lanes_section(self, entries, lanes):
        text = matrix.render(entries, lanes)
        return text.split("## Lanes declared in source with no census")[1].split("## Eager vendor delegation")[0].strip()

    def test_lane_in_no_census_is_listed(self):
        # Census lanes: native {cpu, gpu}, vulkan {vulkan}; "acl" and "zzz_engine" are in no census.
        engines = {"cpu": "LOWERING", "acl": "DELEGATION", "zzz_engine": "UNDECLARED"}
        section = self.lanes_section(self.entries(), engines)
        self.assertEqual(["- acl (DELEGATION): no recorded census contains this lane",
                          "- zzz_engine (UNDECLARED): no recorded census contains this lane"], section.splitlines())

    def test_lane_only_in_a_stale_census_is_listed(self):
        # The vulkan census is 4 days older than the newest: STALE, and it is the only census with "vulkan".
        section = self.lanes_section(self.entries(), {"vulkan": "LOWERING", "cpu": "LOWERING"})
        self.assertEqual(["- vulkan (LOWERING): only in a stale census (nd4j-vulkan, 4.0 days)"], section.splitlines())
        # A lane present in a stale census AND a fresh one is not reported.
        fresh = make_entry("COVERAGE vulkan row_impl F32 CENTRAL_TYPED_ADMISSION\n", backend="nd4j-other",
                           timestamp="2026-11-13T11:00:00.000000Z", tag="fresh")
        self.assertEqual("none", self.lanes_section(self.entries() + [fresh], {"vulkan": "LOWERING"}))

    def test_all_source_lanes_covered_is_none(self):
        self.assertEqual("none", self.lanes_section(self.entries(), {"cpu": "LOWERING", "gpu": "DELEGATION"}))

    def test_source_lanes_unavailable_is_stated_not_raised(self):
        with tempfile.TemporaryDirectory(prefix="coverage-matrix-src-", dir="/tmp") as empty:
            lanes = matrix.source_lanes(repo=empty)
            self.assertIsNone(lanes[0])
            self.assertIn("KernelExprEmitter.h", lanes[1])
            self.assertEqual(f"UNAVAILABLE: {lanes[1]}", self.lanes_section(self.entries(), lanes))
            # Files present but nothing matches either pattern: also unavailable, not an exception.
            for relative in (matrix.ENGINE_CONSTANTS_FILE, matrix.LANE_KINDS_FILE):
                (Path(empty) / relative).parent.mkdir(parents=True, exist_ok=True)
                (Path(empty) / relative).write_text("// nothing\n", encoding="utf-8")
            self.assertIsNone(matrix.source_lanes(repo=empty)[0])
            (Path(empty) / matrix.ENGINE_CONSTANTS_FILE).write_text(
                'inline constexpr const char* kEngineFoo = "foo";\ninline constexpr const char* kEngineBar = "bar";\n',
                encoding="utf-8")
            self.assertIsNone(matrix.source_lanes(repo=empty)[0])  # kinds file still matches nothing
            (Path(empty) / matrix.LANE_KINDS_FILE).write_text("{kEngineFoo, LaneKind::LOWERING},\n", encoding="utf-8")
            # Joined on the constant suffix; an engine without a table entry is UNDECLARED.
            self.assertEqual(({"foo": "LOWERING", "bar": "UNDECLARED"}, None), matrix.source_lanes(repo=empty))
        self.assertIn("UNAVAILABLE: no source-lane mapping was supplied", matrix.render([]))

    def test_source_lanes_on_the_real_repo(self):
        lanes, reason = matrix.source_lanes()
        self.assertIsNone(reason)
        self.assertEqual("LOWERING", lanes["triton"])
        self.assertEqual("DELEGATION", lanes["acl"])

    def test_eager_section_and_not_built(self):
        text = matrix.render(self.entries())
        eager = next(l for l in text.splitlines() if l.startswith("| nd4j-native | oneDNN | 6 |"))
        # rows mapped 2; one with an admitted dtype; one whose every dtype declines; none without dtype data.
        self.assertEqual("| nd4j-native | oneDNN | 6 | 2 | 1 | 1 | 0 |", eager)
        self.assertIn("- NOT_BUILT `acl`: providers=1 mapping expressions=1", text)
        self.assertNotIn("NOT_BUILT `onednn`", text)   # its provider device oneDNN has a DELEGATION_EAGER record
        self.assertNotIn("NOT_BUILT `empty`", text)    # declares nothing
        self.assertNotIn("graph/Foo.cpp", text)        # not a platform directory

    def test_not_built_matches_provider_name_as_device_prefix(self):
        eager = ("COVERAGE_DELEGATION_EAGER cusolver_delegation_eager 1 row_impl DERIVED\n"
                 "COVERAGE_DELEGATION_EAGER_DTYPE cusolver_delegation_eager 1 row_impl F32\n")
        source = dict(SOURCE, platforms={
            "cusolver": {"providers": [{"call": "registerDelegationBackendProvider", "args": ['"cuSOLVER"'], "file": "a"}],
                         "mappings": []},
            "cudnn": {"providers": [{"call": "registerDelegationBackendProvider", "args": ['"cuDNN"'], "file": "b"}],
                      "mappings": []}})
        text = matrix.render([make_entry(CELLS + NATIVE_LINES + eager, backend="nd4j-cuda-12.9"), source])
        self.assertNotIn("NOT_BUILT `cusolver`", text)
        self.assertIn("- NOT_BUILT `cudnn`: providers=1 mapping expressions=0", text)

    def test_no_delegation_source_is_stated(self):
        text = matrix.render(self.entries()[:-1])
        self.assertIn("No delegation-src census is recorded", text)

    def test_discrepancies_section(self):
        text = matrix.render(self.entries())
        section = text.split("## Discrepancies")[1]
        self.assertIn("- `nd4j-native` lane `cpu` row `row_region`: ROW record IMPLEMENTED, cells derive NATIVE_REGION", section)
        self.assertIn("row `row_ghost`: ROW record NATIVE, cells derive NO_CELLS", section)
        clean = matrix.render([make_entry(CELLS)])
        self.assertEqual("none", clean.split("## Discrepancies")[1].strip())

    def test_old_entry_without_row_records_renders(self):
        text = matrix.render([make_entry("COVERAGE cpu a F32 CENTRAL_TYPED_ADMISSION\n")])
        self.assertIn("derived; no ROW records", text)
        self.assertIn("| nd4j-native | cpu | UNKNOWN | 1 | 1 | 0 | 0 | 0 | 0 |", text)
        self.assertEqual("none", text.split("## Discrepancies")[1].strip())

    def test_no_catalog_at_all(self):
        text = matrix.render([])
        self.assertIn("No catalog census is recorded", text)

    def test_deterministic(self):
        entries = self.entries()
        first = matrix.render(entries)
        self.assertEqual(first, matrix.render(entries))
        # Entry order in the list does not matter for the catalogs of different backends.
        self.assertEqual(first, matrix.render([entries[1], entries[0], entries[2], entries[3]]))
        self.assertNotIn("Generated at", first)


REASON_CELLS = """COVERAGE_LANE_KIND cpu LOWERING
COVERAGE_LANE_KIND gpu DELEGATION
COVERAGE cpu r_add F32 CENTRAL_TYPED_ADMISSION
COVERAGE cpu r_add F64 DECLINE DEVICE_LIMIT:FP64 device holds no f64
COVERAGE cpu r_mul F64 DECLINE DEVICE_LIMIT:FP64 device holds no f64
COVERAGE cpu r_sum F64 DECLINE DEVICE_LIMIT:FP64 device computes f64 in f32
COVERAGE cpu r_sup F32 SUPPLY NATIVE_SLOT:r_sup
COVERAGE cpu r_sup F64 SUPPLY NATIVE_SLOT:r_sup
COVERAGE cpu r_cmp F32 DECLINE NATIVE_SLOT:ERF cpu composes ERF, which the table supplies
COVERAGE cpu r_none F32 DECLINE CENTRAL_NO_PROGRAM REDUCE: the row has no central program
COVERAGE cpu r_def F32 NATIVE_DEFERRED NATIVE_DEFERRED:r_def a plan mechanism
COVERAGE cpu r_mask F16 DECLINE ROW_DTYPE_MASK ROW_DTYPE_MASK
COVERAGE cpu r_rej F32 DECLINE LANE_REJECT:ATAN2 cpu rejects ATAN2: not in the table
COVERAGE vulkan r_add F32 DECLINE LANE_REJECT:ADD vulkan rejects ADD: not in the table
COVERAGE gpu r_add F32 DECLINE LANE:gpu no gpu producer
COVERAGE metal r_add F32 DECLINE LANE_REJECT:ADD metal rejects ADD
COVERAGE metal r_mul F32 CENTRAL_TYPED_ADMISSION
"""
REASON_LANES = {"cpu": "LOWERING", "gpu": "DELEGATION", "vulkan": "LOWERING"}


class LoweringReasonsTest(unittest.TestCase):
    def render(self, lanes=REASON_LANES):
        return matrix.render([make_entry(REASON_CELLS)], lanes)

    def section(self, text):
        return text[text.index(matrix.LOWERING_REASONS_PREFIX):text.index("## Lanes declared in source with no census")]

    def rows(self, section, title):
        body = section.split(title + "\n")[1].split("\n###")[0]
        return [[c.strip() for c in l.strip().strip("|").split(" | ")] for l in body.splitlines()
                if l.startswith("| nd4j-native |")]

    def title(self, count):
        return matrix.LOWERING_REASONS_PREFIX + str(count) + matrix.LOWERING_REASONS_SUFFIX + "\n"

    def test_title_counts_every_non_admitted_cell_of_the_live_lowering_lanes(self):
        text = self.render()
        # cpu: ten cells it did not admit (two SUPPLY among them); vulkan: one, its kind read from source.
        self.assertIn(self.title(11), text)
        order = [text.index(m) for m in ("## Coverage by backend", matrix.LOWERING_REASONS_PREFIX,
                                         "## Lanes declared in source with no census")]
        self.assertEqual(sorted(order), order)

    def test_by_cause_folds_row_suffixes_and_keeps_supply_as_its_own_native_slot_group(self):
        # REASON_CELLS predates COVERAGE_CELL_REASON: every checkpoint is the provisional one, marked so.
        p = lambda checkpoint: checkpoint + matrix.PROVISIONAL_SUFFIX
        lane_admission = p(ct.LANE_ADMISSION_CHECKPOINT)
        self.assertEqual([
            ["nd4j-native", "cpu", "DEVICE_LIMIT:FP64", "DECLINE", p("DEVICE"), "3", "3"],
            ["nd4j-native", "cpu", "NATIVE_SLOT:<row>", "SUPPLY", p("LANE_SUPPLY"), "2", "1"],
            ["nd4j-native", "cpu", "CENTRAL_NO_PROGRAM", "DECLINE", p("ROW_DISPATCH or OP_CONTRACT"), "1", "1"],
            ["nd4j-native", "cpu", "LANE_REJECT:ATAN2", "DECLINE", lane_admission, "1", "1"],
            ["nd4j-native", "cpu", "NATIVE_DEFERRED:<row>", "NATIVE_DEFERRED", p("NATIVE_DEFERRED"), "1", "1"],
            ["nd4j-native", "cpu", "NATIVE_SLOT:ERF", "DECLINE", lane_admission, "1", "1"],
            ["nd4j-native", "cpu", "ROW_DTYPE_MASK", "DECLINE", p("PROBE"), "1", "1"],
            ["nd4j-native", "vulkan", "LANE_REJECT:ADD", "DECLINE", lane_admission, "1", "1"],
        ], self.rows(self.section(self.render()), matrix.BY_CAUSE_TITLE))

    def test_by_reason_lists_each_recorded_reason_under_its_cause(self):
        p = lambda checkpoint: checkpoint + matrix.PROVISIONAL_SUFFIX
        rows = self.rows(self.section(self.render()), matrix.BY_REASON_TITLE)
        self.assertEqual([
            ["nd4j-native", "cpu", "DEVICE_LIMIT:FP64", "DECLINE", p("DEVICE"), "device holds no f64", "2", "2",
             "r_add F64, r_mul F64"],
            ["nd4j-native", "cpu", "DEVICE_LIMIT:FP64", "DECLINE", p("DEVICE"), "device computes f64 in f32", "1", "1",
             "r_sum F64"],
        ], [r for r in rows if r[2] == "DEVICE_LIMIT:FP64"])
        self.assertEqual([["nd4j-native", "cpu", "NATIVE_SLOT:<row>", "SUPPLY", p("LANE_SUPPLY"), matrix.SUPPLY_NO_DETAIL,
                           "2", "1", "r_sup F32, r_sup F64"]], [r for r in rows if r[3] == "SUPPLY"])
        self.assertIn(["nd4j-native", "cpu", "CENTRAL_NO_PROGRAM", "DECLINE", p("ROW_DISPATCH or OP_CONTRACT"),
                       "REDUCE: the row has no central program", "1", "1", "r_none F32"], rows)
        # The admitted cell is in no group.
        self.assertFalse(any("r_add F32" in r[8] for r in rows if r[1] == "cpu"))
        self.assertEqual(11, sum(int(r[6]) for r in rows))

    def test_typed_checkpoints_replace_the_provisional_column_per_census(self):
        typed = make_entry(
            "COVERAGE_LANE_KIND cpu LOWERING\n"
            "COVERAGE cpu r_sup F32 SUPPLY NATIVE_SLOT:r_sup\n"
            "COVERAGE_CELL_REASON cpu r_sup F32 checkpoint=LANE_SUPPLY routeCause=SUPPLY_PRIMITIVE family=- "
            "the region runs the native op for supplied ERF\n"
            "COVERAGE cpu r_ctc F32 DECLINE CENTRAL_NO_PROGRAM CTC: the lattice declined\n"
            "COVERAGE_CELL_REASON cpu r_ctc F32 checkpoint=OP_CONTRACT routeCause=NO_PROGRAM family=CTC "
            "CTC: the lattice declined\n"
            "COVERAGE cpu r_a F32 DECLINE TEMPLATE:REDUCE:SUM stage 0: x\n"
            "COVERAGE_CELL_REASON cpu r_a F32 checkpoint=STAGE_PLAN routeCause=PROGRAM_TEMPLATE family=- stage 0: x\n"
            "COVERAGE cpu r_b F32 DECLINE TEMPLATE:REDUCE:SUM stage 0: x\n"
            "COVERAGE_CELL_REASON cpu r_b F32 checkpoint=BACKEND_STAGE routeCause=PROGRAM_TEMPLATE family=- stage 0: x\n"
            "COVERAGE cpu r_c F32 DECLINE LANE_REJECT:ADD cpu rejects ADD\n")
        untyped = make_entry("COVERAGE_LANE_KIND vulkan LOWERING\nCOVERAGE vulkan r F32 DECLINE DEVICE_LIMIT:FP64 x\n",
                             backend="nd4j-vulkan")
        section = self.section(matrix.render([typed, untyped], {"cpu": "LOWERING", "vulkan": "LOWERING"}))
        self.assertEqual([
            ["nd4j-native", "cpu", "CENTRAL_NO_PROGRAM", "DECLINE", "OP_CONTRACT (CTC)", "1", "1"],
            ["nd4j-native", "cpu", "LANE_REJECT:ADD", "DECLINE", matrix.CHECKPOINT_NOT_RECORDED, "1", "1"],
            ["nd4j-native", "cpu", "NATIVE_SLOT:<row>", "SUPPLY", "LANE_SUPPLY", "1", "1"],
            ["nd4j-native", "cpu", "TEMPLATE:REDUCE:SUM", "DECLINE", "BACKEND_STAGE", "1", "1"],
            ["nd4j-native", "cpu", "TEMPLATE:REDUCE:SUM", "DECLINE", "STAGE_PLAN", "1", "1"],
        ], self.rows(section, matrix.BY_CAUSE_TITLE))
        # The census without the record keeps its provisional checkpoint, marked so.
        self.assertIn("| nd4j-vulkan | vulkan | DEVICE_LIMIT:FP64 | DECLINE | DEVICE" + matrix.PROVISIONAL_SUFFIX +
                      " | 1 | 1 |", section)
        reasons = self.rows(section, matrix.BY_REASON_TITLE)
        self.assertIn(["nd4j-native", "cpu", "NATIVE_SLOT:<row>", "SUPPLY", "LANE_SUPPLY",
                       "the region runs the native op for supplied ERF", "1", "1", "r_sup F32"], reasons)

    def test_a_malformed_cell_reason_field_raises(self):
        entry = make_entry("COVERAGE_LANE_KIND cpu LOWERING\nCOVERAGE cpu r F32 DECLINE LANE_REJECT:ADD x\n"
                           "COVERAGE_CELL_REASON cpu r F32 kind=STAGE_PLAN routeCause=- family=- x\n")
        with self.assertRaises(ValueError):
            matrix.render([entry], {"cpu": "LOWERING"})

    def test_first_cells_are_capped(self):
        many = "".join(f"COVERAGE cpu r{i} F64 DECLINE DEVICE_LIMIT:FP64 x\n" for i in range(5))
        text = matrix.render([make_entry("COVERAGE_LANE_KIND cpu LOWERING\n" + many)], {"cpu": "LOWERING"})
        self.assertIn("| r0 F64, r1 F64, r2 F64, ... 2 more |", text)

    def test_delegation_and_retired_lanes_are_not_counted_and_retired_is_listed(self):
        section = self.section(self.render())
        self.assertNotIn("| nd4j-native | gpu |", section)
        self.assertNotIn("| nd4j-native | metal |", section)
        self.assertIn("  - `metal`: nd4j-native census 2026-11-13, cells: 2", section)
        self.assertIn("- Lanes with no lane kind: none.", section)

    def test_a_lane_with_no_kind_is_listed_not_dropped(self):
        lanes = {"cpu": "LOWERING", "gpu": "DELEGATION", "metal": matrix.UNDECLARED, "vulkan": matrix.UNDECLARED}
        section = self.section(self.render(lanes))
        self.assertIn(self.title(10), section)
        self.assertIn("  - `metal` (nd4j-native): non-admitted cells: 1", section)
        self.assertIn("  - `vulkan` (nd4j-native): non-admitted cells: 1", section)
        self.assertIn("- Retired lanes: none.", section)

    def test_without_source_lanes_retirement_is_unavailable_and_census_kinds_still_apply(self):
        section = self.section(self.render(None))
        self.assertIn(self.title(10), section)  # vulkan states no kind in the census
        self.assertIn("- Retired lanes: UNAVAILABLE (no source-lane mapping was supplied)", section)
        self.assertIn("  - `metal` (nd4j-native): non-admitted cells: 1", section)
        self.assertIn("  - `vulkan` (nd4j-native): non-admitted cells: 1", section)

    def test_no_cell_to_report_is_stated(self):
        section = self.section(matrix.render([make_entry("COVERAGE_LANE_KIND cpu LOWERING\n"
                                                         "COVERAGE cpu r F32 CENTRAL_TYPED_ADMISSION\n")],
                                             {"cpu": "LOWERING"}))
        self.assertIn(self.title(0), section)
        self.assertEqual("none", section.split(matrix.BY_CAUSE_TITLE + "\n")[1].split("\n###")[0].strip())

    def test_cause_group_folds_only_a_row_name_suffix(self):
        self.assertEqual("NATIVE_SLOT:<row>", ct.cause_group("r", "NATIVE_SLOT:r"))
        self.assertEqual("NATIVE_SLOT:ERF", ct.cause_group("r", "NATIVE_SLOT:ERF"))
        self.assertEqual("DEVICE_LIMIT:r", ct.cause_group("r", "DEVICE_LIMIT:r"))  # not a row-keyed family
        self.assertEqual("CENTRAL_NO_PROGRAM", ct.cause_group("r", "CENTRAL_NO_PROGRAM"))

    def test_provisional_checkpoint_reads_verdict_and_cause_only(self):
        self.assertEqual(["verdict", "cause"], list(inspect.signature(ct.provisional_checkpoint).parameters))
        self.assertEqual("LANE_SUPPLY", ct.provisional_checkpoint("SUPPLY", "NATIVE_SLOT:r"))
        self.assertEqual("LANE_SUPPLY", ct.provisional_checkpoint("SUPPLY", "UNSPECIFIED"))
        self.assertEqual("PROBE", ct.provisional_checkpoint("DEVICE_BUILD_UNVERIFIED", "DEVICE_BUILD_UNVERIFIED:r"))
        self.assertEqual("PROBE", ct.provisional_checkpoint("DECLINE", "PROBE_MISSING:DTYPE_BINDING"))
        self.assertEqual("DEVICE", ct.provisional_checkpoint("DECLINE", "DEVICE_LIMIT:FP64"))
        self.assertEqual(ct.LANE_ADMISSION_CHECKPOINT, ct.provisional_checkpoint("DECLINE", "TEMPLATE:REDUCE:SUM"))


PROJECTION_HEAD = "COVERAGE_CHECKABLE_LANE acl DELEGATION profiles=2\n"
PROJECTION_ROWS = """COVERAGE_ROW acl row_impl IMPLEMENTED compiled=1 nativeRegion=0 dtypes=2
COVERAGE_ROW acl row_region NATIVE compiled=0 nativeRegion=0 dtypes=1
COVERAGE_ROW_TOTAL acl rows=2 implemented=1 nativeRegion=0 deviceUnverified=0 nativeDeferred=0 native=1
"""


class CheckableLaneTest(unittest.TestCase):
    def native_entry(self, extra, backend="nd4j-native", timestamp="2026-11-13T12:00:00.000000Z", tag="t"):
        return make_entry(CELLS + NATIVE_LINES + extra, backend=backend, timestamp=timestamp, tag=tag)

    def test_parse_tables_accepts_both_kinds_and_still_rejects_unknown(self):
        text = PROJECTION_HEAD + "COVERAGE_CHECKABLE_LANE_ERROR acl some text with spaces\n"
        entry = {"coverage_tables": ct.parse_tables(text)}
        self.assertEqual([["acl", "DELEGATION", "profiles=2"]], ct.records(entry, "CHECKABLE_LANE"))
        self.assertEqual([["acl", "some text with spaces"]], ct.records(entry, "CHECKABLE_LANE_ERROR"))
        with self.assertRaises(ValueError):
            ct.parse_tables("COVERAGE_BOGUS_KIND x\n")
        with self.assertRaises(ValueError):
            ct.parse_tables("COVERAGE_CHECKABLE_LANE_ERROR acl\n")  # an error record needs its text

    def test_row_only_checkable_lane_has_states_and_no_discrepancy(self):
        e = self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS)
        found = []
        states = matrix.row_states(e, found)
        self.assertEqual({"row_impl": "IMPLEMENTED", "row_region": "NATIVE"}, states["acl"])
        self.assertEqual([], [d for d in found if d[0] == "acl"])
        self.assertNotIn("NO_CELLS", matrix.render([e]))

    def test_same_lane_without_the_checkable_record_keeps_no_cells_discrepancies(self):
        e = self.native_entry(PROJECTION_ROWS)
        found = []
        matrix.row_states(e, found)
        self.assertEqual([("acl", "row_impl", "IMPLEMENTED", "NO_CELLS"), ("acl", "row_region", "NATIVE", "NO_CELLS")],
                         [d for d in found if d[0] == "acl"])
        self.assertIn("lane `acl` row `row_impl`: ROW record IMPLEMENTED, cells derive NO_CELLS", matrix.render([e]))

    def test_unknown_row_state_on_a_checkable_lane_is_still_a_discrepancy(self):
        e = self.native_entry(PROJECTION_HEAD + "COVERAGE_ROW acl row_impl BOGUS compiled=0 nativeRegion=0 dtypes=1\n")
        found = []
        matrix.row_states(e, found)
        self.assertEqual([("acl", "row_impl", "BOGUS", "NO_CELLS")], [d for d in found if d[0] == "acl"])

    def test_kind_label_in_coverage_by_backend(self):
        lines = matrix.render([self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS)]).splitlines()
        acl = next(l for l in lines if l.startswith("| nd4j-native | acl |"))
        self.assertEqual("| nd4j-native | acl | DELEGATION (SDK-free table projection) | 2 | 1 | 0 | 1 | 0 | 0 |", acl)

    def test_single_projection_column_from_the_newest_census_before_eager_columns(self):
        newest = self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS + EAGER_LINES, tag="newest")
        older_rows = PROJECTION_HEAD + PROJECTION_ROWS.replace("row_region NATIVE ", "row_region NATIVE_REGION ")
        older = self.native_entry(older_rows, backend="nd4j-other", timestamp="2026-11-13T11:00:00.000000Z", tag="older")
        text = matrix.render([older, newest])
        lines = text.splitlines()
        header = next(l for l in lines if l.startswith("| identity |"))
        self.assertEqual(1, header.count("projection:acl"))
        self.assertLess(header.index("native:gpu"), header.index("projection:acl"))
        self.assertLess(header.index("projection:acl"), header.index("eager native:oneDNN"))
        self.assertNotIn("native:acl", header)
        self.assertNotIn("other:acl", header)
        region = table_row(lines, "native-region")
        self.assertEqual("N", region["projection:acl"])  # the newest census says NATIVE, the older NATIVE_REGION
        self.assertEqual("I", table_row(lines, "native-impl")["projection:acl"])
        self.assertEqual("", table_row(lines, "native-orphan")["projection:acl"])
        # Coverage by backend keeps one line per (artifact, lane).
        self.assertTrue(any(l.startswith("| nd4j-native | acl |") for l in lines))
        self.assertTrue(any(l.startswith("| nd4j-other | acl |") for l in lines))

    def test_cross_artifact_disagreement_is_listed(self):
        newest = self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS)
        older = self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS.replace("row_region NATIVE ", "row_region NATIVE_REGION "),
                                  backend="nd4j-other", timestamp="2026-11-13T11:00:00.000000Z")
        section = matrix.render([older, newest]).split("## Discrepancies")[1]
        self.assertIn("- projection acl row row_region: nd4j-native=NATIVE nd4j-other=NATIVE_REGION", section)
        self.assertNotIn("row row_impl:", section)  # agreement is not listed
        agreeing = matrix.render([self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS),
                                  self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS, backend="nd4j-other")])
        self.assertNotIn("- projection", agreeing.split("## Discrepancies")[1])

    def test_checkable_lane_error_is_listed(self):
        e = self.native_entry("COVERAGE_CHECKABLE_LANE_ERROR nnapi walk threw: bad table\n")
        section = matrix.render([e]).split("## Discrepancies")[1]
        self.assertIn("- nd4j-native nnapi: checkable-lane walk failed: walk threw: bad table", section)
        self.assertNotEqual("none", section.strip())

    def test_checkable_lane_counts_as_in_census(self):
        entries = [self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS)]
        text = matrix.render(entries, {"cpu": "LOWERING", "acl": "DELEGATION", "nnapi": "DELEGATION"})
        section = text.split("## Lanes declared in source with no census")[1].split("## Eager vendor delegation")[0].strip()
        self.assertEqual(["- nnapi (DELEGATION): no recorded census contains this lane"], section.splitlines())
        # The stale-only rule applies to it like any other lane.
        fresh = make_entry(CELLS, backend="nd4j-fresh", timestamp="2026-11-20T00:00:00.000000Z")
        text = matrix.render(entries + [fresh], {"acl": "DELEGATION"})
        section = text.split("## Lanes declared in source with no census")[1].split("## Eager vendor delegation")[0].strip()
        self.assertEqual(["- acl (DELEGATION): only in a stale census (nd4j-native, 6.5 days)"], section.splitlines())

    def test_legend_and_determinism(self):
        entries = [self.native_entry(PROJECTION_HEAD + PROJECTION_ROWS)]
        text = matrix.render(entries)
        self.assertIn("A `projection:<engine>` column comes from the SDK-free projection", text)
        self.assertEqual(text, matrix.render(entries))


class CellReasonRecordTest(unittest.TestCase):
    def test_cell_reason_records_parse_keyed_by_cell_with_a_free_text_reason(self):
        text = ("COVERAGE_CELL_REASON cpu r F64 checkpoint=STAGE_PLAN routeCause=PROGRAM_TEMPLATE family=- stage 0: a b\n"
                "COVERAGE_CELL_REASON cpu s F32 checkpoint=LANE_SUPPLY routeCause=- family=- \n"
                "COVERAGE_CELL_REASON cpu r F64 checkpoint=DEVICE routeCause=DEVICE_LIMIT family=- the newer line\n"
                "COVERAGE_CELL_REASON cpu t F32 checkpoint=OP_CONTRACT routeCause=NO_PROGRAM family=CTC CTC: declined\n")
        entry = {"coverage_tables": ct.parse_tables(text)}
        self.assertEqual(sorted([
            ["cpu", "r", "F64", "checkpoint=DEVICE", "routeCause=DEVICE_LIMIT", "family=-", "the newer line"],
            ["cpu", "s", "F32", "checkpoint=LANE_SUPPLY", "routeCause=-", "family=-", ""],
            ["cpu", "t", "F32", "checkpoint=OP_CONTRACT", "routeCause=NO_PROGRAM", "family=CTC", "CTC: declined"],
        ]), sorted(ct.records(entry, "CELL_REASON")))

    def test_a_cell_reason_record_needs_its_three_typed_fields(self):
        with self.assertRaises(ValueError):
            ct.parse_tables("COVERAGE_CELL_REASON cpu r F64 checkpoint=PROBE\n")


JOIN_STUB_A = ["## Declared coverage (join)", "", "join stub A"]
JOIN_STUB_B = ["## Declared coverage (join)", "", "join stub B"]


class LedgerFileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="coverage-matrix-test-", dir="/tmp")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        # The join section is computed live from the repository; these cases are about the ledger file, so it is
        # pinned (JoinSectionTest covers the section itself).
        self.join = mock.patch.object(matrix, "live_join_section", return_value=list(JOIN_STUB_A))
        self.join.start()
        self.addCleanup(self.join.stop)
        path = self.dir / "ledger.jsonl"
        entries = RenderTest().entries()
        entries.insert(1, {"kind": "grad", "timestamp": "2026-11-13T09:00:00.000000Z", "nested": {"kind": "catalog", "backend": "nd4j-native"}})
        for entry in entries:
            ledger.append_entry(path, entry)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = matrix.main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_reader_matches_read_entries_semantics(self):
        full = ledger.read_entries(self.dir / "ledger.jsonl")
        kept = matrix.read_relevant_entries(self.dir / "ledger.jsonl")
        self.assertEqual(["catalog", "catalog", "delegation-src"], sorted(e["kind"] for e in kept))
        for backend in ("nd4j-native", "nd4j-vulkan"):
            self.assertEqual(ledger.previous_entry(full, "catalog", backend)["tag"],
                             ledger.previous_entry(kept, "catalog", backend)["tag"])
        self.assertEqual("src-fixture", ledger.previous_entry(kept, "delegation-src")["tag"])
        self.assertEqual([], matrix.read_relevant_entries(self.dir / "absent.jsonl"))

    def test_output_path_selection(self):
        self.assertEqual(matrix.PRODUCTION_OUT, matrix.default_out_path(matrix.PRODUCTION_LEDGER_DIR))
        self.assertEqual(matrix.PRODUCTION_OUT, matrix.default_out_path(str(ledger.DEFAULT_LEDGER_DIR)))
        self.assertEqual(self.dir / "coverage-matrix.md", matrix.default_out_path(self.dir))
        self.assertNotEqual(matrix.PRODUCTION_OUT, matrix.default_out_path(self.dir))
        self.assertEqual(matrix.REPO / "libnd4j" / "KERNELSPEC_COVERAGE.md", matrix.PRODUCTION_OUT)

    def test_write_is_atomic_stable_and_scratch_scoped(self):
        code, output = self.run_cli(["write", "--ledger-dir", str(self.dir)])
        self.assertEqual(0, code)
        target = self.dir / "coverage-matrix.md"
        self.assertIn(str(target), output)
        first = target.read_bytes()
        self.assertEqual(first, matrix.render_ledger(self.dir).encode("utf-8"))
        before = target.stat().st_mtime_ns
        matrix.write(self.dir)  # identical content: not rewritten
        self.assertEqual(before, target.stat().st_mtime_ns)
        self.assertEqual([], [p.name for p in self.dir.iterdir() if p.name.endswith(".tmp")])
        explicit = self.dir / "sub" / "m.md"
        self.assertEqual(0, self.run_cli(["write", "--ledger-dir", str(self.dir), "--out", str(explicit)])[0])
        self.assertEqual(first, explicit.read_bytes())

    def test_append_in_progress_is_not_an_entry_yet(self):
        # A concurrent recorder's append that has not finished (no newline yet) is skipped by every
        # reader, not reported as an invalid ledger entry.
        ledger_path = self.dir / "ledger.jsonl"
        complete = ledger.read_entries(ledger_path)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write('{"kind": "catalog", "backend": "nd4j-na')
        self.assertEqual(len(complete), len(ledger.read_entries(ledger_path)))
        self.assertEqual(len(complete), len(ledger.LedgerView(ledger_path)._lines))
        self.assertTrue(matrix.write(self.dir).is_file())

    def test_check_exit_codes(self):
        target = self.dir / "coverage-matrix.md"
        code, output = self.run_cli(["check", "--ledger-dir", str(self.dir)])
        self.assertEqual(1, code)  # the file has not been written
        self.assertIn("does not exist", output)
        matrix.write(self.dir)
        code, output = self.run_cli(["check", "--ledger-dir", str(self.dir)])
        self.assertEqual((0, True), (code, output.startswith("OK")))
        target.write_text(target.read_text(encoding="utf-8").replace("row_impl", "row_changed", 1), encoding="utf-8")
        code, output = self.run_cli(["check", "--ledger-dir", str(self.dir)])
        self.assertEqual(1, code)
        self.assertIn("DIFFERS", output)
        self.assertIn("row_changed", output)
        other = self.dir / "other.md"
        other.write_text("stale\n", encoding="utf-8")
        self.assertEqual(1, self.run_cli(["check", "--ledger-dir", str(self.dir), "--file", str(other)])[0])

    # (c) check compares the whole file, the join section included
    def test_check_fails_when_only_the_join_section_differs(self):
        matrix.write(self.dir)
        target = self.dir / "coverage-matrix.md"
        self.assertIn("join stub A", target.read_text(encoding="utf-8"))
        self.assertEqual(0, self.run_cli(["check", "--ledger-dir", str(self.dir)])[0])
        with mock.patch.object(matrix, "live_join_section", return_value=list(JOIN_STUB_B)):
            code, output = self.run_cli(["check", "--ledger-dir", str(self.dir)])
            self.assertEqual(1, code)
            self.assertIn("DIFFERS", output)
            self.assertIn("-join stub A", output)
            self.assertIn("+join stub B", output)
            self.assertIn("(2 changed lines)", output)  # nothing of the census sections differs
            # write regenerates both: the file now carries the new join section and check passes again.
            matrix.write(self.dir)
            self.assertIn("join stub B", target.read_text(encoding="utf-8"))
            self.assertEqual(0, self.run_cli(["check", "--ledger-dir", str(self.dir)])[0])

    def test_record_regenerates_the_matrix_next_to_a_scratch_ledger(self):
        report = self.dir / "report.txt"
        report.write_text(CELLS + NATIVE_LINES + ROW_LINES, encoding="utf-8")
        scratch = self.dir / "recorded"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(0, ledger.main(["record", "--backend", "nd4j-native", "--report", str(report),
                                             "--ledger-dir", str(scratch)]))
        produced = scratch / "coverage-matrix.md"
        self.assertTrue(produced.is_file())
        self.assertIn(str(produced), out.getvalue())
        self.assertIn("native-impl", produced.read_text(encoding="utf-8"))
        self.assertEqual(0, self.run_cli(["check", "--ledger-dir", str(scratch)])[0])


# ---- the "Declared coverage (join)" section ----

# The census sections of RenderTest().entries() with lanes {"cpu": "LOWERING", "gpu": "DELEGATION"}, exactly as the
# renderer produced them before the join section existed (everything from "## Census provenance" on).
OLD_CENSUS_RENDER = """## Census provenance

- `nd4j-native`: census 2026-11-13T12:00:00.000000Z tag `new` git aaaaaaaaaaaa dirty rows=6 row states from ROW records
- `nd4j-vulkan`: census 2026-11-09T11:00:00.000000Z tag `vk` git aaaaaaaaaaaa clean rows=1 row states from cells (derived; no ROW records) STALE (4.0 days older than the newest census)

## Coverage by backend

| artifact | lane | kind | rows | IMPLEMENTED | NATIVE_REGION | NATIVE | NATIVE_DEFERRED | DEVICE_UNVERIFIED |
|---|---|---|---|---|---|---|---|---|
| nd4j-native | cpu | LOWERING | 6 | 2 | 0 | 2 | 1 | 1 |
| nd4j-native | gpu | DELEGATION | 1 | 0 | 0 | 1 | 0 | 0 |
| nd4j-vulkan | vulkan | UNKNOWN | 1 | 1 | 0 | 0 | 0 | 0 |

## Lowering lanes: 9 cells by reason

Every (row, dtype) cell a LOWERING (kernel expression) lane did not admit, from the latest census of each
artifact: every verdict except CENTRAL_TYPED_ADMISSION, SUPPLY included. Every count here is of cells,
not rows.

- cause: the census cause token. A suffix that is the cell's own row name reads `<row>`, so one cause is
  one group across rows. A SUPPLY cell (the lane runs the row's native op as a native region) is its own
  group under its NATIVE_SLOT cause.
- checkpoint: the admission checkpoint that decided the cell, from the census's typed COVERAGE_CELL_REASON
  record, with the program family that declined the call in parentheses; `not recorded` for a cell such a
  census gives no record. A census recorded before that record existed reads `<checkpoint> (provisional)`:
  read from the verdict and the cause family alone, never from the reason text, and a family that several
  admission checkpoints can produce names each of them.
- reason: the census detail, verbatim; a SUPPLY cell's from its COVERAGE_CELL_REASON record, else
  `not recorded: the census writes no detail for a SUPPLY cell`.
- DELEGATION (vendor graph) lanes are not in this section: what they could cover is the cells their
  vendor maps (COVERAGE_CELL_MAPPING MAPPED), counted under "Op coverage by backend".

### By cause

| artifact | lane | cause | verdict | checkpoint | cells | rows |
|---|---|---|---|---|---|---|
| nd4j-native | cpu | TYPE:FLOAT | DECLINE | STAGE_PLAN, POLICY or BACKEND_STAGE (provisional) | 4 | 4 |
| nd4j-native | cpu | PLAN:MECHANISM | NATIVE_DEFERRED | STAGE_PLAN, POLICY or BACKEND_STAGE (provisional) | 3 | 2 |
| nd4j-native | cpu | DEVICE_BUILD_UNVERIFIED:<row> | DEVICE_BUILD_UNVERIFIED | PROBE (provisional) | 1 | 1 |
| nd4j-native | cpu | UNSPECIFIED | SUPPLY | LANE_SUPPLY (provisional) | 1 | 1 |

### By reason within each cause

| artifact | lane | cause | verdict | checkpoint | reason | cells | rows | first cells |
|---|---|---|---|---|---|---|---|---|
| nd4j-native | cpu | DEVICE_BUILD_UNVERIFIED:<row> | DEVICE_BUILD_UNVERIFIED | PROBE (provisional) | PROBE_INVALID:SAMPLE no emission | 1 | 1 | row_unver F32 |
| nd4j-native | cpu | PLAN:MECHANISM | NATIVE_DEFERRED | STAGE_PLAN, POLICY or BACKEND_STAGE (provisional) | a plan mechanism | 3 | 2 | row_defer F32, row_defer F64, row_native F64 |
| nd4j-native | cpu | TYPE:FLOAT | DECLINE | STAGE_PLAN, POLICY or BACKEND_STAGE (provisional) | unsupported dtype | 4 | 4 | row_impl F64, row_native F32, row_region F64, ... 1 more |
| nd4j-native | cpu | UNSPECIFIED | SUPPLY | LANE_SUPPLY (provisional) | not recorded: the census writes no detail for a SUPPLY cell | 1 | 1 | row_region F32 |

### Lanes outside this section

- Retired lanes (a census lane with no `kEngine` constant in source; its cells are in no table above):
  - `vulkan`: nd4j-vulkan census 2026-11-09, cells: 1
- Lanes with no lane kind: none.

## Lanes declared in source with no census

none

## Eager vendor delegation

| artifact | vendor | engine id | rows mapped | rows with an admitted dtype | rows mapped, every dtype declines | rows mapped, no dtype record |
|---|---|---|---|---|---|---|
| nd4j-native | oneDNN | 6 | 2 | 1 | 1 | 0 |

Source census `src-fixture` 2026-11-13T10:00:00.000000Z: platform directories that declare providers or mapping expressions but have no DELEGATION_EAGER record in the latest catalog of any artifact:
- NOT_BUILT `acl`: providers=1 mapping expressions=1

## Ops without a KernelSpec row

- DECLARABLE (0): none
- LEGACY (1): native-orphan
- LOGIC (0): none

## Matrix

| identity | kind | row | category | native:cpu | native:gpu | vulkan:vulkan | eager native:oneDNN (engine 6) |
|---|---|---|---|---|---|---|---|
| native-impl | DECLARABLE | row_impl | BINARY_ELEMENTWISE | I | N | I | T |
| native-orphan | LEGACY | NO_ROW |  |  |  |  |  |
| native-region | DECLARABLE | row_region | REDUCE | I |  |  | d |

## Discrepancies

- `nd4j-native` lane `cpu` row `row_ghost`: ROW record NATIVE, cells derive NO_CELLS
- `nd4j-native` lane `cpu` row `row_native`: ROW record ABSENT, cells derive NATIVE
- `nd4j-native` lane `cpu` row `row_region`: ROW record IMPLEMENTED, cells derive NATIVE_REGION
"""

LANE_HEADER = ["ROWFACTS_LANE REDUCE_EXPANDED TYPE -", "ROWFACTS_LANE CONTRACT_EXPANDED_FOR_CALL PER_CALL -",
               "ROWFACTS_LANE LANE_INDEX_BRIDGE TYPE -", "ROWFACTS_LANE LANE_INPUT_WRITE TYPE -",
               "ROWFACTS_LANE LANE_OUTPUT_READ TYPE -", "ROWFACTS_LANE LANE_TENSORIZED_CARRIED_REGION TYPE -",
               "ROWFACTS_LANE LANE_NATIVE_SCAN_REGION TYPE -", "ROWFACTS_LANE LANE_FOLD_ORDER_HOST_CHUNKS TYPE FOLD_ORDER",
               "ROWFACTS_LANE LANE_FOLD_ORDER_DEVICE_BLOCK TYPE FOLD_ORDER", "ROWFACTS_LANE LANE_CHUNKED_FOLD TYPE -"]
PRESENTATIONS = ("POSITION", "WHOLE")


def synthetic_facts(chip="cpu"):
    """A small valid ROWFACTS_FORMAT 1 file: one row whose tokens the lane implements, one with an UNDECLARED kind."""
    lines = ["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT " + chip] + LANE_HEADER

    def row(name, dtypes, kind, answer):
        lines.append(f"ROWFACT {name} {dtypes} {kind} -")
        lines.append(f"ROWREGION {name} {dtypes} NONE:synthetic")
        lines.extend(f"ROWTOKENS {name} {dtypes} {p} - {answer}" for p in PRESENTATIONS)
        lines.append(f"ROWEXPR {name} {dtypes} ADD")
        lines.extend(f"ROWEXPR_TEMPLATE {name} {dtypes} {p} - -" for p in PRESENTATIONS)
        lines.extend(f"ROWMONOID {name} {dtypes} {p} - -" for p in PRESENTATIONS)

    row("r_impl", "F16,F32", "MAP", "READ,WRITE")
    row("r_kind", "F32", "SCAN", "UNDECLARED:KIND")
    return "\n".join(lines) + "\n"


def _cell(verdict, verb=None):
    cell = {"verdict": verdict, "via": "synthetic", "statement": None, "admission": None, "line": "synthetic.cpp:1",
            "conditional": False, "libm": False, "requires": [], "alternatives": [], "notes": []}
    if verb:
        cell["verb"] = verb
    return cell


def synthetic_lanes():
    """A coverage_source.read_lane-shaped payload for one engine, with its lane facts (so no source file is read)."""
    tensor = {"READ": _cell("TRANSLATED", "emit"), "WRITE": _cell("TRANSLATED", "emit"),
              "REDUCE": _cell("TRANSLATED", "emit"), "CONTRACT": _cell("TRANSLATED", "emit"),
              "HALVES": _cell("COMPOSED", "expand"), "SELECT": _cell("SUPPLIED", "supply"),
              "BELOW": _cell("TRANSLATED", "emit"), "PAD": _cell("REJECTED", "reject")}
    lane = {"engine": "laneA", "kind": "LOWERING", "status": "READ", "tensor": tensor,
            "expr": {"ADD": _cell("TRANSLATED", "map")},
            "monoids": {"verdicts": {"SUM": {"F32": {"verdict": "TRANSLATED"}}},
                        "reduce": [{"when": "always", "mode": "emit", "where": "synthetic.cpp:3"}], "atoms": []},
            "notes": []}
    return {"lanes": {"laneA": lane}, "universe": {},
            "laneFacts": {"laneA": {"engine": "laneA", "admission_type": "SyntheticMetadataLane",
                                    "emitting_type": "SyntheticLane", "presentation": "POSITION", "facts": {}}}}


def synthetic_delegation():
    mapping = {"route": "r", "api": "api", "entry": "e", "typeConditions": [], "source": "synthetic.h:1",
               "semantic": "gemm", "computeTypes": ["FLOAT32"], "storageTypes": ["FLOAT32"]}
    return {"format": "coverage-delegation/1",
            "backends": {"vendorA": {"family": "eager", "engine": None, "sdkGuard": None, "mappings": [mapping]}},
            "unresolved": []}


# The attribute-resolution reading of the delegation mappings (coverage_join.prepare_delegation): a central describer that always
# states `a` and `b` for the region key `gemm` (the shape of source coverage_join.read_region_describers reads), and a delegation
# read against it -- one mapping that constrains `a` and says nothing of `b` (NEVER_RESOLVES), one that constrains `a` and projects
# `b` (RESOLVES), one of a region key no describer assigns (UNDECIDABLE).  Mappings that carry no `constraints` / `attributes`
# (synthetic_delegation, a delegation read before v12) carry no reading at all.
RESOLUTION_HEADER = "## Delegation mappings that never resolve their region, or whose attribute names are undecidable"
RESOLUTION_DESCRIBER_REL = "libnd4j/include/graph/kernelspec/impl/FxDescribers.cpp"
RESOLUTION_DESCRIBERS = """DispatchProgramMetadata describe(int kind) {
  DispatchProgramMetadata result;
  switch (kind) {
    case 1: {
      result.semantic = "gemm";
      result.attributes.push_back(intsAttribute("a", {1}));
      result.attributes.push_back(intsAttribute("b", {2}));
      break;
    }
  }
  return result;
}
"""
# What read_declared_profiles returns for a repository that holds no DeviceProfile sources: nothing is declared.
STUB_DECLARED = {"engines": {}, "unread": [], "capabilities": [], "capabilityFields": {}, "files": [], "repo": "stub",
                 "unreadEngines": [], "unreadAnyEngine": False, "unexecutedListMutations": []}


def resolution_delegation():
    def mapping(semantic, source, entry, constraints, projections):
        return {"route": "r", "api": "vendor.api", "entry": entry, "typeConditions": [], "source": source,
                "semantic": semantic, "computeTypes": ["FLOAT32"], "storageTypes": ["FLOAT32"],
                "constraints": [{"kind": "INTEGERS", "conditions": [], "unread": None, "name": n, "values": [1]}
                                for n in constraints],
                "attributes": [{"target": t, "source": s, "literal": None, "unread": None} for t, s in projections]}

    return {"format": "coverage-delegation/1", "unresolved": [], "backends": {"vendorA": {
        "family": "eager", "engine": None, "sdkGuard": None, "mappings": [
            mapping("gemm", "vendor.cpp:10", "never", ("a",), ()),
            mapping("gemm", "vendor.cpp:20", "ok", ("a",), (("b_t", "b"),)),
            mapping("fill", "vendor.cpp:30", "undecided", (), ())]}}}


def make_repo(root, facts_chips=()):
    """A temp repository holding only what the join reads with a lane payload: Engine.h and the facts files."""
    root = Path(root)
    engine = root / "libnd4j" / "include" / "execution" / "Engine.h"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_text("enum Engine { ENGINE_CPU = 0, ENGINE_ONEDNN = 6 };\n", encoding="utf-8")
    for chip in facts_chips:
        (root / "libnd4j" / f"KERNELSPEC_ROW_FACTS.{chip}.txt").write_text(synthetic_facts(chip), encoding="utf-8")
    return root


class JoinSectionTest(unittest.TestCase):
    BACKENDS = ["nd4j-native", "nd4j-cuda-12.9"]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="coverage-matrix-join-", dir="/tmp")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        # The temporary repository holds no DeviceProfile sources, so the declared device profiles join_section hands to
        # prepare_delegation are a stub here; the test that reads the real ones is
        # test_declared_profiles_of_the_real_repo_feed_prepare_delegation.
        join = matrix._join()
        self.real_read_declared_profiles = join.read_declared_profiles
        patcher = mock.patch.object(join, "read_declared_profiles", return_value=STUB_DECLARED)
        self.profiles = patcher.start()
        self.addCleanup(patcher.stop)

    def section(self, backends=None, **kw):
        kw.setdefault("lanes_payload", synthetic_lanes())
        kw.setdefault("delegation_reader", synthetic_delegation)
        return matrix.join_section(self.BACKENDS if backends is None else backends, repo=self.root, **kw)

    # (a) no facts file: a stated fact
    def test_no_facts_file_gives_the_stated_section(self):
        make_repo(self.root)
        lines = self.section(self.BACKENDS + ["nd4j-mystery"])
        text = "\n".join(lines)
        self.assertEqual("## Declared coverage (join)", lines[0])
        self.assertIn("Searched `libnd4j/KERNELSPEC_ROW_FACTS.*.txt`", text)
        self.assertIn("no file matches, so the join has no rows yet", text)
        self.assertIn("Chips with a census and no facts file: `cpu` (nd4j-native), `cuda` (nd4j-cuda-12.9).", text)
        self.assertIn("Censuses whose artifact maps to no native-artifact chip: nd4j-mystery.", text)
        self.assertNotIn("## Chip", text)  # nothing was joined
        # Nothing is joined without a facts file: no lane data and no declared device profile is read, and a delegation whose
        # mappings carry no attribute reading (the synthetic one) -- or no delegation reader at all -- adds nothing to the
        # stated section.
        join = matrix._join()
        with mock.patch.object(join, "load_lane_data", side_effect=AssertionError("no lane read without facts")):
            self.assertEqual(lines, self.section(self.BACKENDS + ["nd4j-mystery"], delegation_reader=None))
            self.assertEqual(lines, self.section(self.BACKENDS + ["nd4j-mystery"]))
        self.profiles.assert_not_called()
        # Placed above the census sections, after the two-sentence statement of which section is the answer.
        entries = RenderTest().entries()
        full = matrix.render(entries, {"cpu": "LOWERING"}, lines)
        self.assertLess(full.index("The coverage answer is the section \"Declared coverage (join)\""),
                        full.index("\n## Declared coverage (join)\n"))
        self.assertLess(full.index("\n## Declared coverage (join)\n"), full.index("\n## Census provenance\n"))
        self.assertIn("evidence for that answer, never the answer", full)

    def test_render_without_a_join_section_says_so(self):
        self.assertIn("## Declared coverage (join)\n\nUNAVAILABLE: no join section was supplied to render()",
                      matrix.render([]))

    # (b) a synthetic facts file plus a synthetic lane payload, rendered deterministically
    def test_synthetic_facts_are_joined_and_rendered_by_coverage_join(self):
        make_repo(self.root, facts_chips=["cpu"])
        lines = self.section()
        text = "\n".join(lines)
        self.assertEqual("## Declared coverage (join)", lines[0])
        self.assertIn("Row-facts files read (pattern `libnd4j/KERNELSPEC_ROW_FACTS.*.txt`): "
                      "`libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt` (chip cpu).", text)
        self.assertIn("Delegation half: read from source by `coverage_delegation.py` (1 backends, 1 mappings, "
                      "0 unresolved).", text)
        self.assertIn("Chips with a census and no facts file: `cuda` (nd4j-cuda-12.9).", text)
        self.assertIn("## Chip `cpu`", text)
        self.assertNotIn("## Chip `cuda`", text)  # facts of one chip are never applied to another
        self.assertIn("1. lane `laneA`", text)
        self.assertIn("2. backend `vendorA`", text)
        rows = text.split("### Rows (2)")[1]
        letters = dict(l.split()[:2] for l in rows.splitlines() if l.startswith("r_"))
        self.assertEqual("I", letters["r_impl"][0])  # the lane implements READ, WRITE and ADD
        self.assertEqual("K", letters["r_kind"][0])  # UNDECLARED:KIND
        # The body is coverage_join's own rendering of coverage_join's own run_join, not a copy.
        join = matrix._join()
        rf = join.parse_row_facts(synthetic_facts("cpu"), "cpu", require_artifact=True)
        data, errors, universe = join.load_lane_data(str(self.root), synthetic_lanes())
        models, errs = join.models_for_chip(data, errors, "cpu")
        result = join.run_join(rf, models, errs, synthetic_delegation(), None, join.read_engine_map(str(self.root)),
                               "libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt", universe.get("laneFactsSource"),
                               universe.get("mappedCallsSource"))
        self.assertTrue(text.endswith(join.render_matrix({"cpu": result}).rstrip("\n")))

    def test_join_section_hands_the_mapped_calls_source_to_run_join(self):
        """v15 R2: join_section passed the lane facts status to run_join and dropped the mapped calls status, so the chip section
        of the production matrix stated `Mapped calls source: None.`.  The synthetic payload carries `mappedCalls`, whose status
        is `payload`: it must reach the run_join call and the rendered section."""
        make_repo(self.root, facts_chips=["cpu"])
        payload = dict(synthetic_lanes(), mappedCalls={"lanes": [], "problems": [], "conflicts": []})
        join = matrix._join()
        with mock.patch.object(join, "run_join", wraps=join.run_join) as run_join:
            text = "\n".join(self.section(lanes_payload=payload))
        run_join.assert_called_once()
        args, kwargs = run_join.call_args
        passed = kwargs.get("mapped_calls_source", args[8] if len(args) > 8 else None)
        self.assertEqual("payload", passed)
        self.assertEqual("payload", kwargs.get("lane_facts_source", args[7] if len(args) > 7 else None))
        self.assertIn("Mapped calls source: payload.", text)
        self.assertNotIn("Mapped calls source: None.", text)

    def test_join_section_is_deterministic_and_has_no_wall_clock_text(self):
        make_repo(self.root, facts_chips=["cpu"])
        first = self.section()
        second = self.section()
        self.assertEqual(first, second)
        entries = RenderTest().entries()
        rendered = [matrix.render(entries, {"cpu": "LOWERING"}, self.section()) for _ in range(2)]
        self.assertEqual(rendered[0], rendered[1])
        self.assertEqual([], list(difflib.unified_diff(rendered[0].splitlines(), rendered[1].splitlines(), lineterm="")))
        text = "\n".join(first)
        self.assertIsNone(re.search(r"\d{4}-\d\d-\d\d|\d\d:\d\d:\d\d|STALE|Generated at", text))

    def test_delegation_half_not_wired_is_stated(self):
        make_repo(self.root, facts_chips=["cpu"])
        text = "\n".join(self.section(delegation_reader=None))
        self.assertIn("Delegation half not wired: no delegation reader was supplied", text)
        self.assertNotIn("2. backend", text)

    # (e) the delegation mappings' attribute-resolution reading: read through coverage_join.prepare_delegation, stated once
    def resolution_repo(self, facts_chips=()):
        """A repository holding the central describer; returns the describers coverage_join reads from it."""
        make_repo(self.root, facts_chips=facts_chips)
        describer = self.root / RESOLUTION_DESCRIBER_REL
        describer.parent.mkdir(parents=True, exist_ok=True)
        describer.write_text(RESOLUTION_DESCRIBERS, encoding="utf-8")
        return matrix._join().read_region_describers({RESOLUTION_DESCRIBER_REL: RESOLUTION_DESCRIBERS})

    def test_prepare_delegation_is_called_once_with_the_repository_describers_and_profiles(self):
        describers = self.resolution_repo(facts_chips=["cpu"])
        join = matrix._join()
        made = []

        def reader():
            made.append(resolution_delegation())
            return made[-1]

        with mock.patch.object(join, "prepare_delegation", wraps=join.prepare_delegation) as prepare:
            self.section(delegation_reader=reader)
        prepare.assert_called_once()
        delegation, got_describers, declared = prepare.call_args.args
        self.assertIs(made[0], delegation)  # the delegation the reader returned, not a copy
        self.assertEqual(describers, got_describers)  # read_region_describers(load_describer_sources(repo))
        self.assertIs(STUB_DECLARED, declared)  # read_declared_profiles(repo)
        self.profiles.assert_called_once_with(str(self.root))
        self.assertEqual({"state": "NEVER_RESOLVES", "attribute": "b"},
                         {k: made[0]["backends"]["vendorA"]["mappings"][0]["attributeResolution"][k]
                          for k in ("state", "attribute")})
        self.assertIs(STUB_DECLARED, made[0]["joinContext"]["declared"])

    def test_the_resolution_section_is_rendered_from_prepare_delegations_records(self):
        self.resolution_repo(facts_chips=["cpu"])
        join = matrix._join()
        made = []

        def reader():
            made.append(resolution_delegation())
            return made[-1]

        # (1) the records prepare_delegation attaches are the section: its lines are render_delegation_resolution of the very
        # delegation the reader returned (the inventory of the mappings' own attributeResolution), after the chip section
        lines = self.section(delegation_reader=reader)
        text = "\n".join(lines)
        self.assertEqual(["NEVER_RESOLVES", "RESOLVES", "UNDECIDABLE"],
                         [m["attributeResolution"]["state"] for m in made[0]["backends"]["vendorA"]["mappings"]])
        self.assertTrue(text.endswith("\n".join(join.render_delegation_resolution(made[0])).rstrip("\n")))
        self.assertEqual(1, text.count(RESOLUTION_HEADER))
        self.assertGreater(text.index(RESOLUTION_HEADER), text.index("## Chip `cpu`"))
        self.assertGreater(text.index(RESOLUTION_HEADER), text.index("### Rows (2)"))
        self.assertIn("- backend `vendorA`: NEVER_RESOLVES 1, RESOLVES 1, UNDECIDABLE 1", text)
        self.assertIn("  - NEVER_RESOLVES gemm `vendor.api`/`never` (compute FLOAT32, storage FLOAT32): registered at "
                      "`vendor.cpp:10`", text)
        self.assertIn("always states `b`, which the mapping neither constrains nor projects", text)
        self.assertIn("  - UNDECIDABLE fill: 1 mapping (`vendor.api`): registered at `vendor.cpp:30`", text)
        self.assertIn("no central describer assigns the region key fill a fixed attribute set", text)
        # (2) whatever prepare_delegation attaches is what is stated: records no describer could produce appear verbatim
        def prepare(delegation, describers, declared):
            for m in delegation["backends"]["vendorA"]["mappings"]:
                m["attributeResolution"] = {"state": "NEVER_RESOLVES", "attribute": "zz_attribute", "describer": "fake.cpp:1",
                                            "mapping": m["source"], "blocking": None, "source": m["source"],
                                            "unconsumed": ["zz_attribute (fake.cpp:1)"]}
            return delegation

        with mock.patch.object(join, "prepare_delegation", side_effect=prepare):
            faked = "\n".join(self.section(delegation_reader=resolution_delegation))
        self.assertIn("- backend `vendorA`: NEVER_RESOLVES 3", faked)
        self.assertEqual(3, faked.count("always states `zz_attribute`"))
        self.assertIn("the describer at `fake.cpp:1`", faked)

    def test_without_prepare_delegation_no_resolution_section_is_rendered(self):
        self.resolution_repo(facts_chips=["cpu"])
        join = matrix._join()
        with mock.patch.object(join, "prepare_delegation", side_effect=lambda delegation, *rest: delegation):
            unprepared = "\n".join(self.section(delegation_reader=resolution_delegation))
        self.assertNotIn(RESOLUTION_HEADER, unprepared)
        self.assertNotIn("NEVER_RESOLVES", unprepared)
        self.assertEqual(1, "\n".join(self.section(delegation_reader=resolution_delegation)).count(RESOLUTION_HEADER))

    def test_the_resolution_section_is_stated_without_a_facts_file(self):
        describers = self.resolution_repo()
        join = matrix._join()
        stated = self.section(delegation_reader=None)
        with mock.patch.object(join, "prepare_delegation", wraps=join.prepare_delegation) as prepare, \
                mock.patch.object(join, "load_lane_data", side_effect=AssertionError("no lane read without facts")):
            lines = self.section(delegation_reader=resolution_delegation)
        # the describers only: no row is joined, so no declared device profile is read
        prepare.assert_called_once()
        self.assertEqual(describers, prepare.call_args.args[1])
        self.assertIsNone(prepare.call_args.args[2])
        self.profiles.assert_not_called()
        # the stated no-facts section is untouched; the reading follows it after one blank line and ends with no blank line
        # (render() separates the sections itself)
        self.assertEqual(stated, lines[:len(stated)])
        self.assertEqual(["", RESOLUTION_HEADER, ""], lines[len(stated):len(stated) + 3])
        self.assertNotEqual("", lines[-1])
        self.assertEqual(1, lines.count(RESOLUTION_HEADER))
        self.assertIn("- backend `vendorA`: NEVER_RESOLVES 1, RESOLVES 1, UNDECIDABLE 1", lines)
        prepared = join.prepare_delegation(resolution_delegation(), describers)
        self.assertEqual(lines[len(stated) + 1:], join.render_delegation_resolution(prepared)[:-1])
        full = matrix.render(RenderTest().entries(), {"cpu": "LOWERING"}, lines)
        self.assertEqual(1, full.count(RESOLUTION_HEADER))
        self.assertIn(lines[-1] + "\n\n## Census provenance\n", full)
        self.assertLess(full.index("\n## Declared coverage (join)\n"), full.index(RESOLUTION_HEADER))

    def test_a_delegation_without_readings_states_no_resolution_section(self):
        self.resolution_repo()
        text = "\n".join(self.section(delegation_reader=synthetic_delegation))  # no `constraints` / `attributes`
        self.assertNotIn(RESOLUTION_HEADER, text)
        self.assertEqual([], matrix._join().render_delegation_resolution(synthetic_delegation()))
        self.assertEqual([], matrix._join().render_delegation_resolution(None))

    def test_prepare_delegation_takes_what_join_section_passes(self):
        join = matrix._join()
        self.assertEqual(["delegation", "describers", "declared"], list(inspect.signature(join.prepare_delegation).parameters))
        self.assertEqual(["repo"], list(inspect.signature(self.real_read_declared_profiles).parameters))
        self.assertEqual(["sources"], list(inspect.signature(join.read_region_describers).parameters))
        self.assertEqual(["repo"], list(inspect.signature(join.load_describer_sources).parameters))

    def test_declared_profiles_of_the_real_repo_feed_prepare_delegation(self):
        # Reads the real DeviceProfile sources once (cached per process): what join_section hands prepare_delegation on the real
        # tree is the structure read_declared_profiles returns, the one coverage_join's own CLI hands it.
        join = matrix._join()
        declared = self.real_read_declared_profiles(str(matrix.REPO))
        prepared = join.prepare_delegation(
            resolution_delegation(), join.read_region_describers({RESOLUTION_DESCRIBER_REL: RESOLUTION_DESCRIBERS}), declared)
        self.assertIs(declared, prepared["joinContext"]["declared"])
        self.assertEqual(["NEVER_RESOLVES", "RESOLVES", "UNDECIDABLE"],
                         [m["attributeResolution"]["state"] for m in prepared["backends"]["vendorA"]["mappings"]])

    def test_malformed_facts_file_is_an_error_not_an_absence(self):
        make_repo(self.root)
        # a format version the reader does not know (it reads 1 and 2) fails closed
        (self.root / "libnd4j" / "KERNELSPEC_ROW_FACTS.cpu.txt").write_text("ROWFACTS_FORMAT 3\n", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(ValueError) as caught:
                self.section()
        self.assertIn("libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt", str(caught.exception))
        self.assertIn("expected 'ROWFACTS_FORMAT 1' or 'ROWFACTS_FORMAT 2'", err.getvalue())
        (self.root / "libnd4j" / "KERNELSPEC_ROW_FACTS.cpu.txt").unlink()
        (self.root / "libnd4j" / "KERNELSPEC_ROW_FACTS.gpu.txt").write_text(synthetic_facts(), encoding="utf-8")
        with self.assertRaises(ValueError) as caught:  # a facts file for a name that is not a chip
            self.section()
        self.assertIn("'gpu' is not one of the chips", str(caught.exception))

    def test_backend_chip(self):
        self.assertEqual(["cpu", "cuda", "cuda", "vulkan", "tpu", None],
                         [matrix.backend_chip(b) for b in ("nd4j-native", "nd4j-cuda", "nd4j-cuda-12.9", "nd4j-vulkan",
                                                           "nd4j-tpu", "nd4j-nativeish")])
        self.assertTrue({chip for _prefix, chip in matrix.BACKEND_CHIPS} <= set(matrix._join().CHIPS))

    # (d) the census sections are what the renderer produced before the join section existed
    def test_census_sections_are_unchanged(self):
        entries = RenderTest().entries()
        lanes = {"cpu": "LOWERING", "gpu": "DELEGATION"}
        for join in (None, ["## Declared coverage (join)", "", "any join text"]):
            text = matrix.render(entries, lanes, join)
            census = "## Census provenance" + text.split("## Census provenance", 1)[1]
            self.assertEqual(OLD_CENSUS_RENDER, census)

    def test_live_delegation_is_what_load_delegation_reads(self):
        # Reads the whole libnd4j source twice (about 8 s each): the one place the live reader is exercised.
        import coverage_delegation
        join = matrix._join()
        written = self.root / "delegation.json"
        written.write_text(json.dumps(coverage_delegation.read_inventory().result(), indent=1) + "\n", encoding="utf-8")
        self.assertEqual(join.load_delegation(str(written)), matrix.live_delegation())


class SpecCoverageHeadlineTest(unittest.TestCase):
    def test_headline_ratio_and_exemption_split(self):
        native_extra = (NATIVE_LINES
                        + "COVERAGE_NATIVE declarable/noop DECLARABLE noop REGISTERED UNASSESSED F32 -\n"
                        + "COVERAGE_NATIVE declarable/missing_op DECLARABLE missing_op REGISTERED UNASSESSED F32 -\n")
        entry = make_entry(CELLS + native_extra + ROW_LINES)
        text = matrix.render([entry], {"cpu": "LOWERING", "gpu": "DELEGATION"}, [],
                             exemptions={"declarable/noop"})
        self.assertIn("## Headline KernelSpec row coverage", text)
        self.assertIn("| nd4j-native | 5 | 1 | 4 | 2 | 50.0% | 2 |", text)
        self.assertIn("- EXEMPT (1): declarable/noop", text)
        self.assertIn("- DECLARABLE (1): declarable/missing_op", text)
        self.assertIn("- LEGACY (1): native-orphan", text)

    def test_source_exemptions_reads_real_repo(self):
        exempt = matrix.source_exemptions()
        self.assertIn("declarable/noop", exempt)
        self.assertIn("declarable/split_string", exempt)
        self.assertIn("declarable/compat_string_split", exempt)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Stdlib fixture checks for coverage ledger parsing, deltas and registrations."""
import collections
import contextlib
import copy
import io
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coverage_ledger as ledger
import coverage_tables as ct
import delegation_source as source

FIXTURE = """KernelSpec catalog cross-check: 2 issue(s), 2 spec(s) checked
  [DELEGATION_ROW_SAMPLE_UNRESOLVED] oneDNN lonely: sample has no program
  [DELEGATION_ROW_SAMPLE_DECLINED] oneDNN add: sample rejects geometry
COVERAGE_BUILD add add CANONICAL BINARY_ELEMENTWISE 2 1 READY
COVERAGE_BUILD lonely lonely LEGACY REDUCE 1 0 NEEDS_BUILDER missing recipe
COVERAGE_BUILD_SCALAR add 0 alpha 0 1 true false
COVERAGE_BUILD_IARG add 0 axis 0 1
COVERAGE_BUILD_LITERAL_INT add 0 1 10 1 1 1 0
COVERAGE_BUILD_INDEXMOVEMENT add GATHER REPLACE 1 0 -1 -1 0 1
COVERAGE_BUILD_ALIGNMENT add 0 ELEMENTWISE
COVERAGE_BUILD_MATMUL add 2 1 0
COVERAGE_BUILD_SAMPLE_TARGS add 1 1.0
COVERAGE_BUILD_SAMPLE_BARGS add 1 0
COVERAGE_BUILD_SAMPLE_SHAPE add 0 2 2 3
COVERAGE_BUILD_SAMPLE_STRING add 0 string with spaces
COVERAGE_BUILD_SAMPLE_CONSTANT add 1
COVERAGE_BUILD_SCALAR_BOUND add 0 2 1
COVERAGE_BUILD_SAMPLE_DTYPE add F32 0 F32
COVERAGE_BUILD_SAMPLE_EDGES add F32 0 0 3 0x1p+0 NaN -Infinity
COVERAGE_EXPECTED add F32
COVERAGE_EXPECTED add F64
COVERAGE_EXPECTED lonely F32
COVERAGE_BASE_NOT_A_CELL ggml_dequantize F8 argument 'outputDtype' cannot name F8
COVERAGE cpu add F32 CENTRAL_TYPED_ADMISSION
COVERAGE_CALL_FORM cpu add F32 broadcast 1=2 0=1
COVERAGE_CALL_FORM_DARGS cpu add F32 F16
COVERAGE_EXTENT_SAMPLE_SHAPE add@alt0 0 1 6
COVERAGE_EXTENT_SAMPLE_ARITY add@alt0 1
COVERAGE_EXTENT_SAMPLE_TARGS add@alt0 1 0.5
COVERAGE_EXTENT_SAMPLE_LITERAL_INT add@alt0 0 1 I64 0 1 2
COVERAGE_EXTENT_CELL cpu add@alt0 F32 CENTRAL_TYPED_ADMISSION
COVERAGE_EXTENT_CALL_FORM cpu add@alt0 F32 broadcast 1=2
COVERAGE_EXTENT_CALL_FORM_DARGS cpu add@alt0 F32 F16 I64
COVERAGE_CHECKABLE_EXTENT_CELL acl add@alt0 F64 DECLINE TYPE:DOUBLE checkable extent decline
COVERAGE cpu add F64 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE gpu add F32 DEVICE_BUILD_UNVERIFIED DEVICE absent device build
COVERAGE cpu lonely F32 DECLINE TEMPLATE:REDUCE no lowering
COVERAGE_CELL_REASON cpu lonely F32 checkpoint=STAGE_PLAN routeCause=PROGRAM_TEMPLATE family=- no lowering
COVERAGE hexagon add F32 CENTRAL_TYPED_ADMISSION
COVERAGE levelzero add F32 DECLINE LANE:levelzero no levelzero kernel producer exists yet (admission borrows its source lane's compiler-independent tables, but emission is not wired until a real producer registers)
COVERAGE_PRODUCTION cpu add F32 1 production eligible
COVERAGE_OBSERVED cpu native-add F32 add 1 1 1 1 F32,F32 F32 F32 binary-artifact
COVERAGE_NATIVE native-add DECLARABLE add REGISTERED UNASSESSED F32 add
COVERAGE_NATIVE native-lonely LEGACY lonely REGISTERED UNASSESSED F32 -
COVERAGE_NATIVE native-empty DECLARABLE empty REGISTERED UNASSESSED F32
COVERAGE_DENOMINATOR 2 1 3
COVERAGE_NATIVE_LANE cpu native-add F32 1 1 1 1 CENTRAL_TYPED_ADMISSION - eligible
COVERAGE_NATIVE_OBSERVED cpu native-add F32 1 1 1 1
COVERAGE_SUMMARY cpu 3 1
COVERAGE_ADMISSION_SUMMARY cpu 3 1
COVERAGE_LANE_TOTALS cpu 3 2 1 1 2
COVERAGE_LANE_KIND cpu DELEGATION
COVERAGE_LANE_ROUTES cpu DELEGATION translated=1 mapped_translate=2 delegated=3 native=4 declined=5
COVERAGE_DELEGATION_EAGER oneDNN 6 add HAND_WRITTEN
COVERAGE_DELEGATION_EAGER_ROUTES oneDNN derived=0 hand_written=1
COVERAGE_DELEGATION_EAGER_DTYPE oneDNN 6 add F32
COVERAGE_DELEGATION_DECLINE oneDNN 6 add count=2 shape too small
COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE oneDNN 6 add F64 TYPE:FLOAT fixture dtype decline
COVERAGE_DELEGATION_FMA_POLICY oneDNN add SEPARATE
COVERAGE_DELEGATION_SUBNORMAL_FLUSH oneDNN add
COVERAGE_DELEGATION_ULP add oneDNN 2
COVERAGE_DELEGATION_FOLD_ROUNDINGS oneDNN add 2
COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR oneDNN add ONEDNN_ELTWISE
COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED lonely REDUCE oneDNN,acl sample has no program
COVERAGE_ROW cpu add IMPLEMENTED compiled=1 nativeRegion=0 dtypes=2
COVERAGE_ROW_TOTAL cpu rows=2 implemented=1 nativeRegion=0 deviceUnverified=0 nativeDeferred=0 native=1
COVERAGE_ONE_VALUE_WHOLE cpu cells=2 probed=1 refused=0 unbuilt=0 dropped=1 extentCells=0 extentProbed=0 extentRefused=0 extentUnbuilt=0 extentDropped=0
COVERAGE_CHECKABLE_LANE acl DELEGATION profiles=2
COVERAGE_CHECKABLE_CELL acl add F32 CENTRAL_TYPED_ADMISSION
COVERAGE_CHECKABLE_CELL acl add F64 DECLINE TYPE:DOUBLE checkable decline with spaces
COVERAGE_CELL_MAPPING acl add F64 MAPPED
COVERAGE_CHECKABLE_LANE_ERROR nnapi the projection walk threw with spaces
COVERAGE_TABLE_LANES cpu,gpu
COVERAGE_LANES cpu,gpu
COVERAGE_LANE_PROFILES cpu device0 device1
COVERAGE_LANE_NATIVE_REGIONS cpu native-region
COVERAGE_LANE_KIND_AUDIT cpu example audit detail
COVERAGE_LANE_EXPORT_REGISTRATION hexagon OK
COVERAGE_LANE_EXPORT_REGISTRATION levelzero OK
COVERAGE_LANE_EXPORT_REGISTRATION glow lane glow registered no compiler-independent KernelLane metadata
COVERAGE_EVIDENCE CENTRAL_TYPED_ADMISSION NOT_BUILT NOT_EXECUTED
COVERAGE_PROFILE cpu device0 add F32 CENTRAL_TYPED_ADMISSION
COVERAGE_TENSOR_OP cpu CONTRACT TRANSLATED F32 F16 BF16 F64 I8
COVERAGE_DECODE_CRITICAL add evidence=MEASURED paths=DECODE,MTP because=op-timing export with spaces
COVERAGE_DECODE_CRITICAL_SET members=3 rows=1 noRow=1 alias=1 measured=1 derived=1 conditional=1 problems=1
COVERAGE_DECODE_CRITICAL_NO_ROW kv_cache_quantize reason=NO_KERNELSPEC_ROW declarable=yes evidence=CONDITIONAL paths=DECODE because=only with the QUANTIZED KV strategy with spaces
COVERAGE_DECODE_CRITICAL_ALIAS lonely rowName=add
COVERAGE_DECODE_CRITICAL_LANE cpu F32 cells=1 admitted=1 supplied=0 native=0 deferred=0 unverified=0
COVERAGE_DECODE_CRITICAL_LANE_TOTAL cpu members=3 implemented=1 nativeRegion=0 deviceUnverified=0 nativeDeferred=0 native=0 unswept=0 noRow=1 alias=1
COVERAGE_DECODE_CRITICAL_END members=3 rows=1 noRow=1 alias=1
COVERAGE_ERROR independent coverage error
REFERENCE_ERROR independent reference error
"""

# Every verdict a lane gives a cell, with rows that mix them: cpu admits `central` (CENTRAL_TYPED_ADMISSION), `emitted`
# (EMIT, its original spelling) and the F64 cell of `mixed`; it hands `supplied`, `deferred` and the F32 cell of
# `mixed` to native code and declines `declined`. gpu hands `supplied` to native code.
HANDOFF_REPORT = """COVERAGE cpu central F32 CENTRAL_TYPED_ADMISSION
COVERAGE cpu emitted F32 EMIT
COVERAGE cpu supplied F32 SUPPLY NATIVE_SLOT:supplied the native op runs as a native region
COVERAGE cpu deferred F32 NATIVE_DEFERRED NATIVE_DEFERRED:deferred a plan mechanism runs the row
COVERAGE cpu mixed F32 SUPPLY NATIVE_SLOT:mixed the native op runs as a native region
COVERAGE cpu mixed F64 CENTRAL_TYPED_ADMISSION
COVERAGE cpu declined F32 DECLINE TYPE:FLOAT unsupported dtype
COVERAGE gpu supplied F32 SUPPLY NATIVE_SLOT:supplied the native op runs as a native region
"""

# What git_info answers for a source tree that holds still: the same diff hash before and after a scan.
STILL_TREE = {"sha": "a" * 40, "dirty": False, "dirty_files": 0, "status_sha256": "c" * 64, "status_hash": "c" * 12,
              "source_roots": ["libnd4j/include"], "source_diff_sha256": "a" * 64, "source_diff_hash": "a" * 12}


def entry(text=FIXTURE):
    return {"kind": "catalog", "backend": "nd4j-native", "tag": "fixture", "timestamp": "fixture-time",
            **ledger.parse_catalog_report(text)}


class CoverageLedgerTest(unittest.TestCase):
    @staticmethod
    def call(function, arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = function(arguments)
        return result, output.getvalue()

    def test_every_line_kind_roundtrips(self):
        e = entry()
        self.assertEqual(set(ct.FORMATS), set(ct.unpack_tables(e["coverage_tables"])["records"]) - {"CELL"})
        self.assertEqual(ct.records(e, "BUILD_SAMPLE_STRING")[0], ["add", "0", "string with spaces"])
        self.assertEqual(ct.records(e, "BASE_NOT_A_CELL")[0],
                         ["ggml_dequantize", "F8", "argument 'outputDtype' cannot name F8"])
        self.assertEqual(ct.records(e, "NATIVE")[-1][-1], "-")
        # CALL_FORM's iArg assignments are a variable-length tail kept as one field.
        self.assertEqual(ct.records(e, "CALL_FORM")[0], ["cpu", "add", "F32", "broadcast", "1=2 0=1"])
        # A call form's DArg codes are a variable-length tail kept as one field (ADR-0141 2026-11-27).
        self.assertEqual(ct.records(e, "CALL_FORM_DARGS")[0], ["cpu", "add", "F32", "F16"])
        self.assertEqual(ct.records(e, "EXTENT_CALL_FORM_DARGS")[0], ["cpu", "add@alt0", "F32", "F16 I64"])
        # A CHECKABLE_CELL is spelled as a COVERAGE cell: an admitted one carries no cause, and a decline's
        # free-text reason stays one field.
        checkable = {tuple(record[:3]): record for record in ct.records(e, "CHECKABLE_CELL")}
        self.assertEqual(checkable[("acl", "add", "F32")], ["acl", "add", "F32", "CENTRAL_TYPED_ADMISSION", "", ""])
        self.assertEqual(checkable[("acl", "add", "F64")],
                         ["acl", "add", "F64", "DECLINE", "TYPE:DOUBLE", "checkable decline with spaces"])
        # The decode-critical set's marker and NO_ROW lines keep their free-text evidence as one last field; the
        # summary lines are fixed-width key=value records.
        self.assertEqual(ct.records(e, "DECODE_CRITICAL")[0],
                         ["add", "evidence=MEASURED", "paths=DECODE,MTP", "because=op-timing export with spaces"])
        self.assertEqual(ct.records(e, "DECODE_CRITICAL_NO_ROW")[0],
                         ["kv_cache_quantize", "reason=NO_KERNELSPEC_ROW", "declarable=yes",
                          "evidence=CONDITIONAL", "paths=DECODE",
                          "because=only with the QUANTIZED KV strategy with spaces"])
        self.assertEqual(ct.records(e, "DECODE_CRITICAL_LANE")[0],
                         ["cpu", "F32", "cells=1", "admitted=1", "supplied=0", "native=0", "deferred=0",
                          "unverified=0"])
        self.assertEqual(len(ct.records(e, "DECODE_CRITICAL_LANE_TOTAL")[0]), 10)
        self.assertEqual(len(ct.records(e, "ONE_VALUE_WHOLE")[0]), 11)
        # A row's declared operand edges: <count> values follow the fixed columns, so the record has no fixed width.
        self.assertEqual(ct.records(e, "BUILD_SAMPLE_EDGES")[0],
                         ["add", "F32", "0", "0", "3", "0x1p+0", "NaN", "-Infinity"])
        self.assertEqual(ct.records(e, "DELEGATION_FOLD_ROUNDINGS")[0], ["oneDNN", "add", "2"])
        # A cell's typed reason keeps its free-text detail as one last field.
        self.assertEqual(ct.records(e, "CELL_REASON")[0],
                         ["cpu", "lonely", "F32", "checkpoint=STAGE_PLAN", "routeCause=PROGRAM_TEMPLATE", "family=-",
                          "no lowering"])
        self.assertEqual(e["catalog"]["issue_count"], 2)
        self.assertEqual(e["no_lane_rows"], ["lonely"])
        self.assertEqual(ct.row_view(e)["add"]["observed"][("cpu", "F32")],
                         {"generated", "compiled", "executed", "cached", "emitted"})
        self.assertIn("shape too small", "\n".join(ct.delegation_markdown(e)))
        self.assertIn("DELEGATION_ROW_SAMPLE_DECLINED", "\n".join(ct.delegation_markdown(e)))
        self.assertIn("NO_LANE", "\n".join(ct.rows_markdown(e)))
        self.assertEqual(e["errors"]["coverage_error"], ["independent coverage error"])
        self.assertEqual(ct.parse_tables(FIXTURE + FIXTURE), e["coverage_tables"])

    def test_export_lane_registration_and_declining_lane(self):
        # Real producer shape (KernelLaneCoverage.cpp's new ensureArtifactExportLanesRegistered
        # call, ArtifactIdentity.h): one COVERAGE_LANE_EXPORT_REGISTRATION <engine> <OK|rejection>
        # line per registered export lane, independent of whether that lane's own rows admit or
        # decline. hexagon registers successfully and (unlike levelzero) borrows a real emitter,
        # so its row is admitted; levelzero registers successfully too but every row still
        # declines (reRegisterLaneTablesAsDeclining) -- registration success and row admission
        # are different facts and must never be conflated. "glow" is a synthetic lane (no such
        # engine exists in this codebase) exercising the OTHER case: the registrar itself
        # reporting a rejection, in the exact wording reRegisterLaneTablesAs uses when its source
        # lane never registered (LaneReRegistration.cpp).
        e = entry()
        registrations = {row[0]: row[1] for row in ct.records(e, "LANE_EXPORT_REGISTRATION")}
        self.assertEqual("OK", registrations["hexagon"])
        self.assertEqual("OK", registrations["levelzero"])
        self.assertEqual("lane glow registered no compiler-independent KernelLane metadata",
                         registrations["glow"])
        cells = ct.records(e, "CELL")
        hexagon_add = next(c for c in cells if c[:3] == ["hexagon", "add", "F32"])
        self.assertEqual("CENTRAL_TYPED_ADMISSION", hexagon_add[3])
        levelzero_add = next(c for c in cells if c[:3] == ["levelzero", "add", "F32"])
        self.assertEqual("DECLINE", levelzero_add[3])
        self.assertTrue(levelzero_add[5].startswith("no levelzero kernel producer exists yet"))
        hexagon_lane, levelzero_lane = e["lanes"]["hexagon"], e["lanes"]["levelzero"]
        self.assertEqual(1, hexagon_lane["cells_admit"])
        self.assertEqual(0, hexagon_lane["cells_decline"])
        self.assertEqual(0, levelzero_lane["cells_admit"])
        self.assertEqual(1, levelzero_lane["cells_decline"])

    def test_device_build_unverified_is_explicit_not_admit_not_decline(self):
        # The real producer line (KernelLaneCoverage.cpp, PROBE_INVALID:SAMPLE) must parse
        # through the canonical grammar, keep its own bucket, and never touch the admit or
        # decline counts or rows_any/rows_none.
        e = entry(FIXTURE +
                  "COVERAGE_EXPECTED listdiff F32\n"
                  "COVERAGE cpu listdiff F32 DEVICE_BUILD_UNVERIFIED DEVICE_BUILD_UNVERIFIED:listdiff "
                  "PROBE_INVALID:SAMPLE listdiff: every output of the sample instance is empty, "
                  "which proves no emission\n")
        cells = ct.records(e, "CELL")
        unverified = [c for c in cells if c[3] == "DEVICE_BUILD_UNVERIFIED"]
        self.assertEqual(2, len(unverified))
        self.assertEqual({("gpu", "add", "F32"), ("cpu", "listdiff", "F32")},
                         {(c[0], c[1], c[2]) for c in unverified})
        listdiff = next(c for c in unverified if c[:3] == ["cpu", "listdiff", "F32"])
        self.assertEqual("DEVICE_BUILD_UNVERIFIED:listdiff", listdiff[4])
        self.assertTrue(listdiff[5].startswith("PROBE_INVALID:SAMPLE listdiff:"))
        lane = e["lanes"]["cpu"]
        self.assertEqual(1, lane["cells_unverified"])
        self.assertEqual(1, lane["cells_admit"])
        self.assertEqual(2, lane["cells_decline"])
        self.assertEqual(2, lane["rows_none"]) # lonely declines; listdiff is unverified, neither is admitted.
        self.assertNotIn("listdiff", lane["rows_any_names"])
        gpu = e["lanes"]["gpu"]
        self.assertEqual(1, gpu["cells_unverified"])
        self.assertEqual(0, gpu["cells_admit"])
        self.assertEqual(0, gpu["cells_decline"])
        self.assertEqual(1, gpu["rows_none"])
        # rows view admits listdiff on no lane and carries the unverified cell verdict verbatim.
        table = ct.rows_markdown(e)
        self.assertIn("native identities without row", "\n".join(table))
        # The row identity and its lane verdict are separate columns; preserve both and the cause.
        row_line = next(line for line in table if line.startswith("| listdiff |"))
        self.assertIn("cpu F32: DEVICE_BUILD_UNVERIFIED", row_line)
        self.assertIn("DEVICE_BUILD_UNVERIFIED:listdiff PROBE_INVALID:SAMPLE", row_line)

    def test_supply_and_native_deferred_cells_are_never_admitted_in_the_lane_tallies(self):
        e = entry(HANDOFF_REPORT)
        buckets = ("cells_admit", "cells_supply", "cells_native_deferred", "cells_decline", "cells_unverified")
        cpu, gpu = e["lanes"]["cpu"], e["lanes"]["gpu"]
        # Admitted is CENTRAL_TYPED_ADMISSION and EMIT alone. A SUPPLY or NATIVE_DEFERRED cell has a bucket of its
        # own, so the buckets still sum to the lane's cells and nothing leaves the denominator.
        self.assertEqual((3, 2, 1, 1, 0), tuple(cpu[key] for key in buckets))
        self.assertEqual(7, sum(cpu[key] for key in buckets))
        self.assertEqual((0, 1, 0, 0, 0), tuple(gpu[key] for key in buckets))
        # Only an admitted cell makes a row admitted on its lane: a row whose cells are all native hand-offs is not.
        self.assertEqual(["central", "emitted", "mixed"], cpu["rows_any_names"])
        self.assertEqual((3, 3), (cpu["rows_any"], cpu["rows_none"]))
        self.assertEqual((0, 1), (gpu["rows_any"], gpu["rows_none"]))
        self.assertEqual(["declined", "deferred", "supplied"], e["no_lane_rows"])
        # A hand-off is not a decline: only the declined cell's cause is tallied.
        self.assertEqual({"TYPE:FLOAT": 1}, cpu["decline_causes"])
        view = ct.row_view(e)
        self.assertEqual({("cpu", "F32")}, ct.admitted(view["emitted"]))
        self.assertEqual({("cpu", "F64")}, ct.admitted(view["mixed"]))
        self.assertEqual(set(), ct.admitted(view["supplied"]))
        self.assertEqual(set(), ct.admitted(view["deferred"]))
        table = ct.rows_markdown(e)
        self.assertIn("| no-lane rows | 3 |", table)
        self.assertIn("| lane cpu | 3 |", table)
        self.assertIn("| lane gpu | 0 |", table)
        flagged = {line.split(" | ")[0].lstrip("| ") for line in table if "NO_LANE" in line}
        self.assertEqual({"declined", "deferred", "supplied"}, flagged)
        rendered = self.render_catalog(e)
        self.assertIn("| cpu | 3 | 3 | 3 | 2 | 1 | 1 | 0 | TYPE:FLOAT(1) |", rendered)
        self.assertIn("| gpu | 0 | 1 | 0 | 1 | 0 | 0 | 0 |  |", rendered)
        self.assertIn("Rows admitted on no lane: 3", rendered)
        self.assertIn("never admitted and has its own column", rendered)
        self.assertIn("no_lane_rows=3", ledger.describe_catalog(e))

    def test_an_entry_tallied_under_the_older_definition_reads_like_a_new_one(self):
        new = entry(HANDOFF_REPORT)
        old = copy.deepcopy(new)
        # Recorder version 3 counted a SUPPLY or NATIVE_DEFERRED cell as admitted and kept no tally of either.
        old["recorder_version"] = "3"
        old["lanes"] = {
            "cpu": {"rows_any": 5, "rows_any_names": ["central", "deferred", "emitted", "mixed", "supplied"],
                    "rows_none": 1, "cells_admit": 6, "cells_decline": 1, "cells_unverified": 0,
                    "decline_causes": {"TYPE:FLOAT": 1}},
            "gpu": {"rows_any": 1, "rows_any_names": ["supplied"], "rows_none": 0, "cells_admit": 1,
                    "cells_decline": 0, "cells_unverified": 0, "decline_causes": {}}}
        old["no_lane_rows"] = ["declined"]
        self.assertEqual(6, old["lanes"]["cpu"]["cells_admit"])
        self.assertEqual(3, ledger.catalog_lane_view(old)[0]["cpu"]["cells_admit"])
        self.assertEqual(ledger.catalog_lane_view(new), ledger.catalog_lane_view(old))
        self.assertEqual(ledger.catalog_admission_view(new), ledger.catalog_admission_view(old))
        self.assertIn("no_lane_rows=3", ledger.describe_catalog(old))
        # No lane gained or lost a row between the two: the stored tallies are not what the delta compares.
        delta = "\n".join(ledger.catalog_delta_section(new, old))
        for claim in ("rows gained", "rows lost", "no-lane rows"):
            self.assertNotIn(claim, delta)
        # The view of the old entry has the new columns, taken from its cells, not from what it stored.
        self.assertIn("| cpu | 3 | 3 | 3 | 2 | 1 | 1 | 0 | TYPE:FLOAT(1) |", self.render_catalog(old))
        # A real change is still reported against it: `supplied` becomes a lane's own admission on cpu.
        flipped = entry(HANDOFF_REPORT.replace(
            "COVERAGE cpu supplied F32 SUPPLY NATIVE_SLOT:supplied the native op runs as a native region\n",
            "COVERAGE cpu supplied F32 CENTRAL_TYPED_ADMISSION\n"))
        for previous in (old, new):
            delta = "\n".join(ledger.catalog_delta_section(flipped, previous))
            self.assertIn("- cpu rows gained (1): supplied", delta)
            self.assertIn("- no-lane rows removed (1): supplied", delta)

    def test_an_entry_without_a_cell_table_shows_the_tallies_it_stored_and_not_the_ones_it_never_had(self):
        legacy = entry(HANDOFF_REPORT)
        legacy["coverage_tables"] = {"strings": [], "records": {}}
        legacy["lanes"] = {"cpu": {"rows_any": 1, "rows_any_names": ["central"], "rows_none": 0, "cells_admit": 2,
                                   "cells_decline": 0, "decline_causes": {}}}
        legacy["no_lane_rows"] = ["orphan"]
        self.assertEqual((legacy["lanes"], legacy["no_lane_rows"]), ledger.catalog_lane_view(legacy))
        self.assertEqual(({"cpu": {"central"}}, {"orphan"}), ledger.catalog_admission_view(legacy))
        # A tally the entry never stored is unknown, not zero.
        self.assertIn("| cpu | 1 | 0 | 2 | n/a | n/a | 0 | n/a |  |", self.render_catalog(legacy))

    def render_catalog(self, catalog_entry):
        stamped = {**catalog_entry, "git": {"sha": "0" * 40, "dirty_files": 0}, "artifact": None}
        with tempfile.TemporaryDirectory(prefix="ledger-catalog-view-") as out:
            ledger.render_catalog_markdown(Path(out), "nd4j-native", stamped, None)
            return (Path(out) / "latest-nd4j-native.md").read_text()

    def test_summary_cli_reports_unverified_bucket_and_json_denominator(self):
        import coverage_summary as summary
        import tempfile
        with tempfile.TemporaryDirectory(prefix="ledger-unverified-") as tmp:
            log = Path(tmp) / "catalog-report.txt"
            log.write_text(
                "COVERAGE cpu add F32 CENTRAL_TYPED_ADMISSION\n"
                "COVERAGE cpu add F64 DECLINE TYPE:FLOAT unsupported dtype\n"
                "COVERAGE cpu listdiff F32 DEVICE_BUILD_UNVERIFIED DEVICE_BUILD_UNVERIFIED:listdiff "
                "PROBE_INVALID:SAMPLE listdiff: every output of the sample instance is empty, which proves no emission\n"
                "COVERAGE cpu emitted F32 EMIT\n"
                "COVERAGE cpu supplied F32 SUPPLY\n"
                "COVERAGE cpu delegated F32 NATIVE_DEFERRED delegated region\n")
            rc, out = self.call(summary.main, [str(log)])
            self.assertEqual(0, rc, out)
            self.assertIn("UNVERIFIED", out)
            self.assertIn("DEVICE_BUILD_UNVERIFIED:listdiff(1)", out)
            rc, js = self.call(summary.main, [str(log), "--json"])
            self.assertEqual(0, rc, js)
            payload = json.loads(js)
            lane = next(l for l in payload["lanes"] if l["lane"] == "cpu")
            self.assertEqual(1, lane["admit"])
            self.assertEqual(1, lane["decline"])
            self.assertEqual(1, lane["unverified"])
            self.assertEqual(1, lane["emit"])
            self.assertEqual(1, lane["supply"])
            self.assertEqual(1, lane["natdef"])
            # Admitted is the one shared set (CENTRAL_TYPED_ADMISSION and its original spelling EMIT); a SUPPLY or
            # NATIVE_DEFERRED cell is a hand-off to native code and never admitted.
            self.assertEqual(2, lane["admitted"])
            self.assertEqual(lane["admit"] + lane["emit"], lane["admitted"])
            self.assertIn("admitted = ADMIT + EMIT", self.call(summary.main, [str(log)])[1])
            self.assertEqual(6, lane["total"])
            self.assertEqual(lane["total"], sum(lane[key] for key in
                             ("admit", "emit", "supply", "natdef", "unverified", "decline")))
            # Unknown verdicts still fail closed: the CLI must not accept them.
            bad = Path(tmp) / "bad.txt"
            bad.write_text("COVERAGE cpu add F32 TELEPORTED\n")
            self.assertNotEqual(0, self.call(summary.main, [str(bad)])[0])
            # --expect-lane failure mode preserved.
            self.assertNotEqual(0, self.call(summary.main, [str(log), "--expect-lane", "vulkan"])[0])

    def test_catalog_rows_without_cells(self):
        e = entry("COVERAGE_BUILD row op CANONICAL REDUCE 1 0 READY\n")
        self.assertEqual(e["no_lane_rows"], ["row"])
        self.assertIn("NO_LANE", "\n".join(ct.rows_markdown(e)))

    def test_row_and_delegation_deltas(self):
        before = entry()
        changed = FIXTURE.replace("HAND_WRITTEN", "DERIVED").replace("unsupported dtype", "unsupported dtype")
        changed = changed.replace("COVERAGE cpu add F64 DECLINE TYPE:FLOAT unsupported dtype",
                                  "COVERAGE cpu add F64 CENTRAL_TYPED_ADMISSION")
        changed = changed.replace("F32 -\n", "F32 lonely\n")
        changed += "COVERAGE_DELEGATION_DECLINE oneDNN 6 lonely count=1 new reason\n"
        changed += "COVERAGE_BUILD extra extra CANONICAL MAP 1 0 READY\n"
        changed = changed.replace("COVERAGE_BUILD lonely lonely LEGACY REDUCE 1 0 NEEDS_BUILDER missing recipe\n", "")
        after = entry(changed)
        delta = "\n".join(ct.row_delta(after, before))
        self.assertIn("rows gained (1): extra", delta)
        self.assertIn("add dtype cells gained (1): cpu/F64", delta)
        self.assertIn("native identities row-covered gained (1): native-lonely", delta)
        delegation = "\n".join(ct.delegation_delta(after, before))
        self.assertIn("hand-written→derived conversions (1): oneDNN/6/add", delegation)
        self.assertIn("new reason", delegation)

    def test_macro_parser_and_source_scan(self):
        with tempfile.TemporaryDirectory(prefix="ledger-source-") as root:
            repo = Path(root)
            directory = repo / "libnd4j/include/ops/declarable/platform/vendor"
            directory.mkdir(parents=True)
            (repo / "libnd4j/include/graph").mkdir(parents=True)
            (directory / "helpers.cpp").write_text('''
// PLATFORM_IMPL(fake, ENGINE_X)
#define HELPER(op) PLATFORM_IMPL(op, ENGINE_X) { fn(1, nested(2, 3)); } \\
 PLATFORM_CHECK(op, ENGINE_X) { return true; }
HELPER(add)
const char* ignored = "PLATFORM_IMPL(fake2, ENGINE_X)";
const bool registered = registerDelegationBackendProvider("oneDNN", ENGINE_X, &device, &rows);
auto rows() { return delegate(mapping("api", nested(1, 2)), primitive()); }
''')
            result = source.scan_source(repo, entry())
            vendor = result["platforms"]["vendor"]
            self.assertEqual(list(vendor["helpers"]), ["add@ENGINE_X"])
            self.assertEqual(vendor["helpers"]["add@ENGINE_X"]["rows"], ["add"])
            self.assertEqual(vendor["derived_rows"], ct.records(entry(), "DELEGATION_EAGER"))
            self.assertEqual(vendor["candidate_rows"], ["add", "lonely"])
            self.assertEqual(len(vendor["providers"]), 1)
            self.assertEqual(len(vendor["mappings"]), 1)
            self.assertEqual(len(vendor["helpers"]["add@ENGINE_X"]["macros"]), 2)
            previous = {"tag": "before", **copy.deepcopy(result)}
            current = {"tag": "after", **result}
            current["platforms"]["vendor"]["helpers"].clear()
            self.assertIn("helpers lost (1)", "\n".join(source.source_delta(current, previous)))

    def test_unavailable_catalog_is_unknown_not_no_row(self):
        # No catalog entry for the backend: row membership is UNKNOWN (em dash),
        # never NO_ROW and never a zero; the scan itself stays meaningful.
        with tempfile.TemporaryDirectory(prefix="ledger-unknown-") as root:
            repo = Path(root)
            directory = repo / "libnd4j/include/ops/declarable/platform/vendor"
            directory.mkdir(parents=True)
            (repo / "libnd4j/include/graph").mkdir(parents=True)
            (directory / "helpers.cpp").write_text(
                'PLATFORM_IMPL(add, ENGINE_X) {}\n'
                'const bool registered = registerDelegationBackendProvider("oneDNN", ENGINE_X, &d, &r);\n')
            result = source.scan_source(repo, None)
            vendor = result["platforms"]["vendor"]
            self.assertFalse(vendor["catalog_available"])
            self.assertEqual(result["catalog_state"], source.UNKNOWN)
            self.assertIsNone(result["catalog_rows"])
            self.assertEqual(vendor["helpers"]["add@ENGINE_X"]["rows"], [])
            self.assertEqual(vendor["derived_rows"], [])
            self.assertEqual(vendor["candidate_rows"], [])
            self.assertEqual(len(vendor["providers"]), 1)
            rendered = "\n".join(source.source_markdown({"tag": "t", "timestamp": "x", **result}))
            self.assertIn(source.catalog_summary({"tag": "t", "timestamp": "x", **result}), rendered)
            self.assertIn("Catalog: UNKNOWN", rendered)
            self.assertNotIn("NO_ROW", rendered)
            self.assertIn("| vendor | 1 | 1 | — | 1 | 0 | — |", rendered)
            self.assertIn("| add | ENGINE_X | HAND_WRITTEN | — |", rendered)
            # A second unknown census is not evidence of stability: no row deltas.
            delta = "\n".join(source.source_delta({"tag": "t2", **result}, {"tag": "t1", **result}))
            self.assertIn("No change.", delta)
            self.assertNotIn("row-covered helpers", delta)
            self.assertNotIn("derived rows", delta)

    def test_provided_catalog_zero_rows_is_no_row_and_empty_provided_catalog_is_valid(self):
        # A provided catalog entry (tag present) with zero rows yields a true NO_ROW
        # for every helper: searched and absent, distinct from unavailable.
        with tempfile.TemporaryDirectory(prefix="ledger-norow-") as root:
            repo = Path(root)
            directory = repo / "libnd4j/include/ops/declarable/platform/vendor"
            directory.mkdir(parents=True)
            (repo / "libnd4j/include/graph").mkdir(parents=True)
            (directory / "helpers.cpp").write_text('PLATFORM_IMPL(add, ENGINE_X) {}\n')
            empty_provided = {"kind": "catalog", "backend": "nd4j-native", "tag": "adhoc",
                              "timestamp": "t", "coverage_tables": {"codec": "zlib-base85-json-v1",
                              "data": ct.parse_tables("")["data"]}}
            result = source.scan_source(repo, empty_provided)
            vendor = result["platforms"]["vendor"]
            self.assertTrue(vendor["catalog_available"])
            self.assertEqual(result["catalog_state"], "AVAILABLE")
            self.assertEqual(result["catalog_rows"], 0)
            self.assertEqual(vendor["helpers"]["add@ENGINE_X"]["rows"], [])
            rendered = "\n".join(source.source_markdown({"tag": "t", "timestamp": "x", **result}))
            self.assertIn("Catalog: `adhoc` (nd4j-native), 0 rows.", rendered)
            self.assertIn("| add | ENGINE_X | HAND_WRITTEN | NO_ROW |", rendered)
            self.assertEqual(source.catalog_available(empty_provided), True)
            self.assertEqual(source.catalog_available(None), False)
            self.assertEqual(source.catalog_available({}), False)

    def test_catalog_match_and_unmatch_rows_cross_reference(self):
        # Provided catalog with rows: matched ops bind their rows; unmatched ops are
        # a proven NO_ROW against the same searched catalog, and deltas between two
        # AVAILABLE censuses still report row membership changes.
        with tempfile.TemporaryDirectory(prefix="ledger-match-") as root:
            repo = Path(root)
            directory = repo / "libnd4j/include/ops/declarable/platform/vendor"
            directory.mkdir(parents=True)
            (repo / "libnd4j/include/graph").mkdir(parents=True)
            (directory / "helpers.cpp").write_text(
                'PLATFORM_IMPL(add, ENGINE_X) {}\nPLATFORM_IMPL(orphan, ENGINE_X) {}\n')
            result = source.scan_source(repo, entry())
            vendor = result["platforms"]["vendor"]
            self.assertTrue(vendor["catalog_available"])
            self.assertEqual(vendor["helpers"]["add@ENGINE_X"]["rows"], ["add"])
            self.assertEqual(vendor["helpers"]["orphan@ENGINE_X"]["rows"], [])
            first = {"tag": "t1", "timestamp": "x", **copy.deepcopy(result)}
            rendered = "\n".join(source.source_markdown(first))
            self.assertIn("| add | ENGINE_X | HAND_WRITTEN | add |", rendered)
            self.assertIn("| orphan | ENGINE_X | HAND_WRITTEN | NO_ROW |", rendered)
            self.assertIn("| vendor | 2 | 2 | 1 | 0 | 0 | 0 |", rendered)
            # AVAILABLE -> AVAILABLE: helper loss with its row membership is claimed.
            second = copy.deepcopy(first)
            second["tag"] = "t2"
            del second["platforms"]["vendor"]["helpers"]["add@ENGINE_X"]
            delta = "\n".join(source.source_delta(second, first))
            self.assertIn("helpers lost (1)", delta)
            self.assertIn("row-covered helpers lost (1): add@ENGINE_X/add", delta)

    def test_legacy_entry_without_catalog_infers_unknown(self):
        # Legacy delegation-src entries have no catalog_state: a missing catalog_tag
        # infers UNKNOWN (never a silent 100%/0% or a false zero), while a present
        # tag keeps rendering the examined catalog identity.
        legacy_unknown = {"tag": "legacy-census", "timestamp": "2026-01-01T00:00:00Z",
            "platforms": {"vendor": {"helpers": {"add@ENGINE_X": {
            "op": "add", "engine": "ENGINE_X", "macros": ["PLATFORM_IMPL"], "files": ["f"],
            "rows": []}}, "providers": [], "mappings": [], "derived_rows": [], "candidate_rows": []}},
            "catalog_tag": None, "catalog_backend": "nd4j-native", "catalog_rows": 0, "row_ops": {}}
        self.assertFalse(source.entry_catalog_available(legacy_unknown))
        rendered = "\n".join(source.source_markdown(legacy_unknown))
        self.assertIn("Catalog: UNKNOWN", rendered)
        self.assertIn("| vendor | 1 | 1 | — | 0 | 0 | — |", rendered)
        self.assertIn("| add | ENGINE_X | HAND_WRITTEN | — |", rendered)
        legacy_available = {**legacy_unknown, "catalog_tag": "old", "catalog_rows": 3}
        self.assertTrue(source.entry_catalog_available(legacy_available))
        self.assertIn("Catalog: `old` (nd4j-native), 3 rows.", "\n".join(source.source_markdown(legacy_available)))

    def test_cpp_lexical_boundaries(self):
        text = 'const char* s = R"tag(PLATFORM_IMPL(fake, ENGINE_X) "quoted")tag";\n'
        text += '// comment ' + chr(92) + '\nPLATFORM_IMPL(commented, ENGINE_X)\n'
        text += 'PLATFORM_IMPL_F(real, ENGINE_X, helper_name) {}\n'
        words, definitions = source.cpp_source(text)
        self.assertEqual(list(source.expanded_registrations(words, definitions)),
                         [("PLATFORM_IMPL_F", ["real", "ENGINE_X", "helper_name"])])

    def test_compact_tables(self):
        self.assertLess(len(json.dumps(ct.parse_tables(FIXTURE * 5))), len(FIXTURE * 5))
        with self.assertRaises(ValueError):
            ct.parse_tables("COVERAGE_DELEGATION_EAGER broken")
        with self.assertRaises(ValueError):
            ct.parse_tables("COVERAGE_UNKNOWN op data")

    def test_latest_cell_and_empty_fields(self):
        e = entry(FIXTURE + "COVERAGE cpu add F64 CENTRAL_TYPED_ADMISSION\n"
                  "COVERAGE_BUILD_SAMPLE_STRING add 1 \n")
        self.assertEqual(e["conflicting_cells"], 1)
        self.assertIn(("cpu", "F64"), ct.admitted(ct.row_view(e)["add"]))
        self.assertEqual(ct.records(e, "BUILD_SAMPLE_STRING")[-1], ["add", "1", ""])
        with self.assertRaises(ValueError):
            entry("COVERAGE malformed\n")

    def test_the_admitted_set_is_defined_once_and_imported_by_every_reader(self):
        import coverage_matrix
        import coverage_summary
        import rowparity_delta
        # KernelLaneCoverage.cpp counts a cell admitted when it is CENTRAL_TYPED_ADMISSION; EMIT is that outcome under
        # its original name. SUPPLY (NATIVE_SUPPLY as a route), NATIVE_DEFERRED, DECLINE and an unverified device build
        # are never admitted (ADR-0184 section 6).
        self.assertEqual({"CENTRAL_TYPED_ADMISSION", "EMIT"}, set(ct.ADMIT))
        for verdict in ("SUPPLY", "NATIVE_SUPPLY", "NATIVE_DEFERRED", "DECLINE", "DEVICE_BUILD_UNVERIFIED"):
            self.assertNotIn(verdict, ct.ADMIT)
        self.assertIs(rowparity_delta.ADMIT, ct.ADMIT)
        self.assertIs(coverage_matrix.ct, ct)
        self.assertIs(coverage_summary.coverage_tables, ct)
        self.assertIs(ledger.coverage_tables, ct)
        self.assertFalse(hasattr(coverage_summary, "ADMIT_VERDICTS"))
        self.assertFalse(hasattr(ledger, "ADMIT_VERDICTS"))
        tools = Path(ledger.__file__).resolve().parent
        spelled = sorted(path.name for path in tools.glob("*.py") if not path.name.startswith("test_")
                         and re.search(r"^\s*ADMIT\w*\s*=", path.read_text(encoding="utf-8"), re.MULTILINE))
        self.assertEqual(["coverage_tables.py"], spelled, "a second spelling of the admitted set")

    def test_passing_info_summary(self):
        parsed = ledger.parse_tests_log("[INFO] Tests run: 42, Failures: 0, Errors: 0, Skipped: 0, "
                                        "Time elapsed: 40.29 s -- in pkg.ShapeSegment\n")
        self.assertEqual(parsed["classes"]["pkg.ShapeSegment"]["status"], "PASSED")
        self.assertEqual(parsed["classes"]["pkg.ShapeSegment"]["tests"], 42)
        self.assertEqual(parsed["totals"]["passing_classes"], 1)

    def test_failing_cases_and_causes(self):
        parsed = ledger.parse_tests_log("""[ERROR] Tests run: 2, Failures: 1, Errors: 1, Skipped: 0, Time elapsed: 1 s <<< FAILURE! -- in pkg.Bad
[ERROR] pkg.Bad.check(Backend, String)[1] -- Time elapsed: 0.1 s <<< FAILURE!
java.lang.AssertionError: wrong value
    at pkg.Bad.check(Bad.java:10)
Caused by: java.lang.IllegalStateException: kernel failed

[ERROR] pkg.Bad.check(Backend, String)[2] -- Time elapsed: 0.2 s <<< ERROR!
java.lang.RuntimeException: no kernel
""")
        c = parsed["classes"]["pkg.Bad"]
        self.assertEqual(c["status"], "FAILED")
        self.assertEqual(len(c["failing_cases"]), 2)
        detail = c["failing_cases"]["pkg.Bad.check(Backend, String)[1]"]
        self.assertEqual(detail["cause"], "java.lang.AssertionError: wrong value")
        self.assertEqual(len(detail["causes"]), 2)
        self.assertEqual(parsed["totals"]["failing_cases"], 2)

    def test_crashed_fork_exit_signal_last_started_and_delta(self):
        text = """[INFO] Running pkg.ImageResize
o.n.c.t.BaseND4JTest - ImageResize.first
o.n.c.t.BaseND4JTest - ImageResize.last
o.n.c.t.BaseND4JTest - ImageResize.last: 1 ms, threadCount: (1->1)
[ERROR] ExecutionException The forked VM terminated without properly saying goodbye. VM crash or System.exit called?
[ERROR] Process Exit Code: 134
[ERROR] Crashed tests:
[ERROR] pkg.ImageResize
[ERROR] org.apache.maven.surefire.booter.SurefireBooterForkException: fork exited
[ERROR] Process Exit Code: 134
[ERROR] Crashed tests:
[ERROR] pkg.ImageResize
"""
        parsed = ledger.parse_tests_log(text)
        self.assertEqual(len(parsed["classes"]), 1)
        c = parsed["classes"]["pkg.ImageResize"]
        self.assertEqual((c["status"], c["exit_code"], c["signal"]), ("CRASHED", 134, "SIGABRT"))
        self.assertEqual(c["last_test_case"], "ImageResize.last")
        self.assertIsNone(c["tests"])
        self.assertEqual(parsed["totals"]["failing_classes"], 1)
        self.assertEqual(parsed["totals"]["crashed_classes"], 1)
        passed = ledger.parse_tests_log("[INFO] Tests run: 3, Failures: 0, Errors: 0, Skipped: 0, "
                                        "Time elapsed: 1 s -- in pkg.ImageResize")
        before, after = {"tag": "a", "timestamp": "a", **parsed}, {"tag": "b", "timestamp": "b", **passed}
        delta = "\n".join(ledger.tests_delta_section(after, before))
        self.assertIn("CRASHED -> PASSED", delta)
        self.assertIn("newly passing (1): pkg.ImageResize#CRASHED", delta)
        self.assertIn("crashes included): 1 -> 0", delta)

    def test_incomplete_is_not_passing(self):
        parsed = ledger.parse_tests_log("[INFO] Running pkg.Partial\n")
        self.assertEqual(parsed["totals"]["failing_classes"], 1)
        self.assertEqual(parsed["failing_tests"], ["pkg.Partial#INCOMPLETE"])

    def test_shared_fork_crash_records_every_unstarted_class_not_run(self):
        text = """[INFO] Running pkg.A
[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 1 s -- in pkg.A
[INFO] Running pkg.B
[ERROR] ExecutionException The forked VM terminated without properly saying goodbye. VM crash or System.exit called?
[ERROR] Process Exit Code: 134
[ERROR] Crashed tests:
[ERROR] pkg.B
"""
        parsed = ledger.parse_tests_log(text, ["pkg.A", "pkg.B", "pkg.C", "pkg.D"])
        statuses = {name: c["status"] for name, c in parsed["classes"].items()}
        self.assertEqual(statuses, {"pkg.A": "PASSED", "pkg.B": "CRASHED", "pkg.C": "NOT_RUN", "pkg.D": "NOT_RUN"})
        self.assertIn("crashed in pkg.B", parsed["classes"]["pkg.C"]["cause"])
        self.assertEqual(parsed["totals"]["not_run_classes"], 2)
        self.assertEqual(parsed["totals"]["failing_classes"], 3)
        self.assertEqual(parsed["failing_tests"], ["pkg.B#CRASHED", "pkg.C#NOT_RUN", "pkg.D#NOT_RUN"])
        # A fork that ended normally, or a stage that was not a shared fork, invents nothing.
        finished = text.split("[INFO] Running pkg.B")[0]
        self.assertEqual(sorted(ledger.parse_tests_log(finished, ["pkg.A", "pkg.C"])["classes"]), ["pkg.A"])
        self.assertNotIn("pkg.C", ledger.parse_tests_log(text)["classes"])
        self.assertEqual(ledger.parse_tests_log(text)["totals"]["not_run_classes"], 0)
        # A simple name is keyed by the qualified name its one source gives it, as every other class is.
        with tempfile.TemporaryDirectory(prefix="ledger-sources-", dir="/tmp") as root:
            source = Path(root) / "org/example/Unstarted.java"
            source.parent.mkdir(parents=True)
            source.write_text("class Unstarted {}\n")
            resolved = ledger.parse_tests_log(text, ["A", "Unstarted"], source_root=Path(root))
            self.assertEqual(resolved["classes"]["org.example.Unstarted"]["status"], "NOT_RUN")
            self.assertNotIn("A", resolved["classes"])
            with self.assertRaises(ValueError):
                ledger.parse_tests_log(text, ["Absent"], source_root=Path(root))

    def test_empty_record_fails_and_no_append(self):
        with self.assertRaises(ValueError):
            ledger.parse_catalog_report("ordinary output without a coverage report\n")
        with tempfile.TemporaryDirectory(prefix="ledger-fail-", dir="/tmp") as root:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ledger.main(["record", "--backend", "nd4j-native", "--report", root + "/absent",
                                              "--ledger-dir", root]), 2)
            self.assertFalse((Path(root) / "ledger.jsonl").exists())

    def test_catalog_tallies_on_a_ledger_without_a_catalog(self):
        # Only a gate run records a catalog. A test batch that ran no gate passes --allow-no-catalog:
        # the tally appends nothing and exits 0. Every other caller keeps the error.
        for tally in ("ops", "delegation-grid"):
            with self.subTest(tally=tally), tempfile.TemporaryDirectory(prefix="ledger-nocat-", dir="/tmp") as root:
                path = Path(root) / "ledger.jsonl"
                ledger.append_entry(path, {"kind": "tests", "timestamp": "1", "tag": "batch",
                                           "backend": "nd4j-native", "log": root + "/run/01-correctness.log"})
                before = path.read_bytes()
                command = [tally, "--run-dir", root + "/run", "--tag", "batch", "--ledger-dir", root]
                failure = io.StringIO()
                with contextlib.redirect_stderr(failure):
                    self.assertEqual(2, ledger.main(command))
                self.assertIn("no catalog entries in ledger", failure.getvalue())
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(0, ledger.main(command + ["--allow-no-catalog"]))
                self.assertIn(f"NOT_RECORDED {tally}:", output.getvalue())
                self.assertEqual(before, path.read_bytes())
        # The primitives tally needs no catalog, so it has no such switch.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            ledger.build_parser().parse_args(["primitives", "--allow-no-catalog"])

    def test_batch_tallies_tolerate_a_ledger_without_a_catalog(self):
        # run_test_batch.sh records every stage; without this, each batch that ran no gate exited 3.
        # The wrapper's own recorder function runs here, with python3 replaced by a command recorder.
        script = (Path(ledger.__file__).parent / "run_test_batch.sh").read_text()
        recorder = "record_test_ledger() {" + script.split("record_test_ledger() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
        harness = ('python3() { shift; printf "%s\\n" "$*"; }\n'
                   "WORKFLOW_DIR=/workflow WORKFLOW_BACKEND=nd4j-native TAG=batch\n"
                   "WORKFLOW_RESULTS_RUN_ARGS=(--run-dir /run)\n" + recorder + "record_test_ledger /run/01-correctness.log\n")
        calls = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual(["tests --log /run/01-correctness.log --backend nd4j-native --tag batch",
                          "ops --tag batch --allow-no-catalog --run-dir /run",
                          "delegation-grid --tag batch --allow-no-catalog --run-dir /run",
                          "primitives --tag batch --run-dir /run"], calls)

    def test_grad_observation_history_including_older_backfill(self):
        old = {"kind": "grad", "timestamp": "1", "id": "old", "class_status": {"Fixed": "THROWING"}}
        new = {"kind": "grad", "timestamp": "2", "id": "new", "class_status": {"Fixed": "IMPLEMENTED"},
               "missing_dodiff": [], "throwing_dodiff": []}
        ledger.grad_history(new, [old])
        h = new["class_history"]["Fixed"]
        self.assertEqual(h["first_seen"]["id"], "old")
        self.assertEqual(h["last_seen"]["id"], "new")
        self.assertEqual(h["last_gap_seen"]["id"], "old")
        self.assertEqual(h["first_implemented_seen"]["id"], "new")
        rendered = "\n".join(ledger.grad_delta_section(new, None))
        self.assertIn("implemented at first sight is not a measured fix", rendered)
        self.assertIn("Fixed", rendered)
        self.assertIn("THROWING [old]", rendered)

    def test_backfill_chronology_duplicates_and_invalid_rows(self):
        with tempfile.TemporaryDirectory(prefix="ledger-backfill-", dir="/tmp") as root:
            root = Path(root)
            a, b, tsv = root / "a.log", root / "b.log", root / "reports.tsv"
            a.write_text(FIXTURE)
            b.write_text(FIXTURE.replace("CANONICAL", "CUSTOM"))
            tsv.write_text("path\tmtime\tbackend\tcommit\n" +
                           f"{b}\t2\tcpu\t{'b' * 40}\n{a}\t1\tcpu\t{'a' * 40}\n{a}\t3\tcpu\t{'a' * 40}\n")
            args = ["backfill", "--tsv", str(tsv), "--ledger-dir", str(root / "out")]
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "resolve_artifact", return_value=None):
                self.assertEqual(ledger.main(args), 0)
                self.assertEqual(ledger.main(args), 0)
            entries = ledger.read_entries(root / "out/ledger.jsonl")
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["git"]["sha"], "a" * 40)
            self.assertEqual(entries[1]["parent_id"], entries[0]["id"])
            self.assertTrue(all(e["backfilled"] for e in entries))
            self.assertEqual(entries[0]["report_sha256"], ledger.sha256_file(a))
            self.assertIn("recording_git", entries[0])
            tsv.write_text(tsv.read_text() + "broken\trow\n")
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                self.assertEqual(ledger.main(args), 2)
            self.assertIn("reports.tsv:5:", error.getvalue())
            self.assertEqual(len(ledger.read_entries(root / "out/ledger.jsonl")), 2)

    def test_backfill_diagnostic_header_catalog_only_and_census_json(self):
        with tempfile.TemporaryDirectory(prefix="ledger-history-", dir="/tmp") as root:
            root = Path(root)
            report = root / "catalog-only.log"
            report.write_text("[ERROR] KernelSpec catalog cross-check: 1 issue(s), 2 spec(s) checked\n"
                              "[ERROR]   [BAD_TYPE] add: invalid dtype\n")
            census = root / "census.json"
            census.write_text(json.dumps({"schema": "dl4j.op-coverage.census", "report": FIXTURE,
                                           "createdAt": "2000-01-01T00:00:00Z", "artifact": "cuda",
                                           "buildFingerprint": "producer-fingerprint"}))
            tsv = root / "diagnostic.tsv"
            tsv.write_text("path\tmtime\tbackend\tbest_guess_commit\tkind\tattribution\n" +
                           f"{report}\t1\tvulkan\t{'a' * 40}\tcatalog-only\tmtime-estimate\n" +
                           f"{census}\t2\tcuda\t{'a' * 40}\tcensus-json\tmtime-estimate\n")
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "resolve_artifact", return_value=None):
                self.assertEqual(ledger.main(["backfill", "--tsv", str(tsv), "--ledger-dir", str(root / "out")]), 0)
            saved = ledger.read_entries(root / "out/ledger.jsonl")
            self.assertEqual(saved[0]["backend"], "nd4j-vulkan")
            self.assertEqual(saved[0]["catalog"]["issue_count"], 1)
            self.assertIn("measurement absent", saved[0]["coverage_scope"])
            self.assertEqual(saved[0]["backfill_metadata"]["attribution"], "mtime-estimate")
            self.assertIn("supplied estimate", "\n".join(ct.lineage_header(saved[0])))
            self.assertEqual(saved[1]["backfill_metadata"]["producer"]["buildFingerprint"], "producer-fingerprint")
            self.assertEqual(ct.row_view(saved[1]).keys(), ct.row_view(entry()).keys())

    def test_dirty_source_diff_identifies_same_status_edits(self):
        diff = [b"first diff"]
        def git(*args):
            if args[0] == "rev-parse":
                return b"a" * 40 + b"\n"
            if args[0] == "status":
                return b" M libnd4j/include/op.cpp\n"
            if args[0] == "diff":
                return diff[0]
            return b""
        with patch.object(ledger, "git_run", side_effect=git):
            before = ledger.git_info(["libnd4j/include"])
            diff[0] = b"second diff"
            after = ledger.git_info(["libnd4j/include"])
        self.assertEqual(before["sha"], after["sha"])
        self.assertEqual(before["status_hash"], after["status_hash"])
        self.assertNotEqual(before["source_diff_hash"], after["source_diff_hash"])
        self.assertTrue(after["dirty"])

    def test_grad_cli_and_grad_backfill_evidence(self):
        snapshot = {"total_classes": 1, "missing_dodiff": [], "throwing_dodiff": [],
                    "counts": {"missing": 0, "throwing": 0, "total_gap": 0},
                    "class_status": {"Fixed": "IMPLEMENTED"}}
        with tempfile.TemporaryDirectory(prefix="ledger-grad-", dir="/tmp") as root:
            root = Path(root)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "resolve_artifact", return_value=None), \
                    patch.object(ledger, "census_grad", return_value=snapshot):
                self.assertEqual(ledger.main(["grad", "--ledger-dir", str(root)]), 0)
                live = ledger.read_entries(root / "ledger.jsonl")[0]
                old = {"kind": "grad", **copy.deepcopy(snapshot)}
                old["throwing_dodiff"] = ["Fixed (ops/Fixed.java)"]
                old["class_status"]["Fixed"] = "THROWING"
                old["counts"].update(throwing=1, total_gap=1)
                evidence = root / "older-grad.json"
                evidence.write_text(json.dumps(old))
                tsv = root / "older.tsv"
                tsv.write_text(f"{evidence}\t1\tcpu\t{'a' * 40}\n")
                self.assertEqual(ledger.main(["backfill", "--tsv", str(tsv), "--ledger-dir", str(root)]), 0)
                latest = (root / "latest-grad.md").read_text()
                self.assertTrue(latest.startswith("## Lineage\n"))
                self.assertIn(live["id"], latest)
                self.assertIn("THROWING", latest)
                self.assertIn("IMPLEMENTED", latest)
                self.assertEqual(ledger.main(["show", "--kind", "grad", "--ledger-dir", str(root)]), 0)
                self.assertEqual(ledger.main(["diff", "--kind", "grad", "--from", "1", "--to", "2",
                                              "--ledger-dir", str(root)]), 0)
                self.assertEqual(ledger.sha256_file(live["report"]), live["report_sha256"])

    def test_tests_cli_lineage_and_legacy_parent(self):
        with tempfile.TemporaryDirectory(prefix="ledger-tests-", dir="/tmp") as root:
            root = Path(root)
            log = root / "tests.log"
            log.write_text("[INFO] Tests run: 42, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 1 s -- in pkg.Pass\n")
            old = {"kind": "tests", "timestamp": "2000-01-01T00:00:00Z", "tag": "legacy",
                   "backend": "nd4j-native", **ledger.parse_tests_log(log.read_text())}
            ledger.append_entry(root / "ledger.jsonl", old)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "resolve_artifact", return_value=None):
                self.assertEqual(ledger.main(["tests", "--backend", "nd4j-native", "--log", str(log),
                                              "--ledger-dir", str(root)]), 0)
                self.assertEqual(ledger.main(["diff", "--kind", "tests", "--backend", "nd4j-native",
                                              "--from", "1", "--to", "2", "--ledger-dir", str(root)]), 0)
            saved = ledger.read_entries(root / "ledger.jsonl")
            self.assertTrue(saved[1]["parent_id"].startswith("legacy-"))
            self.assertEqual(saved[1]["parent_id"], saved[0]["id"])
            self.assertEqual(saved[1]["log_sha256"], ledger.sha256_file(log))
            self.assertTrue((root / "latest-tests-nd4j-native.md").read_text().startswith("## Lineage\n"))

    def test_cli_record_show_diff(self):
        with tempfile.TemporaryDirectory(prefix="ledger-cli-") as root:
            report = Path(root) / "catalog.txt"
            report.write_text(FIXTURE)
            args = ["record", "--backend", "nd4j-native", "--report", str(report), "--ledger-dir", root]
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "resolve_artifact", return_value=None):
                self.assertEqual(ledger.main(args), 0)
                self.assertEqual(ledger.main(args), 0)
                for kind in ("rows", "delegation"):
                    self.assertEqual(ledger.main(["show", "--kind", kind, "--ledger-dir", root]), 0)
                    self.assertEqual(ledger.main(["diff", "--kind", kind, "--backend", "nd4j-native",
                                                  "--from", "1", "--to", "2", "--ledger-dir", root]), 0)
            for kind in ("rows", "delegation"):
                self.assertTrue((Path(root) / f"latest-{kind}-nd4j-native.md").is_file())
            self.assertEqual(len(ledger.read_entries(Path(root) / "ledger.jsonl")), 2)
            saved = ledger.read_entries(Path(root) / "ledger.jsonl")
            self.assertEqual(saved[1]["parent_id"], saved[0]["id"])
            for e in saved:
                self.assertEqual(e["recorder_version"], "4")
                self.assertTrue(e["git"]["sha"])
                self.assertEqual(len(e["git"]["source_diff_hash"]), 12)
                self.assertEqual(e["report_sha256"], ledger.sha256_file(report))
            for name in ("latest-nd4j-native.md", "latest-rows-nd4j-native.md", "latest-delegation-nd4j-native.md"):
                self.assertTrue((Path(root) / name).read_text().startswith("## Lineage\n"))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(ledger.main(["diff", "--backend", "nd4j-native", "--from", "1", "--to", "2",
                                              "--ledger-dir", root]), 0)
            self.assertIn(saved[0]["id"], output.getvalue())
            self.assertIn(saved[1]["id"], output.getvalue())
            # The census refuses a source tree that changed while it ran (the next test); the working tree this
            # suite runs in is edited by other work at any time, so this recording is fed a tree that holds still.
            with contextlib.redirect_stdout(io.StringIO()), patch.object(ledger, "git_info", return_value=STILL_TREE), \
                    patch.object(ledger, "resolve_artifact", return_value=None), \
                    patch.object(source, "scan_source", return_value={
                        "platforms": {}, "catalog_tag": "fixture", "catalog_backend": "nd4j-native",
                        "catalog_rows": 2}):
                for _ in range(2):
                    self.assertEqual(ledger.main(["delegation-src", "--ledger-dir", root]), 0)
                self.assertEqual(ledger.main(["show", "--kind", "delegation-src", "--ledger-dir", root]), 0)
                self.assertEqual(ledger.main(["diff", "--kind", "delegation-src", "--from", "1", "--to", "2",
                                              "--ledger-dir", root]), 0)
            self.assertTrue((Path(root) / "latest-delegation-src.md").read_text().startswith("## Lineage\n"))

    def test_delegation_census_refuses_a_source_tree_that_changed_while_it_ran(self):
        with tempfile.TemporaryDirectory(prefix="ledger-census-race-") as root:
            changed = {**STILL_TREE, "source_diff_sha256": "b" * 64, "source_diff_hash": "b" * 12}
            error = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(error), \
                    patch.object(ledger, "git_info", side_effect=[STILL_TREE, changed]), \
                    patch.object(ledger, "resolve_artifact", return_value=None), \
                    patch.object(source, "scan_source", return_value={
                        "platforms": {}, "catalog_tag": "fixture", "catalog_backend": "nd4j-native",
                        "catalog_rows": 2}):
                self.assertEqual(ledger.main(["delegation-src", "--ledger-dir", root]), 2)
            self.assertIn("delegation source changed during census; no entry appended", error.getvalue())
            self.assertEqual([], ledger.read_entries(Path(root) / "ledger.jsonl"))

    def test_case_identity_tier1_and_tier4_kernel_primitive_conformance(self):
        # namedLaneProbeCases() reuses primitiveConformanceCases() directly: CoverageCell.label()'s
        # own "<lane>/<row>/<DTYPE_ENUM>/<verdict>" shape, already handled by CASE_TIER1.
        self.assertEqual(("triton", "add", "F32"),
                          ledger.case_identity_from_display_name(
                              "KernelPrimitiveConformanceTest", "TRITON/add/FLOAT/CENTRAL_TYPED_ADMISSION"))
        # witnessLaneProbeCases() reshapes a tagged (row, dtype) into
        # "<lane>/<EXPR|TENSOR>/<primitive>/<DTYPE_ENUM>/<row>" (CASE_TIER4): the row moves to the
        # last slot, sourced from the original CoverageCell.row, never hand-typed.
        self.assertEqual(("triton", "add", "F32"),
                          ledger.case_identity_from_display_name(
                              "KernelPrimitiveConformanceTest", "TRITON/EXPR/add/FLOAT/add"))
        # A census-only engine with no LaneUnderTest mapping (lane == null in CoverageCell.label())
        # is a real cell this heuristic cannot place -- never a guess.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "glow/add/FLOAT/DECLINE"))
        # A 5-token name whose 2nd token is neither EXPR nor TENSOR is not the CASE_TIER4 shape,
        # and its 2nd token is not lowercase either, so CASE_TIER1 must not mis-fire on it.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "TRITON/SIZE/add/FLOAT/add"))

    def test_case_identity_keyed_cell_tokens(self):
        # ADR-0196: a row whose output type is a call argument (cast, bitcast, ggml_dequantize) has one census
        # cell per (dtype, target) pair, token "<BASE>><TARGET>"; CoverageCell.label() spells it with DataType
        # names, and the case is credited to that pair, never to the bare base or to the target.
        self.assertEqual(("openvino", "cast", "F32>I64"),
                         ledger.case_identity_from_display_name(
                             "KernelPrimitiveConformanceTest", "OPENVINO/cast/FLOAT>INT64/CENTRAL_TYPED_ADMISSION"))
        self.assertEqual(("triton", "bitcast", "BF16>F8_E5M2"),
                         ledger.case_identity_from_display_name(
                             "KernelPrimitiveConformanceTest", "TRITON/bitcast/BFLOAT16>FLOAT8_E5M2/DECLINE"))
        # An unkeyed FP8 cell is one whole name, not FLOAT8 cut at '_'.
        self.assertEqual(("triton", "add", "F8_E5M2"),
                         ledger.case_identity_from_display_name(
                             "KernelPrimitiveConformanceTest", "TRITON/add/FLOAT8_E5M2/CENTRAL_TYPED_ADMISSION"))
        # KernelPrimitiveValueTest's conversion label "<A>to<B>" is the call's (A, B) cell.
        self.assertEqual(("triton", "cast", "F32>I64"),
                         ledger.case_identity_from_display_name(
                             "KernelPrimitiveValueTest", "triton/EXPR/cast/F32toI64/cast"))
        # A pair whose half names no dtype is a cell nobody can place: never a guess at either half.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "OPENVINO/cast/FLOAT>NOT_A_TYPE/CENTRAL_TYPED_ADMISSION"))

    def test_case_identity_tier2_peft_matmul(self):
        self.assertEqual(("triton", "lora_matmul", "F32"),
                          ledger.case_identity_from_display_name(
                              "PeftMatmulLaneParityTest", "lora_matmul FLOAT lane=TRITON"))
        self.assertEqual(("ptx", "dora_matmul_bp", "BF16"),
                          ledger.case_identity_from_display_name(
                              "PeftMatmulLaneParityTest", "dora_matmul_bp nonSquare BFLOAT16 lane=PTX"))
        self.assertEqual(("vulkan", "lora_matmul", "F16"),
                          ledger.case_identity_from_display_name(
                              "PeftMatmulLaneParityTest", "lora_matmul scaling=0.5 VULKAN HALF"))
        # The OneDNN-only test methods carry no lane parameter at all ("OneDNN" is literal text,
        # not an alias this heuristic resolves) -- never guesses a lane from unrelated text.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "PeftMatmulLaneParityTest", "lora_matmul rank3 OneDNN FLOAT"))

    def test_case_identity_tier3_kernel_primitive_value(self):
        # Case.label(lane): "<lane>/<family>/<primitive>/<dtypeLabel>/<op>" -- op is the row, used
        # verbatim (no op-name-to-row-name alias table exists anywhere in this codebase); only
        # dtypeLabel's leading short code (coverageDtypeCode, already F32/BF16/..., never a
        # DataType enum name) is the cell's own dtype -- any .native/to<X>/layout suffix after it
        # is ignored.
        self.assertEqual(("triton", "log1p", "F32"),
                          ledger.case_identity_from_display_name(
                              "KernelPrimitiveValueTest", "triton/EXPR/log1p/F32/log1p"))
        self.assertEqual(("cpu_mlir", "add", "BF16"),
                          ledger.case_identity_from_display_name(
                              "KernelPrimitiveValueTest", "cpu_mlir/MIXED/add.withF16/BF16.native/add"))
        self.assertEqual(("stablehlo", "floor", "F64"),
                          ledger.case_identity_from_display_name(
                              "KernelPrimitiveValueTest", "stablehlo/EXPR/floor/F64.forder/floor"))
        # "native" is the reference-execution variant every case also runs, never a ledger lane.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelPrimitiveValueTest", "native/EXPR/log1p/F32/log1p"))
        # Wrong token count (e.g. a 4-token CoverageCell-style label) never guesses.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelPrimitiveValueTest", "triton/add/F32/DECLINE"))

    def test_not_cell_scoped_classes_marked_distinctly_not_as_zero_attribution(self):
        seen = {"KernelSpecCatalogConsistencyTest": 97, "OpBackendCoverageCensusTest": 5,
                "KernelPrimitiveTransientLaneProbeTest": 2, "KernelPrimitiveValueTest": 3}
        attributed = {"KernelPrimitiveValueTest": 2}
        entry_ops = {"timestamp": "t", "tag": "fixture", "catalog_sources": {}, "tests_sources": {},
                     "log_files": [], "tee_log_unattributed_failures": 0, "results_files": [],
                     "case_evidence_classes_seen": seen, "case_evidence_classes_attributed": attributed,
                     "lanes": [], "lanes_with_no_cells": [], "rows": {}, "lane_summary": {}}
        with tempfile.TemporaryDirectory(prefix="ledger-notcellscoped-") as out:
            ledger.render_ops_markdown(Path(out), entry_ops, None)
            rendered = (Path(out) / "latest-ops.md").read_text()
        self.assertIn("- KernelSpecCatalogConsistencyTest: not cell-scoped (97 whole-report assertions)", rendered)
        self.assertIn("- OpBackendCoverageCensusTest: not cell-scoped (5 whole-report assertions)", rendered)
        # KernelPrimitiveTransientLaneProbeTest is NOT 'not cell-scoped' any more: its labels carry
        # no KernelSpec row, so the ops tiers attribute none of them (0/2), while the primitives
        # tally attributes them through primitive_identity_from_display_name's own 4-token branch.
        # The ops view names that explicitly instead of reading as a heuristic failure.
        self.assertIn("- KernelPrimitiveTransientLaneProbeTest: 0/2", rendered)
        self.assertIn("cell-scoped for the `primitives` tally only", rendered)
        self.assertNotIn("KernelPrimitiveTransientLaneProbeTest: not cell-scoped", rendered)
        self.assertIn("- KernelPrimitiveValueTest: 2/3", rendered)
        self.assertNotIn("KernelSpecCatalogConsistencyTest: 0/97", rendered)

    def test_abort_and_skip_statuses_never_credit_pass_or_fail(self):
        with tempfile.TemporaryDirectory(prefix="ledger-abort-skip-") as root:
            results = Path(root) / "results-1.jsonl"
            records = [
                # JUnit assumption failure (assumeTrue(false, ...), the mechanism every
                # lane-declines-this-cell skip in this suite uses) -- status ABORT, never PASS.
                {"type": "test", "backend": "nd4j-native", "testClass": "x.KernelPrimitiveValueTest",
                 "testMethod": "primitiveValue", "displayName": "triton/EXPR/log1p/F32/log1p",
                 "status": "ABORT", "durationMs": 1},
                # @Disabled / testDisabled -- status SKIP, a different JUnit lifecycle callback.
                {"type": "test", "backend": "nd4j-native", "testClass": "x.KernelPrimitiveValueTest",
                 "testMethod": "primitiveValue", "displayName": "nvrtc/EXPR/log1p/F32/log1p",
                 "status": "SKIP", "durationMs": 0},
                {"type": "test", "backend": "nd4j-native", "testClass": "x.KernelPrimitiveValueTest",
                 "testMethod": "primitiveValue", "displayName": "ptx/EXPR/log1p/F32/log1p",
                 "status": "PASS", "durationMs": 1},
                {"type": "test", "backend": "nd4j-native", "testClass": "x.KernelPrimitiveValueTest",
                 "testMethod": "primitiveValue", "displayName": "vulkan/EXPR/log1p/F32/log1p",
                 "status": "FAIL", "durationMs": 1},
            ]
            results.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            tallies, seen, attributed = ledger.scan_case_results_store([results])
            # ABORT/SKIP never reach seen/attributed counting or the tallies -- only PASS/FAIL do.
            self.assertEqual(2, seen["KernelPrimitiveValueTest"])
            self.assertEqual(2, attributed["KernelPrimitiveValueTest"])
            self.assertNotIn(("triton", "log1p"), tallies)
            self.assertNotIn(("nvrtc", "log1p"), tallies)
            self.assertEqual(1, tallies[("ptx", "log1p")]["pass"])
            self.assertEqual(0, tallies[("ptx", "log1p")]["fail"])
            self.assertEqual(1, tallies[("vulkan", "log1p")]["fail"])
            self.assertEqual(0, tallies[("vulkan", "log1p")]["pass"])
            # A lane with only the ABORT sibling's tally (i.e. none) must stay DECLINED, never
            # CONFIRMED, when fed back through compute_ops_states.
            rows, _ = ledger.compute_ops_states(
                {"log1p": {("triton", "F32"): ("DECLINE", "LANE:triton", "nd4j-native")}}, {}, tallies)
            self.assertEqual("DECLINED", rows["log1p"]["triton"]["state"])
            self.assertEqual(0, rows["log1p"]["triton"]["case_pass"])

    def test_scan_tee_log_failures_tracks_owning_class_and_shares_identity_function(self):
        # scan_tee_log_failures used to extract identity from the failing line's OWN captured
        # text via an inline CASE_TIER1-only regex, never the class that line belongs to. That
        # breaks on the exact shape Surefire's plain-text summary actually prints for a
        # DelegationCatalogParityTest-style @ParameterizedTest -- the legacy
        # "method(ParamTypes)[N]" identifier, with no "/" in it at all -- but it also means a
        # genuinely CASE_TIER1-shaped display name ("TRITON/add/FLOAT") was NEVER attributed to
        # its owning class, so a class sharing a row name with a different class's cell could
        # misattribute. This fixture instead drives the fixed path: track the "[INFO] Running
        # <class>" line, then call case_identity_from_display_name(simple_class, m[1]) -- the
        # SAME function scan_case_results_store uses -- exactly like the real tee log shape.
        with tempfile.TemporaryDirectory(prefix="ledger-tee-scan-") as root:
            log = Path(root) / "run.log"
            log.write_text(
                "[INFO] Running org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelSpecLaneRowParityTest\n"
                "[ERROR] TRITON/add/FLOAT  -- Time elapsed: 0.012 s <<< FAILURE!\n"
                "[INFO] Running org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest\n"
                "[ERROR] DelegationCatalogParityTest.delegationMatchesNative(String, String, String, String, "
                "DataType)[27]  -- Time elapsed: 0.004 s <<< FAILURE!\n",
                encoding="utf-8",
            )
            tallies, unattributed = ledger.scan_tee_log_failures([(log, "nd4j-native")])
            # The CASE_TIER1-shaped failure attributes to its OWN row/lane, under its tracked class.
            self.assertEqual(1, tallies[("triton", "add")]["fail"])
            self.assertIn("F32", tallies[("triton", "add")]["dtypes_fail"])
            # The legacy method(ParamTypes)[N] identifier carries no row/lane/dtype at all --
            # case_identity_from_display_name correctly returns None for it, same as
            # scan_case_results_store would for the identical string. It must count as
            # unattributed, never alias onto an unrelated (lane, row) cell.
            self.assertEqual(1, unattributed)
            self.assertNotIn(("triton", "delegationMatchesNative"), tallies)

    def test_extent_identity_counts_per_lane_family_set_tier(self):
        # The EXTENT_IDENTITY witness lines count per (lane, family, alt set, tier). A gate=FAILING line names a gated
        # family. A family with CLOSED sites only is a gate candidate. A SHARED_MISS or COLLISION is a finding and keeps
        # its family out of the candidates.
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "run.log"
            log.write_text(
                "[INFO] Running org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelSpecLaneRowParityTest\n"
                "EXTENT_IDENTITY CPU_MLIR add alt0 MAP memory scope=segment engine=cpu_mlir seg[0-0] primary=aa "
                "alt=bb shapeTable=0 hit=0 gate=FAILING verdict=OPEN\n"
                "EXTENT_IDENTITY CPU_MLIR mul alt0 MAP memory scope=segment engine=cpu_mlir seg[0-0] primary=aa "
                "alt=aa shapeTable=1 hit=0 gate=FAILING verdict=CLOSED\n"
                "EXTENT_IDENTITY CPU_MLIR reduce_sum alt0 MAP_FOLD memory scope=segment engine=cpu_mlir seg[0-0] "
                "primary=a1 alt=b1 shapeTable=0 hit=0 gate=- verdict=OPEN\n"
                "\x1b[0mEXTENT_IDENTITY NVRTC add alt0 MAP disk scope=shared engine=nvrtc seg[0-0] primary=cc "
                "alt=cc shapeTable=0 hit=0 gate=- verdict=SHARED_MISS\n"
                "EXTENT_IDENTITY NVRTC add alt1 MAP memory scope=segment engine=nvrtc seg[0-0] primary=absent "
                "alt=dd shapeTable=0 hit=0 gate=- verdict=UNMEASURED\n"
                "EXTENT_IDENTITY TRITON add - RANGE memory scope=segment engine=triton seg[0-1] primary=ee "
                "alt=- shapeTable=- hit=1 gate=- verdict=COLLISION\n"
                "EXTENT_IDENTITY ONEDNN add alt0 DELEGATED memory scope=segment engine=onednn_graph seg[0-0] "
                "primary=- alt=- shapeTable=0 hit=0 gate=- verdict=UNMEASURABLE\n"
                "[INFO] EXTENT_IDENTITY TRITON_CPU sub alt0 MAP memory scope=shared engine=triton_cpu seg[0-0] "
                "primary=ff alt=ff shapeTable=1 hit=1 gate=- verdict=CLOSED\n"
                "EXTENT_IDENTITY TRITON_CPU sub alt0 MAP memory scope=shared engine=triton_cpu seg[0-0] "
                "primary=ff alt=ff verdict=CLOSED\n",
                encoding="utf-8",
            )
            result = ledger.scan_extent_identity([log])
        cells = {(c["lane"], c["family"], c["set"], c["tier"]): c for c in result["cells"]}
        # The last line is malformed (no shapeTable/hit/gate) and is not counted.
        self.assertEqual(7, len(cells))
        cpu = cells[("CPU_MLIR", "MAP", "alt0", "memory")]
        self.assertEqual((1, 1, "FAILING"), (cpu["open"], cpu["closed"], cpu["gate"]))
        # A folding MAP is its own family: OPEN and ungated while CPU_MLIR:MAP is gated.
        fold = cells[("CPU_MLIR", "MAP_FOLD", "alt0", "memory")]
        self.assertEqual((1, "-"), (fold["open"], fold["gate"]))
        self.assertEqual(1, cells[("NVRTC", "MAP", "alt0", "disk")]["shared_miss"])
        self.assertEqual(1, cells[("NVRTC", "MAP", "alt1", "memory")]["unmeasured"])
        self.assertEqual(1, cells[("TRITON", "RANGE", "-", "memory")]["collision"])
        self.assertEqual(1, cells[("ONEDNN", "DELEGATED", "alt0", "memory")]["unmeasurable"])
        self.assertEqual(1, cells[("TRITON_CPU", "MAP", "alt0", "memory")]["closed"])
        self.assertEqual(["CPU_MLIR:MAP"], result["gated"])
        # NVRTC:MAP has a SHARED_MISS, TRITON:RANGE a COLLISION, ONEDNN nothing CLOSED; CPU_MLIR:MAP is already gated.
        self.assertEqual(["TRITON_CPU:MAP"], result["gate_candidates"])
        self.assertEqual({"shared_miss": 1, "collision": 1}, result["findings"])

    def test_extent_sets_fold_into_their_row_state(self):
        # Each row's swept alternatives fold into its (row, lane) state: add's rank-changing alt0 is declined (a
        # RANK_GAP that never blocks CONFIRMED) and its alt1 passes; mul's alt0 fails (DEFECT, naming the set); div's
        # alt0 is admitted but never ran (keeps div out of CONFIRMED); sub's one seed form is declined (a uniform
        # CALL_FORM decline); pick admits one of its two seed forms and declines the other (a mixed group: DEFECT).
        text = (
            "COVERAGE_TABLE_LANES cpu\n"
            "COVERAGE_LANES cpu\n"
            "COVERAGE_BUILD_SAMPLE_SHAPE add 0 2 2 3\n"
            "COVERAGE_BUILD_SAMPLE_SHAPE mul 0 2 2 3\n"
            "COVERAGE_BUILD_SAMPLE_SHAPE div 0 2 2 3\n"
            "COVERAGE cpu add F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE cpu mul F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE cpu div F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE cpu sub F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE cpu pick F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_CELL cpu pick@formS1 F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_CELL cpu pick@formS2 F32 DECLINE EXTENT:seed seed out of range\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE add@alt0 0 3 1 2 3\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE add@alt1 0 2 4 6\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE mul@alt0 0 2 4 6\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE div@alt0 0 2 4 6\n"
            "COVERAGE_EXTENT_CELL cpu add@alt0 F32 DECLINE TEMPLATE:RANK rank three unsupported\n"
            "COVERAGE_EXTENT_CELL cpu add@alt1 F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_CELL cpu mul@alt0 F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_CELL cpu div@alt0 F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_CELL cpu sub@formSEED F32 DECLINE EXTENT:seed seed out of range\n"
        )
        catalogs = {"nd4j-native": entry(text)}
        merged_rows, issue_cells, _lanes, _dropped = ledger.merge_catalog_rows(catalogs)

        def passed(count_pass, count_fail=0):
            tally = ledger.new_case_tally()
            tally["pass"], tally["fail"] = count_pass, count_fail
            return tally

        tallies = {("cpu", row): passed(1) for row in ("add", "mul", "div", "sub", "pick")}
        tallies[("cpu", "add@alt1")] = passed(1)
        tallies[("cpu", "pick@formS1")] = passed(1)
        tallies[("cpu", "mul@alt0")] = passed(0, 1)
        rows, summary = ledger.compute_ops_states(merged_rows, issue_cells, tallies)
        self.assertEqual({"CONFIRMED": 5}, dict(summary["cpu"]))
        extent_cells, rank_changed = ledger.merge_extent_cells(catalogs)
        self.assertEqual({("add", "alt0"): True, ("add", "alt1"): False, ("mul", "alt0"): False,
                          ("div", "alt0"): False}, rank_changed)
        form_groups = {"sub": {"formSEED": "SEED"}, "pick": {"formS1": "SEED", "formS2": "SEED"}}
        extent_summary = ledger.fold_extent_sets(rows, summary, extent_cells, rank_changed, issue_cells, tallies,
                                                 form_groups)
        self.assertEqual({"add": "CONFIRMED", "mul": "DEFECT", "div": "ADMITTED_UNTESTED", "sub": "CONFIRMED",
                          "pick": "DEFECT"},
                         {row: rows[row]["cpu"]["state"] for row in rows})
        self.assertEqual([{"group": "SEED", "admitted": ["formS1"], "declined": ["formS2"]}],
                         rows["pick"]["cpu"]["mixed_form_groups"])
        self.assertNotIn("mixed_form_groups", rows["sub"]["cpu"])
        self.assertEqual([{"set": "alt0", "gap": "RANK_GAP", "cause": "TEMPLATE:RANK",
                           "reason": "rank three unsupported"}], rows["add"]["cpu"]["declined_sets"])
        self.assertEqual("CONFIRMED", rows["add"]["cpu"]["extent_sets"]["alt1"]["state"])
        self.assertEqual(["alt0"], rows["mul"]["cpu"]["defect_sets"])
        self.assertEqual(["alt0"], rows["div"]["cpu"]["untested_sets"])
        self.assertEqual("CALL_FORM", rows["sub"]["cpu"]["declined_sets"][0]["gap"])
        # lane_summary still sums to the row count; the alternatives' own counts are apart.
        self.assertEqual({"CONFIRMED": 2, "DEFECT": 2, "ADMITTED_UNTESTED": 1}, dict(summary["cpu"]))
        self.assertEqual({"sets": 7, "defect_sets": 1, "untested_sets": 1, "declined_rank_gap": 1,
                          "declined_call_form": 2, "mixed_form_groups": 1}, extent_summary["cpu"])
        # A parity case of an alternative is attributed to its own census row token, never to its row.
        self.assertEqual(("triton", "add@alt1", "F32"),
                         ledger.case_identity_from_display_name("KernelSpecLaneRowParityTest", "TRITON/add@alt1/FLOAT"))
        self.assertEqual(("triton", "sub@formSEED", "F32"),
                         ledger.case_identity_from_display_name("KernelSpecLaneRowParityTest",
                                                                "TRITON/sub@formSEED/FLOAT"))
        self.assertEqual(("token_sample", "formSEED"), ledger.extent_set_of("token_sample@formSEED"))
        self.assertEqual(("add", None), ledger.extent_set_of("add"))

    def test_rowgraph_alternatives_fold_as_graph_gaps(self):
        # ADR-0141: each RowGraph of a row that declares several is a swept alternative "<row>@graph...". A graph the
        # lane declines at every dtype is a GRAPH gap (a declared call of the row the lane does not take), counted per
        # lane and never blocking CONFIRMED; a graph it admits folds like any other set.
        text = (
            "COVERAGE_TABLE_LANES cpu\n"
            "COVERAGE_LANES cpu\n"
            "COVERAGE_BUILD_SAMPLE_SHAPE norm 0 2 4 8\n"
            "COVERAGE cpu norm F32 DECLINE TEMPLATE:REDUCE a declared RowGraph call of the row is not admitted\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE norm@graph_s4x8_t0 0 2 4 8\n"
            "COVERAGE_EXTENT_SAMPLE_ARITY norm@graph_s4x8_t0 1\n"
            "COVERAGE_EXTENT_SAMPLE_TARGS norm@graph_s4x8_t0 1 0\n"
            "COVERAGE_EXTENT_CELL cpu norm@graph_s4x8_t0 F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE norm@graph_s4x8_s1_t3_l1vm1 0 2 4 8\n"
            "COVERAGE_EXTENT_SAMPLE_SHAPE norm@graph_s4x8_s1_t3_l1vm1 1 1 1\n"
            "COVERAGE_EXTENT_SAMPLE_ARITY norm@graph_s4x8_s1_t3_l1vm1 2\n"
            "COVERAGE_EXTENT_SAMPLE_TARGS norm@graph_s4x8_s1_t3_l1vm1 1 3\n"
            "COVERAGE_EXTENT_SAMPLE_LITERAL_INT norm@graph_s4x8_s1_t3_l1vm1 0 1 I64 0 1 -1\n"
            "COVERAGE_EXTENT_CELL cpu norm@graph_s4x8_s1_t3_l1vm1 F32 DECLINE TEMPLATE:REDUCE axes input unsupported\n"
        )
        catalogs = {"nd4j-native": entry(text)}
        merged_rows, issue_cells, _lanes, _dropped = ledger.merge_catalog_rows(catalogs)
        tally = ledger.new_case_tally()
        tally["pass"] = 1
        tallies = {("cpu", "norm@graph_s4x8_t0"): tally}
        rows, summary = ledger.compute_ops_states(merged_rows, issue_cells, tallies)
        extent_cells, rank_changed = ledger.merge_extent_cells(catalogs)
        self.assertEqual({("norm", "graph_s4x8_t0"): False, ("norm", "graph_s4x8_s1_t3_l1vm1"): False}, rank_changed)
        extent_summary = ledger.fold_extent_sets(rows, summary, extent_cells, rank_changed, issue_cells, tallies)
        self.assertEqual([{"set": "graph_s4x8_s1_t3_l1vm1", "gap": "GRAPH", "cause": "TEMPLATE:REDUCE",
                           "reason": "axes input unsupported"}], rows["norm"]["cpu"]["declined_sets"])
        self.assertEqual("CONFIRMED", rows["norm"]["cpu"]["extent_sets"]["graph_s4x8_t0"]["state"])
        self.assertEqual(1, extent_summary["cpu"]["declined_graph"])
        self.assertEqual(("norm", "graph_s4x8_s1_t3_l1vm1"), ledger.extent_set_of("norm@graph_s4x8_s1_t3_l1vm1"))
        self.assertEqual(("triton", "norm@graph_s4x8_t0", "F32"),
                         ledger.case_identity_from_display_name("KernelSpecLaneRowParityTest",
                                                                "TRITON/norm@graph_s4x8_t0/FLOAT"))

    def test_not_runnable_lane_distinct_from_declined(self):
        # Real producer shape (KernelLaneCoverage.cpp): a lane with coverageDeviceProfiles(engine)
        # empty declines every dtype of every row with this exact cause -- it was never actually
        # probed, unlike "cpu"'s real per-row TYPE:FLOAT decline below.
        text = (
            "COVERAGE_EXPECTED add F32\n"
            "COVERAGE_EXPECTED add F64\n"
            "COVERAGE_EXPECTED mul F32\n"
            "COVERAGE_TABLE_LANES cpu,ghost\n"
            "COVERAGE_LANES cpu,ghost\n"
            "COVERAGE cpu add F32 CENTRAL_TYPED_ADMISSION\n"
            "COVERAGE cpu add F64 DECLINE TYPE:FLOAT unsupported dtype\n"
            "COVERAGE cpu mul F32 DECLINE TYPE:FLOAT unsupported dtype\n"
            "COVERAGE ghost add F32 DECLINE PROBE_MISSING:DEVICE_PROFILE no coverage device "
            "profile is defined or registered for ghost\n"
            "COVERAGE ghost add F64 DECLINE PROBE_MISSING:DEVICE_PROFILE no coverage device "
            "profile is defined or registered for ghost\n"
            "COVERAGE ghost mul F32 DECLINE PROBE_MISSING:DEVICE_PROFILE no coverage device "
            "profile is defined or registered for ghost\n"
        )
        catalog = entry(text)
        merged_rows, issue_cells, lanes, dropped = ledger.merge_catalog_rows({"nd4j-native": catalog})
        self.assertEqual(["cpu", "ghost"], lanes)
        self.assertEqual([], dropped)
        rows_result, lane_summary = ledger.compute_ops_states(merged_rows, issue_cells, {})
        self.assertEqual("DECLINED", rows_result["mul"]["cpu"]["state"])
        self.assertEqual("TYPE:FLOAT", rows_result["mul"]["cpu"]["decline_cause"])
        self.assertEqual("NOT_RUNNABLE", rows_result["add"]["ghost"]["state"])
        self.assertEqual("PROBE_MISSING:DEVICE_PROFILE", rows_result["add"]["ghost"]["decline_cause"])
        self.assertEqual("NOT_RUNNABLE", rows_result["mul"]["ghost"]["state"])
        self.assertEqual({"ADMITTED_UNTESTED": 1, "DECLINED": 1}, dict(lane_summary["cpu"]))
        self.assertEqual({"NOT_RUNNABLE": 2}, dict(lane_summary["ghost"]))

        entry_ops = {"timestamp": "t", "tag": "fixture", "catalog_sources": {}, "tests_sources": {},
                     "log_files": [], "tee_log_unattributed_failures": 0, "results_files": [],
                     "case_evidence_classes_seen": {}, "case_evidence_classes_attributed": {},
                     "lanes": lanes, "lanes_with_no_cells": dropped, "rows": rows_result,
                     "lane_summary": lane_summary}
        with tempfile.TemporaryDirectory(prefix="ledger-notrunnable-") as out:
            ledger.render_ops_markdown(Path(out), entry_ops, None)
            rendered = (Path(out) / "latest-ops.md").read_text()
        self.assertIn("| lane | CONFIRMED | ADMITTED_UNTESTED | DEFECT | DECLINED | NOT_RUNNABLE | NATIVE_REGION | "
                      "NATIVE_DEFERRED | total rows |", rendered)
        self.assertIn("| ghost | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 2 |", rendered)
        self.assertIn("| cpu | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 2 |", rendered)
        self.assertIn("| add | ghost | NOT_RUNNABLE | - | 0/0 | PROBE_MISSING:DEVICE_PROFILE |", rendered)
        self.assertIn("| mul | cpu | DECLINED | - | 0/0 | TYPE:FLOAT |", rendered)
        self.assertIn("never DEFECT): none.", rendered)

    def test_lanes_with_no_cells_reported_not_silently_dropped(self):
        # "phantom" is in COVERAGE_TABLE_LANES (registered) but never produces a single COVERAGE
        # cell -- it must show up as an explicit note, not vanish from the report with no trace.
        text = ("COVERAGE_EXPECTED add F32\n"
                "COVERAGE_TABLE_LANES cpu,phantom\n"
                "COVERAGE_LANES cpu,phantom\n"
                "COVERAGE cpu add F32 CENTRAL_TYPED_ADMISSION\n")
        catalog = entry(text)
        merged_rows, issue_cells, lanes, dropped = ledger.merge_catalog_rows({"nd4j-native": catalog})
        self.assertEqual(["cpu"], lanes)
        self.assertEqual(["phantom"], dropped)
        rows_result, lane_summary = ledger.compute_ops_states(merged_rows, issue_cells, {})
        entry_ops = {"timestamp": "t", "tag": "fixture", "catalog_sources": {}, "tests_sources": {},
                     "log_files": [], "tee_log_unattributed_failures": 0, "results_files": [],
                     "case_evidence_classes_seen": {}, "case_evidence_classes_attributed": {},
                     "lanes": lanes, "lanes_with_no_cells": dropped, "rows": rows_result,
                     "lane_summary": lane_summary}
        with tempfile.TemporaryDirectory(prefix="ledger-dropped-") as out:
            ledger.render_ops_markdown(Path(out), entry_ops, None)
            rendered = (Path(out) / "latest-ops.md").read_text()
        self.assertIn("contributed zero coverage cells anywhere above", rendered)
        self.assertIn("phantom", rendered)
        self.assertNotIn("| phantom |", rendered)  # no cell data exists for it -- never a table row

    def test_native_handoff_pairs_have_their_own_ops_states(self):
        def cells(*verdicts):
            return {("cpu", dtype): (verdict, cause, "nd4j-native")
                    for dtype, (verdict, cause) in zip(("F32", "F64", "I32"), verdicts)}

        merged = {
            "central": cells(("CENTRAL_TYPED_ADMISSION", "")),
            "emitted": cells(("EMIT", "")),
            "supplied": cells(("SUPPLY", "NATIVE_SLOT:supplied"), ("SUPPLY", "NATIVE_SLOT:supplied")),
            "deferred": cells(("NATIVE_DEFERRED", "NATIVE_DEFERRED:deferred")),
            "mixed": cells(("SUPPLY", "NATIVE_SLOT:mixed"), ("DECLINE", "TYPE:FLOAT")),
            "plain": cells(("DECLINE", "TYPE:FLOAT")),
            "partial": cells(("NATIVE_DEFERRED", "NATIVE_DEFERRED:partial"), ("DECLINE", "TYPE:FLOAT")),
            "unbuilt": cells(("DEVICE_BUILD_UNVERIFIED", "DEVICE_BUILD_UNVERIFIED:unbuilt")),
        }
        passing, failing = ledger.new_case_tally(), ledger.new_case_tally()
        passing["pass"] = 1
        passing["dtypes_pass"].add("F32")
        failing["fail"] = 2
        failing["dtypes_fail"].add("F32")
        rows, summary = ledger.compute_ops_states(merged, {}, {("cpu", "central"): passing, ("cpu", "supplied"): failing})
        # A lane admits a row only through a verdict in coverage_tables.ADMIT (CENTRAL_TYPED_ADMISSION, EMIT). A pair
        # whose cells are SUPPLY (a native region) or all NATIVE_DEFERRED takes the state of that hand-off, by the one
        # row-state rule; a pair that is neither admitted nor handed to native code is DECLINED.
        self.assertEqual({"central": "CONFIRMED", "emitted": "ADMITTED_UNTESTED", "supplied": "NATIVE_REGION",
                          "deferred": "NATIVE_DEFERRED", "mixed": "NATIVE_REGION", "plain": "DECLINED",
                          "partial": "DECLINED", "unbuilt": "DECLINED"},
                         {row: rows[row]["cpu"]["state"] for row in rows})
        self.assertEqual({"CONFIRMED": 1, "ADMITTED_UNTESTED": 1, "NATIVE_REGION": 2, "NATIVE_DEFERRED": 1,
                          "DECLINED": 3}, summary["cpu"])
        self.assertEqual({"supplied": "NATIVE_SLOT:supplied", "deferred": "NATIVE_DEFERRED:deferred",
                          "mixed": "NATIVE_SLOT:mixed", "plain": "TYPE:FLOAT", "partial": "NATIVE_DEFERRED:partial",
                          "unbuilt": "DEVICE_BUILD_UNVERIFIED:unbuilt"},
                         {row: rows[row]["cpu"]["decline_cause"] for row in rows if "decline_cause" in rows[row]["cpu"]})
        self.assertEqual(["F32"], rows["emitted"]["cpu"]["admitted_dtypes"])
        self.assertEqual([], rows["supplied"]["cpu"]["admitted_dtypes"])
        # A case result on a hand-off pair stays in its counts; it never makes the pair CONFIRMED or DEFECT.
        self.assertEqual((0, 2), (rows["supplied"]["cpu"]["case_pass"], rows["supplied"]["cpu"]["case_fail"]))
        entry_ops = {"timestamp": "t", "tag": "fixture", "catalog_sources": {}, "tests_sources": {},
                     "log_files": [], "tee_log_unattributed_failures": 0, "results_files": [],
                     "case_evidence_classes_seen": {}, "case_evidence_classes_attributed": {},
                     "lanes": ["cpu"], "lanes_with_no_cells": [], "rows": rows, "lane_summary": summary}
        with tempfile.TemporaryDirectory(prefix="ledger-handoff-") as out:
            ledger.render_ops_markdown(Path(out), entry_ops, None)
            rendered = (Path(out) / "latest-ops.md").read_text()
        self.assertIn("| cpu | 1 | 1 | 0 | 3 | 0 | 2 | 1 | 8 |", rendered)
        self.assertIn("| central | cpu | CONFIRMED | F32 | 1/0 |  |", rendered)
        self.assertIn("| supplied | cpu | NATIVE_REGION | - | 0/2 | NATIVE_SLOT:supplied |", rendered)
        self.assertIn("| deferred | cpu | NATIVE_DEFERRED | - | 0/0 | NATIVE_DEFERRED:deferred |", rendered)
        self.assertIn("| mixed | cpu | NATIVE_REGION | - | 0/0 | NATIVE_SLOT:mixed |", rendered)
        # The failing case is named instead of leaving the tally.
        self.assertIn("never DEFECT): supplied/cpu.", rendered)
        self.assertIn("native_region=2 native_deferred=1", ledger.describe_ops(entry_ops))
        # An entry recorded before the admitted set was one is compared with this one: the delta says that a pair
        # that moved to a native state is a change of the admitted set, not of the catalogs.
        previous = {"tag": "older", "timestamp": "t0", "recorder_version": "3",
                    "rows": {"supplied": {"cpu": {"state": "ADMITTED_UNTESTED"}}}}
        current = {**entry_ops, "recorder_version": ledger.RECORDER_VERSION}
        delta = "\n".join(ledger.ops_delta_section(current, previous))
        self.assertIn("recorded by recorder version 3, which counted a SUPPLY or NATIVE_DEFERRED cell as admitted", delta)
        self.assertIn("- supplied/cpu: ADMITTED_UNTESTED -> NATIVE_REGION", delta)
        same = "\n".join(ledger.ops_delta_section(current, {**previous, "recorder_version": ledger.RECORDER_VERSION}))
        self.assertNotIn("recorded by recorder version", same)
        self.assertIn("recorded by recorder version legacy",
                      "\n".join(ledger.ops_delta_section(current, {k: v for k, v in previous.items()
                                                                   if k != "recorder_version"})))

    def test_delegation_delta_ignores_dict_key_order_but_not_real_changes(self):
        provider = {"call": "delegate", "args": ["oneDNN", "ENGINE_X"], "file": "helpers.cpp"}
        reordered = {"args": ["oneDNN", "ENGINE_X"], "call": "delegate", "file": "helpers.cpp"}
        self.assertEqual(provider, reordered)  # same dict; just a different literal key order
        changed = {"call": "delegate", "args": ["oneDNN", "ENGINE_Y"], "file": "helpers.cpp"}
        before = {"tag": "before",
                  "platforms": {"vendor": {"helpers": {}, "providers": [], "mappings": [provider]}}}
        after_reordered = {"tag": "after",
                           "platforms": {"vendor": {"helpers": {}, "providers": [], "mappings": [reordered]}}}
        after_changed = {"tag": "after2",
                        "platforms": {"vendor": {"helpers": {}, "providers": [], "mappings": [changed]}}}
        delta = "\n".join(source.source_delta(after_reordered, before))
        self.assertIn("No change.", delta)
        self.assertNotIn("gained", delta)
        self.assertNotIn("lost", delta)
        delta2 = "\n".join(source.source_delta(after_changed, before))
        self.assertIn("provider/mapping expressions gained (1)", delta2)
        self.assertIn("provider/mapping expressions lost (1)", delta2)

    def test_case_identity_tier5_delegation_catalog_parity(self):
        # DelegationCatalogParityTest's @ParameterizedTest(name = "{0}/{3}/{4}") puts the device
        # token verbatim first -- unlike CASE_TIER1's lane, no alias table translates it, so a
        # mixed-case ("oneDNN"), all-lowercase ("acl") and underscored ("cudnn_delegation_eager")
        # vendor token all round-trip unchanged.
        self.assertEqual(("oneDNN", "add", "F32"),
                          ledger.case_identity_from_display_name(
                              "DelegationCatalogParityTest", "oneDNN/add/FLOAT"))
        self.assertEqual(("acl", "add", "I32"),
                          ledger.case_identity_from_display_name(
                              "DelegationCatalogParityTest", "acl/add/INT32"))
        self.assertEqual(("cudnn_delegation_eager", "batch_to_space", "BF16"),
                          ledger.case_identity_from_display_name(
                              "DelegationCatalogParityTest", "cudnn_delegation_eager/batch_to_space/BFLOAT16"))

    def test_case_identity_tier1_kernelspec_legacy_identity_parity(self):
        # KernelSpecLegacyIdentityParityTest.LegacyCase#toString(): "<lane>/legacy_<family
        # lowercase>_<opNum>/<DTYPE_ENUM>/<verdict>" -- the full-sweep ledger stage's new provider
        # for bare legacy/<FAMILY>/<opNumber> native identities with no KernelSpec row (hasRow==0).
        # Same CASE_TIER1 shape every other lane-row-dtype class uses, no new regex needed.
        self.assertEqual(("cpu_mlir", "legacy_scalar_7", "F32"),
                          ledger.case_identity_from_display_name(
                              "KernelSpecLegacyIdentityParityTest", "CPU_MLIR/legacy_scalar_7/FLOAT/EMIT"))
        self.assertEqual(("triton", "legacy_pairwise_transform_same_1", "I64"),
                          ledger.case_identity_from_display_name(
                              "KernelSpecLegacyIdentityParityTest",
                              "TRITON/legacy_pairwise_transform_same_1/LONG/EMIT"))
        # A negative native opNum is spelled "m<magnitude>" (never "-<magnitude>", which would
        # fall outside CASE_TIER1_RE's row-name character class [a-z][a-z0-9_]*).
        self.assertEqual(("openvino", "legacy_reduce3_m1", "F64"),
                          ledger.case_identity_from_display_name(
                              "KernelSpecLegacyIdentityParityTest", "OPENVINO/legacy_reduce3_m1/DOUBLE/EMIT"))
        # A class not in CASE_TIER1_CLASSES never resolves this shape, same precedent as every
        # other tier-exclusivity check in this file.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "SomeOtherTest", "CPU_MLIR/legacy_scalar_7/FLOAT/EMIT"))
        # Row names in real ~/.dl4j/test-results records are not always
        # CASE_TIER1's snake_case shape. "lstmLayer" is camelCase; the legacy transform-op family
        # rows carry an embedded "/" of their own ("transform_strict/Erf" is ONE row token, split
        # from the rest only by partitioning off the first and last "/", never by a character class).
        self.assertEqual(("oneDNN", "lstmLayer", "F32"),
                          ledger.case_identity_from_display_name("DelegationCatalogParityTest", "oneDNN/lstmLayer/FLOAT"))
        self.assertEqual(("oneDNN", "transform_strict/Erf", "F64"),
                          ledger.case_identity_from_display_name(
                              "DelegationCatalogParityTest", "oneDNN/transform_strict/Erf/DOUBLE"))
        # A display name this shaped is only ever CASE_TIER5 for a class registered for it -- a
        # class not in CASE_TIER5_CLASSES never resolves it, even though the grammar happens to be
        # the same "<word>/<word>/<WORD>" shape CASE_TIER1 also matches.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "KernelSpecLaneRowParityTest", "oneDNN/add/FLOAT"))
        # An unrecognized dtype token never guesses.
        self.assertIsNone(ledger.case_identity_from_display_name(
            "DelegationCatalogParityTest", "oneDNN/add/NOT_A_DTYPE"))

    def test_delegation_abort_and_skip_never_credit_confirmed(self):
        with tempfile.TemporaryDirectory(prefix="ledger-delegation-abort-") as root:
            results = Path(root) / "results-1.jsonl"
            records = [
                # The ONE abort reason DelegationCatalogParityTest.java's own assumeTrue(helperRan,
                # ...) uses for a real per-case vendor decline.
                {"type": "test", "testClass": "x.DelegationCatalogParityTest",
                 "testMethod": "delegationMatchesNative", "displayName": "oneDNN/add/FLOAT",
                 "status": "ABORT", "durationMs": 1,
                 "error": "add/F32: onednn helper did not actually run with the engine enabled (not exercised)"},
                # A harness-side "can't build this case at all" abort -- carries no vendor-specific
                # decline signal (every vendor's case for this row would abort identically).
                {"type": "test", "testClass": "x.DelegationCatalogParityTest",
                 "testMethod": "delegationMatchesNative", "displayName": "acl/mul/FLOAT",
                 "status": "ABORT", "durationMs": 1,
                 "error": "mul: NEEDS_BUILDER -- no generic recipe; the shared KernelCatalogConstruction "
                          "recipe has no generic eager construction for this row yet"},
                # @Disabled / testDisabled -- status SKIP, never even reaches the tallies.
                {"type": "test", "testClass": "x.DelegationCatalogParityTest",
                 "testMethod": "delegationMatchesNative", "displayName": "MPS/sub/FLOAT",
                 "status": "SKIP", "durationMs": 0},
                {"type": "test", "testClass": "x.DelegationCatalogParityTest",
                 "testMethod": "delegationMatchesNative", "displayName": "cudnn_delegation_eager/div/FLOAT",
                 "status": "PASS", "durationMs": 1},
            ]
            results.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            tallies, seen, attributed = ledger.scan_delegation_case_results([results])
            # SKIP is filtered before class/identity attribution, exactly like scan_case_results_store
            # filters ABORT/SKIP both -- only here PASS/FAIL/ABORT all count as "seen".
            self.assertEqual(3, seen["DelegationCatalogParityTest"])
            self.assertEqual(3, attributed["DelegationCatalogParityTest"])
            self.assertEqual(1, tallies[("oneDNN", "add")]["declined"])
            self.assertEqual(0, tallies[("oneDNN", "add")]["pass"])
            self.assertEqual(0, tallies[("oneDNN", "add")]["fail"])
            self.assertEqual({"F32"}, tallies[("oneDNN", "add")]["dtypes_declined"])
            self.assertEqual(1, tallies[("acl", "mul")]["aborted_other"])
            self.assertEqual(0, tallies[("acl", "mul")]["declined"])
            self.assertEqual(1, tallies[("cudnn_delegation_eager", "div")]["pass"])
            self.assertNotIn(("MPS", "sub"), tallies)

            # Fed back through compute_delegation_grid_states: a row admitted for a vendor with
            # only an ABORT-declined case (no PASS) must stay ADMITTED_UNTESTED, never CONFIRMED --
            # mirrors compute_ops_states never promoting a lane whose tally has no "pass".
            grid, summary, _vendors, _rows = ledger.compute_delegation_grid_states(
                admitted_rows={"oneDNN": {"add"}}, admitted_dtypes={"oneDNN": {"add": {"F32"}}},
                eager_rows={}, decline_rows={}, decline_reason={}, vendors_seen={"oneDNN"},
                census_rows={}, case_tallies=tallies)
            self.assertEqual("ADMITTED_UNTESTED", grid["add"]["oneDNN"]["state"])
            self.assertEqual(0, grid["add"]["oneDNN"]["case_pass"])
            self.assertIn("declined at runtime for: F32", grid["add"]["oneDNN"]["note"])

    def test_delegation_grid_six_states(self):
        # Real producer shapes (KernelLaneCoverage.cpp): oneDNN admits "add"/F32, HAND_WRITTEN-maps
        # it too, and declined "mul" at least once; acl admits "div"/I32 and "sqrt"/F32. Every other
        # VENDOR_DIRECTORY_ALIASES vendor (Accelerate, MPS, cudnn/cusolver/miopen_delegation_eager)
        # has ZERO records anywhere in this catalog -- never observed compiled into any run.
        text = (
            "COVERAGE_DELEGATION_EAGER oneDNN 6 add HAND_WRITTEN\n"
            "COVERAGE_DELEGATION_EAGER_DTYPE oneDNN 6 add F32\n"
            "COVERAGE_DELEGATION_DECLINE oneDNN 6 mul count=1 shape too small\n"
            "COVERAGE_DELEGATION_EAGER_DTYPE acl 3 div I32\n"
            "COVERAGE_DELEGATION_EAGER_DTYPE acl 3 sqrt F32\n"
        )
        catalog = entry(text)
        admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen = \
            ledger.merge_delegation_catalogs({"nd4j-native": catalog})
        self.assertEqual({"oneDNN", "acl"}, vendors_seen)
        self.assertEqual({"add"}, admitted_rows["oneDNN"])
        self.assertEqual({"div", "sqrt"}, admitted_rows["acl"])
        self.assertEqual({"mul"}, decline_rows["oneDNN"])
        self.assertEqual("shape too small", decline_reason[("oneDNN", "mul")])

        # delegation-src census: oneDNN's source maps "sub" (a row the runtime catalog above never
        # mentions at all) -- real evidence the vendor considered it, distinct from a row neither
        # census nor runtime ever names (DECLINED vs UNMAPPED).
        census_entry = {"platforms": {"mkldnn": {"helpers": {"sub@ENGINE_X": {"rows": ["sub"]}}}}}
        census_rows = ledger.census_delegation_rows(census_entry)
        self.assertEqual({"sub"}, census_rows["oneDNN"])

        tally_add = ledger.new_delegation_case_tally()
        tally_add["pass"], tally_add["dtypes_pass"] = 1, {"F32"}
        tally_sqrt = ledger.new_delegation_case_tally()
        tally_sqrt["fail"], tally_sqrt["dtypes_fail"] = 1, {"F32"}
        case_tallies = {("oneDNN", "add"): tally_add, ("acl", "sqrt"): tally_sqrt}

        grid, summary, vendors, rows = ledger.compute_delegation_grid_states(
            admitted_rows, admitted_dtypes, eager_rows, decline_rows, decline_reason, vendors_seen,
            census_rows, case_tallies)
        self.assertEqual({"add", "mul", "sub", "div", "sqrt"}, set(rows))
        self.assertEqual(7, len(vendors))  # all VENDOR_DIRECTORY_ALIASES vendors, even unseen ones

        self.assertEqual("CONFIRMED", grid["add"]["oneDNN"]["state"])
        self.assertEqual("DECLINED", grid["mul"]["oneDNN"]["state"])
        self.assertEqual("shape too small", grid["mul"]["oneDNN"]["note"])
        self.assertEqual("DECLINED", grid["sub"]["oneDNN"]["state"])  # census-only, no decline record
        self.assertEqual("UNMAPPED", grid["div"]["oneDNN"]["state"])  # acl's row; oneDNN has nothing
        self.assertEqual("UNMAPPED", grid["sqrt"]["oneDNN"]["state"])
        self.assertEqual("ADMITTED_UNTESTED", grid["div"]["acl"]["state"])
        self.assertEqual(["I32"], grid["div"]["acl"]["admitted_dtypes"])
        self.assertEqual("DEFECT", grid["sqrt"]["acl"]["state"])
        self.assertEqual("UNMAPPED", grid["add"]["acl"]["state"])  # oneDNN's row; acl has nothing
        for vendor in ("Accelerate", "MPS", "cudnn_delegation_eager", "cusolver_delegation_eager",
                       "miopen_delegation_eager"):
            for row in ("add", "mul", "sub", "div", "sqrt"):
                self.assertEqual("NOT_RUNNABLE", grid[row][vendor]["state"],
                                 f"{row}/{vendor} should be NOT_RUNNABLE: vendor has zero evidence anywhere")
        self.assertEqual({"CONFIRMED": 1, "DECLINED": 2, "UNMAPPED": 2}, summary["oneDNN"])
        self.assertEqual({"UNMAPPED": 3, "ADMITTED_UNTESTED": 1, "DEFECT": 1}, summary["acl"])
        self.assertEqual({"NOT_RUNNABLE": 5}, summary["Accelerate"])

        entry_grid = {"timestamp": "t", "tag": "fixture", "catalog_sources": {"nd4j-native": "cat-1"},
                      "census_source": None, "results_files": [], "case_evidence_classes_seen": {},
                      "case_evidence_classes_attributed": {}, "vendors": vendors, "rows": grid,
                      "vendor_summary": summary}
        with tempfile.TemporaryDirectory(prefix="ledger-delegation-grid-") as out:
            ledger.render_delegation_grid_markdown(Path(out), entry_grid, None)
            rendered = (Path(out) / "latest-delegation.md").read_text()
        self.assertIn("| oneDNN | 1 | 0 | 0 | 2 | 2 | 0 | 5 |", rendered)
        self.assertIn("| Accelerate | 0 | 0 | 0 | 0 | 0 | 5 | 5 |", rendered)
        self.assertIn("| add | oneDNN | CONFIRMED | F32 | 1/0 | PASS dtypes: F32 |", rendered)
        self.assertIn("| sqrt | acl | DEFECT | F32 | 0/1 | FAIL dtypes: F32 |", rendered)
        self.assertIn("| div | oneDNN | UNMAPPED |", rendered)

    def test_primitive_identity_kernel_primitive_value_and_conformance(self):
        # KernelPrimitiveValueTest.Case.label(lane): CASE_TIER3's own 5-token shape, but unlike
        # case_identity_from_display_name this also keeps the family and primitive tokens.
        self.assertEqual(("triton", "EXPR", "log1p", "F32", "log1p"),
                          ledger.primitive_identity_from_display_name(
                              "KernelPrimitiveValueTest", "triton/EXPR/log1p/F32/log1p"))
        # A MIXED-family variant primitive token keeps its own ".withF16" suffix verbatim (no
        # alias table invents a base name); only the dtype token's own suffix is stripped.
        self.assertEqual(("cpu_mlir", "MIXED", "add.withF16", "BF16", "add"),
                          ledger.primitive_identity_from_display_name(
                              "KernelPrimitiveValueTest", "cpu_mlir/MIXED/add.withF16/BF16.native/add"))
        # "native" is the reference execution (the baseline): its primitive evidence is a column too.
        self.assertEqual(("native", "EXPR", "log1p", "F32", "log1p"), ledger.primitive_identity_from_display_name(
            "KernelPrimitiveValueTest", "native/EXPR/log1p/F32/log1p"))
        # Wrong token count never guesses.
        self.assertIsNone(ledger.primitive_identity_from_display_name(
            "KernelPrimitiveValueTest", "triton/add/F32/DECLINE"))

        # KernelPrimitiveConformanceTest / KernelPrimitiveAllLaneConformanceTest's witnessed cases
        # use CASE_TIER4's own shape, keeping the family and primitive tokens CASE_TIER4 itself
        # discards (it only needs lane/row/dtype for the `ops` ledger).
        self.assertEqual(("triton", "EXPR", "add", "F32", "add"),
                          ledger.primitive_identity_from_display_name(
                              "KernelPrimitiveConformanceTest", "TRITON/EXPR/add/FLOAT/add"))
        self.assertEqual(("nvrtc", "TENSOR", "reduce", "F64", "reduce_sum"),
                          ledger.primitive_identity_from_display_name(
                              "KernelPrimitiveAllLaneConformanceTest", "NVRTC/TENSOR/reduce/DOUBLE/reduce_sum"))
        # A case that fell back to CASE_TIER1's shape (no witness tag) carries no primitive
        # identity at all -- intentionally not matched here, unlike case_identity_from_display_name.
        self.assertIsNone(ledger.primitive_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "TRITON/add/FLOAT/CENTRAL_TYPED_ADMISSION"))
        # A census-only engine with no LaneUnderTest mapping is a real cell this heuristic cannot
        # place -- never a guess.
        self.assertIsNone(ledger.primitive_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "glow/add/FLOAT/DECLINE"))
        # A 5-token name whose 2nd token is neither EXPR nor TENSOR is not the CASE_TIER4 shape.
        self.assertIsNone(ledger.primitive_identity_from_display_name(
            "KernelPrimitiveConformanceTest", "TRITON/SIZE/add/FLOAT/add"))
        # Classes outside PRIMITIVE_CLASSES carry no primitive identity via this function.
        self.assertIsNone(ledger.primitive_identity_from_display_name(
            "KernelSpecLaneRowParityTest", "TRITON/add/FLOAT/CENTRAL_TYPED_ADMISSION"))

    def test_enumerate_kernelspec_primitives_synthetic_headers(self):
        with tempfile.TemporaryDirectory(prefix="kernelspec-enum-") as root:
            root_path = Path(root)
            (root_path / "KernelExpr.h").write_text(
                "namespace kernelspec {\n"
                "enum class ExprOp : uint8_t {\n"
                "  // leaves\n"
                "  INPUT = 0,\n"
                "  SCALAR_PARAM,\n"
                "  // a << n: the low bits(T) bits of a * 2^n, 0 once n >= bits(T).\n"
                "  SHL,\n"
                "  /* block comment, with a comma, too */\n"
                "  CONVERT\n"
                "};\n"
                "enum class SelectCompareIdiom { NONE, MAX, MIN, MAX_SWAPPED };\n",
                encoding="utf-8")
            (root_path / "KernelTemplates.h").write_text(
                "enum class TensorOp : uint8_t {\n"
                "  WIDEN = 0,\n"
                "  NARROW,\n"
                "  IOTA\n"
                "};\n",
                encoding="utf-8")
            # Forward declaration only (no '{' body): must never false-positive as a definition.
            (root_path / "TransientElementwiseRow.h").write_text(
                "enum class TensorOp : uint8_t;\n", encoding="utf-8")
            universe = ledger.enumerate_kernelspec_primitives(root_path)
        self.assertEqual({"input", "scalar_param", "shl", "convert"}, universe["EXPR"])
        self.assertEqual({"widen", "narrow", "iota"}, universe["TENSOR"])

    def test_enumerate_kernelspec_primitives_real_repo_counts(self):
        # Regression anchor as of this primitives ledger's introduction (grep
        # libnd4j/include/graph/kernelspec/{KernelExpr.h,KernelTemplates.h}); a deliberate
        # primitive addition/removal should bump these numbers, not silently drift.
        universe = ledger.enumerate_kernelspec_primitives()
        # 80: ExprOp::SQRT_SEED appended after CONVERT (KernelExpr.h; the lane's unrounded square root that
        # SQRT composes from). 81: ExprOp::OUTPUT_EXTENT appended after SQRT_SEED (the extent of an output axis,
        # the leaf beside OUTPUT_COORD). 84: ExprOp::LOG10 and ExprOp::LOG2 (ADR-0196's base-10 / base-2 logarithm
        # compositions) and ExprOp::INPUT_LAST_AXIS_AT appended after OUTPUT_EXTENT. 87: ExprOp::INPUT_EXTENT,
        # ExprOp::ARG_PARAM and ExprOp::SCALAR_INTEGRAL appended after INPUT_LAST_AXIS_AT (P1+P2 stage 1, ruling 9d592b03).
        # 89: ExprOp::WORDS_TO_64 and ExprOp::HIGH_WORD_64 appended after SCALAR_INTEGRAL (the 64-bit word pair).
        self.assertEqual(89, len(universe["EXPR"]))
        self.assertIn("high_word_64", universe["EXPR"])  # last enumerator, no trailing comma in source
        # 22: TensorOp::PAD appended after IOTA (KernelTemplates.h; the optional token an
        # expanded REDUCE pads a non-power-of-two presented last axis with). 27: the U26 unit 2 whole-space norm
        # primitives WINDOW, TREE_FOLD, GATHER_ROW, CLASS_POSITION (ADR-0184's addendum) and HALVING_LOOP appended after
        # PAD (KernelLaneTables.h).
        self.assertEqual(27, len(universe["TENSOR"]))
        self.assertIn("log1p", universe["EXPR"])
        self.assertIn("convert", universe["EXPR"])
        self.assertIn("sqrt_seed", universe["EXPR"])
        self.assertIn("output_extent", universe["EXPR"])
        self.assertIn("log10", universe["EXPR"])
        self.assertIn("log2", universe["EXPR"])
        self.assertIn("input_last_axis_at", universe["EXPR"])  # last enumerator, no trailing comma in source
        self.assertIn("iota", universe["TENSOR"])
        self.assertIn("pad", universe["TENSOR"])
        for op in ("window", "tree_fold", "gather_row", "class_position"):
            self.assertIn(op, universe["TENSOR"])
        self.assertIn("halving_loop", universe["TENSOR"])  # last enumerator, no trailing comma in source

    def test_scan_primitive_case_results_pass_fail_abort_skip(self):
        with tempfile.TemporaryDirectory(prefix="ledger-primitives-scan-") as root:
            results = Path(root) / "results-1.jsonl"
            records = [
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "triton/EXPR/log1p/F32/log1p", "status": "PASS"},
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "triton/EXPR/log1p/F16/log1p", "status": "FAIL",
                 "error": "reason=mismatch at index 5 expected 1.0 got 2.0"},
                # The fail-closed "never built for this backend artifact" skip: NOT_RUNNABLE.
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "nvrtc/EXPR/log1p/F32/log1p", "status": "ABORT",
                 "error": "Requires lane NVRTC KernelExpr probe on backend artifact nd4j-native"},
                # Any other abort reason is a real, primitive-specific decline: DECLINED.
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "ptx/EXPR/add/F32/add", "status": "ABORT",
                 "error": "shape mismatch, declined for safety"},
                # SKIP (e.g. @Disabled) carries no evidence either way.
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "triton/EXPR/log1p/F32/log1p", "status": "SKIP"},
                # Not one of PRIMITIVE_CLASSES: ignored entirely, never counted as seen.
                {"type": "test", "testClass": "x.KernelSpecLaneRowParityTest",
                 "displayName": "triton/add/FLOAT", "status": "PASS"},
            ]
            results.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            tallies, fail_reasons, seen, attributed = ledger.scan_primitive_case_results([results])
        self.assertEqual(4, seen["KernelPrimitiveValueTest"])
        self.assertEqual(4, attributed["KernelPrimitiveValueTest"])
        self.assertNotIn("KernelSpecLaneRowParityTest", seen)
        self.assertEqual(1, tallies[("triton", "EXPR", "log1p")]["pass"])
        self.assertEqual(1, tallies[("triton", "EXPR", "log1p")]["fail"])
        self.assertEqual(1, tallies[("nvrtc", "EXPR", "log1p")]["not_runnable"])
        self.assertEqual(0, tallies[("nvrtc", "EXPR", "log1p")]["declined"])
        self.assertEqual(1, tallies[("ptx", "EXPR", "add")]["declined"])
        self.assertEqual(0, tallies[("ptx", "EXPR", "add")]["not_runnable"])
        self.assertEqual({"mismatch at index N expected N.N got N.N": 1},
                          dict(fail_reasons[("triton", "EXPR", "log1p")]))

    def test_compute_primitive_states_five_states_and_defect_dtype_breakdown(self):
        universe = {"EXPR": {"log1p", "add", "sqrt"}, "TENSOR": set()}
        tally_log1p_triton = ledger.new_primitive_case_tally()
        tally_log1p_triton["pass"], tally_log1p_triton["dtypes_pass"] = 1, {"F32"}
        tally_log1p_triton["fail"], tally_log1p_triton["dtypes_fail"] = 1, {"F16"}
        tally_add_ptx = ledger.new_primitive_case_tally()
        tally_add_ptx["declined"], tally_add_ptx["dtypes_declined"] = 1, {"F32"}
        tally_add_nvrtc = ledger.new_primitive_case_tally()
        tally_add_nvrtc["not_runnable"], tally_add_nvrtc["dtypes_not_runnable"] = 1, {"F32"}
        # Both a real decline AND a not-runnable abort, no pass/fail: DECLINED wins -- real probe
        # evidence on at least one dtype outweighs "never probed" evidence on others, mirroring
        # compute_ops_states's own "every cause must be the same token for NOT_RUNNABLE" rule.
        tally_add_vulkan = ledger.new_primitive_case_tally()
        tally_add_vulkan["declined"], tally_add_vulkan["dtypes_declined"] = 1, {"F16"}
        tally_add_vulkan["not_runnable"], tally_add_vulkan["dtypes_not_runnable"] = 1, {"F32"}
        case_tallies = {("triton", "EXPR", "log1p"): tally_log1p_triton,
                        ("ptx", "EXPR", "add"): tally_add_ptx,
                        ("nvrtc", "EXPR", "add"): tally_add_nvrtc,
                        ("vulkan", "EXPR", "add"): tally_add_vulkan}

        grid, summary, lanes, rows = ledger.compute_primitive_states(universe, case_tallies)
        self.assertEqual(["nvrtc", "ptx", "triton", "vulkan"], lanes)
        self.assertEqual({("EXPR", "add"), ("EXPR", "log1p"), ("EXPR", "sqrt")}, set(rows))

        self.assertEqual("DEFECT", grid["EXPR:log1p"]["triton"]["state"])
        self.assertEqual(["F16"], grid["EXPR:log1p"]["triton"]["case_fail_dtypes"])
        self.assertEqual("DEFECT F16", ledger.primitive_cell_label(grid["EXPR:log1p"]["triton"]))
        # sqrt is in the catalog universe but zero evidence on any lane: ADMITTED_UNTESTED
        # everywhere, never silently absent.
        for lane in lanes:
            self.assertEqual("ADMITTED_UNTESTED", grid["EXPR:sqrt"][lane]["state"])
            self.assertTrue(grid["EXPR:sqrt"][lane]["in_universe"])
        self.assertEqual("DECLINED", grid["EXPR:add"]["ptx"]["state"])
        self.assertEqual("NOT_RUNNABLE", grid["EXPR:add"]["nvrtc"]["state"])
        self.assertEqual("DECLINED", grid["EXPR:add"]["vulkan"]["state"])
        # log1p/vulkan: catalog primitive, no evidence on that particular lane.
        self.assertEqual("ADMITTED_UNTESTED", grid["EXPR:log1p"]["vulkan"]["state"])

        self.assertEqual({"DEFECT": 1, "ADMITTED_UNTESTED": 2}, summary["triton"])
        self.assertEqual({"DECLINED": 1, "ADMITTED_UNTESTED": 2}, summary["ptx"])
        self.assertEqual({"NOT_RUNNABLE": 1, "ADMITTED_UNTESTED": 2}, summary["nvrtc"])
        self.assertEqual({"DECLINED": 1, "ADMITTED_UNTESTED": 2}, summary["vulkan"])

    def test_canonicalize_primitive_tallies_maps_cases_onto_catalog_primitives(self):
        universe = {"EXPR": {"add", "tanh"}, "TENSOR": {"take", "contract"}}
        self.assertEqual(("TENSOR", "take"), ledger.resolve_primitive(universe, "TENSOR", "TAKE"))
        self.assertEqual(("TENSOR", "contract"), ledger.resolve_primitive(universe, "LAYOUT", "CONTRACT"))
        self.assertEqual(("EXPR", "add"), ledger.resolve_primitive(universe, "MIXED", "add.withF16"))
        self.assertEqual(("EXPR", "add"), ledger.resolve_primitive(universe, "EXPR", "add~reversed"))
        self.assertEqual(("EXPR", "tanh"), ledger.resolve_primitive(universe, "PROMOTE", "tanh"))
        self.assertEqual(("SHAPE", "empty"), ledger.resolve_primitive(universe, "SHAPE", "empty"))

        upper = ledger.new_primitive_case_tally()
        upper["pass"], upper["dtypes_pass"] = 2, {"F32"}
        layout = ledger.new_primitive_case_tally()
        layout["fail"], layout["dtypes_fail"] = 1, {"F64"}
        mixed = ledger.new_primitive_case_tally()
        mixed["pass"], mixed["dtypes_pass"] = 1, {"F16"}
        tallies, reasons = ledger.canonicalize_primitive_tallies(
            universe,
            {("triton", "TENSOR", "TAKE"): upper, ("triton", "LAYOUT", "CONTRACT"): layout,
             ("triton", "MIXED", "add.withF16"): mixed},
            {("triton", "LAYOUT", "CONTRACT"): collections.Counter({"N wrong element(s)": 1})})
        self.assertEqual(2, tallies[("triton", "TENSOR", "take")]["pass"])
        self.assertEqual({"F64"}, tallies[("triton", "TENSOR", "contract")]["dtypes_fail"])
        self.assertEqual({"F16"}, tallies[("triton", "EXPR", "add")]["dtypes_pass"])
        self.assertEqual({"N wrong element(s)": 1}, dict(reasons[("triton", "TENSOR", "contract")]))
        grid, _summary, _lanes, rows = ledger.compute_primitive_states(universe, tallies)
        self.assertNotIn(("TENSOR", "TAKE"), rows)
        self.assertEqual("CONFIRMED", grid["TENSOR:take"]["triton"]["state"])
        self.assertEqual("DEFECT", grid["TENSOR:contract"]["triton"]["state"])

    def test_expr_name_aliases_resolve_to_enumerators(self):
        # Real repo: exprOpName (impl/KernelExpr.cpp) spellings that differ from the enumerator.
        aliases = ledger.kernelspec_expr_name_aliases()
        self.assertEqual("cmp_eq", aliases["eq"])
        self.assertEqual("const_f", aliases["const"])
        self.assertEqual("scalar_param", aliases["scalar"])
        universe = {"EXPR": {"cmp_eq", "const_f"}, "TENSOR": set()}
        self.assertEqual(("EXPR", "cmp_eq"), ledger.resolve_primitive(universe, "EXPR", "eq", aliases))
        self.assertEqual(("EXPR", "cmp_eq"), ledger.resolve_primitive(universe, "EXPR", "cmp_eq", aliases))
        self.assertEqual(("EXPR", "const_f"), ledger.resolve_primitive(universe, "EXPR", "const", aliases))

    def test_compute_primitive_states_evidence_only_row_outside_universe(self):
        # A family outside {EXPR, TENSOR} (e.g. KernelPrimitiveValueTest's own MIXED/SIZE/...
        # families) is still a real row once evidence names it -- never dropped just because it
        # has no ExprOp/TensorOp catalog backing.
        universe = {"EXPR": set(), "TENSOR": set()}
        tally = ledger.new_primitive_case_tally()
        tally["pass"], tally["dtypes_pass"] = 1, {"BF16"}
        case_tallies = {("cpu_mlir", "MIXED", "add.withF16"): tally}
        grid, summary, lanes, rows = ledger.compute_primitive_states(universe, case_tallies)
        self.assertEqual([("MIXED", "add.withF16")], rows)
        self.assertEqual("CONFIRMED", grid["MIXED:add.withF16"]["cpu_mlir"]["state"])
        self.assertFalse(grid["MIXED:add.withF16"]["cpu_mlir"]["in_universe"])

    def test_render_primitives_markdown_grid_and_defect_reasons(self):
        universe = {"EXPR": {"log1p", "add"}, "TENSOR": set()}
        tally_fail = ledger.new_primitive_case_tally()
        tally_fail["fail"], tally_fail["dtypes_fail"] = 2, {"I8", "I16"}
        grid, summary, lanes, rows = ledger.compute_primitive_states(
            universe, {("triton", "EXPR", "log1p"): tally_fail})
        entry = {"timestamp": "t", "tag": "fixture", "results_files": [],
                 "case_evidence_classes_seen": {}, "case_evidence_classes_attributed": {},
                 "universe": {f: sorted(n) for f, n in universe.items()}, "lanes": lanes,
                 "rows": grid, "lane_summary": summary,
                 "defect_reasons": {"EXPR:log1p": {"triton": {"value mismatch": 2}}}}
        with tempfile.TemporaryDirectory(prefix="ledger-primitives-render-") as out:
            ledger.render_primitives_markdown(Path(out), entry, None)
            rendered = (Path(out) / "latest-primitives.md").read_text()
        self.assertIn("2 ExprOp + 0 TensorOp = 2 primitives", rendered)
        self.assertIn("| triton | 0 | 1 | 1 | 0 | 0 | 2 |", rendered)
        self.assertIn("| EXPR:log1p | DEFECT I16,I8 |", rendered)
        self.assertIn("| EXPR:add | ADMITTED_UNTESTED |", rendered)
        self.assertIn("EXPR:log1p / triton: 2x value mismatch", rendered)

    def test_primitives_cli_end_to_end_and_ledger_kind_whitelist(self):
        with tempfile.TemporaryDirectory(prefix="ledger-primitives-cli-") as root:
            results = Path(root) / "results-1.jsonl"
            records = [
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "triton/EXPR/log1p/F32/log1p", "status": "PASS"},
                {"type": "test", "testClass": "x.KernelPrimitiveValueTest",
                 "displayName": "triton/EXPR/add/F16/add", "status": "FAIL", "error": "reason=boom"},
            ]
            results.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            args = ["primitives", "--results-file", str(results), "--tag", "cli-test", "--ledger-dir", root]
            output = io.StringIO()
            # The census refuses a source tree that changed while it ran; the working tree this suite runs in is
            # edited by other work at any time, so the recording is fed a tree that holds still.
            with contextlib.redirect_stdout(output), patch.object(ledger, "git_info", return_value=STILL_TREE), \
                    patch.object(ledger, "resolve_artifact", return_value=None):
                self.assertEqual(0, ledger.main(args))
                # A second primitives run (and a `read_entries` call any other subcommand would
                # also make) must not choke on the "primitives" kind just appended -- this is
                # the regression this test guards against.
                self.assertEqual(0, ledger.main(args))
            self.assertIn("RECORDED primitives", output.getvalue())
            self.assertTrue((Path(root) / "latest-primitives.md").is_file())
            entries = ledger.read_entries(Path(root) / "ledger.jsonl")
            self.assertEqual(2, len(entries))
            self.assertEqual(["primitives", "primitives"], [e["kind"] for e in entries])
            self.assertEqual(entries[0]["id"], entries[1]["parent_id"])
            rendered = (Path(root) / "latest-primitives.md").read_text()
            self.assertIn("DEFECT", rendered)
            self.assertIn("ExprOp + ", rendered)


SWEEP_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativeDeclarableDtypeSweepTest"


def sweep_line(name, status, error=None, backend="nd4j-native", ts=None, cls=SWEEP_CLASS, method="sweep"):
    record = {"type": "test", "testClass": cls, "testMethod": method, "displayName": name, "status": status,
              "backend": backend}
    if error is not None:
        record["error"] = error
    if ts is not None:
        record["ts"] = ts
    return json.dumps(record)


class NativeSweepWorklistTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="ledger-native-sweep-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _results(self, lines, name="results-1.jsonl"):
        path = self.dir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_parse_failure_every_class_and_message_shape(self):
        for cls in ledger.NATIVE_SWEEP_FAILURE_CLASSES:
            self.assertEqual((cls, "lin_space", "INT32"),
                             ledger.parse_native_sweep_failure(f"{cls}: declarable/lin_space dtype=INT32"))
        self.assertEqual(("OUTPUT_DTYPE_IGNORED", "lin_space", "HALF"), ledger.parse_native_sweep_failure(
            "java.lang.AssertionError: OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=HALF: got INT32"))
        self.assertEqual(("BRAND_NEW", "x", "FLOAT"),
                         ledger.parse_native_sweep_failure("BRAND_NEW: declarable/x dtype=FLOAT"))
        self.assertEqual(("LADDER_MISMATCH", "a", "FLOAT"), ledger.parse_native_sweep_failure(
            "LADDER_MISMATCH: declarable/a dtype=FLOAT; see NO_KERNELSPEC_ROW: declarable/b dtype=INT32"))
        for text in (None, "", 3, "java.lang.NullPointerException", "declarable/foo dtype=FLOAT",
                     "lower: declarable/foo dtype=FLOAT", "CLASS: other/foo dtype=FLOAT", "CLASS: declarable/foo"):
            self.assertIsNone(ledger.parse_native_sweep_failure(text), repr(text))

    def test_results_group_by_class_op_and_distinct_cells(self):
        path = self._results([
            sweep_line("a", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_line("b", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=HALF"),
            sweep_line("c", "FAIL", "NO_KERNELSPEC_ROW: declarable/bar dtype=FLOAT"),
            sweep_line("d", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8"),
            sweep_line("e", "FAIL", "BRAND_NEW: declarable/zed dtype=FLOAT"),
            # the same cell failing in a second case (e.g. narrow + wide run) is still one cell
            sweep_line("f", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8", method="wide"),
            sweep_line("g", "PASS"),
            sweep_line("h", "ABORT"),
        ])
        result = ledger.finalize_native_sweep(ledger.scan_native_sweep_results([path]))["nd4j-native"]
        self.assertEqual({"ABORT": 1, "FAIL": 6, "PASS": 1}, result["cases"])
        self.assertEqual(5, result["failing_cells"])
        self.assertEqual(["NO_KERNELSPEC_ROW", "OUTPUT_DTYPE_IGNORED", "BRAND_NEW"],
                         [c["class"] for c in result["classes"]])
        rows = result["classes"][0]
        self.assertEqual((3, 2), (rows["cells"], rows["ops"]))
        self.assertEqual([("foo", 2, ["FLOAT", "HALF"]), ("bar", 1, ["FLOAT"])],
                         [(i["op"], i["cells"], i["dtypes"]) for i in rows["per_op"]])
        self.assertEqual(1, result["classes"][1]["cells"])

    def test_newest_result_per_case_supersedes_and_other_inputs_are_ignored(self):
        path = self._results([
            sweep_line("a", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT", ts="2026-11-09T01:00:00Z"),
            sweep_line("a", "PASS", ts="2026-11-09T02:00:00Z"),
            sweep_line("b", "PASS", ts="2026-11-09T01:00:00Z"),
            sweep_line("b", "FAIL", "NONDETERMINISTIC: declarable/bar dtype=FLOAT", ts="2026-11-09T02:00:00Z"),
            sweep_line("x", "FAIL", "NO_KERNELSPEC_ROW: declarable/zzz dtype=FLOAT", cls="x.OtherTest"),
            json.dumps({"type": "milestone", "testClass": SWEEP_CLASS}),
            "not json",
        ])
        result = ledger.finalize_native_sweep(ledger.scan_native_sweep_results([path]))["nd4j-native"]
        self.assertEqual(1, result["failing_cells"])
        self.assertEqual([("NONDETERMINISTIC", 1)], [(c["class"], c["cells"]) for c in result["classes"]])

    def test_failures_without_prefix_are_unclassified_and_backends_separate(self):
        path = self._results([
            sweep_line("a", "FAIL", "java.lang.IllegalStateException: boom"),
            sweep_line("b", "FAIL"),
            sweep_line("c", "FAIL", "NO_OUTPUTS: declarable/foo dtype=FLOAT", backend="nd4j-cuda-12.9"),
        ])
        result = ledger.finalize_native_sweep(ledger.scan_native_sweep_results([path]))
        self.assertEqual({"nd4j-native", "nd4j-cuda-12.9"}, set(result))
        self.assertEqual((2, 2), (result["nd4j-native"]["unclassified"], result["nd4j-native"]["failing_cells"]))
        self.assertEqual([], result["nd4j-native"]["classes"])
        self.assertEqual(1, result["nd4j-cuda-12.9"]["failing_cells"])

    def test_tee_log_failures_dedupe_and_rollup_lines_stay_planned_or_informational(self):
        log = self.dir / "sweep.log"
        log.write_text("\n".join([
            "[INFO] Running org.x.NativeDeclarableDtypeSweepTest",
            "NATIVE_SWEEP_NO_KERNELSPEC_ROW declarable/foo cells=4114",
            "NATIVE_SWEEP_NO_KERNELSPEC_ROW declarable/bar cells=3",
            "NATIVE_SWEEP_NEEDS_BUILDER declarable/baz cells=26",
            "NATIVE_SWEEP_OUTPUT_DTYPE_DRIVEN declarable/lin_space cells=12",
            "\x1b[31m[ERROR]\x1b[0m   Sweep.case[1] OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8 requested",
            "java.lang.AssertionError: OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8: got INT32",
            "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=HALF",
        ]), encoding="utf-8")
        result = ledger.finalize_native_sweep(ledger.scan_native_sweep_logs([log], "nd4j-native"))["nd4j-native"]
        # the roll-up lines are not failures, and are not counted as failing cells
        self.assertEqual(2, result["failing_cells"])
        self.assertEqual([("OUTPUT_DTYPE_IGNORED", 2, 1)],
                         [(c["class"], c["cells"], c["ops"]) for c in result["classes"]])
        self.assertEqual([("NO_KERNELSPEC_ROW", 4117, 2), ("NEEDS_BUILDER", 26, 1)],
                         [(c["class"], c["cells"], c["ops"]) for c in result["planned"]])
        self.assertEqual("foo", result["planned"][0]["per_op"][0]["op"])
        self.assertEqual([("OUTPUT_DTYPE_DRIVEN", 12, 1)],
                         [(c["class"], c["cells"], c["ops"]) for c in result["informational"]])

    def test_results_and_log_evidence_union_for_one_backend(self):
        path = self._results([sweep_line("a", "FAIL", "LADDER_MISMATCH: declarable/foo dtype=FLOAT")])
        log = self.dir / "sweep.log"
        log.write_text("LADDER_MISMATCH: declarable/foo dtype=HALF\n", encoding="utf-8")
        acc = ledger.scan_native_sweep_results([path])
        ledger.scan_native_sweep_logs([log], "nd4j-native", acc)
        result = ledger.finalize_native_sweep(acc)["nd4j-native"]
        self.assertEqual(2, result["failing_cells"])
        self.assertEqual({"FAIL": 1}, result["cases"])

    def _entry(self, backends, tag="t"):
        return {"timestamp": "2026-11-10T00:00:00Z", "tag": tag, "results_files": ["r"], "log_files": [],
                "backends": backends}

    def test_render_markdown_and_delta(self):
        before = self._entry(ledger.finalize_native_sweep(ledger.scan_native_sweep_results([self._results([
            sweep_line("a", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_line("b", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=HALF"),
            sweep_line("c", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8"),
            sweep_line("d", "FAIL", "boom")]), ])), tag="before")
        after = self._entry(ledger.finalize_native_sweep(ledger.scan_native_sweep_results([self._results([
            sweep_line("a", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_line("c", "PASS")], name="results-2.jsonl")])), tag="after")
        after["git"] = before["git"] = {"sha": "abc", "dirty": False}
        out = self.dir / "out"
        with patch.object(ct, "lineage_header", return_value=["<lineage>"]):
            ledger.render_native_sweep_markdown(out, after, before)
        rendered = (out / "latest-native-sweep.md").read_text()
        self.assertIn("| NO_KERNELSPEC_ROW | 1 | 1 |", rendered)
        self.assertIn("- `foo` cells=1 dtypes=FLOAT", rendered)
        self.assertIn("- nd4j-native / NO_KERNELSPEC_ROW: 2 -> 1 failing cells", rendered)
        self.assertIn("- nd4j-native / OUTPUT_DTYPE_IGNORED: 1 -> 0 failing cells", rendered)
        self.assertIn(f"- nd4j-native / {ledger.NATIVE_SWEEP_UNCLASSIFIED}: 1 -> 0 failing cases", rendered)

    def test_delta_without_previous_is_a_baseline(self):
        self.assertIn("establishes the baseline", "\n".join(ledger.native_sweep_delta_section(self._entry({}), None)))

    def test_cli_end_to_end_show_diff_and_kind_whitelist(self):
        results = self._results([
            sweep_line("a", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_line("b", "FAIL", "NO_KERNELSPEC_ROW: declarable/bar dtype=FLOAT"),
            sweep_line("c", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8")])
        ledger_dir = self.dir / "ledger"
        args = ["native-sweep", "--results-file", str(results), "--tag", "cli", "--ledger-dir", str(ledger_dir)]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(0, ledger.main(args))
            self.assertEqual(0, ledger.main(args))  # a second read_entries must accept the new kind
        self.assertIn("RECORDED native-sweep backends=1 failing_cells=3 NO_KERNELSPEC_ROW=2 OUTPUT_DTYPE_IGNORED=1",
                      output.getvalue())
        entries = ledger.read_entries(ledger_dir / "ledger.jsonl")
        self.assertEqual(["native-sweep", "native-sweep"], [e["kind"] for e in entries])
        self.assertEqual(entries[0]["id"], entries[1]["parent_id"])
        self.assertIn("NO_KERNELSPEC_ROW", (ledger_dir / "latest-native-sweep.md").read_text())
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(0, ledger.main(["show", "--kind", "native-sweep", "--ledger-dir", str(ledger_dir)]))
            self.assertEqual(0, ledger.main(["diff", "--kind", "native-sweep", "--from", "1", "--to", "2",
                                             "--ledger-dir", str(ledger_dir)]))
        self.assertIn("=== native-sweep ===", shown.getvalue())
        self.assertIn("failing_cells=3", shown.getvalue())
        self.assertIn("No per-class failing-cell changes.", shown.getvalue())

    def test_cli_rejects_log_without_backend_and_missing_inputs(self):
        log = self.dir / "sweep.log"
        log.write_text("NO_OUTPUTS: declarable/foo dtype=FLOAT\n", encoding="utf-8")
        results = self._results([sweep_line("a", "PASS")])
        ledger_dir = self.dir / "ledger"
        common = ["--results-file", str(results), "--ledger-dir", str(ledger_dir)]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(2, ledger.main(["native-sweep", "--log", str(log)] + common))
            self.assertEqual(2, ledger.main(["native-sweep", "--results-file", str(self.dir / "nope.jsonl"),
                                             "--ledger-dir", str(ledger_dir)]))
        self.assertIn("--log-backend is required", err.getvalue())
        self.assertIn("do not exist", err.getvalue())
        self.assertFalse((ledger_dir / "ledger.jsonl").exists())
        ok = io.StringIO()
        with contextlib.redirect_stdout(ok):
            self.assertEqual(0, ledger.main(["native-sweep", "--log", str(log), "--log-backend", "nd4j-native"] + common))
        entry = ledger.read_entries(ledger_dir / "ledger.jsonl")[0]
        self.assertEqual(1, entry["backends"]["nd4j-native"]["failing_cells"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

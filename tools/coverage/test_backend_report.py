#!/usr/bin/env python3
"""Unit tests for backend_report.py on a synthetic (artifact, lane) model.

Run: cd tools/coverage && python3 -m unittest -v test_backend_report
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import op_coverage as oc  # noqa: E402
import backend_report as br  # noqa: E402
import coverage_trend  # noqa: E402


# --------------------------------------------------------------------------- synthetic fixtures
#
# Self-contained (not imported from test_op_coverage.py) so this test file stays stable while
# other agents edit op_coverage.py/test_op_coverage.py concurrently; it only depends on the
# documented census/ledger JSON schema, exercised through the real oc.build_model().

def identity(key, row, dtypes, primary=None, kind="DECLARABLE"):
    return {"identity": key, "kind": kind, "primary": primary or key,
            "nativeDtypeMask": ",".join(dtypes), "nativeDtypeAuthority": "NATIVE_INPUT0_DESCRIPTOR", "row": row}


def cell(lane, key, dtype, admitted, verdict, cause="", reason="", declared=True, route=None):
    c = {"lane": lane, "identity": key, "dtype": dtype, "declared": declared, "admitted": admitted,
         "executed": False, "executionEvidence": "NOT_OBSERVED", "productionAdmitted": admitted,
         "typedProbeVerified": admitted, "emitted": admitted, "buildVerified": admitted, "cached": False,
         "verdict": verdict, "cause": cause, "reason": reason}
    if route is not None:
        c["route"] = route
    return c


def census(artifact, lanes, identities, cells, lane_kinds=None, issues=0):
    native = {"schemaVersion": 1, "primaryCount": len(identities), "legacyCount": 0,
              "denominator": len(identities), "identities": identities, "cells": cells}
    lines = ["COVERAGE_LANES " + ",".join(lanes)]
    for lane, kind in (lane_kinds or {}).items():
        lines.append(f"COVERAGE_LANE_KIND {lane} {kind}")
    return {"schema": oc.CENSUS_SCHEMA, "schemaVersion": oc.SCHEMA_VERSION, "artifact": artifact,
            "nativeOpsClass": "Nd4j" + artifact, "backendClass": "Backend", "buildFingerprint": "fp-" + artifact,
            "createdAt": "2026-10-25T00:00:00Z", "catalogIssueCount": issues, "native": native,
            "report": "\n".join(lines) + "\n"}


def ledger_record(artifact, test, status, cells):
    # Mirrors test_op_coverage.py's own ledger_record() auto-stamp: a real ledger always
    # carries a buildFingerprint matching its artifact's census (this file's census() above
    # always sets "fp-" + artifact), so every fixture here needs the same stamp or it reads
    # as legacy/unstamped evidence under ADR-0151 section 3 and is excluded from the merge.
    stamped = [dict(c, buildFingerprint=c.get("buildFingerprint", "fp-" + artifact)) for c in cells]
    return {"schema": oc.LEDGER_SCHEMA, "schemaVersion": oc.SCHEMA_VERSION, "artifact": artifact,
            "test": test, "status": status, "cells": stamped}


def exec_cell(lane, key, dtype, executed=1, failed=0, failure="", mode="EMIT"):
    return {"lane": lane, "identity": key, "dtype": dtype, "mode": mode, "executed": executed,
            "failed": failed, "failure": failure}


class Fixture:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def close(self):
        self._tmp.cleanup()

    def put_census(self, doc, name=None):
        path = self.dir / (name or f"census-{doc['artifact']}.json")
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def put_ledger(self, records, name="ledger-cpu-1.jsonl"):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path


# Two lanes: cpu_mlir (LOWERING, "own kernel" lane) and onednn_graph (DELEGATION, route-tracked).
# Each exercises a different cell status so every bucket in _status_breakdown is covered on at
# least one lane: EXECUTED_PASS, DECLINED, ADMITTED_UNTESTED, EXECUTED_TEST_FAILED,
# DEVICE_UNVERIFIED, NO_ROW, EXECUTED_FAIL, EXECUTED_UNADMITTED, UNLISTED.
IDENTITIES = [
    identity("declarable/Add", "add", ["F32", "F16"]),
    identity("declarable/Sub", "sub", ["F32"]),
    identity("declarable/Div", "div", ["F32"]),
    identity("declarable/Pow", "pow", ["F32"]),
    identity("legacy/BROADCAST/0", "mul", ["F32"], primary="Mul", kind="LEGACY"),
]

CPU_MLIR_CELLS = [
    cell("cpu_mlir", "declarable/Add", "F32", True, "CENTRAL_TYPED_ADMISSION"),
    cell("cpu_mlir", "declarable/Add", "F16", False, "DECLINE", cause="TOKEN_MISSING:add_half",
         reason="no half token"),
    cell("cpu_mlir", "declarable/Sub", "F32", True, "CENTRAL_TYPED_ADMISSION"),
    cell("cpu_mlir", "declarable/Div", "F32", True, "CENTRAL_TYPED_ADMISSION"),
    cell("cpu_mlir", "declarable/Pow", "F32", False, "DEVICE_BUILD_UNVERIFIED", cause="DEVICE_LIMIT",
         reason="needs ACL NEON runtime; verified on arm-cpu-01"),
    cell("cpu_mlir", "legacy/BROADCAST/0", "F32", False, "DECLINE", cause="NO_ROW", reason="NO_ROW",
         declared=False),
]

ONEDNN_CELLS = [
    # A native supply is exported admitted=false (ADR-0184): reported beside admission, never as it.
    cell("onednn_graph", "declarable/Add", "F32", False, "SUPPLY", cause="NATIVE_SLOT:add", route="NATIVE_SUPPLY"),
    cell("onednn_graph", "declarable/Add", "F16", True, "CENTRAL_TYPED_ADMISSION", route="TRANSLATED"),
    cell("onednn_graph", "declarable/Sub", "F32", False, "DECLINE", cause="ROW_DTYPE_MASK",
         reason="mask excludes op"),
    cell("onednn_graph", "declarable/Div", "F32", False, "DECLINE", cause="LANE_COMPUTE_TYPE",
         reason="unsupported compute type"),
    cell("onednn_graph", "declarable/Pow", "F32", False, "DEVICE_BUILD_UNVERIFIED", cause="DEVICE_LIMIT",
         reason="needs oneDNN graph plugin; verified on x86-avx512-01"),
    cell("onednn_graph", "legacy/BROADCAST/0", "F32", False, "DECLINE", cause="NO_ROW", reason="NO_ROW",
         declared=False),
]

LANE_KINDS = {"cpu_mlir": "LOWERING", "onednn_graph": "DELEGATION"}

LEDGER_RECORDS = [
    ledger_record("cpu", "AddTest#pass", "PASS", [exec_cell("cpu_mlir", "declarable/Add", "F32")]),
    ledger_record("cpu", "DivTest#abort", "ABORT", [exec_cell("cpu_mlir", "declarable/Div", "F32", failed=0)]),
    ledger_record("cpu", "GhostTest#pass", "PASS", [exec_cell("cpu_mlir", "declarable/Ghost", "F32")]),
    ledger_record("cpu", "AddSupplyTest#fail", "FAIL",
                  [exec_cell("onednn_graph", "declarable/Add", "F32", failed=1, failure="mismatch")]),
    ledger_record("cpu", "AddHalfTest#pass", "PASS", [exec_cell("onednn_graph", "declarable/Add", "F16")]),
    ledger_record("cpu", "SubUnadmittedTest#pass", "PASS",
                  [exec_cell("onednn_graph", "declarable/Sub", "F32")]),
]


def build_synthetic_model():
    fx = Fixture()
    try:
        census_path = fx.put_census(census("cpu", ["cpu_mlir", "onednn_graph"], IDENTITIES,
                                            CPU_MLIR_CELLS + ONEDNN_CELLS, lane_kinds=LANE_KINDS))
        ledger_path = fx.put_ledger(LEDGER_RECORDS)
        censuses, ledgers, runs = oc.collect_inputs([str(census_path), str(ledger_path)])
        return oc.build_model(censuses, ledgers, runs)
    finally:
        fx.close()


class StatusBreakdownTests(unittest.TestCase):
    def test_partitions_without_overlap_except_admitted(self):
        statuses = ["EXECUTED_PASS", "DECLINED", "NO_ROW", "ADMITTED_UNTESTED", "DEVICE_UNVERIFIED",
                    "EXECUTED_FAIL"]
        b = br._status_breakdown(statuses)
        self.assertEqual(b["catalog"], 6)
        self.assertEqual(b["verified"], 1)
        self.assertEqual(b["untested"], 1)
        self.assertEqual(b["failed"], 1)
        self.assertEqual(b["declined"], 1)
        self.assertEqual(b["deviceUnverified"], 1)
        self.assertEqual(b["noRow"], 1)
        self.assertEqual(b["other"], 0)
        # admitted overlaps verified + untested here (EXECUTED_PASS, ADMITTED_UNTESTED are both
        # in oc.ADMITTED_STATUSES); DECLINED/NO_ROW/DEVICE_UNVERIFIED/EXECUTED_FAIL are not... but
        # EXECUTED_FAIL *is* admitted (declined after admission), so admitted = 3.
        self.assertEqual(b["admitted"], 3)

    def test_empty_is_all_zero(self):
        b = br._status_breakdown([])
        self.assertEqual(b, {"catalog": 0, "verified": 0, "untested": 0, "failed": 0, "declined": 0,
                             "deviceUnverified": 0, "noRow": 0, "scopeExcluded": 0, "nativeDeferred": 0,
                             "fixtureNotProductOp": 0, "nativeSupply": 0, "admitted": 0, "other": 0})

    def test_native_supply_is_its_own_bucket_and_never_admitted(self):
        # ADR-0184: a supply is neither admitted nor a decline nor remaining work; one whose execution failed is a defect.
        b = br._status_breakdown(["NATIVE_SUPPLY", "NATIVE_SUPPLY", "NATIVE_SUPPLY_FAIL", "EXECUTED_PASS"])
        self.assertEqual(b["nativeSupply"], 2)
        self.assertEqual(b["failed"], 1)
        self.assertEqual(b["admitted"], 1)          # only EXECUTED_PASS
        self.assertEqual(b["verified"], 1)
        self.assertEqual(b["declined"], 0)
        self.assertEqual(b["untested"], 0)
        self.assertEqual(b["other"], 0)
        self.assertNotIn("NATIVE_SUPPLY", oc.ADMITTED_STATUSES)
        self.assertNotIn("NATIVE_SUPPLY_FAIL", oc.ADMITTED_STATUSES)

    def test_native_deferred_and_fixture_are_their_own_buckets(self):
        # ADR-0169: neither is remaining work (untested/declined/noRow) and neither is admitted.
        b = br._status_breakdown(["NATIVE_DEFERRED", "NATIVE_DEFERRED", "FIXTURE_NOT_PRODUCT_OP", "NO_ROW"])
        self.assertEqual(b["nativeDeferred"], 2)
        self.assertEqual(b["fixtureNotProductOp"], 1)
        self.assertEqual(b["noRow"], 1)
        self.assertEqual(b["untested"], 0)
        self.assertEqual(b["declined"], 0)
        self.assertEqual(b["admitted"], 0)
        self.assertEqual(b["other"], 0)

    def test_scope_excluded_is_admitted_policy_not_remaining_work(self):
        b = br._status_breakdown(["SCOPE_EXCLUDED", "SCOPE_EXCLUDED", "ADMITTED_UNTESTED"])
        self.assertEqual(b["scopeExcluded"], 2)
        self.assertEqual(b["untested"], 1)          # only the genuinely untested cell
        self.assertEqual(b["declined"], 0)
        self.assertEqual(b["admitted"], 3)          # scope-excluded cells are admitted
        self.assertEqual(b["other"], 0)

    def test_every_status_order_entry_is_bucketed(self):
        # Guards against op_coverage.py growing a STATUS_ORDER entry this module was not taught
        # about (it would otherwise silently fall into "other").
        b = br._status_breakdown(oc.STATUS_ORDER)
        self.assertEqual(b["other"], 0)

    def test_admission_contradiction_buckets_as_failed(self):
        b = br._status_breakdown(["ADMISSION_CONTRADICTION"])
        self.assertEqual(b["failed"], 1)
        self.assertEqual(b["other"], 0)

    def test_not_runnable_buckets_as_device_unverified(self):
        b = br._status_breakdown(["NOT_RUNNABLE"])
        self.assertEqual(b["deviceUnverified"], 1)
        self.assertEqual(b["other"], 0)

    def test_unmapped_buckets_as_declined(self):
        b = br._status_breakdown(["UNMAPPED"])
        self.assertEqual(b["declined"], 1)
        self.assertEqual(b["other"], 0)


class OpCategoryTests(unittest.TestCase):
    def test_legacy_uses_type_segment(self):
        self.assertEqual(br.op_category({"identity": "legacy/BROADCAST/0", "kind": "LEGACY"}),
                         "LEGACY:BROADCAST")

    def test_declarable_uses_kind(self):
        self.assertEqual(br.op_category({"identity": "declarable/Add", "kind": "DECLARABLE"}), "DECLARABLE")

    def test_explicit_category_field_wins(self):
        self.assertEqual(br.op_category({"identity": "declarable/Add", "kind": "DECLARABLE",
                                         "category": "BINARY_ELEMENTWISE"}), "BINARY_ELEMENTWISE")


class BestStatusPerOpTests(unittest.TestCase):
    def test_picks_best_evidence_across_dtypes(self):
        cells = [{"identity": "x", "status": "DECLINED"}, {"identity": "x", "status": "EXECUTED_PASS"}]
        self.assertEqual(br.best_status_per_op(cells), {"x": "EXECUTED_PASS"})

    def test_native_supply_outranks_a_decline_and_yields_to_admission(self):
        # A supply is better evidence than a decline for the op, but it is never an admission.
        declined = [{"identity": "x", "status": "DECLINED"}, {"identity": "x", "status": "NATIVE_SUPPLY"}]
        self.assertEqual(br.best_status_per_op(declined), {"x": "NATIVE_SUPPLY"})
        admitted = [{"identity": "x", "status": "NATIVE_SUPPLY"}, {"identity": "x", "status": "ADMITTED_UNTESTED"}]
        self.assertEqual(br.best_status_per_op(admitted), {"x": "ADMITTED_UNTESTED"})


class BackendReportModelTests(unittest.TestCase):
    """End-to-end: build a real oc.build_model() and verify every report section against it."""

    @classmethod
    def setUpClass(cls):
        cls.model = build_synthetic_model()

    def test_list_backends_includes_native_and_both_lanes(self):
        self.assertEqual(br.list_backends(self.model),
                         [("cpu", "cpu_mlir"), ("cpu", "native"), ("cpu", "onednn_graph")])

    def test_cpu_mlir_headline_buckets(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        ops = report["headline"]["ops"]
        # Add, Sub, Div, Pow, Mul (census identities) + Ghost (ledger-only, UNLISTED) = 6.
        self.assertEqual(ops["catalog"], 6)
        # Add has one EXECUTED_PASS dtype cell (F32) and one DECLINED dtype cell (F16); best
        # evidence per op wins, so Add's op-level status is EXECUTED_PASS, not DECLINED.
        self.assertEqual(ops["verified"], 1)       # Add
        self.assertEqual(ops["declined"], 0)
        self.assertEqual(ops["untested"], 1)       # Sub
        self.assertEqual(ops["failed"], 2)         # Div (EXECUTED_TEST_FAILED), Ghost (UNLISTED)
        self.assertEqual(ops["deviceUnverified"], 1)  # Pow
        self.assertEqual(ops["noRow"], 1)          # Mul
        # The cell-level breakdown still sees Add/F16's decline; only the op-level rollup hides it.
        cells = report["headline"]["cells"]
        self.assertEqual(cells["declined"], 1)

    def test_cpu_mlir_unlisted_ghost_is_a_defect_not_in_catalog(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        ghost = [d for d in report["defects"] if d["identity"] == "declarable/Ghost"]
        self.assertEqual(len(ghost), 1)
        self.assertEqual(ghost[0]["status"], "UNLISTED")
        self.assertIn("GhostTest#pass", ghost[0]["tests"])
        # Ghost has no identities[] entry, so it must not appear in the category/catalog view.
        self.assertNotIn("declarable/Ghost", {op for ops in report["untestedWorklist"].values() for op in ops})

    def test_onednn_graph_emitted_vs_supplied(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        h = report["headline"]
        # Add/F32 is SUPPLY (native-slot supply): must not count as "emitted by this lane".
        # Add/F16 is CENTRAL_TYPED_ADMISSION: this lane's own kernel.
        self.assertEqual(h["suppliedNativeOps"], 1)
        self.assertEqual(h["emittedByLaneOps"], 1)
        self.assertEqual(h["suppliedNativeCells"], 1)
        self.assertEqual(h["emittedByLaneCells"], 1)
        # ADR-0184: the supply is reported, never admitted. Only Add/F16 is admitted, so the SUPPLY verdict
        # is in no admitted tally and the supply cell is in no admitted figure.
        self.assertEqual(h["cells"]["admitted"], 1)
        self.assertEqual(h["ops"]["admitted"], 1)
        self.assertEqual(h["verdictCellCounts"], {"CENTRAL_TYPED_ADMISSION": 1})
        supply = [c for c in self.model["cells"]
                  if (c["lane"], c["identity"], c["dtype"]) == ("onednn_graph", "declarable/Add", "F32")]
        self.assertEqual(len(supply), 1)
        self.assertFalse(supply[0]["admitted"])
        self.assertNotIn(supply[0]["status"], oc.ADMITTED_STATUSES)
        # The supply is no decline either: the lane's declines are Div and Sub, not Add/F32.
        self.assertEqual(h["cells"]["declined"], 1)

    def test_onednn_graph_defects_include_fail_and_unadmitted(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        by_status = {d["identity"]: d["status"] for d in report["defects"]}
        # The failing execution of the supply is the supply's own defect: it was never an admission.
        self.assertEqual(by_status["declarable/Add"], "NATIVE_SUPPLY_FAIL")
        self.assertEqual(by_status["declarable/Sub"], "EXECUTED_UNADMITTED")

    def test_route_mix_available_only_for_delegation_lane(self):
        delegation = br.build_backend_report(self.model, "cpu", "onednn_graph")["routeMix"]
        lowering = br.build_backend_report(self.model, "cpu", "cpu_mlir")["routeMix"]
        self.assertTrue(delegation["available"])
        self.assertEqual(delegation["cellCounts"]["NATIVE_SUPPLY"], 1)
        self.assertEqual(delegation["cellCounts"]["TRANSLATED"], 1)
        # Translated work is TRANSLATED + MAPPED_TRANSLATE + DELEGATED; the native supply is counted apart.
        self.assertEqual(delegation["translatedCells"], 1)
        self.assertEqual(delegation["nativeSupplyCells"], 1)
        self.assertEqual(delegation["translatedOps"], 1)
        # declarable/Add has two cells with genuinely different routes (NATIVE_SUPPLY at F32,
        # TRANSLATED at F16) -- a real route conflict, correctly reported as MIXED rather than
        # picking one arbitrarily. Every other identity in this fixture carries no route at all
        # and is excluded, not guessed into a bucket.
        self.assertEqual(delegation["opCounts"], {"MIXED": 1})
        self.assertFalse(lowering["available"])
        self.assertEqual(lowering["laneKind"], "LOWERING")

    def test_decline_causes_grouped_by_full_and_by_head(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        by_cause = {r["cause"]: r for r in report["declineCauses"]["byCause"]}
        self.assertIn("TOKEN_MISSING:add_half", by_cause)
        self.assertEqual(by_cause["TOKEN_MISSING:add_half"]["cells"], 1)
        self.assertEqual(by_cause["TOKEN_MISSING:add_half"]["ops"], ["declarable/Add"])
        by_head = {r["cause"]: r for r in report["declineCauses"]["byHead"]}
        self.assertIn("TOKEN_MISSING", by_head)
        # NO_ROW cells are their own status, never counted as a DECLINE worklist cause.
        self.assertNotIn("NO_ROW", by_cause)

    def test_decline_cause_heads_merge_parametric_causes(self):
        cells = [
            {"identity": "a", "dtype": "F32", "status": "DECLINED", "cause": "TOKEN_MISSING:add"},
            {"identity": "b", "dtype": "F32", "status": "DECLINED", "cause": "TOKEN_MISSING:sub"},
        ]
        dc = br._decline_causes(cells, top=10)
        by_head = {r["cause"]: r for r in dc["byHead"]}
        self.assertEqual(by_head["TOKEN_MISSING"]["cells"], 2)
        self.assertEqual(by_head["TOKEN_MISSING"]["opCount"], 2)

    def test_row_coverage_counts_ops_not_dtype_cells(self):
        cells = [
            {"identity": "a", "dtype": "F32", "status": "ADMITTED_UNTESTED", "verdict": "CENTRAL_TYPED_ADMISSION"},
            {"identity": "a", "dtype": "F16", "status": "DECLINED", "verdict": "DECLINE", "cause": "X"},
            {"identity": "b", "dtype": "F32", "status": "NATIVE_SUPPLY", "verdict": "SUPPLY"},
            {"identity": "b", "dtype": "F16", "status": "DECLINED", "verdict": "DECLINE", "cause": "X"},
            {"identity": "c", "dtype": "F32", "status": "DECLINED", "verdict": "DECLINE", "cause": "Y:c"},
            {"identity": "d", "dtype": "F32", "status": "NO_ROW", "verdict": "DECLINE", "cause": "NO_ROW"},
        ]
        rc = br._row_coverage(cells)
        # `b` is only a native supply (reported, never admitted): its own bucket, never counted as implemented.
        self.assertEqual((rc["ops"], rc["implemented"], rc["nativeRegion"], rc["native"], rc["other"]),
                         (4, 1, 1, 1, 1))
        self.assertEqual(rc["nativeCallsInImplementedOps"], 1)
        self.assertEqual(rc["nativeOps"], ["c"])
        # A supply is no admitted call, so the lane covers neither `b` nor `c`: both are on the worklist, and the
        # declined call of covered op `a` is not.
        dc = br._decline_causes(cells, top=10)
        self.assertEqual([(r["cause"], r["ops"]) for r in dc["opsWithoutImplementation"]],
                         [("X", ["b"]), ("Y", ["c"])])
        self.assertEqual(sum(r["cells"] for r in dc["byCause"]), 3)

    def test_row_coverage_never_credits_a_supply_to_the_lane(self):
        # An op whose only non-declined cells are supplies is never implemented, however many dtypes it supplies.
        cells = [{"identity": "s", "dtype": dtype, "status": "NATIVE_SUPPLY", "verdict": "SUPPLY"}
                 for dtype in ("F32", "F16", "BF16")]
        rc = br._row_coverage(cells)
        self.assertEqual((rc["ops"], rc["implemented"], rc["nativeRegion"]), (1, 0, 1))
        h = br._headline(cells, br._status_breakdown(c["status"] for c in cells),
                         br._status_breakdown(br.best_status_per_op(cells).values()))
        self.assertEqual((h["emittedByLaneOps"], h["emittedByLaneCells"]), (0, 0))
        self.assertEqual((h["suppliedNativeOps"], h["suppliedNativeCells"]), (1, 3))
        self.assertEqual((h["cells"]["admitted"], h["ops"]["admitted"]), (0, 0))
        self.assertEqual((h["cells"]["nativeSupply"], h["ops"]["nativeSupply"]), (3, 1))
        self.assertEqual(h["verdictCellCounts"], {})

    def test_remaining_cells_exclude_declined_calls_of_covered_ops(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        cells = report["headline"]["cells"]
        # declarable/Add is covered (F32 admitted), so its declined F16 call is not remaining work.
        self.assertEqual(report["rowCoverage"]["nativeCallsInImplementedOps"], 1)
        self.assertEqual(report["remaining"]["cells"]["remaining"], cells["untested"] + cells["failed"])

    def test_untested_worklist_grouped_by_category(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        self.assertEqual(report["untestedWorklist"], {"DECLARABLE": ["declarable/Sub"]})

    def test_device_unverified_examples_carry_reason(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        examples = {e["identity"]: e["reason"] for e in report["headline"]["deviceUnverifiedExamples"]}
        self.assertIn("arm-cpu-01", examples["declarable/Pow"])

    def test_remaining_excludes_device_limited(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        ops = report["headline"]["ops"]
        rem = report["remaining"]["ops"]
        self.assertEqual(rem["deviceLimited"], ops["deviceUnverified"])
        self.assertEqual(rem["remaining"], ops["untested"] + ops["failed"] + ops["declined"])

    def test_native_lane_has_registered_statuses_and_no_route_mix(self):
        report = br.build_backend_report(self.model, "cpu", "native")
        self.assertEqual(report["laneKind"], "NATIVE")
        self.assertFalse(report["routeMix"]["available"])
        # every declared identity gets a native REGISTERED* cell per dtype
        self.assertGreater(report["headline"]["ops"]["catalog"], 0)
        self.assertEqual(report["headline"]["ops"]["declined"], 0)  # native lane never DECLINEs

    def test_category_matrix_catalog_matches_headline(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        total = sum(b["catalog"] for b in report["categoryMatrix"].values())
        self.assertEqual(total, report["headline"]["ops"]["catalog"])

    def test_dtype_matrix_cell_counts_sum_to_total_cells(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        total = sum(b["catalog"] for b in report["dtypeMatrix"].values())
        self.assertEqual(total, report["headline"]["cells"]["catalog"])

    def test_markdown_renders_all_nine_sections(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        md = br.render_backend_markdown(report)
        for heading in ("## 1. Headline", "## 2. Route mix", "## 3. Family/category matrix",
                        "## 4. Dtype matrix", "## 5. Primitive coverage", "## 6. Decline causes",
                        "## 7. Admitted-but-untested", "## 8. Defects", "## 9. How much is left"):
            self.assertIn(heading, md)

    def test_markdown_states_the_supply_apart_from_admission(self):
        md = br.render_backend_markdown(br.build_backend_report(self.model, "cpu", "onednn_graph"))
        self.assertIn("native-supply", md)
        self.assertIn("never admitted", md)
        self.assertIn("Translated (TRANSLATED + MAPPED_TRANSLATE + DELEGATED): 1 cells, 1 ops.", md)
        self.assertIn("Native supply (`NATIVE_SUPPLY`; reported beside admission, never translated work): 1 cells.", md)

    def test_write_backend_reports_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            reports = br.write_backend_reports(self.model, out)
            self.assertEqual(len(reports), len(br.list_backends(self.model)))
            backends_json = json.loads((out / "backends.json").read_text(encoding="utf-8"))
            self.assertEqual(len(backends_json["backends"]), len(reports))
            for artifact, lane in br.list_backends(self.model):
                md_path = out / "backends" / f"{br.backend_key(artifact, lane)}.md"
                self.assertTrue(md_path.is_file(), f"missing {md_path}")
            index = br.render_index_section(reports)
            self.assertIn("cpu__onednn_graph", index)
            self.assertIn("cpu__cpu_mlir", index)
            self.assertIn("cpu__native", index)

    def test_index_sorted_by_artifact_then_lane(self):
        reports = [br.build_backend_report(self.model, a, l) for a, l in br.list_backends(self.model)]
        index = br.render_index_section(reports)
        rows = [line for line in index.splitlines() if line.startswith("| cpu |")]
        lanes_in_order = [row.split("|")[2].strip() for row in rows]
        self.assertEqual(lanes_in_order, sorted(lanes_in_order))


def _history_record(headline):
    return {"schema": coverage_trend.HISTORY_SCHEMA, "schemaVersion": coverage_trend.HISTORY_SCHEMA_VERSION,
            "recordedAt": "2026-01-01T00:00:00+00:00", "modelGeneratedAt": None, "gitCommit": None,
            "gitDirty": None, "headline": headline}


class BackendReportTrendTests(unittest.TestCase):
    """coverage_trend.deltas_for wiring: a backend report shows a trend only when the caller
    supplies an already-loaded history (opt-in, mirrors op_coverage.py's own --history rule)."""

    @classmethod
    def setUpClass(cls):
        cls.model = build_synthetic_model()
        cls.key = "cpu:cpu_mlir"
        cls.current = coverage_trend.headline_counts(cls.model)[cls.key]

    def test_trend_is_none_without_history(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        self.assertIsNone(report["trend"])

    def test_trend_is_none_without_history_even_for_other_lane(self):
        report = br.build_backend_report(self.model, "cpu", "onednn_graph")
        self.assertIsNone(report["trend"])

    def test_trend_first_run_has_no_previous(self):
        history = [_history_record({self.key: self.current})]
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir", history=history)
        self.assertEqual(report["trend"]["current"], self.current)
        self.assertIsNone(report["trend"]["vsPrevious"])

    def test_trend_shows_delta_vs_previous_and_first(self):
        previous = dict(self.current, verified=max(self.current["verified"] - 1, 0))
        history = [_history_record({self.key: previous}), _history_record({self.key: self.current})]
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir", history=history)
        trend = report["trend"]
        self.assertEqual(trend["current"], self.current)
        self.assertEqual(trend["vsPrevious"]["verified"], self.current["verified"] - previous["verified"])
        self.assertEqual(trend["vsFirst"]["verified"], self.current["verified"] - previous["verified"])

    def test_render_backend_markdown_omits_trend_section_without_history(self):
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir")
        self.assertNotIn("### Trend", br.render_backend_markdown(report))

    def test_render_backend_markdown_shows_trend_section_with_history(self):
        history = [_history_record({self.key: self.current})]
        report = br.build_backend_report(self.model, "cpu", "cpu_mlir", history=history)
        md = br.render_backend_markdown(report)
        self.assertIn("### Trend", md)
        self.assertIn("n/a", md)  # no previous run yet for this pair

    def test_write_backend_reports_threads_history_into_every_report(self):
        history = [_history_record({self.key: self.current})]
        with tempfile.TemporaryDirectory() as tmp:
            reports = br.write_backend_reports(self.model, Path(tmp), history=history)
        cpu_mlir = next(r for r in reports if r["artifact"] == "cpu" and r["lane"] == "cpu_mlir")
        self.assertIsNotNone(cpu_mlir["trend"])
        # A lane with no history entry still gets a trend dict (all-None), not a KeyError.
        native = next(r for r in reports if r["artifact"] == "cpu" and r["lane"] == "native")
        self.assertIsNotNone(native["trend"])
        self.assertIsNone(native["trend"]["current"])


class CmdBackendCliTests(unittest.TestCase):
    def setUp(self):
        self.model = build_synthetic_model()
        self.tmp = tempfile.TemporaryDirectory()
        self.model_path = Path(self.tmp.name) / "coverage.json"
        self.model_path.write_text(json.dumps(self.model), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = oc.main(["backend", str(self.model_path)] + args)
        return rc, buf.getvalue()

    def test_backend_subcommand_json(self):
        rc, output = self._run(["--lane", "onednn_graph", "--format", "json"])
        self.assertEqual(rc, 0)
        payload = json.loads(output)
        self.assertEqual(payload["artifact"], "cpu")
        self.assertEqual(payload["lane"], "onednn_graph")

    def test_backend_subcommand_markdown_default(self):
        rc, output = self._run(["--lane", "cpu_mlir"])
        self.assertEqual(rc, 0)
        self.assertIn("# Backend report: cpu / cpu_mlir", output)

    def test_backend_subcommand_artifact_filter_narrows_to_zero(self):
        rc, output = self._run(["--lane", "cpu_mlir", "--artifact", "gpu-does-not-exist"])
        self.assertEqual(rc, 2)


class CmdReportHookTests(unittest.TestCase):
    """Verifies op_coverage.py's `report` hook wires backend_report in: backends/*.md,
    backends.json and a backends index section in summary.md."""

    def test_report_writes_backend_artifacts(self):
        model = build_synthetic_model()
        with tempfile.TemporaryDirectory() as tmp:
            census_dir = Path(tmp) / "in"
            census_dir.mkdir()
            fx = Fixture()
            try:
                census_path = census_dir / "census-cpu.json"
                census_path.write_text(json.dumps(
                    census("cpu", ["cpu_mlir", "onednn_graph"], IDENTITIES,
                           CPU_MLIR_CELLS + ONEDNN_CELLS, lane_kinds=LANE_KINDS)), encoding="utf-8")
                ledger_path = census_dir / "ledger-cpu-1.jsonl"
                ledger_path.write_text("".join(json.dumps(r) + "\n" for r in LEDGER_RECORDS),
                                       encoding="utf-8")
            finally:
                fx.close()
            out_dir = Path(tmp) / "out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = oc.main(["report", str(census_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "backends.json").is_file())
            self.assertTrue((out_dir / "backends" / "cpu__cpu_mlir.md").is_file())
            self.assertTrue((out_dir / "backends" / "cpu__onednn_graph.md").is_file())
            self.assertTrue((out_dir / "backends" / "cpu__native.md").is_file())
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("## Backends (per artifact x lane)", summary)
            self.assertIn("cpu__onednn_graph", summary)

    def test_report_with_history_shows_trend_in_backend_markdown_and_summary(self):
        """End-to-end: --history makes both the top-level Trend section and every per-backend
        report's own Trend section populated, reading the *same* already-appended history
        (not a double-append -- the second run's "Δ previous" is +0, not n/a, because both
        runs see the identical synthetic model)."""
        with tempfile.TemporaryDirectory() as tmp:
            census_dir = Path(tmp) / "in"
            census_dir.mkdir()
            fx = Fixture()
            try:
                census_path = census_dir / "census-cpu.json"
                census_path.write_text(json.dumps(
                    census("cpu", ["cpu_mlir", "onednn_graph"], IDENTITIES,
                           CPU_MLIR_CELLS + ONEDNN_CELLS, lane_kinds=LANE_KINDS)), encoding="utf-8")
                ledger_path = census_dir / "ledger-cpu-1.jsonl"
                ledger_path.write_text("".join(json.dumps(r) + "\n" for r in LEDGER_RECORDS),
                                       encoding="utf-8")
            finally:
                fx.close()
            history_path = Path(tmp) / "history.jsonl"

            def run_report(out_name):
                out_dir = Path(tmp) / out_name
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = oc.main(["report", str(census_dir), "--out", str(out_dir),
                                  "--history", str(history_path)])
                self.assertEqual(rc, 0)
                return out_dir

            out1 = run_report("out1")
            self.assertEqual(1, len(coverage_trend.load_history(history_path)))
            summary1 = (out1 / "summary.md").read_text(encoding="utf-8")
            self.assertIn("## Trend", summary1)
            backend_md1 = (out1 / "backends" / "cpu__cpu_mlir.md").read_text(encoding="utf-8")
            self.assertIn("### Trend", backend_md1)
            self.assertIn("n/a", backend_md1)  # first-ever run for this pair

            out2 = run_report("out2")
            # One append per run -- not one append per backend report rendered.
            self.assertEqual(2, len(coverage_trend.load_history(history_path)))
            backend_md2 = (out2 / "backends" / "cpu__cpu_mlir.md").read_text(encoding="utf-8")
            self.assertIn("### Trend", backend_md2)
            self.assertIn("+0", backend_md2)  # identical synthetic model both runs


def _vendor_cell(lane, identity, dtype, status, library, version=None, mapping_kind=None):
    return {"artifact": "cpu", "lane": lane, "identity": identity, "dtype": dtype, "declared": status != "UNMAPPED",
            "admitted": status not in ("UNMAPPED", "NOT_RUNNABLE"), "verdict": status, "cause": status,
            "reason": "synthetic", "execution": None, "status": status, "layer": "EAGER_DELEGATION",
            "vendorLibrary": library, "vendorVersion": version, "mappingKind": mapping_kind, "vendorEngineCode": "12"}


class VendorCellRenderingTests(unittest.TestCase):
    """build_backend_report/render_backend_markdown must treat Layer A eager-delegation cells
    (delegation_backends.py's EAGER_CELL_EXTRA_FIELDS/layer contract) as a first-class backend,
    with no vendor-specific code in this module -- everything comes from the cells themselves."""

    def _model(self):
        cells = [
            _vendor_cell("oneDNN", "add", "F32", "EXECUTED_PASS", "oneDNN", version="3.4.1", mapping_kind="DERIVED"),
            _vendor_cell("oneDNN", "sub", "NONE", "UNMAPPED", "oneDNN", version="3.4.1"),
            _vendor_cell("acl", "add", "NONE", "NOT_RUNNABLE", "ARM Compute Library"),
        ]
        return {"artifacts": {"cpu": {"lanes": ["oneDNN", "acl"], "ledgerFiles": []}},
                "identities": {}, "cells": cells, "coverageLayers": {}, "primitives": {}}

    def test_vendor_lane_kind_derived_from_cell_layer(self):
        report = br.build_backend_report(self._model(), "cpu", "oneDNN")
        self.assertEqual(report["laneKind"], "EAGER_DELEGATION")
        self.assertEqual(report["vendorInfo"],
                         {"library": "oneDNN", "version": "3.4.1", "derivedHelpers": 1, "handWrittenHelpers": 0})

    def test_eager_headline_counts_every_admitted_op_as_implemented(self):
        # An eager vendor cell carries its status as its verdict, so none ever names CENTRAL_TYPED_ADMISSION: a headline
        # read from verdicts reports "0 of N" for a lane that admits ops. The admission status decides instead.
        cells = [
            _vendor_cell("oneDNN", "a", "F32", "EXECUTED_PASS", "oneDNN", mapping_kind="DERIVED"),
            _vendor_cell("oneDNN", "a", "F16", "ADMITTED_UNTESTED", "oneDNN", mapping_kind="DERIVED"),
            _vendor_cell("oneDNN", "b", "F32", "ADMITTED_UNTESTED", "oneDNN", mapping_kind="HAND_WRITTEN"),
            _vendor_cell("oneDNN", "c", "NONE", "DECLINED", "oneDNN", mapping_kind="DERIVED"),
            _vendor_cell("oneDNN", "d", "NONE", "UNMAPPED", "oneDNN"),
            _vendor_cell("oneDNN", "e", "F32", "EXECUTED_FAIL", "oneDNN", mapping_kind="DERIVED"),
        ]
        model = {"artifacts": {"cpu": {"lanes": ["oneDNN"], "ledgerFiles": []}},
                 "identities": {}, "cells": cells, "coverageLayers": {}, "primitives": {}}
        report = br.build_backend_report(model, "cpu", "oneDNN")
        rc, h = report["rowCoverage"], report["headline"]
        self.assertEqual((rc["ops"], rc["implemented"], rc["nativeRegion"], rc["native"], rc["other"]),
                         (5, 3, 0, 2, 0))
        self.assertEqual(rc["implemented"], h["ops"]["admitted"])
        self.assertEqual((h["emittedByLaneOps"], h["emittedByLaneCells"]), (3, 4))
        self.assertEqual((h["suppliedNativeOps"], h["suppliedNativeCells"]), (0, 0))
        self.assertIn("**3 of 5** ops have a call this lane serves with its own kernel",
                      br.render_backend_markdown(report))
        # Helpers are counted per op, not per dtype cell: `a` is one derived helper that admits two dtypes.
        self.assertEqual(report["vendorInfo"],
                         {"library": "oneDNN", "version": None, "derivedHelpers": 3, "handWrittenHelpers": 1})

    def test_a_supply_is_never_a_lane_own_kernel_even_if_a_producer_admits_it(self):
        self.assertTrue(br.is_own_kernel({"status": "ADMITTED_UNTESTED", "verdict": "CENTRAL_TYPED_ADMISSION"}))
        self.assertTrue(br.is_own_kernel({"status": "REGISTERED", "verdict": "REGISTERED"}))
        self.assertFalse(br.is_own_kernel({"status": "ADMITTED_UNTESTED", "verdict": "SUPPLY"}))
        self.assertFalse(br.is_own_kernel({"status": "NATIVE_SUPPLY", "verdict": "SUPPLY"}))
        self.assertFalse(br.is_own_kernel({"status": "DECLINED", "verdict": "DECLINE"}))

    def test_route_mix_lane_kind_matches_report_lane_kind_for_vendor_lane(self):
        report = br.build_backend_report(self._model(), "cpu", "acl")
        self.assertEqual(report["routeMix"]["laneKind"], report["laneKind"])
        self.assertFalse(report["routeMix"]["available"])

    def test_vendor_report_renders_without_crashing(self):
        report = br.build_backend_report(self._model(), "cpu", "acl")
        md = br.render_backend_markdown(report)
        self.assertIn("Vendor library: **ARM Compute Library**", md)
        self.assertIn("(version: UNAVAILABLE)", md)
        self.assertIn("## 1. Headline", md)

    def test_list_backends_discovers_vendor_lanes_from_artifact_lanes(self):
        model = self._model()
        self.assertIn(("cpu", "oneDNN"), br.list_backends(model))
        self.assertIn(("cpu", "acl"), br.list_backends(model))

    def test_non_vendor_lane_has_no_vendor_info(self):
        model = self._model()
        model["artifacts"]["cpu"]["lanes"].append("triton")
        model["cells"].append({"artifact": "cpu", "lane": "triton", "identity": "add", "dtype": "F32",
                               "declared": True, "admitted": True, "verdict": "CENTRAL_TYPED_ADMISSION",
                               "cause": "", "reason": "", "execution": None, "status": "ADMITTED_UNTESTED"})
        report = br.build_backend_report(model, "cpu", "triton")
        self.assertIsNone(report["vendorInfo"])


SWEEP_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativeDeclarableDtypeSweepTest"


def build_model_with_sweep(records):
    """Synthetic model plus a TestResultRecorderExtension JSONL of `(backend, name, status, error)` sweep cases."""
    fx = Fixture()
    try:
        census_path = fx.put_census(census("cpu", ["cpu_mlir", "onednn_graph"], IDENTITIES,
                                            CPU_MLIR_CELLS + ONEDNN_CELLS, lane_kinds=LANE_KINDS))
        ledger_path = fx.put_ledger(LEDGER_RECORDS)
        results = fx.dir / "results.jsonl"
        results.write_text("".join(json.dumps(
            {"type": "test", "testClass": SWEEP_CLASS, "testMethod": "sweep", "displayName": name,
             "status": status, "backend": backend, "error": error}) + "\n"
            for backend, name, status, error in records), encoding="utf-8")
        censuses, ledgers, runs = oc.collect_inputs([str(census_path), str(ledger_path)])
        return oc.build_model(censuses, ledgers, runs, None, oc.collect_test_results([str(results)]))
    finally:
        fx.close()


class NativeSweepHowMuchIsLeftTests(unittest.TestCase):
    RECORDS = [
        ("nd4j-native", "foo/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
        ("nd4j-native", "foo/HALF", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=HALF"),
        ("nd4j-native", "bar/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/bar dtype=FLOAT"),
        ("nd4j-native", "lin/INT8", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8"),
        ("nd4j-native", "ok/FLOAT", "PASS", None),
    ]

    def setUp(self):
        self.model = build_model_with_sweep(self.RECORDS)

    def test_native_lane_of_the_swept_artifact_carries_the_worklist(self):
        report = br.build_backend_report(self.model, "cpu", oc.NATIVE_LANE)
        self.assertEqual(1, len(report["nativeSweep"]))
        entry = report["nativeSweep"][0]
        self.assertEqual("nd4j-native", entry["backend"])
        self.assertEqual(4, entry["failingCells"])
        self.assertEqual([("NO_KERNELSPEC_ROW", 3, 2), ("OUTPUT_DTYPE_IGNORED", 1, 1)],
                         [(c["class"], c["cells"], c["ops"]) for c in entry["classes"]])

    def test_compiled_lanes_never_carry_the_native_worklist(self):
        for lane in ("cpu_mlir", "onednn_graph"):
            self.assertEqual([], br.build_backend_report(self.model, "cpu", lane)["nativeSweep"])

    def test_section_9_lists_class_op_and_cell_counts(self):
        md = br.render_backend_markdown(br.build_backend_report(self.model, "cpu", oc.NATIVE_LANE))
        section = md.split("## 9. How much is left", 1)[1]
        self.assertIn("native dtype sweep `nd4j-native`: **4 failing cell(s)**", section)
        self.assertIn("`NO_KERNELSPEC_ROW`: 3 cell(s) over 2 op(s): `foo` (2), `bar` (1)", section)
        self.assertIn("`OUTPUT_DTYPE_IGNORED`: 1 cell(s) over 1 op(s): `lin_space` (1)", section)

    def test_section_9_unchanged_without_sweep_evidence(self):
        model = build_synthetic_model()
        report = br.build_backend_report(model, "cpu", oc.NATIVE_LANE)
        self.assertEqual([], report["nativeSweep"])
        self.assertNotIn("native dtype sweep", br.render_backend_markdown(report))

    def test_sweep_for_another_artifact_is_not_attributed_here(self):
        model = build_model_with_sweep([("nd4j-cuda-12.9", "foo/FLOAT", "FAIL",
                                         "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT")])
        self.assertEqual([], br.build_backend_report(model, "cpu", oc.NATIVE_LANE)["nativeSweep"])

    def test_write_backend_reports_persists_sweep_in_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            br.write_backend_reports(self.model, Path(tmp))
            data = json.loads((Path(tmp) / "backends.json").read_text(encoding="utf-8"))
            native = [b for b in data["backends"] if b["lane"] == oc.NATIVE_LANE][0]
            self.assertEqual(4, native["nativeSweep"][0]["failingCells"])


if __name__ == "__main__":
    unittest.main()

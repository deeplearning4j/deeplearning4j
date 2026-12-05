#!/usr/bin/env python3
"""Unit tests for delegation_backends.py (Layer A eager vendor-delegation coverage) on synthetic
census/identity/test-result fixtures -- no native build, no op_coverage.py import required.

Run: python3 -m unittest tools/coverage/test_delegation_backends.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delegation_backends as db  # noqa: E402


def make_census(artifact, eager=None, eager_dtype=None, routes=None, decline=None):
    return {"artifact": artifact, "report": {
        "delegationEager": eager or [],
        "delegationEagerDtype": eager_dtype or [],
        "delegationEagerRoutes": routes or {},
        "delegationDecline": decline or [],
    }}


def eager(vendor, row, mode="DERIVED", code="12"):
    return {"vendor": vendor, "code": code, "row": row, "mode": mode}


def eager_dtype(vendor, row, dtype, code="12"):
    return {"vendor": vendor, "code": code, "row": row, "dtype": dtype}


def decline(vendor, op, count=1, reason="declined", code="12"):
    return {"vendor": vendor, "code": code, "op": op, "count": count, "reason": reason}


def identities(*rows):
    return {row: {"identity": row, "kind": "DECLARABLE", "primary": row, "row": row, "artifacts": {}}
            for row in rows}


def test_result(display_name, status, backend="cpu", test_class="org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest",
                 error=None):
    return {"path": "x.jsonl", "line": 1, "testClass": test_class, "testMethod": "delegationMatchesNative",
            "displayName": display_name, "status": status, "backend": backend, "ts": None, "commit": "abc",
            "error": error}


def cells_for(result, artifact, vendor, row):
    return [c for c in result["cells"].values() if c["artifact"] == artifact and c["lane"] == vendor
            and c["identity"] == row]


class CaseIdentityTests(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(db.case_identity_from_display_name("oneDNN/add/FLOAT"), ("oneDNN", "add", "F32"))

    def test_compound_row_with_embedded_slash(self):
        self.assertEqual(db.case_identity_from_display_name("oneDNN/transform_strict/Erf/FLOAT"),
                         ("oneDNN", "transform_strict/Erf", "F32"))

    def test_no_slash_is_unattributed(self):
        self.assertIsNone(db.case_identity_from_display_name("oneDNN"))

    def test_unknown_dtype_is_unattributed(self):
        self.assertIsNone(db.case_identity_from_display_name("oneDNN/add/NOT_A_DTYPE"))


class ArtifactForBackendTests(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(db._artifact_for_backend("cpu", {"cpu"}), "cpu")

    def test_alias_match(self):
        self.assertEqual(db._artifact_for_backend("nd4j-native", {"cpu"}), "cpu")

    def test_cuda_prefix(self):
        self.assertEqual(db._artifact_for_backend("nd4j-cuda-12.9", {"cuda"}), "cuda")

    def test_unresolvable_is_passthrough(self):
        self.assertEqual(db._artifact_for_backend("mystery-backend", {"cpu"}), "mystery-backend")


class BuildDelegationCellsTests(unittest.TestCase):
    def test_vendor_with_no_evidence_is_not_runnable(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        acl_cells = cells_for(result, "cpu", "acl", "add")
        self.assertEqual(len(acl_cells), 1)
        self.assertEqual(acl_cells[0]["status"], "NOT_RUNNABLE")
        self.assertFalse(acl_cells[0]["declared"])
        self.assertEqual(acl_cells[0]["dtype"], "NONE")

    def test_full_vendor_roster_always_enumerated(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        vendors_present = {c["lane"] for c in result["cells"].values()}
        self.assertTrue(set(db.VENDOR_LIBRARY_INFO).issubset(vendors_present))

    def test_declined_via_eager_row_with_no_dtype_admission(self):
        census = make_census("cpu", eager=[eager("oneDNN", "matmul")])
        result = db.build_delegation_cells([census], identities("matmul"))
        cell = cells_for(result, "cpu", "oneDNN", "matmul")[0]
        self.assertEqual(cell["status"], "DECLINED")
        self.assertTrue(cell["declared"])
        self.assertFalse(cell["admitted"])

    def test_declined_via_runtime_decline_record(self):
        census = make_census("cpu", decline=[decline("cusolver_delegation_eager", "add", reason="unsupported op")])
        result = db.build_delegation_cells([census], identities("add"))
        cell = cells_for(result, "cpu", "cusolver_delegation_eager", "add")[0]
        self.assertEqual(cell["status"], "DECLINED")
        self.assertEqual(cell["reason"], "unsupported op")

    def test_unmapped_when_another_vendor_names_the_row(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add"), eager("cudnn_delegation_eager", "conv2d")],
                              eager_dtype=[eager_dtype("oneDNN", "add", "F32"), eager_dtype("cudnn_delegation_eager", "conv2d", "F32")])
        result = db.build_delegation_cells([census], identities("add", "conv2d"))
        cell = cells_for(result, "cpu", "oneDNN", "conv2d")[0]
        self.assertEqual(cell["status"], "UNMAPPED")
        self.assertFalse(cell["declared"])

    def test_admitted_untested_without_case_evidence(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "ADMITTED_UNTESTED")
        self.assertIsNone(cell["execution"])

    def test_executed_pass(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "PASS")]
        result = db.build_delegation_cells([census], identities("add"), results)
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_PASS")
        self.assertEqual(cell["execution"]["executed"], 1)

    def test_executed_fail(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "FAIL", error="mismatch")]
        result = db.build_delegation_cells([census], identities("add"), results)
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_FAIL")
        self.assertIn("mismatch", cell["reason"])

    def test_fail_wins_over_declined_abort(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "FAIL", error="mismatch"),
                   test_result("oneDNN/add/FLOAT", "ABORT",
                               error="Assumption failed: add/FLOAT: onednn helper did not actually run with the engine enabled (not exercised)")]
        result = db.build_delegation_cells([census], identities("add"), results)
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_FAIL")

    def test_admission_contradiction(self):
        census = make_census("cpu", eager=[eager("oneDNN", "batchnorm_bp")],
                              eager_dtype=[eager_dtype("oneDNN", "batchnorm_bp", "F32")])
        results = [test_result("oneDNN/batchnorm_bp/FLOAT", "ABORT",
                               error="Assumption failed: batchnorm_bp/FLOAT: onednn helper did not actually run with the engine enabled (not exercised)")]
        result = db.build_delegation_cells([census], identities("batchnorm_bp"), results)
        cell = cells_for(result, "cpu", "oneDNN", "batchnorm_bp")[0]
        self.assertEqual(cell["status"], "ADMISSION_CONTRADICTION")
        contradiction_findings = [f for f in result["findings"] if f["rule"] == "DELEGATION_ADMISSION_CONTRADICTION"]
        self.assertEqual(len(contradiction_findings), 1)
        self.assertEqual(contradiction_findings[0]["severity"], db.ERROR)
        self.assertEqual(contradiction_findings[0]["lane"], "oneDNN")

    def test_pass_wins_over_declined_abort(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "PASS"),
                   test_result("oneDNN/add/FLOAT", "ABORT",
                               error="Assumption failed: add/FLOAT: onednn helper did not actually run with the engine enabled (not exercised)")]
        result = db.build_delegation_cells([census], identities("add"), results)
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_PASS")

    def test_latest_result_wins_over_stale_rerun(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        stale_fail = test_result("oneDNN/add/FLOAT", "FAIL", error="old mismatch")
        stale_fail["ts"] = "2026-11-07T00:00:00Z"
        latest_pass = test_result("oneDNN/add/FLOAT", "PASS")
        latest_pass["ts"] = "2026-11-09T00:00:00Z"
        # Stale-first ordering: a naive accumulate-everything tally would still see fail=1 and
        # wrongly report EXECUTED_FAIL even though the latest rerun passed.
        result = db.build_delegation_cells([census], identities("add"), [stale_fail, latest_pass])
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_PASS")
        self.assertEqual(cell["execution"]["executed"], 1)
        self.assertEqual(cell["execution"]["failed"], 0)

    def test_vendor_library_version_overlay(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"), vendor_library_versions={"oneDNN": "3.4.1"})
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["vendorVersion"], "3.4.1")
        acl_cell = cells_for(result, "cpu", "acl", "add")[0]
        self.assertIsNone(acl_cell["vendorVersion"])

    def test_mapping_kind_derived_vs_hand_written(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add", mode="DERIVED"),
                                           eager("acl", "conv2d", mode="HAND_WRITTEN")],
                              eager_dtype=[eager_dtype("oneDNN", "add", "F32"), eager_dtype("acl", "conv2d", "F32")])
        result = db.build_delegation_cells([census], identities("add", "conv2d"))
        self.assertEqual(cells_for(result, "cpu", "oneDNN", "add")[0]["mappingKind"], "DERIVED")
        self.assertEqual(cells_for(result, "cpu", "acl", "conv2d")[0]["mappingKind"], "HAND_WRITTEN")

    def test_unknown_vendor_gets_cell_and_finding_not_crash(self):
        census = make_census("cpu", eager=[eager("newVendor", "add")], eager_dtype=[eager_dtype("newVendor", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        cell = cells_for(result, "cpu", "newVendor", "add")[0]
        self.assertEqual(cell["vendorLibrary"], "newVendor")
        unknown_findings = [f for f in result["findings"] if f["rule"] == "DELEGATION_UNKNOWN_VENDOR"]
        self.assertEqual(len(unknown_findings), 1)

    def test_row_unresolved_falls_back_and_flags(self):
        census = make_census("cpu", eager=[eager("oneDNN", "ghost_row")], eager_dtype=[eager_dtype("oneDNN", "ghost_row", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        cell = cells_for(result, "cpu", "oneDNN", "row:ghost_row")[0]
        self.assertEqual(cell["status"], "ADMITTED_UNTESTED")
        unresolved = [f for f in result["findings"] if f["rule"] == "DELEGATION_ROW_UNRESOLVED"]
        self.assertEqual(len(unresolved), 1)

    def test_eager_mode_conflict_is_flagged(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add", mode="DERIVED"),
                                           eager("oneDNN", "add", mode="HAND_WRITTEN")])
        result = db.build_delegation_cells([census], identities("add"))
        conflicts = [f for f in result["findings"] if f["rule"] == "DELEGATION_EAGER_MODE_CONFLICT"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["severity"], db.ERROR)

    def test_multiple_identity_aliases_for_one_row_each_get_a_cell(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        idents = identities("add_alias_1", "add_alias_2")
        idents["add_alias_1"]["row"] = "add"
        idents["add_alias_2"]["row"] = "add"
        result = db.build_delegation_cells([census], idents)
        self.assertEqual(len(cells_for(result, "cpu", "oneDNN", "add_alias_1")), 1)
        self.assertEqual(len(cells_for(result, "cpu", "oneDNN", "add_alias_2")), 1)

    def test_census_with_no_delegation_evidence_produces_no_cells(self):
        census = make_census("cpu")
        result = db.build_delegation_cells([census], identities("add"))
        self.assertEqual(result["cells"], {})

    def test_artifact_lanes_include_full_vendor_roster(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        result = db.build_delegation_cells([census], identities("add"))
        self.assertIn("cpu", result["artifactLanes"])
        self.assertTrue(set(db.VENDOR_LIBRARY_INFO).issubset(set(result["artifactLanes"]["cpu"])))

    def test_backend_alias_join_across_artifact_naming(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add")], eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "PASS", backend="nd4j-native")]
        result = db.build_delegation_cells([census], identities("add"), results)
        cell = cells_for(result, "cpu", "oneDNN", "add")[0]
        self.assertEqual(cell["status"], "EXECUTED_PASS")


class HeadlineCountsTests(unittest.TestCase):
    def test_vendor_headline_counts(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add"), eager("oneDNN", "matmul")],
                              eager_dtype=[eager_dtype("oneDNN", "add", "F32")])
        results = [test_result("oneDNN/add/FLOAT", "PASS")]
        result = db.build_delegation_cells([census], identities("add", "matmul"), results)
        counts = db.vendor_headline_counts(result["cells"].values())
        self.assertEqual(counts["oneDNN"]["EXECUTED_PASS"], 1)
        self.assertEqual(counts["oneDNN"]["DECLINED"], 1)
        self.assertGreater(counts["ARM Compute Library"]["NOT_RUNNABLE"], 0)

    def test_hand_written_helper_counts(self):
        census = make_census("cpu", eager=[eager("oneDNN", "add", mode="DERIVED"),
                                           eager("acl", "conv2d", mode="HAND_WRITTEN")],
                              eager_dtype=[eager_dtype("oneDNN", "add", "F32"), eager_dtype("acl", "conv2d", "F32")])
        result = db.build_delegation_cells([census], identities("add", "conv2d"))
        counts = db.hand_written_helper_counts(result["cells"].values())
        self.assertEqual(counts["oneDNN"]["derived"], 1)
        self.assertEqual(counts["ARM Compute Library"]["handWritten"], 1)


if __name__ == "__main__":
    unittest.main()

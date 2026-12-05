#!/usr/bin/env python3
"""Unit tests for op_coverage.py on synthetic censuses and ledgers.

Run: python3 -m unittest tools/coverage/test_op_coverage.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import op_coverage as oc  # noqa: E402


def identity(key, row, dtypes, primary=None, kind="DECLARABLE", category=None):
    doc = {"identity": key, "kind": kind, "primary": primary or key, "nativeDtypeMask": ",".join(dtypes),
           "nativeDtypeAuthority": "NATIVE_INPUT0_DESCRIPTOR", "row": row}
    if category is not None:
        doc["category"] = category
    return doc


def cell(lane, key, dtype, admitted, verdict=None, cause="", reason="", declared=True, production=None, probed=None,
         route=None, route_policy=None):
    verdict = verdict or ("EMIT" if admitted else "DECLINE")
    if not declared:
        cause = cause or "NO_ROW"
    # Native export: the typed probe counts as verified for every verdict it did not decline.
    probed = verdict != "DECLINE" if probed is None else probed
    doc = {"lane": lane, "identity": key, "dtype": dtype, "declared": declared, "admitted": admitted,
           "executed": False, "executionEvidence": "NOT_OBSERVED",
           "productionAdmitted": admitted if production is None else production,
           "typedProbeVerified": probed,
           "verdict": verdict, "cause": cause if not admitted else "", "reason": reason}
    if route is not None:
        doc["route"] = route
    # ADR-0167 per-op routing policy: the matched nd4j.dsp.opLaneRoute rule text, or
    # "DEFAULT" when the active policy has no matching rule. None only models a census
    # produced before this field existed.
    if route_policy is not None:
        doc["routePolicy"] = route_policy
    return doc


def scope_excluded_cell(lane, key, dtype, category):
    """An ADMITTED cell the lane annotates SCOPE_EXCLUDED:<category> (KernelLaneCoverage.cpp): the verdict
    stays CENTRAL_TYPED_ADMISSION (never DECLINE) and `cell()` zeroes the cause of admitted cells, so
    the marker is set afterwards, exactly as the native export carries it."""
    doc = cell(lane, key, dtype, True, verdict="CENTRAL_TYPED_ADMISSION")
    doc["cause"] = oc.SCOPE_EXCLUDED_PREFIX + category
    return doc


def census(artifact, lanes, identities, cells, report_extra="", issues=0):
    native = {"schemaVersion": 1, "primaryCount": len(identities), "legacyCount": 0,
              "denominator": len(identities), "identities": identities, "cells": cells}
    return {"schema": oc.CENSUS_SCHEMA, "schemaVersion": oc.SCHEMA_VERSION, "artifact": artifact,
            "nativeOpsClass": "Nd4j" + artifact, "backendClass": "Backend", "buildFingerprint": "fp-" + artifact,
            "createdAt": "2026-10-25T00:00:00Z", "catalogIssueCount": issues, "native": native,
            "report": "COVERAGE_LANES " + ",".join(lanes) + "\n" + report_extra}


def ledger_record(artifact, test, status, cells, auto_fingerprint=True):
    # Real ledgers are always artifact-scoped and (as of ADR-0151 section 3's native stamp)
    # always carry a buildFingerprint matching their artifact's census ("fp-" + artifact is
    # the census() helper's own convention above). Auto-stamping here keeps every
    # pre-existing exec_cell(...) fixture call representing well-formed modern evidence
    # without having to pass build_fingerprint at every call site; a cell that already set
    # its own (e.g. a deliberately mismatched) buildFingerprint is left alone either way.
    # Pass auto_fingerprint=False to construct genuinely legacy (pre-fingerprint) evidence.
    stamped = [dict(c) for c in cells]
    if auto_fingerprint:
        for c in stamped:
            c.setdefault("buildFingerprint", "fp-" + artifact)
    return {"schema": oc.LEDGER_SCHEMA, "schemaVersion": oc.SCHEMA_VERSION, "artifact": artifact,
            "test": test, "status": status, "cells": stamped}


def exec_cell(lane, key, dtype, executed=1, failed=0, failure="", mode="EMIT", build_fingerprint=None):
    result = {"lane": lane, "identity": key, "dtype": dtype, "mode": mode, "executed": executed,
              "failed": failed, "failure": failure}
    if build_fingerprint is not None:
        result["buildFingerprint"] = build_fingerprint
    return result


def cuda_census():
    ids = [identity("add", "add", ["FLOAT32", "HALF"]), identity("unique", "-", ["FLOAT32"])]
    cells = [cell("triton", "add", "FLOAT32", True), cell("triton", "add", "HALF", False, cause="TOKEN_MISSING:x",
                                                           reason="no half token"),
             cell("nvrtc", "add", "FLOAT32", True), cell("nvrtc", "add", "HALF", True),
             cell("triton", "unique", "FLOAT32", False, declared=False, reason="NO_ROW"),
             cell("nvrtc", "unique", "FLOAT32", False, declared=False, reason="NO_ROW")]
    return census("cuda", ["triton", "nvrtc"], ids, cells)


def vulkan_census(add_half=True):
    ids = [identity("add", "add", ["FLOAT32", "HALF"]), identity("unique", "-", ["FLOAT32"])]
    cells = [cell("vulkan", "add", "FLOAT32", True),
             cell("vulkan", "add", "HALF", add_half, cause="" if add_half else "PRODUCTION_DECLINE",
                  reason="" if add_half else "vulkan half off"),
             cell("vulkan", "unique", "FLOAT32", False, declared=False, reason="NO_ROW")]
    return census("vulkan", ["vulkan"], ids, cells)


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

    def put_ledger(self, records, name="ledger-cuda-1.jsonl"):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    def model(self, *inputs):
        censuses, ledgers, runs = oc.collect_inputs([str(p) for p in (inputs or [self.dir])])
        return oc.build_model(censuses, ledgers, runs)


def findings(model, rule):
    return [f for f in model["findings"] if f["rule"] == rule]


def status_of(model, artifact, lane, key, dtype):
    for c in model["cells"]:
        if (c["artifact"], c["lane"], c["identity"], c["dtype"]) == (artifact, lane, key, dtype):
            return c["status"]
    raise AssertionError(f"no cell {artifact} {lane} {key} {dtype}")


def cell_of(model, artifact, lane, key, dtype):
    for c in model["cells"]:
        if (c["artifact"], c["lane"], c["identity"], c["dtype"]) == (artifact, lane, key, dtype):
            return c
    raise AssertionError(f"no cell {artifact} {lane} {key} {dtype}")


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = oc.main(argv)
    return code, out.getvalue(), err.getvalue()


class CensusOnlyTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def test_statuses_without_ledger(self):
        self.fx.put_census(cuda_census())
        model = self.fx.model()
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual("DECLINED", status_of(model, "cuda", "triton", "add", "HALF"))
        self.assertEqual("NO_ROW", status_of(model, "cuda", "triton", "unique", "FLOAT32"))
        self.assertEqual("REGISTERED", status_of(model, "cuda", "native", "add", "HALF"))
        self.assertEqual(["unique"], [f["identity"] for f in findings(model, "NO_ROW")])
        # ADR-0168 section 8: triton admits a call of `add`, so the HALF call it does not take runs on the
        # native op and is no finding; no dtype-parity rule exists.
        self.assertEqual([], [f for f in findings(model, "DECLINE") if f["lane"] == "triton" and f["identity"] == "add"])
        self.assertEqual([], findings(model, "DTYPE_PARITY"))
        self.assertEqual(["GPU_PARITY"], [r["rule"] for r in model["rulesNotEvaluated"]])
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])

    def test_device_build_unverified_is_not_a_decline(self):
        ids = [identity("add", "add", ["FLOAT32", "HALF"])]
        cells = [cell("nnapi", "add", "FLOAT32", False, verdict=oc.DEVICE_BUILD_UNVERIFIED,
                      cause="DEVICE_BUILD_UNVERIFIED:add", reason="NNAPI runtime absent on host"),
                 cell("nnapi", "add", "HALF", False, cause="ROW_DTYPE_MASK", reason="no half")]
        self.fx.put_census(census("cpu", ["nnapi"], ids, cells))
        model = self.fx.model()
        self.assertEqual("DEVICE_UNVERIFIED", status_of(model, "cpu", "nnapi", "add", "FLOAT32"))
        self.assertEqual("DECLINED", status_of(model, "cpu", "nnapi", "add", "HALF"))
        unverified = findings(model, "DEVICE_UNVERIFIED")
        self.assertEqual([("nnapi", "add", "FLOAT32")], [(f["lane"], f["identity"], f["dtype"]) for f in unverified])
        self.assertEqual(oc.GAP, unverified[0]["severity"])
        self.assertEqual(["HALF"], [f["dtype"] for f in findings(model, "DECLINE")])
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])

    def test_scope_excluded_is_admitted_policy_not_a_decline_or_a_gap(self):
        # Triton admits the reduction (capability) but does not compile it by default (ADR-0136 C.7).
        ids = [identity("reduce_sum", "reduce_sum", ["FLOAT32", "HALF"]), identity("add", "add", ["FLOAT32"])]
        cells = [scope_excluded_cell("triton", "reduce_sum", "FLOAT32", "REDUCTION"),
                 cell("triton", "reduce_sum", "HALF", False, cause="TOKEN_MISSING:half", reason="no half token"),
                 cell("triton", "add", "FLOAT32", True, verdict="CENTRAL_TYPED_ADMISSION")]
        self.fx.put_census(census("cuda", ["triton"], ids, cells))
        model = self.fx.model()
        self.assertEqual("SCOPE_EXCLUDED", status_of(model, "cuda", "triton", "reduce_sum", "FLOAT32"))
        stored = cell_of(model, "cuda", "triton", "reduce_sum", "FLOAT32")
        self.assertTrue(stored["admitted"])
        self.assertEqual("CENTRAL_TYPED_ADMISSION", stored["verdict"])  # the admission verdict is untouched
        self.assertEqual("SCOPE_EXCLUDED:REDUCTION", stored["cause"])
        self.assertIn("SCOPE_EXCLUDED", oc.ADMITTED_STATUSES)
        self.assertNotIn("SCOPE_EXCLUDED", oc.EXECUTED_STATUSES)
        # An ordinary admitted cell and a genuine decline keep their own statuses.
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual("DECLINED", status_of(model, "cuda", "triton", "reduce_sum", "HALF"))
        # Policy is not a finding: no UNTESTED gap and no error. The scope-excluded cell is an admitted call of
        # the op, so the op is covered and the HALF call the lane does not take is no gap (ADR-0168 section 8).
        self.assertEqual([], findings(model, "UNTESTED"))
        self.assertEqual([], findings(model, "DECLINE"))
        self.assertEqual([], findings(model, "DTYPE_PARITY"))
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])

    def test_native_deferred_row_is_its_own_status_not_work_not_a_decline(self):
        # ADR-0169: a CONTROL/LIST/HOST_EFFECT row is executed by the DSP plan; every lane reports NATIVE_DEFERRED.
        ids = [identity("Switch", "Switch", ["FLOAT32"], category="CONTROL"), identity("add", "add", ["FLOAT32"])]
        cells = [cell("triton", "Switch", "FLOAT32", False, verdict=oc.NATIVE_DEFERRED, cause="NATIVE_DEFERRED:Switch",
                      reason="CONTROL: executed by the DSP plan (ADR-0153), not lowered by this lane"),
                 cell("nvrtc", "Switch", "FLOAT32", False, verdict=oc.NATIVE_DEFERRED, cause="NATIVE_DEFERRED:Switch",
                      reason="CONTROL: executed by the DSP plan (ADR-0153), not lowered by this lane"),
                 cell("triton", "add", "FLOAT32", True), cell("nvrtc", "add", "FLOAT32", True)]
        self.fx.put_census(census("cuda", ["triton", "nvrtc"], ids, cells))
        model = self.fx.model()
        self.assertEqual("NATIVE_DEFERRED", status_of(model, "cuda", "triton", "Switch", "FLOAT32"))
        self.assertEqual("NATIVE_DEFERRED", status_of(model, "cuda", "nvrtc", "Switch", "FLOAT32"))
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertNotIn("NATIVE_DEFERRED", oc.ADMITTED_STATUSES)
        self.assertNotIn("NATIVE_DEFERRED", oc.EXECUTED_STATUSES)
        self.assertIn("NATIVE_DEFERRED", oc.STATUS_ORDER)
        self.assertIn("NATIVE_DEFERRED", oc.GRID_SYMBOL)
        # Not untested work, not a decline, not a missing row, not an error: no finding at all for the row.
        for rule in ("DECLINE", "UNTESTED", "NO_ROW", "DTYPE_PARITY", "DEVICE_UNVERIFIED", "HONESTY"):
            self.assertEqual([], [f for f in findings(model, rule) if f.get("identity") == "Switch"], rule)
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])
        # Its row is registered, so the identity itself is not reported as missing.
        self.assertEqual("CONTROL", model["identities"]["Switch"]["category"])

    def test_exempt_fixture_and_opaque_native_are_named_statuses_not_no_row(self):
        # ADR-0169 coverage-contract exemptions: no row, but a named reason, visible under their own status.
        fixture = identity("noop", "-", ["FLOAT32"])
        fixture.update(exemption="FIXTURE_NOT_PRODUCT_OP", exemptionReason="FIXTURE_NOT_PRODUCT_OP")
        string = identity("split_string", "-", ["UTF8"])
        string.update(exemption="OPAQUE_NATIVE", exemptionReason="NO_STRING_KERNEL_DTYPE")
        ids = [fixture, string, identity("unique", "-", ["FLOAT32"])]
        cells = [cell("triton", "noop", "FLOAT32", False, verdict=oc.NATIVE_DEFERRED, declared=False,
                      cause="FIXTURE_NOT_PRODUCT_OP:noop", reason="FIXTURE_NOT_PRODUCT_OP: test fixture"),
                 cell("triton", "split_string", "UTF8", False, verdict=oc.NATIVE_DEFERRED, declared=False,
                      cause="NATIVE_DEFERRED:split_string", reason="NO_STRING_KERNEL_DTYPE: no string dtype bit"),
                 cell("triton", "unique", "FLOAT32", False, declared=False, reason="NO_ROW")]
        self.fx.put_census(census("cuda", ["triton"], ids, cells))
        model = self.fx.model()
        self.assertEqual("FIXTURE_NOT_PRODUCT_OP", status_of(model, "cuda", "triton", "noop", "FLOAT32"))
        self.assertEqual("NATIVE_DEFERRED", status_of(model, "cuda", "triton", "split_string", "UTF8"))
        self.assertEqual("NO_ROW", status_of(model, "cuda", "triton", "unique", "FLOAT32"))
        # Only the genuinely rowless op is a NO_ROW work item; the exempt ones are counted under their status.
        self.assertEqual(["unique"], [f["identity"] for f in findings(model, "NO_ROW")])
        self.assertEqual("FIXTURE_NOT_PRODUCT_OP", model["identities"]["noop"]["exemption"])
        self.assertEqual("NO_STRING_KERNEL_DTYPE", model["identities"]["split_string"]["exemptionReason"])
        self.assertIsNone(model["identities"]["unique"]["exemption"])
        self.assertEqual(Counter({"FIXTURE_NOT_PRODUCT_OP": 1, "NATIVE_DEFERRED": 1, "NO_ROW": 1}),
                         Counter(c["status"] for c in model["cells"] if c["lane"] == "triton"))
        self.assertEqual([], findings(model, "HONESTY"))
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])

    def test_rowless_deferred_cell_without_a_named_cause_is_an_honesty_error(self):
        # A rowless cell must say NO_ROW or name its exemption; a producer that lost the reason is a defect.
        ids = [identity("mystery", "-", ["FLOAT32"])]
        cells = [cell("triton", "mystery", "FLOAT32", False, verdict=oc.NATIVE_DEFERRED, declared=False,
                      cause="UNNAMED", reason="")]
        self.fx.put_census(census("cuda", ["triton"], ids, cells))
        honesty = findings(self.fx.model(), "HONESTY")
        self.assertEqual(1, len(honesty))
        self.assertIn("missing row was not reported as NO_ROW", honesty[0]["detail"])

    def test_native_deferred_does_not_hide_a_real_decline_on_the_same_identity(self):
        # The deferred status is per cell: a different dtype of the same row that truly declines stays a gap.
        ids = [identity("create_list", "create_list", ["FLOAT32", "HALF"], category="LIST")]
        cells = [cell("triton", "create_list", "FLOAT32", False, verdict=oc.NATIVE_DEFERRED,
                      cause="NATIVE_DEFERRED:create_list", reason="LIST: executed by the DSP plan (ADR-0152)"),
                 cell("triton", "create_list", "HALF", False, cause="TOKEN_MISSING:half", reason="no half token")]
        self.fx.put_census(census("cuda", ["triton"], ids, cells))
        model = self.fx.model()
        self.assertEqual("NATIVE_DEFERRED", status_of(model, "cuda", "triton", "create_list", "FLOAT32"))
        self.assertEqual("DECLINED", status_of(model, "cuda", "triton", "create_list", "HALF"))
        self.assertEqual(["HALF"], [f["dtype"] for f in findings(model, "DECLINE")])
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])

    def test_scope_excluded_cause_on_a_declined_cell_stays_declined(self):
        # The marker only means something on an ADMITTED cell; a decline that happens to carry the text is still a decline.
        ids = [identity("reduce_sum", "reduce_sum", ["FLOAT32"])]
        self.fx.put_census(census("cuda", ["triton"], ids, [
            cell("triton", "reduce_sum", "FLOAT32", False, cause="SCOPE_EXCLUDED:REDUCTION", reason="declined")]))
        self.assertEqual("DECLINED", status_of(self.fx.model(), "cuda", "triton", "reduce_sum", "FLOAT32"))

    def test_gpu_parity_needs_both_families(self):
        self.fx.put_census(cuda_census())
        self.fx.put_census(vulkan_census(add_half=False))
        model = self.fx.model()
        self.assertEqual([], model["rulesNotEvaluated"])
        parity = findings(model, "GPU_PARITY")
        self.assertEqual([("add", "HALF", "vulkan")], [(f["identity"], f["dtype"], f["lane"]) for f in parity])
        self.assertIn("PRODUCTION_DECLINE", parity[0]["detail"])

    def test_gpu_parity_clean_when_vulkan_matches(self):
        self.fx.put_census(cuda_census())
        self.fx.put_census(vulkan_census(add_half=True))
        self.assertEqual([], findings(self.fx.model(), "GPU_PARITY"))

    def test_honesty_rejects_admission_without_production(self):
        doc = cuda_census()
        doc["native"]["cells"][0]["productionAdmitted"] = False
        self.fx.put_census(doc)
        honesty = findings(self.fx.model(), "HONESTY")
        self.assertEqual(1, len(honesty))
        self.assertIn("production decline", honesty[0]["detail"])

    def test_honesty_rejects_admission_without_typed_probe(self):
        doc = cuda_census()
        doc["native"]["cells"][0]["typedProbeVerified"] = False
        self.fx.put_census(doc)
        honesty = findings(self.fx.model(), "HONESTY")
        self.assertEqual(["ADMITTED without a verified typed admission walk triton add FLOAT32"], [f["detail"] for f in honesty])

    def test_unverified_sample_is_not_fabricated_typed_admission(self):
        cells = [cell("nnapi", "add", "FLOAT32", False, verdict=oc.DEVICE_BUILD_UNVERIFIED,
                      cause="DEVICE_BUILD_UNVERIFIED:add", reason="NNAPI runtime absent on host", probed=False)]
        self.fx.put_census(census("cpu", ["nnapi"], [identity("add", "add", ["FLOAT32"])], cells))
        honesty = findings(self.fx.model(), "HONESTY")
        self.assertEqual([], honesty)
        stored = self.fx.model()["cells"]
        self.assertFalse(any(c.get("emitted") or c.get("buildVerified") for c in stored))

    def test_source_generation_cannot_attest_to_compile_or_another_dtype(self):
        native = cuda_census()["native"]
        native["observations"] = [{"lane": "triton", "identity": "add", "dtype": "FLOAT32", "row": "add",
                                  "inputs": "FLOAT32,FLOAT32", "outputs": "FLOAT32", "compute": "FLOAT32",
                                  "generated": True, "compiled": False, "executed": False,
                                  "cached": False, "artifact": ""}]
        native["cells"][0].update(emitted=True, buildVerified=True)
        native["cells"][1].update(emitted=True, buildVerified=False)
        problems = [p["detail"] for p in oc.honesty_problems(native, "cuda")]
        self.assertIn("BUILD receipt mismatch triton add FLOAT32", problems)
        self.assertIn("EMITTED without matching production signature triton add HALF", problems)
        native["observations"][0].update(compiled=True)
        problems = [p["detail"] for p in oc.honesty_problems(native, "cuda")]
        self.assertTrue(any("successful artifact evidence lacks identity" in p for p in problems))

    def test_keyed_observation_storage_is_checked_per_half(self):
        # ADR-0196: a cast/bitcast/ggml_dequantize observation carries its cell key "<BASE>><TARGET>" (the export's
        # nativeCoverageCellKey): it joins its keyed cell, and its storage is read per half.
        def native_with(inputs, outputs):
            return {"cells": [{"lane": "openvino", "identity": "declarable/cast", "dtype": "F32>I64", "declared": True,
                               "admitted": False, "executed": False, "verdict": "DECLINE", "cause": "NATIVE_SLOT:cast"}],
                    "observations": [{"lane": "openvino", "identity": "declarable/cast", "dtype": "F32>I64",
                                      "row": "cast", "inputs": inputs, "outputs": outputs, "compute": "F32",
                                      "generated": True, "compiled": False, "executed": False, "cached": False,
                                      "artifact": ""}]}

        def storage_problems(native):
            return [p["detail"] for p in oc.honesty_problems(native, "cpu")
                    if "storage" in p["detail"] or "absent" in p["detail"]]

        self.assertEqual([], storage_problems(native_with("F32", "I64")))
        self.assertEqual(["observed target differs from actual native output storage "
                          "('openvino', 'declarable/cast', 'F32>I64')"], storage_problems(native_with("F32", "I32")))
        self.assertEqual(["observed dtype differs from actual native storage signature "
                          "('openvino', 'declarable/cast', 'F32>I64')"], storage_problems(native_with("I64", "I64")))

    def test_cell_without_typed_probe_field_is_malformed(self):
        doc = cuda_census()
        del doc["native"]["cells"][1]["typedProbeVerified"]
        self.fx.put_census(doc)
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(self.fx.dir / "r")])
        self.assertEqual(2, code)
        self.assertIn("field 'typedProbeVerified' must be a boolean", stderr)

    def test_census_error_and_catalog_issues_are_errors(self):
        self.fx.put_census(census("cuda", ["triton"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("triton", "add", "FLOAT32", True)],
                                  report_extra="COVERAGE_ERROR boom\n", issues=2))
        details = [f["detail"] for f in findings(self.fx.model(), "CENSUS_ERROR")]
        self.assertEqual(["COVERAGE_ERROR boom", "kernelSpecCatalogIssueCount = 2"], sorted(details))

    def test_backend_only_and_build_gap(self):
        extra = ("COVERAGE_BACKEND_ONLY vulkan my_vk_op\n"
                 "COVERAGE_BUILD addrow add DECLARABLE PAIRWISE 2 0 NEEDS_BUILDER cell=in:0 no builder for x\n")
        self.fx.put_census(census("vulkan", ["vulkan"], [identity("add", "addrow", ["FLOAT32"])],
                                  [cell("vulkan", "add", "FLOAT32", True)], report_extra=extra))
        model = self.fx.model()
        self.assertEqual(["catalog entry outside KernelSpecOpTable: my_vk_op"],
                         [f["detail"] for f in findings(model, "BACKEND_ONLY")])
        self.assertEqual(["row addrow: no builder for x"], [f["detail"] for f in findings(model, "BUILD_GAP")])

    def test_identity_category_is_carried_and_absence_is_unavailable(self):
        self.fx.put_census(census("cpu", ["cpu_mlir"],
                                  [identity("add", "add", ["FLOAT32"], category="BINARY_ELEMENTWISE"),
                                   identity("ghost", "-", ["FLOAT32"])],
                                  [cell("cpu_mlir", "add", "FLOAT32", True),
                                   cell("cpu_mlir", "ghost", "FLOAT32", False, declared=False)]))
        model = self.fx.model()
        self.assertEqual(model["identities"]["add"]["category"], "BINARY_ELEMENTWISE")
        # older census with no "category" field at all -- UNAVAILABLE (None), never fabricated.
        self.assertIsNone(model["identities"]["ghost"]["category"])

    def test_cell_route_is_carried_and_absence_is_unavailable(self):
        self.fx.put_census(census("cpu", ["onednn_graph"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("onednn_graph", "add", "FLOAT32", True, route="TRANSLATED")]))
        self.fx.put_census(census("vulkan", ["vulkan"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("vulkan", "add", "FLOAT32", True)]), name="census-vulkan.json")
        model = self.fx.model()
        routed = next(c for c in model["cells"] if c["artifact"] == "cpu" and c["lane"] == "onednn_graph")
        self.assertEqual(routed["route"], "TRANSLATED")
        unrouted = next(c for c in model["cells"] if c["artifact"] == "vulkan" and c["lane"] == "vulkan")
        self.assertIsNone(unrouted["route"])

    def test_cell_route_policy_is_carried_and_absence_is_unavailable(self):
        self.fx.put_census(census("cpu", ["onednn_graph"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("onednn_graph", "add", "FLOAT32", True, route="TRANSLATED",
                                        route_policy="add=translated")]))
        self.fx.put_census(census("vulkan", ["vulkan"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("vulkan", "add", "FLOAT32", True, route_policy="DEFAULT")]),
                           name="census-vulkan.json")
        self.fx.put_census(census("cuda", ["triton"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("triton", "add", "FLOAT32", True)]), name="census-cuda.json")
        model = self.fx.model()
        ruled = next(c for c in model["cells"] if c["artifact"] == "cpu" and c["lane"] == "onednn_graph")
        self.assertEqual(ruled["routePolicy"], "add=translated")
        default = next(c for c in model["cells"] if c["artifact"] == "vulkan" and c["lane"] == "vulkan")
        self.assertEqual(default["routePolicy"], "DEFAULT")
        # older census with no "routePolicy" field at all -- UNAVAILABLE (None), never fabricated
        # as "DEFAULT"; callers must not conflate the two.
        unavailable = next(c for c in model["cells"] if c["artifact"] == "cuda" and c["lane"] == "triton")
        self.assertIsNone(unavailable["routePolicy"])

    def test_unknown_lane_is_an_error(self):
        self.fx.put_census(census("cuda", ["warp"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("warp", "add", "FLOAT32", True)]))
        self.assertEqual(["warp"], [f["lane"] for f in findings(self.fx.model(), "UNKNOWN_LANE")])

    def test_artifact_op_mismatch(self):
        self.fx.put_census(cuda_census())
        vk = vulkan_census()
        vk["native"]["identities"] = vk["native"]["identities"][:1]
        vk["native"]["denominator"] = 1
        vk["native"]["cells"] = [c for c in vk["native"]["cells"] if c["identity"] == "add"]
        self.fx.put_census(vk)
        mismatch = findings(self.fx.model(), "ARTIFACT_OP_MISMATCH")
        self.assertEqual([("unique", "registered in cuda but not in vulkan")],
                         [(f["identity"], f["detail"]) for f in mismatch])


class MalformedInputTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def test_denominator_must_match(self):
        doc = cuda_census()
        doc["native"]["denominator"] = 7
        self.fx.put_census(doc)
        with self.assertRaisesRegex(oc.CoverageError, "denominator"):
            self.fx.model()

    def test_two_censuses_for_one_artifact(self):
        self.fx.put_census(cuda_census())
        self.fx.put_census(cuda_census(), name="census-cuda-again.json")
        with self.assertRaisesRegex(oc.CoverageError, "two censuses"):
            self.fx.model()

    def test_lane_outside_report_lanes(self):
        doc = cuda_census()
        doc["report"] = "COVERAGE_LANES triton\n"
        self.fx.put_census(doc)
        with self.assertRaisesRegex(oc.CoverageError, "not in COVERAGE_LANES"):
            self.fx.model()

    def test_ledger_failure_needs_reason(self):
        self.fx.put_census(cuda_census())
        self.fx.put_ledger([ledger_record("cuda", "T#a", "FAIL", [exec_cell("triton", "add", "FLOAT32", 0, 1)])])
        with self.assertRaisesRegex(oc.CoverageError, "failure reason"):
            self.fx.model()

    def test_ledger_cell_needs_an_execution(self):
        self.fx.put_census(cuda_census())
        self.fx.put_ledger([ledger_record("cuda", "T#a", "PASS", [exec_cell("triton", "add", "FLOAT32", 0, 0)])])
        with self.assertRaisesRegex(oc.CoverageError, "at least one execution"):
            self.fx.model()

    def test_ledger_alone_has_no_denominator(self):
        path = self.fx.put_ledger([ledger_record("cuda", "T#a", "PASS", [])])
        with self.assertRaisesRegex(oc.CoverageError, "at least one census"):
            self.fx.model(path)

    def test_bad_run_metadata(self):
        self.fx.put_census(cuda_census())
        (self.fx.dir / "run.json").write_text(json.dumps({"schema": oc.RUN_SCHEMA, "schemaVersion": 1}),
                                             encoding="utf-8")
        with self.assertRaisesRegex(oc.CoverageError, "gitCommit"):
            self.fx.model()


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        self.fx.put_census(cuda_census())

    def test_execution_statuses_and_rules(self):
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#f32", "PASS", [exec_cell("triton", "add", "FLOAT32", 3),
                                                          exec_cell("native", "add", "HALF", 1, mode="NATIVE")]),
            ledger_record("cuda", "AddTest#half", "PASS", [exec_cell("triton", "add", "HALF", 1)]),
            ledger_record("cuda", "AddTest#nvrtc", "FAIL", [exec_cell("nvrtc", "add", "FLOAT32", 0, 2, "err 700")]),
            ledger_record("cuda", "AddTest#nvrtcHalf", "ABORT", [exec_cell("nvrtc", "add", "HALF", 1)]),
            ledger_record("cuda", "Ghost#x", "PASS", [exec_cell("triton", "ghost", "FLOAT32", 1)]),
        ])
        model = self.fx.model()
        self.assertEqual("EXECUTED_PASS", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual("EXECUTED_PASS", status_of(model, "cuda", "native", "add", "HALF"))
        self.assertEqual("REGISTERED_UNTESTED", status_of(model, "cuda", "native", "add", "FLOAT32"))
        self.assertEqual("EXECUTED_UNADMITTED", status_of(model, "cuda", "triton", "add", "HALF"))
        self.assertEqual("EXECUTED_FAIL", status_of(model, "cuda", "nvrtc", "add", "FLOAT32"))
        self.assertEqual("EXECUTED_TEST_FAILED", status_of(model, "cuda", "nvrtc", "add", "HALF"))
        self.assertEqual("UNLISTED", status_of(model, "cuda", "triton", "ghost", "FLOAT32"))
        self.assertIn("err 700", findings(model, "EXEC_FAIL")[0]["detail"])
        self.assertEqual(1, len(findings(model, "EXEC_UNADMITTED")))
        self.assertEqual(1, len(findings(model, "UNLISTED_EXECUTION")))
        self.assertEqual(["AddTest#nvrtcHalf"], [f["detail"].split(": ")[1] for f in findings(model, "EXEC_TEST_FAILED")])
        self.assertEqual(5, model["artifacts"]["cuda"]["ledgerTests"])

    def test_forced_lane_execution_outranks_scope_excluded(self):
        # LaneUnderTest.TRITON forces the lane (tritonCompileAll=true): a SCOPE_EXCLUDED cell that a test
        # really executes is EXECUTED_PASS -- the annotation never hides execution evidence.
        ids = [identity("reduce_sum", "reduce_sum", ["FLOAT32"])]
        self.fx.put_census(census("cuda", ["triton"], ids,
                                  [scope_excluded_cell("triton", "reduce_sum", "FLOAT32", "REDUCTION")]))
        self.fx.put_ledger([ledger_record("cuda", "ReduceTest#forced", "PASS",
                                          [exec_cell("triton", "reduce_sum", "FLOAT32", 2)])])
        model = self.fx.model()
        self.assertEqual("EXECUTED_PASS", status_of(model, "cuda", "triton", "reduce_sum", "FLOAT32"))
        self.assertEqual([], findings(model, "EXEC_UNADMITTED"))

    def test_scope_excluded_with_a_ledger_present_is_not_untested_work(self):
        ids = [identity("reduce_sum", "reduce_sum", ["FLOAT32"]), identity("add", "add", ["FLOAT32"])]
        self.fx.put_census(census("cuda", ["triton"], ids, [
            scope_excluded_cell("triton", "reduce_sum", "FLOAT32", "REDUCTION"),
            cell("triton", "add", "FLOAT32", True, verdict="CENTRAL_TYPED_ADMISSION")]))
        self.fx.put_ledger([ledger_record("cuda", "T#other", "PASS", [exec_cell("native", "add", "FLOAT32", 1, mode="NATIVE")])])
        model = self.fx.model()
        self.assertEqual("SCOPE_EXCLUDED", status_of(model, "cuda", "triton", "reduce_sum", "FLOAT32"))
        self.assertEqual("ADMITTED_UNTESTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual({("triton", "add")}, {(f["lane"], f["identity"]) for f in findings(model, "UNTESTED")})

    def test_ledger_for_unknown_artifact(self):
        self.fx.put_ledger([ledger_record("vulkan", "T#a", "PASS", [exec_cell("vulkan", "add", "FLOAT32")])],
                           name="ledger-vulkan-1.jsonl")
        self.assertEqual(1, len(findings(self.fx.model(), "LEDGER_WITHOUT_CENSUS")))

    def test_untested_admission_is_a_gap_once_a_ledger_exists(self):
        self.fx.put_ledger([ledger_record("cuda", "T#a", "PASS", [exec_cell("triton", "add", "FLOAT32")])])
        untested = findings(self.fx.model(), "UNTESTED")
        self.assertEqual({("nvrtc", "FLOAT32"), ("nvrtc", "HALF")}, {(f["lane"], f["dtype"]) for f in untested})


def legacy_alias_census(alias_cause="LEGACY_ALIAS:declarable/shift_bits"):
    # ADR-0151: ShiftLeft (SCALAR_INT) is never addressed by number from any Java path; its
    # kernel only runs through the shift_bits declarable (BroadcastIntOpsTuple::custom).
    ids = [identity("shiftleft", "-", ["INT32"], primary="ShiftLeft", kind="LEGACY"),
           identity("declarable/shift_bits", "shift_bits", ["INT32"], primary="shift_bits")]
    cells = [cell("cpu", "shiftleft", "INT32", False, cause=alias_cause, reason="legacy opNum, no frontend"),
             cell("cpu", "declarable/shift_bits", "INT32", True)]
    return census("cpu", ["cpu"], ids, cells)


class LegacyAliasTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def test_legacy_alias_inherits_pass(self):
        self.fx.put_census(legacy_alias_census())
        self.fx.put_ledger([ledger_record("cpu", "ShiftBitsTest#f32", "PASS",
                                          [exec_cell("cpu", "declarable/shift_bits", "INT32")])])
        model = self.fx.model()
        self.assertEqual("EXECUTED_PASS", status_of(model, "cpu", "cpu", "declarable/shift_bits", "INT32"))
        self.assertEqual("EXECUTED_PASS", status_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        self.assertEqual("declarable/shift_bits", cell_of(model, "cpu", "cpu", "shiftleft", "INT32")["aliasOf"])
        self.assertFalse(findings(model, "LEGACY_ALIAS_MISSING"))

    def test_legacy_alias_inherits_fail(self):
        self.fx.put_census(legacy_alias_census())
        self.fx.put_ledger([ledger_record("cpu", "ShiftBitsTest#f32", "FAIL",
                                          [exec_cell("cpu", "declarable/shift_bits", "INT32", executed=0, failed=1,
                                                     failure="mismatch")])])
        model = self.fx.model()
        self.assertEqual("EXECUTED_FAIL", status_of(model, "cpu", "cpu", "declarable/shift_bits", "INT32"))
        self.assertEqual("EXECUTED_FAIL", status_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        self.assertEqual("declarable/shift_bits", cell_of(model, "cpu", "cpu", "shiftleft", "INT32")["aliasOf"])

    def test_legacy_alias_missing_target_is_an_error(self):
        self.fx.put_census(legacy_alias_census(alias_cause="LEGACY_ALIAS:declarable/does_not_exist"))
        model = self.fx.model()
        # Never invent credit: the alias target is absent from this census, so the legacy
        # cell keeps the status it would have gotten on its own (not admitted -> DECLINED).
        self.assertEqual("DECLINED", status_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        self.assertNotIn("aliasOf", cell_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        missing = findings(model, "LEGACY_ALIAS_MISSING")
        self.assertEqual(1, len(missing))
        self.assertEqual(oc.ERROR, missing[0]["severity"])
        self.assertIn("declarable/does_not_exist", missing[0]["detail"])
        self.assertIn("shiftleft", missing[0]["detail"])

    def test_non_alias_legacy_cell_is_unaffected(self):
        self.fx.put_census(legacy_alias_census(alias_cause="TOKEN_MISSING:x"))
        model = self.fx.model()
        self.assertEqual("DECLINED", status_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        self.assertNotIn("aliasOf", cell_of(model, "cpu", "cpu", "shiftleft", "INT32"))
        self.assertFalse(findings(model, "LEGACY_ALIAS_MISSING"))


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def report(self, out):
        code, stdout, stderr = run_main(["report", str(self.fx.dir), "--out", str(out)])
        self.assertEqual(0, code, stderr)
        return out / "coverage.json"

    def test_report_writes_every_output_and_escapes_html(self):
        doc = cuda_census()
        doc["native"]["cells"][1]["reason"] = "</script><script>alert(1)</script>"
        self.fx.put_census(doc)
        (self.fx.dir / "run.json").write_text(json.dumps({
            "schema": oc.RUN_SCHEMA, "schemaVersion": 1, "gitCommit": "abc123", "gitDirty": True,
            "collectedAt": "2026-10-25T00:00:00Z"}), encoding="utf-8")
        out = self.fx.dir / "report"
        model = json.loads(self.report(out).read_text(encoding="utf-8"))
        self.assertEqual("abc123", model["runs"][0]["gitCommit"])
        for name in ("summary.md", "cells.csv", "coverage.html"):
            self.assertTrue((out / name).is_file(), name)
        html = (out / "coverage.html").read_text(encoding="utf-8")
        self.assertEqual(1, html.count("</script>"), "data must not close the script element")
        self.assertIn("abc123", (out / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(len(model["cells"]) + 1, len((out / "cells.csv").read_text(encoding="utf-8").splitlines()))

    def test_unlisted_identity_still_rendered(self):
        self.fx.put_census(cuda_census())
        self.fx.put_ledger([ledger_record("cuda", "Ghost#x", "PASS", [exec_cell("triton", "ghost", "FLOAT32")])])
        out = self.fx.dir / "report"
        self.report(out)
        html = (out / "coverage.html").read_text(encoding="utf-8")
        self.assertIn('["ghost","UNLISTED","?"]', html)

    def test_check_and_baseline(self):
        self.fx.put_census(cuda_census())
        baseline = self.report(self.fx.dir / "base")
        code, stdout, _ = run_main(["check", str(baseline)])
        self.assertEqual(0, code, stdout)
        code, stdout, _ = run_main(["check", str(baseline), "--fail-on", "gap"])
        self.assertEqual(1, code)
        self.assertIn("NO_ROW", stdout)
        code, stdout, _ = run_main(["check", str(baseline), "--rule", "GPU_PARITY"])
        self.assertEqual(1, code, "a requested rule that was not evaluated must fail")

        regressed = cuda_census()
        regressed["native"]["cells"][2] = cell("nvrtc", "add", "FLOAT32", False, cause="PRODUCTION_DECLINE")
        self.fx.put_census(regressed)
        current = self.report(self.fx.dir / "now")
        code, stdout, _ = run_main(["check", str(current), "--baseline", str(baseline)])
        self.assertEqual(1, code)
        self.assertIn("REGRESSION ADMISSION_LOST cuda|nvrtc|add|FLOAT32", stdout)
        code, stdout, _ = run_main(["diff", str(baseline), str(current)])
        self.assertEqual(0, code)
        self.assertIn("ADMISSION_LOST", stdout)
        code, stdout, _ = run_main(["check", str(baseline), "--baseline", str(baseline)])
        self.assertEqual(0, code, stdout)

    def test_query_and_ops(self):
        self.fx.put_census(cuda_census())
        model = self.report(self.fx.dir / "r")
        code, stdout, _ = run_main(["query", str(model), "--lane", "triton", "--cause", "TOKEN_MISSING:*",
                                    "--format", "csv"])
        self.assertEqual(0, code)
        self.assertEqual(2, len(stdout.splitlines()))
        self.assertIn("add,HALF,DECLINED", stdout)
        code, stdout, _ = run_main(["ops", str(model), "--op", "^add$"])
        self.assertEqual(0, code)
        self.assertIn("cuda:triton", stdout)
        self.assertNotIn("unique", stdout)

    def test_causes_groups_non_admitted_cells(self):
        self.fx.put_census(cuda_census())
        model = self.report(self.fx.dir / "r")
        code, stdout, _ = run_main(["causes", str(model), "--format", "csv"])
        self.assertEqual(0, code)
        rows = stdout.splitlines()
        self.assertEqual("lane,cause,ops,cells,dtypes,exampleOps", rows[0])
        self.assertIn("cuda:triton,TOKEN_MISSING:x,1,1,HALFx1,add", rows)
        self.assertIn("cuda:nvrtc,NO_ROW,1,1,FLOAT32x1,unique", rows)
        self.assertFalse([r for r in rows if r.startswith("cuda:native")], "native cells are registered, not causes")

    def test_malformed_input_exits_2(self):
        (self.fx.dir / "census-cuda.json").write_text("{", encoding="utf-8")
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(self.fx.dir / "r")])
        self.assertEqual(2, code)
        self.assertIn("cannot read census", stderr)


# --------------------------------------------------------------------------- primitives view


def primitive_decl_report(exprs, tensors=None, dtypes=None, rows=None, witnesses=None):
    """Build a synthetic PRIMITIVE_DECL ABI text block.

    exprs/tensors: {lane: {opName: verdict}} for a real per-op universe, or {lane: "NOT_RUN:<reason>"}
    for a whole-family skip. dtypes: {lane: {dtypeLabel: SUPPLIED|DECLINED}}.
    rows: {(family, primitive): "<row>" or "NONE:<reason>"}.
    witnesses: {(family, primitive): [(dtypeLabel, row), ...]} -- an empty list means "- NONE".
    """
    lines = []
    totals = Counter()

    def family_lines(lanes, family):
        for lane, ops in lanes.items():
            if isinstance(ops, str):
                lines.append(f"PRIMITIVE_DECL {lane} {family} {ops}")
                totals["NOT_RUN"] += 1
            else:
                lines.append(f"PRIMITIVE_DECL_UNIVERSE {lane} {family} {len(ops)}")
                for op, verdict in ops.items():
                    lines.append(f"PRIMITIVE_DECL {lane} {family} {op} {verdict}")
                    totals[verdict.split(":", 1)[0]] += 1

    family_lines(exprs, "EXPR")
    family_lines(tensors or {}, "TENSOR")
    for lane, cells in (dtypes or {}).items():
        for dtype, verdict in cells.items():
            lines.append(f"PRIMITIVE_DECL {lane} DTYPE {dtype} {verdict}")
            totals[verdict.split(":", 1)[0]] += 1
    for (family, primitive), row in (rows or {}).items():
        lines.append(f"PRIMITIVE_ROW {family} {primitive} {row}")
    for (family, primitive), witness_list in (witnesses or {}).items():
        if not witness_list:
            lines.append(f"PRIMITIVE_WITNESS {family} {primitive} - NONE")
        else:
            for dtype, row in witness_list:
                lines.append(f"PRIMITIVE_WITNESS {family} {primitive} {dtype} {row}")
    for verdict, count in totals.items():
        lines.append(f"PRIMITIVE_DECL_TOTALS {verdict} {count}")
    return "\n".join(lines) + "\n"


def primitive_conformance_report(cells, probe_targets=None, conversions=None):
    """cells: {(probe, dtypeLabel): verdict}; probe_targets: {probe: (family, primitive)};
    conversions: {(fromLabel, toLabel): verdict}."""
    lines = []
    totals = Counter()
    for (probe, dtype_label), verdict in cells.items():
        lines.append(f"PRIMITIVE_CELL {probe} {dtype_label} both {verdict}")
        totals[verdict.split(":", 1)[0].split(" ", 1)[0]] += 1
    for verdict, count in totals.items():
        lines.append(f"PRIMITIVE_CELL_TOTALS {verdict} {count}")
    for probe, (family, primitive) in (probe_targets or {}).items():
        lines.append(f"PRIMITIVE_PROBE_TARGET {probe} {family} {primitive}")
    conv_totals = Counter()
    for (from_label, to_label), verdict in (conversions or {}).items():
        lines.append(f"CONVERSION_CELL {from_label} {to_label} both {verdict}")
        conv_totals[verdict.split(":", 1)[0].split(" ", 1)[0]] += 1
    for verdict, count in conv_totals.items():
        lines.append(f"CONVERSION_CELL_TOTALS {verdict} {count}")
    return "\n".join(lines) + "\n"


def test_result_line(test_class, test_method, display_name, status, backend="cuda", ts=None, commit=None,
                     error=None):
    rec = {"type": "test", "testClass": test_class, "testMethod": test_method,
           "displayName": display_name, "status": status, "backend": backend}
    if ts is not None:
        rec["ts"] = ts
    if commit is not None:
        rec["commit"] = commit
    if error is not None:
        rec["error"] = error
    return json.dumps(rec)


PCT_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelPrimitiveConformanceTest"
PVT_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelPrimitiveValueTest"
ALL_LANE_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelPrimitiveAllLaneConformanceTest"
TRANSIENT_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelPrimitiveTransientLaneProbeTest"


def minimal_cuda_primitive_census(expr_cpu_mlir, expr_triton, expr_mlx=None, tensor_cpu_mlir=None,
                                  conformance_cells=None, probe_targets=None, artifact="cuda"):
    ids = [identity("add", "add", ["FLOAT32"])]
    cells = [cell("triton", "add", "FLOAT32", True), cell("cpu_mlir", "add", "FLOAT32", True)]
    exprs = {"cpu_mlir": expr_cpu_mlir, "triton": expr_triton}
    if expr_mlx is not None:
        exprs["mlx"] = expr_mlx
        cells.append(cell("mlx", "add", "FLOAT32", True))
    doc = census(artifact, sorted(exprs), ids, cells)
    doc["primitiveDeclarationReport"] = primitive_decl_report(
        exprs, tensors=({"cpu_mlir": tensor_cpu_mlir} if tensor_cpu_mlir else None))
    doc["primitiveConformanceReport"] = primitive_conformance_report(
        conformance_cells or {("SCALAR_MEETS_TILE:add", "F32"): "MATCH"},
        probe_targets or {"SCALAR_MEETS_TILE:add": ("EXPR", "ADD")})
    return doc


class PrimitivesParseTest(unittest.TestCase):
    def test_rows_and_witnesses_parsed(self):
        text = primitive_decl_report(
            {"cpu_mlir": {"ADD": "TRANSLATED"}},
            rows={("EXPR", "ADD"): "add", ("EXPR", "LGAMMA"): "NONE:no-isolating-row"},
            witnesses={("EXPR", "ADD"): [("F32", "add")], ("EXPR", "LGAMMA"): []})
        parsed = oc.parse_primitive_declaration_report(text, "t")
        self.assertEqual({"row": "add", "reason": None}, parsed["rows"][("EXPR", "ADD")])
        self.assertEqual({"row": None, "reason": "no-isolating-row"}, parsed["rows"][("EXPR", "LGAMMA")])
        self.assertEqual([{"dtype": "F32", "row": "add"}], parsed["witnesses"][("EXPR", "ADD")])
        self.assertEqual([], parsed["witnesses"][("EXPR", "LGAMMA")])

    def test_universe_mismatch_fails_closed(self):
        text = "PRIMITIVE_DECL_UNIVERSE cpu_mlir EXPR 2\nPRIMITIVE_DECL cpu_mlir EXPR ADD TRANSLATED\n" \
               "PRIMITIVE_DECL_TOTALS TRANSLATED 1\n"
        with self.assertRaisesRegex(oc.CoverageError, "universe says 2 but 1"):
            oc.parse_primitive_declaration_report(text, "t")

    def test_malformed_primitive_row_fails_closed(self):
        text = "PRIMITIVE_DECL_UNIVERSE cpu_mlir EXPR 1\nPRIMITIVE_DECL cpu_mlir EXPR ADD TRANSLATED\n" \
               "PRIMITIVE_DECL_TOTALS TRANSLATED 1\nPRIMITIVE_ROW BOGUS ADD add\n"
        with self.assertRaisesRegex(oc.CoverageError, "invalid PRIMITIVE_ROW family"):
            oc.parse_primitive_declaration_report(text, "t")

    def test_conformance_cell_totals_mismatch_fails_closed(self):
        text = "PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 2\n"
        with self.assertRaisesRegex(oc.CoverageError, "PRIMITIVE_CELL totals disagree"):
            oc.parse_primitive_conformance_report(text, "t")

    def test_conformance_unrecognized_line_fails_closed(self):
        text = "PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 1\nGARBAGE\n"
        with self.assertRaisesRegex(oc.CoverageError, "unrecognized primitive conformance line"):
            oc.parse_primitive_conformance_report(text, "t")

    def test_conformance_sample_invalid_verdict_totals_by_literal_key(self):
        text = ("PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both SAMPLE_INVALID no input rows\n"
                "PRIMITIVE_CELL_TOTALS SAMPLE_INVALID 1\n")
        parsed = oc.parse_primitive_conformance_report(text, "t")
        self.assertEqual("SAMPLE_INVALID no input rows", parsed["cells"][("SCALAR_MEETS_TILE:add", "F32")])
        self.assertEqual({"SAMPLE_INVALID": 1}, parsed["cellTotals"])

    def test_conformance_harness_truth_selfcheck_is_parsed_not_rejected(self):
        # KernelPrimitiveConformance.cpp emits these on CONSTRUCTED inputs; they witness the
        # fp64-truth verdict function, not any op's accuracy.
        text = ("PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 1\n"
                "HARNESS_TRUTH_SELFCHECK native_baseline native 3 ulp, lane 2 ulp -> baseline\n"
                "HARNESS_TRUTH_SELFCHECK mixed_output_dtype compared=1 native=3 lane=0\n")
        parsed = oc.parse_primitive_conformance_report(text, "t")
        self.assertEqual({"native_baseline": "native 3 ulp, lane 2 ulp -> baseline",
                          "mixed_output_dtype": "compared=1 native=3 lane=0"}, parsed["harnessSelfChecks"])

    def test_conformance_harness_truth_selfcheck_duplicate_fails_closed(self):
        text = ("PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 1\n"
                "HARNESS_TRUTH_SELFCHECK native_baseline a\nHARNESS_TRUTH_SELFCHECK native_baseline b\n")
        with self.assertRaisesRegex(oc.CoverageError, "duplicate HARNESS_TRUTH_SELFCHECK"):
            oc.parse_primitive_conformance_report(text, "t")

    def test_conformance_reinterpret_cells_and_totals(self):
        text = ("PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 1\n"
                "REINTERPRET_CELL BOOL BOOL both MATCH\n"
                "REINTERPRET_CELL F32 I8 native MATCH\n"
                "REINTERPRET_CELL F16 I8 none DECLINED:no-such-row\n"
                "REINTERPRET_CELL_TOTALS MATCH 2\nREINTERPRET_CELL_TOTALS DECLINED 1\n")
        parsed = oc.parse_primitive_conformance_report(text, "t")
        self.assertEqual({"mode": "native", "verdict": "MATCH"}, parsed["reinterpretCells"][("F32", "I8")])
        self.assertEqual({"MATCH": 2, "DECLINED": 1}, parsed["reinterpretTotals"])

    def test_conformance_reinterpret_totals_mismatch_fails_closed(self):
        text = ("PRIMITIVE_CELL SCALAR_MEETS_TILE:add F32 both MATCH\nPRIMITIVE_CELL_TOTALS MATCH 1\n"
                "REINTERPRET_CELL BOOL BOOL both MATCH\nREINTERPRET_CELL_TOTALS MATCH 2\n")
        with self.assertRaisesRegex(oc.CoverageError, "REINTERPRET_CELL totals disagree"):
            oc.parse_primitive_conformance_report(text, "t")

    def test_supplied_expr_declaration_is_accepted_and_counted_apart(self):
        # RowDispatch.h PrimitiveTranslation::SUPPLIED: the lane runs native's own kernel as a
        # region of its graph -- neither a lane translation nor a rejection.
        text = ("PRIMITIVE_DECL_UNIVERSE cpu_mlir EXPR 2\n"
                "PRIMITIVE_DECL cpu_mlir EXPR ADD TRANSLATED\nPRIMITIVE_DECL cpu_mlir EXPR LGAMMA SUPPLIED\n"
                "PRIMITIVE_DECL_TOTALS TRANSLATED 1\nPRIMITIVE_DECL_TOTALS SUPPLIED 1\n")
        parsed = oc.parse_primitive_declaration_report(text, "t")
        self.assertEqual("SUPPLIED", parsed["declarations"][("cpu_mlir", "EXPR", "LGAMMA")])


class PrimitivesModelTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def _model(self, doc, test_results_records=()):
        self.fx.put_census(doc)
        if test_results_records:
            (self.fx.dir / "results.jsonl").write_text(
                "\n".join(test_results_records) + "\n", encoding="utf-8")
        censuses, ledgers, runs = oc.collect_inputs([str(self.fx.dir)])
        test_results = oc.collect_test_results([str(self.fx.dir / "results.jsonl")]) \
            if test_results_records else []
        return oc.build_model(censuses, ledgers, runs, None, test_results)

    def _prim(self, model, artifact, lane, family, primitive):
        key = f"{artifact}|{lane}|{family}|{primitive}"
        for c in model["primitives"]["cells"]:
            if c["key"] == key:
                return c
        raise AssertionError(f"no primitive cell {key}")

    def test_every_state(self):
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED", "SUB": "NOT_TRANSLATED"},
            expr_triton={"ADD": "TRANSLATED", "SUB": "TRANSLATED"},
            expr_mlx="NOT_RUN:no-exprPrimitive-hook",
        )
        records = [
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT/ADMITTED", "PASS"),
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "CPU_MLIR/add/FLOAT/ADMITTED", "FAIL"),
        ]
        model = self._model(doc, records)
        self.assertEqual("LANE_VERIFIED", self._prim(model, "cuda", "triton", "EXPR", "ADD")["state"])
        self.assertEqual("LANE_DEFECT", self._prim(model, "cuda", "cpu_mlir", "EXPR", "ADD")["state"])
        self.assertEqual("DECLARED_UNEXECUTED", self._prim(model, "cuda", "triton", "EXPR", "SUB")["state"])
        self.assertEqual("REJECTED", self._prim(model, "cuda", "cpu_mlir", "EXPR", "SUB")["state"])
        self.assertEqual("NOT_RUN", self._prim(model, "cuda", "mlx", "EXPR", "ADD")["state"])
        self.assertEqual("NOT_RUN", self._prim(model, "cuda", "mlx", "EXPR", "SUB")["state"])
        self.assertEqual(1, self._prim(model, "cuda", "triton", "EXPR", "ADD")["casePass"])
        self.assertEqual(1, self._prim(model, "cuda", "cpu_mlir", "EXPR", "ADD")["caseFail"])
        self.assertEqual({"EXPR": 2, "TENSOR": 0}, {f: model["primitives"]["universe"][f]["count"]
                                                    for f in oc.PRIMITIVE_FAMILIES})
        self.assertFalse(model["primitives"]["artifactsWithoutDeclarations"])
        self.assertFalse(model["primitives"]["artifactsWithoutConformance"])
        self.assertEqual("NATIVE_REFERENCE_MATCH", model["primitives"]["nativeReferenceByPrimitive"]["EXPR/ADD"]["status"])

    def test_fixed_later_build_reports_lane_verified(self):
        # Same concrete case (identical display name): FAILed under an older build, then PASSed
        # under a later one. Only the latest-by-ts outcome may count -- the primitive must not be
        # stuck at LANE_DEFECT forever because of a since-fixed historical failure.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "FAIL",
                             ts="2026-01-01T00:00:00Z", commit="aaa1111"),
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "PASS",
                             ts="2026-02-01T00:00:00Z", commit="bbb2222"),
        ]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_VERIFIED", cell["state"])
        self.assertEqual(1, cell["casePass"])
        self.assertEqual(0, cell["caseFail"])
        self.assertEqual("bbb2222", cell["evidenceCommit"])
        self.assertEqual(1, model["primitives"]["staleEvidenceCount"])
        self.assertEqual("aaa1111", model["primitives"]["staleEvidence"][0]["commit"])

    def test_broken_later_build_reports_lane_defect(self):
        # Same concrete case: PASSed under an older build, then FAILed under a later one. The
        # cell must flip to LANE_DEFECT, not stay LANE_VERIFIED on the strength of the old pass.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "PASS",
                             ts="2026-01-01T00:00:00Z", commit="aaa1111"),
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "FAIL",
                             ts="2026-02-01T00:00:00Z", commit="bbb2222"),
        ]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_DEFECT", cell["state"])
        self.assertEqual(0, cell["casePass"])
        self.assertEqual(1, cell["caseFail"])
        self.assertEqual("bbb2222", cell["evidenceCommit"])
        self.assertEqual(1, model["primitives"]["staleEvidenceCount"])

    def test_mixed_builds_use_latest_build_only(self):
        # Two DIFFERENT cases (different dtypes) feeding the same cell, from two different builds.
        # The older build's PASS must never be unioned with the newer build's FAIL into one state:
        # the cell's state is derived purely from the single latest build with any evidence.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "PASS",
                             ts="2026-01-01T00:00:00Z", commit="aaa1111"),
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/HALF/add", "FAIL",
                             ts="2026-02-01T00:00:00Z", commit="bbb2222"),
        ]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_DEFECT", cell["state"])
        self.assertEqual(0, cell["casePass"])
        self.assertEqual(1, cell["caseFail"])
        self.assertEqual("bbb2222", cell["evidenceCommit"])
        # The FLOAT/PASS case from the older build is excluded from the state as stale, not mixed in.
        self.assertNotIn("F32", cell["dtypes"])
        self.assertIn("F16", cell["dtypes"])
        self.assertEqual(1, model["primitives"]["staleEvidenceCount"])
        stale = model["primitives"]["staleEvidence"][0]
        self.assertEqual("aaa1111", stale["commit"])
        self.assertEqual("TRITON/EXPR/ADD/FLOAT/add", stale["displayName"])

    def test_no_build_identity_falls_back_to_timestamp_only(self):
        # Neither record carries a "commit" -- the build-consistency rule degenerates to ordering
        # by timestamp alone (never a hard failure), and the gap is surfaced via the two counters.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "FAIL",
                             ts="2026-01-01T00:00:00Z"),
            test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "TRITON/EXPR/ADD/FLOAT/add", "PASS",
                             ts="2026-02-01T00:00:00Z"),
        ]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_VERIFIED", cell["state"])
        self.assertIsNone(cell["evidenceCommit"])
        self.assertEqual(2, model["primitives"]["recordsWithoutBuildIdentity"])
        self.assertEqual(0, model["primitives"]["recordsWithoutTimestamp"])

    def test_witness_gap_and_no_probe_row(self):
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED", "LGAMMA": "NOT_TRANSLATED"},
            expr_triton={"ADD": "TRANSLATED", "LGAMMA": "TRANSLATED"})
        doc["primitiveDeclarationReport"] += "PRIMITIVE_WITNESS EXPR LGAMMA - NONE\n"
        records = [test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "WITNESS_GAP:EXPR/LGAMMA", "ABORT")]
        model = self._model(doc, records)
        self.assertIn({"family": "EXPR", "primitive": "LGAMMA"}, model["primitives"]["noProbeRow"])
        self.assertFalse(model["primitives"]["unattributedCases"])

    def test_witness_case_attributes_directly_to_primitive(self):
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [test_result_line(PCT_CLASS, "witnessPrimitiveConformance", "MLX/EXPR/ADD/FLOAT/add", "PASS")]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "mlx", "EXPR", "ADD")
        self.assertEqual("LANE_VERIFIED", cell["state"])
        self.assertEqual(1, cell["casePass"])

    def test_witness_case_row_may_contain_a_slash(self):
        # Real-world display names: CoverageCell.row is not always plain snake_case (e.g.
        # "CPU_MLIR/EXPR/atan2/FLOAT/broadcast/Atan2") -- the row tail must not be anchored to a
        # shape, since it plays no part in attribution (lane/family/primitive/dtype already do).
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [test_result_line(PCT_CLASS, "witnessPrimitiveConformance",
                                    "MLX/EXPR/ADD/FLOAT/broadcast/Atan2", "PASS")]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "mlx", "EXPR", "ADD")
        self.assertEqual("LANE_VERIFIED", cell["state"])
        self.assertFalse(model["primitives"]["unattributedCases"])

    def test_named_lane_case_verdict_suffix_is_optional(self):
        # Older recorded evidence has no trailing "/{verdict}" segment at all.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT", "PASS")]
        model = self._model(doc, records)
        cell = self._prim(model, "cuda", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_VERIFIED", cell["state"])
        self.assertFalse(model["primitives"]["unattributedCases"])

    def test_unattributable_case_is_counted_never_dropped(self):
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "not-a-recognized-display-name", "PASS"),
            test_result_line("org.example.SomeUnrelatedTest", "someMethod", "TRITON/add/FLOAT/ADMITTED", "PASS"),
        ]
        model = self._model(doc, records)
        self.assertEqual(1, len(model["primitives"]["unattributedCases"]))
        self.assertEqual("not-a-recognized-display-name",
                         model["primitives"]["unattributedCases"][0]["displayName"])

    def test_missing_declaration_or_conformance_report_is_unavailable_not_zero(self):
        doc = census("vulkan", ["vulkan"], [identity("add", "add", ["FLOAT32"])],
                     [cell("vulkan", "add", "FLOAT32", True)])
        model = self._model(doc)
        self.assertEqual(["vulkan"], model["primitives"]["artifactsWithoutDeclarations"])
        self.assertEqual(["vulkan"], model["primitives"]["artifactsWithoutConformance"])
        self.assertEqual({"EXPR": 0, "TENSOR": 0}, {f: model["primitives"]["universe"][f]["count"]
                                                    for f in oc.PRIMITIVE_FAMILIES})

    def test_primitives_cli_and_csv(self):
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        self.fx.put_census(doc)
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out)])
        self.assertEqual(0, code, stderr)
        self.assertTrue((out / "primitives.csv").is_file())
        csv_text = (out / "primitives.csv").read_text(encoding="utf-8")
        self.assertIn("cuda,triton,EXPR,ADD", csv_text)
        code, stdout, stderr = run_main(["primitives", str(out / "coverage.json"), "--state", "DECLARED_UNEXECUTED",
                                         "--format", "csv"])
        self.assertEqual(0, code, stderr)
        self.assertIn("cuda,triton,EXPR,ADD,DECLARED_UNEXECUTED", stdout)
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("## Primitives", summary)

    def test_check_baseline_flags_primitive_regression(self):
        before = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        self.fx.put_census(before)
        (self.fx.dir / "results.jsonl").write_text(
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT/ADMITTED", "PASS")
            + "\n", encoding="utf-8")
        censuses, ledgers, runs = oc.collect_inputs([str(self.fx.dir)])
        test_results = oc.collect_test_results([str(self.fx.dir / "results.jsonl")])
        baseline_model = oc.build_model(censuses, ledgers, runs, None, test_results)
        baseline_path = self.fx.dir / "baseline.json"
        baseline_path.write_text(json.dumps(baseline_model), encoding="utf-8")

        now_model = oc.build_model(censuses, ledgers, runs, None, [])
        now_path = self.fx.dir / "now.json"
        now_path.write_text(json.dumps(now_model), encoding="utf-8")

        code, stdout, _ = run_main(["check", str(now_path), "--baseline", str(baseline_path)])
        self.assertEqual(1, code)
        self.assertIn("PRIMITIVE_LANE_REGRESSED", stdout)

    # ---- reconciliation with tools/agent-workflow/coverage_ledger.py's `primitives` tally ----

    def test_value_test_lane_cases_credit_the_same_lanes_the_ledger_credits(self):
        # KernelPrimitiveValueTest is the class that produced coverage_ledger.py's confirmed=174
        # tally. Its display names are already the ledger's own short lane spelling
        # ("triton/EXPR/abs/F32/Abs"), so the same PASS must credit the same (lane, primitive)
        # cell here. The store's backend field is the Maven artifactId "nd4j-native", which must
        # normalize onto this cpu census's artifact exactly as a real run does.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        records = [
            test_result_line(PVT_CLASS, "primitiveValue", "triton/EXPR/ADD/F32/add", "PASS", backend="nd4j-native"),
            test_result_line(PVT_CLASS, "primitiveValue", "native/EXPR/ADD/F32/add", "PASS", backend="nd4j-native"),
            test_result_line(PVT_CLASS, "primitiveValue", "acl/EXPR/ADD/F32/add", "ABORT", backend="nd4j-native",
                             error="Requires lane ACL on backend artifact nd4j-native to be available"),
        ]
        model = self._model(doc, records)
        self.assertEqual("LANE_VERIFIED", self._prim(model, "cpu", "triton", "EXPR", "ADD")["state"])
        self.assertEqual("LANE_VERIFIED", self._prim(model, "cpu", "native", "EXPR", "ADD")["state"])
        # An ABORT naming the lane as not built into this artifact is NOT_RUNNABLE, never a defect
        # and never a decline -- the same classification coverage_ledger.py applies.
        acl = self._prim(model, "cpu", "acl", "EXPR", "ADD")
        self.assertEqual("LANE_NOT_RUNNABLE", acl["state"])
        self.assertEqual(0, acl["caseFail"])

    def test_all_lane_conformance_case_attributes_like_named_lane(self):
        # KernelPrimitiveAllLaneConformanceTest reuses CoverageCell.label(), the exact shape
        # namedLanePrimitiveConformance uses, so it must attribute through the same row->primitive
        # probe-target map instead of being dropped as unattributed.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(ALL_LANE_CLASS, "allLanePrimitiveConformance", "TRITON/add/FLOAT/CENTRAL_TYPED_ADMISSION",
                             "PASS"),
        ]
        model = self._model(doc, records)
        self.assertEqual("LANE_VERIFIED", self._prim(model, "cuda", "triton", "EXPR", "ADD")["state"])
        self.assertFalse(model["primitives"]["unattributedCases"])

    def test_abort_decline_is_lane_declined_not_defect(self):
        # A real per-primitive decline (the probe ran and refused): a distinct state, never
        # LANE_DEFECT and never LANE_VERIFIED -- mirroring coverage_ledger.py's DECLINED.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        records = [
            test_result_line(PVT_CLASS, "primitiveValue", "triton/EXPR/ADD/F32/add", "ABORT", backend="nd4j-native",
                             error="DECLINED:sample: reference oracle rejected the sample"),
        ]
        model = self._model(doc, records)
        cell = self._prim(model, "cpu", "triton", "EXPR", "ADD")
        self.assertEqual("LANE_DECLINED", cell["state"])
        self.assertEqual(0, cell["caseFail"])
        self.assertEqual(1, cell["caseDeclined"])

    def test_abort_unwitnessed_is_never_a_decline(self):
        # The lane admitted and ran the case but the primitive stayed unwitnessed: a proof gap that
        # keeps the declared state unchanged (DECLARED_UNEXECUTED), never DECLINED (which would
        # claim a refusal that never happened) and never LANE_DEFECT.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        records = [
            test_result_line(PVT_CLASS, "primitiveValue", "triton/EXPR/ADD/F32/add", "ABORT", backend="nd4j-native",
                             error="UNWITNESSED: lane published no emitted-primitives line"),
            # Same case shape for a primitive with NO declaration row: no state can be claimed at
            # all (UNAVAILABLE), still never a decline.
            test_result_line(PVT_CLASS, "primitiveValue", "triton/EXPR/FMA/F32/fma", "ABORT", backend="nd4j-native",
                             error="UNEXERCISED: no emitted line for fma"),
        ]
        model = self._model(doc, records)
        add_cell = self._prim(model, "cpu", "triton", "EXPR", "ADD")
        self.assertEqual("DECLARED_UNEXECUTED", add_cell["state"])
        self.assertEqual(0, add_cell["caseDeclined"])
        self.assertEqual(0, add_cell["caseFail"])
        fma_cell = self._prim(model, "cpu", "triton", "EXPR", "FMA")
        self.assertEqual("UNAVAILABLE", fma_cell["state"])
        self.assertEqual(0, fma_cell["caseDeclined"])

    def test_transient_probe_primitive_without_catalog_row_is_verified(self):
        # A primitive NO catalog row uses can still carry real per-lane execution evidence through
        # the transient probe; with no declaration row at all, the passing case alone must make the
        # cell LANE_VERIFIED (never silently absent, never UNAVAILABLE).
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        doc["primitiveDeclarationReport"] += ("PRIMITIVE_WITNESS EXPR FMA - NONE\n"
                                              "PRIMITIVE_WITNESS EXPR LOOP_CARRIED - NONE\n")
        records = [
            test_result_line(TRANSIENT_CLASS, "transientPrimitiveProbe", "triton/EXPR/FMA/F32", "PASS",
                             backend="nd4j-native"),
            test_result_line(TRANSIENT_CLASS, "transientPrimitiveProbe", "triton/EXPR/LOOP_CARRIED/F32", "ABORT",
                             backend="nd4j-native", error="DECLINED:no-device-profile:cpu"),
        ]
        model = self._model(doc, records)
        fma = self._prim(model, "cpu", "triton", "EXPR", "FMA")
        self.assertEqual("LANE_VERIFIED", fma["state"])
        carried = self._prim(model, "cpu", "triton", "EXPR", "LOOP_CARRIED")
        self.assertEqual("LANE_NOT_RUNNABLE", carried["state"])
        coverage = model["primitives"]["probeCoverage"]
        self.assertIn("EXPR/FMA", coverage["probedByTransientOrDirectCase"])
        self.assertIn("EXPR/LOOP_CARRIED", coverage["probedByTransientOrDirectCase"])
        self.assertNotIn("EXPR/FMA", coverage["trulyUnprobed"])

    def test_probe_split_separates_covered_from_truly_unprobed(self):
        # The "no catalog row uses this primitive" list must split in two: covered by a
        # transient/direct probe vs truly unprobed (the actual work list).
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        doc["primitiveDeclarationReport"] += ("PRIMITIVE_WITNESS EXPR FMA - NONE\n"
                                              "PRIMITIVE_WITNESS TENSOR IOTA - NONE\n")
        records = [
            test_result_line(TRANSIENT_CLASS, "transientPrimitiveProbe", "triton/EXPR/FMA/F32", "PASS",
                             backend="nd4j-native"),
        ]
        model = self._model(doc, records)
        coverage = model["primitives"]["probeCoverage"]
        self.assertIn("EXPR/FMA", coverage["probedByTransientOrDirectCase"])
        self.assertIn("TENSOR/IOTA", coverage["trulyUnprobed"])
        self.assertNotIn("TENSOR/IOTA", coverage["probedByTransientOrDirectCase"])
        no_row = {f"{item['family']}/{item['primitive']}" for item in model["primitives"]["noProbeRow"]}
        self.assertTrue({"EXPR/FMA", "TENSOR/IOTA"} <= no_row)

    def test_skip_only_evidence_is_not_a_probe(self):
        # A SKIP proves nothing executed: a primitive whose only cases are SKIPs stays truly
        # unprobed even though case records exist for it. (Primitive names keep the case's own
        # casing: TENSOR cases name the enumerator spelling "PREFIX".)
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"}, artifact="cpu")
        doc["primitiveDeclarationReport"] += "PRIMITIVE_WITNESS TENSOR PREFIX - NONE\n"
        records = [
            test_result_line(PVT_CLASS, "primitiveValue", "triton/TENSOR/PREFIX/F32/prefix", "SKIP",
                             backend="nd4j-native"),
        ]
        model = self._model(doc, records)
        coverage = model["primitives"]["probeCoverage"]
        self.assertIn("TENSOR/PREFIX", coverage["trulyUnprobed"])
        cell = self._prim(model, "cpu", "triton", "TENSOR", "PREFIX")
        self.assertEqual(1, cell["caseSkip"])

    def test_state_mapping_to_ledger_vocabulary_is_named_in_summary(self):
        # The two tools classify identically; the summary must name the mapping so a reader can
        # reconcile this table against latest-primitives.md without guessing.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT/ADMITTED", "PASS"),
        ]
        self.fx.put_census(doc)
        (self.fx.dir / "results.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out),
                                    "--test-results", str(self.fx.dir / "results.jsonl")])
        self.assertEqual(0, code, stderr)
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("LANE_VERIFIED=CONFIRMED", summary)
        self.assertIn("LANE_NOT_RUNNABLE=NOT_RUNNABLE", summary)
        self.assertIn("coverage_ledger.py", summary)

    def test_no_test_results_input_is_named_not_silent(self):
        # Without --test-results the view is declaration-only; the summary must say so rather than
        # reading as "zero primitives verified".
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        self.fx.put_census(doc)
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out)])
        self.assertEqual(0, code, stderr)
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("No per-lane test-result evidence was joined", summary)
        model = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        self.assertFalse(model["primitives"]["testResultsJoined"])
        self.assertIsNone(model["testResultsScope"])

    def test_test_results_scope_is_explicit_and_printed_in_summary(self):
        # --test-results is itself an explicit file list (never an implicit "all history" scan);
        # this just makes the evaluated scope visible in the summary rather than implicit, since
        # the per-case "latest wins" rule resolves within exactly this scope.
        doc = minimal_cuda_primitive_census(
            expr_cpu_mlir={"ADD": "TRANSLATED"}, expr_triton={"ADD": "TRANSLATED"})
        records = [
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT/ADMITTED", "PASS",
                             ts="2026-11-07T00:00:00Z"),
            test_result_line(PCT_CLASS, "namedLanePrimitiveConformance", "TRITON/add/FLOAT/ADMITTED", "PASS",
                             ts="2026-11-09T00:00:00Z"),
        ]
        self.fx.put_census(doc)
        (self.fx.dir / "results.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out),
                                    "--test-results", str(self.fx.dir / "results.jsonl")])
        self.assertEqual(0, code, stderr)
        model = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
        scope = model["testResultsScope"]
        self.assertEqual(scope["recordCount"], 2)
        self.assertEqual(scope["fileCount"], 1)
        self.assertIn("results.jsonl", scope["files"][0])
        self.assertEqual(scope["earliestTs"], "2026-11-07T00:00:00Z")
        self.assertEqual(scope["latestTs"], "2026-11-09T00:00:00Z")
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Test-result evidence scope: 2 record(s) from 1 file(s)", summary)
        self.assertIn("2026-11-07T00:00:00Z", summary)
        self.assertIn("2026-11-09T00:00:00Z", summary)
        self.assertIn("latest result in this scope is used", summary)


def supply_cell(lane, key, dtype, row="add"):
    """A native supply exactly as the census exports it (KernelLaneCoverage.cpp, ADR-0184): verdict SUPPLY, route
    NATIVE_SUPPLY, cause NATIVE_SLOT:<row>, a verified typed walk and a production route, and admitted=false."""
    return cell(lane, key, dtype, False, verdict="SUPPLY", cause="NATIVE_SLOT:" + row, production=True,
                route="NATIVE_SUPPLY")


class NativeSupplyContractTest(unittest.TestCase):
    """ADR-0184: delegation is the vendor operation list plus automatic translation, and native supply is never
    admission. A SUPPLY cell is reported beside admission under its own status; it is in no admitted count."""

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def _lane_census(self, cells, ids=None):
        ids = ids or [identity("add", "add", ["FLOAT32", "HALF"])]
        self.fx.put_census(census("cuda", ["triton"], ids, cells))

    def _delegation_census(self, route_line):
        ids = [identity("add", "add", ["FLOAT32", "HALF"]), identity("sub", "sub", ["FLOAT32"])]
        cells = [cell("onednn_graph", "add", "FLOAT32", True, verdict="CENTRAL_TYPED_ADMISSION", route="TRANSLATED"),
                 cell("onednn_graph", "add", "HALF", True, verdict="CENTRAL_TYPED_ADMISSION", route="MAPPED_TRANSLATE"),
                 supply_cell("onednn_graph", "sub", "FLOAT32", row="sub")]
        extra = "COVERAGE_LANE_KIND onednn_graph DELEGATION\n" + route_line + "\n"
        self.fx.put_census(census("cpu", ["onednn_graph"], ids, cells, report_extra=extra))

    def test_status_vocabulary(self):
        for status in ("NATIVE_SUPPLY", "NATIVE_SUPPLY_FAIL"):
            self.assertIn(status, oc.STATUS_ORDER)
            self.assertIn(status, oc.GRID_SYMBOL)
            self.assertNotIn(status, oc.ADMITTED_STATUSES)
        self.assertIn("NATIVE_SUPPLY_FAIL", oc.EXECUTED_STATUSES)
        self.assertEqual(len(set(oc.GRID_SYMBOL.values())), len(oc.GRID_SYMBOL), "every status needs its own grid symbol")

    def test_supply_cell_has_its_own_status_and_is_not_admitted(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        model = self.fx.model()
        self.assertEqual("NATIVE_SUPPLY", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "HALF"))
        stored = cell_of(model, "cuda", "triton", "add", "FLOAT32")
        self.assertFalse(stored["admitted"])
        self.assertEqual(("SUPPLY", "NATIVE_SUPPLY", "NATIVE_SLOT:add"), (stored["verdict"], stored["route"], stored["cause"]))
        # Reported beside admission: no decline, no untested work, no unadmitted execution, no error.
        self.assertEqual([], [f for f in model["findings"] if f.get("lane") == "triton" and f.get("dtype") == "FLOAT32"])
        self.assertFalse([f for f in model["findings"] if f["severity"] == oc.ERROR])
        totals = oc.lane_totals(model)["cuda:triton"]
        self.assertEqual(1, totals["NATIVE_SUPPLY"])
        self.assertEqual(1, sum(n for s, n in totals.items() if s in oc.ADMITTED_STATUSES))   # the HALF cell alone

    def test_supply_is_not_untested_work_once_a_ledger_exists(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        self.fx.put_ledger([ledger_record("cuda", "T#native", "PASS",
                                          [exec_cell("native", "add", "FLOAT32", 1, mode="NATIVE")])])
        model = self.fx.model()
        self.assertEqual("NATIVE_SUPPLY", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual({("triton", "HALF")}, {(f["lane"], f["dtype"]) for f in findings(model, "UNTESTED")})

    def test_executed_supply_is_neither_an_admission_nor_an_unadmitted_execution(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        self.fx.put_ledger([ledger_record("cuda", "SupplyTest#pass", "PASS",
                                          [exec_cell("triton", "add", "FLOAT32", 2, mode="SUPPLY")])])
        model = self.fx.model()
        self.assertEqual("NATIVE_SUPPLY", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual(2, cell_of(model, "cuda", "triton", "add", "FLOAT32")["execution"]["executed"])
        self.assertEqual([], findings(model, "EXEC_UNADMITTED"))
        self.assertEqual([], findings(model, "EXEC_FAIL"))

    def test_failed_supply_is_a_defect_that_was_never_an_admission(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        self.fx.put_ledger([ledger_record("cuda", "SupplyTest#fail", "FAIL",
                                          [exec_cell("triton", "add", "FLOAT32", 0, 1, "mismatch", mode="SUPPLY")])])
        model = self.fx.model()
        self.assertEqual("NATIVE_SUPPLY_FAIL", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        failures = findings(model, "EXEC_FAIL")
        self.assertEqual(1, len(failures))
        self.assertEqual(oc.ERROR, failures[0]["severity"])
        self.assertTrue(failures[0]["detail"].startswith("native supply failed"))
        self.assertIn("mismatch", failures[0]["detail"])

    def test_supply_executed_only_inside_failing_tests_is_a_gap(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        self.fx.put_ledger([ledger_record("cuda", "SupplyTest#abort", "ABORT",
                                          [exec_cell("triton", "add", "FLOAT32", 1, mode="SUPPLY")])])
        model = self.fx.model()
        self.assertEqual("NATIVE_SUPPLY_FAIL", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        failed = findings(model, "EXEC_TEST_FAILED")
        self.assertEqual(1, len(failed))
        self.assertEqual(oc.GAP, failed[0]["severity"])
        self.assertIn("native supply executed only inside failing tests: SupplyTest#abort", failed[0]["detail"])

    def test_export_that_flags_a_supply_admitted_is_an_honesty_error(self):
        doc = census("cuda", ["triton"], [identity("add", "add", ["FLOAT32"])], [supply_cell("triton", "add", "FLOAT32")])
        doc["native"]["cells"][0]["admitted"] = True
        self.fx.put_census(doc)
        model = self.fx.model()
        self.assertEqual(["SUPPLY counted as admitted triton add FLOAT32"],
                         [f["detail"] for f in findings(model, "HONESTY")])
        # Whatever the export says, the tool never counts the supply as admitted.
        self.assertEqual("NATIVE_SUPPLY", status_of(model, "cuda", "triton", "add", "FLOAT32"))

    def test_supply_is_a_grid_cell_html_class_and_summary_column(self):
        self._lane_census([supply_cell("triton", "add", "FLOAT32"), cell("triton", "add", "HALF", True)])
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out)])
        self.assertEqual(0, code, stderr)
        html = (out / "coverage.html").read_text(encoding="utf-8")
        self.assertIn(".supply{", html)
        self.assertIn("native supply (not admission)", html)
        payload = json.loads(html.split("const D = ", 1)[1].split(";\nconst $ = ", 1)[0])
        self.assertIn("NATIVE_SUPPLY", payload["statuses"])
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("NATIVE_SUPPLY", summary.split("## Lane totals")[1].split("## Rules")[0])
        code, stdout, _ = run_main(["ops", str(out / "coverage.json"), "--op", "^add$"])
        self.assertEqual(0, code)
        self.assertIn("S=NATIVE_SUPPLY", stdout)

    def test_delegation_translated_count_sums_the_three_translated_routes_and_never_native_supply(self):
        self._delegation_census("COVERAGE_LANE_ROUTES onednn_graph DELEGATION translated=2 mapped_translate=1 "
                                "delegated=3 native=4 declined=5")
        entry = next(e for e in self.fx.model()["coverageLayers"]["delegation"]
                     if (e["artifact"], e["lane"]) == ("cpu", "onednn_graph"))
        aggregate = entry["routeAggregate"]
        self.assertEqual({"translated": 2, "mapped_translate": 1, "delegated": 3, "native": 4, "declined": 5},
                         aggregate["counts"])
        self.assertEqual(6, aggregate["translatedCells"])        # 2 + 1 + 3: the native count is not in it
        self.assertEqual(4, aggregate["nativeSupplyCells"])
        per_identity = entry["perIdentityRoutes"]
        self.assertEqual(2, per_identity["translatedCells"])     # TRANSLATED add/FLOAT32 + MAPPED_TRANSLATE add/HALF
        self.assertEqual(1, per_identity["nativeSupplyCells"])   # the sub/FLOAT32 supply
        self.assertEqual(6, oc.translated_route_cells(aggregate["counts"]))
        self.assertEqual(2, oc.translated_cell_routes({"TRANSLATED": 1, "MAPPED_TRANSLATE": 1, "NATIVE_SUPPLY": 7,
                                                       "NONE": 9}))
        self.assertIn("supply reported beside it", entry["registeredCensusEvidence"]["interpretation"])

    def test_delegation_route_aggregate_is_unavailable_without_a_routes_line(self):
        self._delegation_census("")
        entry = next(e for e in self.fx.model()["coverageLayers"]["delegation"] if e["lane"] == "onednn_graph")
        self.assertEqual("UNAVAILABLE", entry["routeAggregate"]["status"])
        self.assertIsNone(entry["routeAggregate"]["translatedCells"])
        self.assertIsNone(entry["routeAggregate"]["nativeSupplyCells"])

    def test_supply_is_not_a_delegation_mapping_mode(self):
        self.assertEqual({"DELEGATE", "MAPPED_TRANSLATE"}, oc.DELEGATION_MODES)
        self._delegation_census("COVERAGE_LANE_ROUTES onednn_graph DELEGATION translated=1 mapped_translate=1 "
                                "delegated=0 native=1 declined=0")
        censuses, ledgers, runs = oc.collect_inputs([str(self.fx.dir)])

        def inventory(mappings):
            return {"schema": oc.LAYER_SCHEMA, "schemaVersion": oc.LAYER_SCHEMA_VERSION, "delegation": [{
                "artifact": "cpu", "lane": "onednn_graph", "library": "oneDNN", "version": "3.4.1",
                "mappingDefinition": "one record per native identity, vendor operation and dtype",
                "mappingCountUnit": "mapping record", "mappings": mappings}]}

        delegate = {"nativeIdentity": "add", "mode": "DELEGATE", "vendorOperation": "eltwise_add",
                    "dtype": "FLOAT32", "evidence": "oneDNN eltwise primitive"}
        # A mapping list needs no operation inventory, and a delegation mapping carries a vendor operation.
        model = oc.build_model(censuses, ledgers, runs, inventory([delegate]))
        audited = next(e for e in model["coverageLayers"]["delegation"] if e["lane"] == "onednn_graph")["auditedMappings"]
        self.assertEqual({"DELEGATE": 1}, audited["recordsByMode"])
        self.assertEqual((1, 1), (audited["uniqueMappedNativeOps"], audited["uniqueVendorOperations"]))
        self.assertNotIn("nativeSupplyOps", audited)
        supply = dict(delegate, nativeIdentity="sub", mode="SUPPLY")
        del supply["vendorOperation"]
        with self.assertRaises(oc.CoverageError) as raised:
            oc.build_model(censuses, ledgers, runs, inventory([delegate, supply]))
        self.assertIn("SUPPLY is a native supply, never a delegation mapping (ADR-0184)", str(raised.exception))
        with self.assertRaises(oc.CoverageError) as raised:
            oc.build_model(censuses, ledgers, runs, inventory([{k: v for k, v in delegate.items() if k != "vendorOperation"}]))
        self.assertIn("DELEGATE mappings require vendorOperation", str(raised.exception))


class DelegationBackendIntegrationTest(unittest.TestCase):
    """build_model's own wiring to delegation_backends.py: STATUS_ORDER/ADMITTED_STATUSES/
    GRID_SYMBOL extension, the cell/finding/artifactLanes merge, and the vendor_library_versions
    passthrough. delegation_backends.py's own unit tests cover the Layer A evidence logic itself;
    this only covers op_coverage.py's side of the hook."""

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def test_status_vocabulary_extended_with_layer_a_statuses(self):
        for status in ("ADMISSION_CONTRADICTION", "UNMAPPED", "NOT_RUNNABLE"):
            self.assertIn(status, oc.STATUS_ORDER)
            self.assertIn(status, oc.GRID_SYMBOL)
        self.assertIn("ADMISSION_CONTRADICTION", oc.ADMITTED_STATUSES)
        self.assertNotIn("UNMAPPED", oc.ADMITTED_STATUSES)
        self.assertNotIn("NOT_RUNNABLE", oc.ADMITTED_STATUSES)

    def test_build_model_merges_vendor_cells_and_lanes(self):
        extra = ("COVERAGE_DELEGATION_EAGER oneDNN 12 add DERIVED\n"
                 "COVERAGE_DELEGATION_EAGER_DTYPE oneDNN 12 add F32\n")
        self.fx.put_census(census("cpu", ["cpu_mlir"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("cpu_mlir", "add", "FLOAT32", True)], report_extra=extra))
        model = self.fx.model()
        self.assertIn("oneDNN", model["artifacts"]["cpu"]["lanes"])
        vendor_cells = [c for c in model["cells"] if c["lane"] == "oneDNN"]
        self.assertTrue(vendor_cells)
        self.assertEqual(status_of(model, "cpu", "oneDNN", "add", "F32"), "ADMITTED_UNTESTED")

    def test_vendor_library_versions_overlay_reaches_build_model(self):
        extra = "COVERAGE_DELEGATION_EAGER oneDNN 12 add DERIVED\n"
        self.fx.put_census(census("cpu", ["cpu_mlir"], [identity("add", "add", ["FLOAT32"])],
                                  [cell("cpu_mlir", "add", "FLOAT32", True)], report_extra=extra))
        censuses, ledgers, runs = oc.collect_inputs([str(self.fx.dir)])
        model = oc.build_model(censuses, ledgers, runs, vendor_library_versions={"oneDNN": "3.4.1"})
        vendor_cell = next(c for c in model["cells"] if c["lane"] == "oneDNN")
        self.assertEqual(vendor_cell["vendorVersion"], "3.4.1")

    def test_vendor_cell_covering_a_dtype_subset_is_no_finding(self):
        # A vendor mapping covers the calls it translates (e.g. F32-only); the native op runs the rest
        # (ADR-0168 section 8). No rule reports the dtypes a covered op leaves to native.
        extra = ("COVERAGE_DELEGATION_EAGER oneDNN 12 add DERIVED\n"
                 "COVERAGE_DELEGATION_EAGER_DTYPE oneDNN 12 add F32\n")
        self.fx.put_census(census("cpu", ["cpu_mlir"], [identity("add", "add", ["F32", "F16"])],
                                  [cell("cpu_mlir", "add", "F32", True), cell("cpu_mlir", "add", "F16", True)],
                                  report_extra=extra))
        model = self.fx.model()
        self.assertEqual([], findings(model, "DTYPE_PARITY"))
        self.assertEqual(status_of(model, "cpu", "oneDNN", "add", "F32"), "ADMITTED_UNTESTED")


class LedgerFingerprintTest(unittest.TestCase):
    """ADR-0151 section 3: a ledger's buildFingerprint must agree with its artifact's census
    before it is merged as execution evidence."""

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        self.fx.put_census(cuda_census())  # buildFingerprint == "fp-cuda" (see census() helper)

    def test_load_ledger_derives_record_fingerprint_from_cells(self):
        path = self.fx.put_ledger([
            ledger_record("cuda", "T#a", "PASS", [exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda")]),
        ])
        records = oc.load_ledger(path)
        self.assertEqual("fp-cuda", records[0]["buildFingerprint"])

    def test_load_ledger_legacy_record_has_no_fingerprint(self):
        path = self.fx.put_ledger([
            ledger_record("cuda", "T#a", "PASS", [exec_cell("triton", "add", "FLOAT32")], auto_fingerprint=False),
        ])
        records = oc.load_ledger(path)
        self.assertIsNone(records[0]["buildFingerprint"])

    def test_load_ledger_rejects_mixed_fingerprints_in_one_record(self):
        path = self.fx.put_ledger([
            ledger_record("cuda", "T#a", "PASS", [
                exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda"),
                exec_cell("native", "add", "HALF", mode="NATIVE", build_fingerprint="fp-cuda-OLD"),
            ]),
        ])
        with self.assertRaises(oc.CoverageError):
            oc.load_ledger(path)

    def test_matching_fingerprint_merges_normally(self):
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#f32", "PASS",
                           [exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda")]),
        ])
        model = self.fx.model()
        self.assertEqual("EXECUTED_PASS", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual(1, model["artifacts"]["cuda"]["ledgerTests"])
        self.assertEqual(0, model["artifacts"]["cuda"]["staleLedgerRecords"])
        self.assertEqual(0, model["artifacts"]["cuda"]["unstampedLedgerRecords"])
        self.assertEqual([], findings(model, "STALE_LEDGER"))
        self.assertEqual([], findings(model, "UNSTAMPED_LEDGER"))

    def test_stale_fingerprint_is_not_merged_but_is_reported(self):
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#f32", "PASS",
                           [exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda-OLD-BUILD")]),
        ])
        model = self.fx.model()
        # Not merged: the cell keeps its census-only status (no ledger counted for this
        # artifact at all), never promoted to EXECUTED_PASS by evidence from a different build.
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual(0, model["artifacts"]["cuda"]["ledgerTests"])
        self.assertEqual(1, model["artifacts"]["cuda"]["staleLedgerRecords"])
        stale = findings(model, "STALE_LEDGER")
        self.assertEqual(1, len(stale))
        self.assertIn("fp-cuda-OLD-BUILD", stale[0]["detail"])
        self.assertIn("fp-cuda", stale[0]["detail"])
        self.assertEqual("error", stale[0]["severity"])

    def test_unstamped_legacy_ledger_is_not_merged_but_is_reported(self):
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#f32", "PASS", [exec_cell("triton", "add", "FLOAT32")],
                           auto_fingerprint=False),  # legacy, no fp
        ])
        model = self.fx.model()
        self.assertEqual("ADMITTED", status_of(model, "cuda", "triton", "add", "FLOAT32"))
        self.assertEqual(0, model["artifacts"]["cuda"]["ledgerTests"])
        self.assertEqual(1, model["artifacts"]["cuda"]["unstampedLedgerRecords"])
        unstamped = findings(model, "UNSTAMPED_LEDGER")
        self.assertEqual(1, len(unstamped))
        self.assertIn("excluded from verification credit", unstamped[0]["detail"])
        self.assertEqual("gap", unstamped[0]["severity"])

    def test_empty_cells_record_is_exempt_from_the_fingerprint_check(self):
        # A SKIP/disabled-test record with zero cells carries no evidence either way.
        self.fx.put_ledger([ledger_record("cuda", "AddTest#disabled", "SKIP", [])])
        model = self.fx.model()
        self.assertEqual([], findings(model, "STALE_LEDGER"))
        self.assertEqual([], findings(model, "UNSTAMPED_LEDGER"))
        self.assertEqual(1, model["artifacts"]["cuda"]["ledgerTests"])

    def test_summary_reports_stale_and_unstamped_counts(self):
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#stale", "PASS",
                           [exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda-OLD")]),
        ])
        out = self.fx.dir / "report"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out), "--history",
                                     str(self.fx.dir / "history.jsonl")])
        self.assertEqual(0, code, stderr)
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("excluded from merge", summary)
        self.assertIn("STALE_LEDGER", summary)

    def test_trend_section_labels_the_caller_supplied_history_path_not_the_default(self):
        # render_delta_section's own history_path default is only a label (coverage_trend.
        # record_and_delta is not used by cmd_report, which appends/loads itself so the same
        # history list backs both the top-level Trend section and every backend report's
        # trend) -- the printed "History:" line must name the --history path the caller gave,
        # never fall back to coverage_trend.DEFAULT_HISTORY_PATH just because it wasn't
        # threaded through render_delta_section's own history_path kwarg.
        self.fx.put_ledger([
            ledger_record("cuda", "AddTest#f32", "PASS",
                           [exec_cell("triton", "add", "FLOAT32", build_fingerprint="fp-cuda")]),
        ])
        out = self.fx.dir / "report"
        custom_history = self.fx.dir / "custom-history.jsonl"
        code, _, stderr = run_main(["report", str(self.fx.dir), "--out", str(out), "--history",
                                     str(custom_history)])
        self.assertEqual(0, code, stderr)
        summary = (out / "summary.md").read_text(encoding="utf-8")
        self.assertIn(f"History: `{custom_history}`", summary)
        self.assertNotIn(str(oc.coverage_trend.DEFAULT_HISTORY_PATH), summary)


SWEEP_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativeDeclarableDtypeSweepTest"


def sweep_rec(display_name, status, error=None, backend="nd4j-native", ts=None, test_class=SWEEP_CLASS,
              method="sweep"):
    """A load_test_results()-shaped record (what build_native_sweep consumes)."""
    return {"path": "p", "line": 1, "testClass": test_class, "testMethod": method, "displayName": display_name,
            "status": status, "backend": backend, "error": error, "ts": ts,
            "tsSort": oc._parse_test_result_ts(ts), "commit": None}


class NativeSweepWorklistTest(unittest.TestCase):
    def test_parse_failure_every_class_and_message_shape(self):
        for cls in oc.NATIVE_SWEEP_FAILURE_CLASSES:
            self.assertEqual((cls, "lin_space", "INT32"),
                             oc.parse_native_sweep_failure(f"{cls}: declarable/lin_space dtype=INT32"))
        # surefire / JUnit wrap the message in an exception name, and detail may follow the dtype
        self.assertEqual(("OUTPUT_DTYPE_IGNORED", "lin_space", "HALF"), oc.parse_native_sweep_failure(
            "java.lang.AssertionError: OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=HALF: "
            "requested HALF got INT32"))
        # a class this tool has not been taught still groups
        self.assertEqual(("BRAND_NEW_CLASS", "x", "FLOAT"),
                         oc.parse_native_sweep_failure("BRAND_NEW_CLASS: declarable/x dtype=FLOAT"))
        # first match wins: a message that quotes another failure keeps its own leading class
        self.assertEqual(("LADDER_MISMATCH", "a", "FLOAT"), oc.parse_native_sweep_failure(
            "LADDER_MISMATCH: declarable/a dtype=FLOAT; see NO_KERNELSPEC_ROW: declarable/b dtype=INT32"))

    def test_parse_failure_rejects_unprefixed_text(self):
        for text in (None, "", 7, "java.lang.NullPointerException", "declarable/foo dtype=FLOAT",
                     "lower_case: declarable/foo dtype=FLOAT", "CLASS: other/foo dtype=FLOAT",
                     "CLASS: declarable/foo"):
            self.assertIsNone(oc.parse_native_sweep_failure(text), repr(text))

    def test_groups_per_class_per_op_with_cell_counts(self):
        records = [
            sweep_rec("a/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_rec("a/HALF", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=HALF"),
            sweep_rec("b/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/bar dtype=FLOAT"),
            sweep_rec("c/INT8", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT8"),
            sweep_rec("c/INT16", "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=INT16"),
            sweep_rec("d/FLOAT", "FAIL", "BRAND_NEW: declarable/zed dtype=FLOAT"),
            sweep_rec("ok/FLOAT", "PASS"),
            sweep_rec("skip/FLOAT", "SKIP"),
        ]
        sweep = oc.build_native_sweep(records, {"cpu"})
        entry = sweep["nd4j-native"]
        self.assertEqual("cpu", entry["artifact"])
        self.assertEqual({"FAIL": 6, "PASS": 1, "SKIP": 1}, entry["cases"])
        self.assertEqual(6, entry["failingCells"])
        self.assertEqual(0, entry["unclassified"])
        # the test's own class order first, unknown classes last
        self.assertEqual(["NO_KERNELSPEC_ROW", "OUTPUT_DTYPE_IGNORED", "BRAND_NEW"],
                         [c["class"] for c in entry["classes"]])
        rows, ignored, new = entry["classes"]
        self.assertEqual((3, 2), (rows["cells"], rows["ops"]))
        # largest op first: foo has two dtypes, bar one
        self.assertEqual([("foo", 2, ["FLOAT", "HALF"]), ("bar", 1, ["FLOAT"])],
                         [(i["op"], i["cells"], i["dtypes"]) for i in rows["perOp"]])
        self.assertEqual([("lin_space", 2, ["INT16", "INT8"])],
                         [(i["op"], i["cells"], i["dtypes"]) for i in ignored["perOp"]])
        self.assertEqual(1, new["cells"])

    def test_same_cell_failing_in_two_cases_counts_once(self):
        records = [
            sweep_rec("narrow/FLOAT", "FAIL", "LADDER_MISMATCH: declarable/foo dtype=FLOAT", method="narrow"),
            sweep_rec("wide/FLOAT", "FAIL", "LADDER_MISMATCH: declarable/foo dtype=FLOAT", method="wide"),
        ]
        entry = oc.build_native_sweep(records)["nd4j-native"]
        self.assertEqual(1, entry["failingCells"])
        self.assertEqual(1, entry["classes"][0]["cells"])

    def test_newest_result_per_case_supersedes_older_failure(self):
        fixed = [sweep_rec("a/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT",
                           ts="2026-11-09T01:00:00Z"),
                 sweep_rec("a/FLOAT", "PASS", ts="2026-11-09T02:00:00.5Z")]
        entry = oc.build_native_sweep(fixed)["nd4j-native"]
        self.assertEqual(0, entry["failingCells"])
        self.assertEqual({"PASS": 1}, entry["cases"])
        self.assertEqual([], entry["classes"])
        # the reverse order: a later failure is not hidden by an earlier pass
        broken = [sweep_rec("a/FLOAT", "PASS", ts="2026-11-09T01:00:00Z"),
                  sweep_rec("a/FLOAT", "FAIL", "NONDETERMINISTIC: declarable/foo dtype=FLOAT",
                            ts="2026-11-09T02:00:00Z")]
        self.assertEqual(1, oc.build_native_sweep(broken)["nd4j-native"]["failingCells"])
        # fractional seconds order numerically, not as strings: .5 is later than .25 but ".5Z" > ".25Z" as text
        frac = [sweep_rec("a/FLOAT", "FAIL", "NONDETERMINISTIC: declarable/foo dtype=FLOAT",
                          ts="2026-11-09T02:00:00.25Z"),
                sweep_rec("a/FLOAT", "PASS", ts="2026-11-09T02:00:00.5Z")]
        self.assertEqual(0, oc.build_native_sweep(frac)["nd4j-native"]["failingCells"])

    def test_failure_without_class_prefix_is_unclassified_not_dropped(self):
        records = [sweep_rec("a/FLOAT", "FAIL", "java.lang.IllegalStateException: boom"),
                   sweep_rec("b/FLOAT", "FAIL", None),
                   sweep_rec("c/FLOAT", "FAIL", "NO_OUTPUTS: declarable/foo dtype=FLOAT")]
        entry = oc.build_native_sweep(records)["nd4j-native"]
        self.assertEqual(2, entry["unclassified"])
        self.assertEqual(3, entry["failingCells"])
        lines = io.StringIO()
        oc.render_native_sweep_lines(lines.write, entry, 5)
        self.assertIn(f"`{oc.NATIVE_SWEEP_UNCLASSIFIED}`: 2 failing case(s)", lines.getvalue())

    def test_other_test_classes_and_backends_are_separated(self):
        records = [
            sweep_rec("a/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            sweep_rec("a/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT",
                      backend="nd4j-cuda-12.9"),
            sweep_rec("a/FLOAT", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT",
                      test_class="x.SomeOtherTest"),
        ]
        sweep = oc.build_native_sweep(records, {"cpu", "cuda-12.9"})
        self.assertEqual({"nd4j-native", "nd4j-cuda-12.9"}, set(sweep))
        self.assertEqual("cuda-12.9", sweep["nd4j-cuda-12.9"]["artifact"])
        for entry in sweep.values():
            self.assertEqual(1, entry["failingCells"])

    def test_no_sweep_records_is_unavailable_not_zero(self):
        self.assertIsNone(oc.build_native_sweep([]))
        self.assertIsNone(oc.build_native_sweep([sweep_rec("a", "FAIL", "X: declarable/o dtype=D",
                                                           test_class="x.SomeOtherTest")]))
        out = io.StringIO()
        oc.render_native_sweep_section(out.write, None, 5)
        self.assertIn("UNAVAILABLE, not zero", out.getvalue())

    def test_render_lines_cap_ops_per_class(self):
        records = [sweep_rec(f"{i}/FLOAT", "FAIL", f"NO_KERNELSPEC_ROW: declarable/op{i} dtype=FLOAT")
                   for i in range(5)]
        entry = oc.build_native_sweep(records)["nd4j-native"]
        out = io.StringIO()
        oc.render_native_sweep_lines(out.write, entry, 2)
        text = out.getvalue()
        self.assertIn("**5 failing cell(s)**", text)
        self.assertIn("`NO_KERNELSPEC_ROW`: 5 cell(s) over 5 op(s)", text)
        self.assertIn("... 3 more ops", text)

    def test_model_carries_sweep_and_summary_has_how_much_is_left_section(self):
        fx = Fixture()
        self.addCleanup(fx.close)
        fx.put_census(census("cpu", ["triton"], [identity("add", "add", ["FLOAT32"])],
                             [cell("triton", "add", "FLOAT32", True)]))
        results = fx.dir / "results.jsonl"
        results.write_text("\n".join([
            test_result_line(SWEEP_CLASS, "sweep", "a/FLOAT", "FAIL", backend="nd4j-native",
                             error="NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT"),
            test_result_line(SWEEP_CLASS, "sweep", "a/HALF", "FAIL", backend="nd4j-native",
                             error="OUTPUT_DTYPE_IGNORED: declarable/lin_space dtype=HALF"),
        ]) + "\n", encoding="utf-8")
        censuses, ledgers, runs = oc.collect_inputs([str(fx.dir)])
        model = oc.build_model(censuses, ledgers, runs, None, oc.collect_test_results([str(results)]))
        self.assertEqual(2, model["nativeSweep"]["nd4j-native"]["failingCells"])
        summary = oc.render_summary(model, 10)
        self.assertIn("## Native dtype sweep: what is left (failing cells by class)", summary)
        self.assertIn("`NO_KERNELSPEC_ROW`: 1 cell(s) over 1 op(s): `foo` (1)", summary)
        self.assertIn("`OUTPUT_DTYPE_IGNORED`: 1 cell(s) over 1 op(s): `lin_space` (1)", summary)

    def test_model_without_sweep_results_has_no_section(self):
        fx = Fixture()
        self.addCleanup(fx.close)
        fx.put_census(census("cpu", ["triton"], [identity("add", "add", ["FLOAT32"])],
                             [cell("triton", "add", "FLOAT32", True)]))
        censuses, ledgers, runs = oc.collect_inputs([str(fx.dir)])
        model = oc.build_model(censuses, ledgers, runs)
        self.assertIsNone(model["nativeSweep"])
        self.assertNotIn("Native dtype sweep", oc.render_summary(model, 10))


if __name__ == "__main__":
    unittest.main()

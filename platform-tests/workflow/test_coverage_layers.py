#!/usr/bin/env python3
"""Coverage-layer reporting fixtures. These tests are authored for parent validation only."""
import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/coverage"))
import op_coverage as oc


def identity(name, row, primary=None, kind="DECLARABLE"):
    return {"identity": name, "kind": kind, "primary": primary or name, "row": row,
            "nativeDtypeMask": "F32,F64"}


def native_cell(lane, name, dtype, verdict, route=None):
    admitted = verdict in ("CENTRAL_TYPED_ADMISSION", "SUPPLY")
    return {"lane": lane, "identity": name, "dtype": dtype, "declared": True,
            "admitted": admitted, "productionAdmitted": admitted, "typedProbeVerified": admitted,
            "verdict": verdict, "route": route,
            "cause": "" if admitted else "DECLINED", "reason": ""}


def census(artifact, identities, lanes, cells=(), lane_kinds=None, lane_routes=None,
           primitive_declarations=None, central_program=None):
    native = {"denominator": len(identities), "identities": identities, "cells": list(cells)}
    if central_program is not None:
        native["centralProgramEvidence"] = central_program
    return {
        "path": artifact + ".json", "artifact": artifact,
        "meta": {"nativeOpsClass": "Nd4j" + artifact, "backendClass": "fixture",
                 "buildFingerprint": "fixture", "createdAt": "2026-11-03T00:00:00Z"},
        "catalogIssueCount": 0,
        "native": native,
        "report": {"lanes": lanes, "laneKinds": lane_kinds or {}, "laneRoutes": lane_routes or {},
                   "errors": [], "backendOnly": [], "build": []},
        "primitiveDeclarations": (oc.parse_primitive_declaration_report(
            primitive_declarations, artifact + ": primitiveDeclarationReport")
            if primitive_declarations is not None else None),
    }


def central_program(identities, states, fully_classified=True, enumerated_complete=True):
    entries = []
    for ident in identities:
        mask = ident["nativeDtypeMask"]
        dtypes = [value for value in mask.split(",") if value] if mask not in ("", "-") else ["NONE"]
        for dtype in dtypes:
            status = states[(ident["identity"], dtype)]
            entries.append({"identity": ident["identity"], "kind": ident["kind"], "primary": ident["primary"],
                            "dtype": dtype, "status": status, "dispatchProfiles": 1,
                            "reason": "fixture evidence" if status == "UNKNOWN" else ""})
    return {"schemaVersion": 1, "source": oc.CENTRAL_PROGRAM_SOURCE,
            "unit": "native identity x native descriptor dtype",
            "enumeratedComplete": enumerated_complete, "fullyClassified": fully_classified,
            "entryCount": len(entries), "unknownCount": sum(row["status"] == "UNKNOWN" for row in entries),
            "entries": entries}


class CoverageLayersTest(unittest.TestCase):
    def test_triton_requires_evidenced_cuda_artifact_context(self):
        for artifact in ("cpu", "nd4j-native", "vulkan", "nd4j-vulkan", "legacy-label"):
            with self.subTest(artifact=artifact):
                self.assertIsNone(oc.lane_family_for_artifact(artifact, "triton"))
        self.assertEqual("cuda", oc.lane_family_for_artifact("nd4j-cuda-12.9", "triton"))

    def test_cpu_triton_census_does_not_satisfy_cuda_gpu_parity_family(self):
        ids = [identity("op", "row-op")]
        censuses = [
            census("cpu", ids, ["triton"], [native_cell("triton", "op", "F32", "CENTRAL_TYPED_ADMISSION")]),
            census("vulkan", ids, ["vulkan"], [native_cell("vulkan", "op", "F32", "DECLINED")]),
        ]
        model = oc.build_model(censuses, [])
        self.assertEqual([], [finding for finding in model["findings"] if finding["rule"] == "GPU_PARITY"])
        rule = next(item for item in model["rulesNotEvaluated"] if item["rule"] == "GPU_PARITY")
        self.assertIn("cuda", rule["reason"])

    def test_cpu_triton_admission_does_not_mask_cuda_decline_against_vulkan(self):
        ids = [identity("op", "row-op")]
        censuses = [
            census("cpu", ids, ["triton"], [native_cell("triton", "op", "F32", "CENTRAL_TYPED_ADMISSION")]),
            census("cuda", ids, ["triton"], [native_cell("triton", "op", "F32", "DECLINED")]),
            census("vulkan", ids, ["vulkan"], [native_cell("vulkan", "op", "F32", "CENTRAL_TYPED_ADMISSION")]),
        ]
        model = oc.build_model(censuses, [])
        parity = [finding for finding in model["findings"] if finding["rule"] == "GPU_PARITY"]
        self.assertEqual([("op", "F32", "cuda")],
                         [(finding["identity"], finding["dtype"], finding["lane"]) for finding in parity])
        self.assertIn("Vulkan admits", parity[0]["detail"])
        self.assertIn("no CUDA lane", parity[0]["detail"])

    def test_load_census_ingests_producer_primitive_report(self):
        primitive = "\n".join(("PRIMITIVE_DECL triton EXPR ADD TRANSLATED",
                                  "PRIMITIVE_DECL triton EXPR SUB COMPOSED",
                                  "PRIMITIVE_DECL triton EXPR DIV NOT_TRANSLATED",
                                  "PRIMITIVE_DECL triton EXPR NOT_RUN:no-exprPrimitive-hook",
                                  "PRIMITIVE_DECL triton TENSOR REDUCE_SUM NOT_TRANSLATED",
                                  "PRIMITIVE_DECL triton DTYPE F32 SUPPLIED",
                                  "PRIMITIVE_DECL_TOTALS COMPOSED 1",
                                  "PRIMITIVE_DECL_TOTALS NOT_RUN 1",
                                  "PRIMITIVE_DECL_TOTALS NOT_TRANSLATED 2",
                                  "PRIMITIVE_DECL_TOTALS SUPPLIED 1",
                                  "PRIMITIVE_DECL_TOTALS TRANSLATED 1"))
        document = {"schema": oc.CENSUS_SCHEMA, "schemaVersion": 1, "artifact": "cpu",
                    "catalogIssueCount": 0, "report": "COVERAGE_LANES triton",
                    "native": {"denominator": 1, "identities": [identity("op", "row")], "cells": []},
                    "primitiveDeclarationReport": primitive}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "census-cpu.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            loaded = oc.load_census(path)
        self.assertEqual("TRANSLATED", loaded["primitiveDeclarations"]["declarations"][("triton", "EXPR", "ADD")])
        model = oc.build_model([loaded], [])
        summary = oc.render_summary(model, 10)
        self.assertIn("Native translation primitive declarations", summary)
        self.assertIn("| cpu | triton | EXPR | PARTIAL | 4 | UNAVAILABLE | UNAVAILABLE | 1 | 1 | 1 | 1 |", summary)
        self.assertIn("| cpu | triton | TENSOR | DECLARATION_ONLY | 1 | UNAVAILABLE | UNAVAILABLE | 0 | 0 | 1 | 0 |", summary)
        self.assertIn("framework-token denominator", summary)
        self.assertIn("| cpu | triton | EXPR | DIV | NOT_RUN:no-exprPrimitive-hook |", summary)
        self.assertIn("| cpu | triton | TENSOR | REDUCE_SUM | — |", summary)
        worklist = summary.split("Declaration-level translation worklist", 1)[1]
        self.assertNotIn("SUB", worklist)
        self.assertNotIn("frameworkTokenCount: 3", summary)

    def test_native_producer_evidence_deduplicates_aliases_and_retains_dtype_lower_bound(self):
        ids = [identity("alias-a", "shared-row", "canonical"),
               identity("alias-b", "shared-row", "canonical"),
               identity("missing", None, "missing"),
               identity("no-program", "row-no-program", "no-program"),
               identity("legacy:7", "legacy-row", "legacy-primary", "LEGACY")]
        states = {
            ("alias-a", "F32"): "SHARED_PROGRAM", ("alias-a", "F64"): "UNKNOWN",
            ("alias-b", "F32"): "SHARED_PROGRAM", ("alias-b", "F64"): "SHARED_PROGRAM",
            ("missing", "F32"): "NO_ROW", ("missing", "F64"): "NO_ROW",
            ("no-program", "F32"): "NO_SHARED_PROGRAM", ("no-program", "F64"): "NO_SHARED_PROGRAM",
            ("legacy:7", "F32"): "SHARED_PROGRAM", ("legacy:7", "F64"): "SHARED_PROGRAM",
        }
        export = central_program(ids, states, fully_classified=False)
        model = oc.build_model([census("cpu", ids, ["cpu_mlir"], central_program=export)], [])
        semantics = model["coverageLayers"]["semantics"]
        self.assertEqual("PARTIAL", semantics["status"])
        self.assertEqual(4, semantics["registeredNativeOps"])
        self.assertEqual(1, semantics["declarableAliasIdentitiesDeduplicated"])
        self.assertIsNone(semantics["implementedBySharedKernelSpecOps"])
        self.assertEqual(2, semantics["knownImplementedOps"])
        self.assertEqual(1, semantics["unknownDtypeEntries"])
        self.assertEqual(1, semantics["missingKernelSpecRowOps"])
        self.assertEqual(1, semantics["knownRowWithoutSharedProgramOps"])
        self.assertEqual(0, semantics["unresolvedUniqueNativeOps"])
        self.assertEqual("UNKNOWN", next(op for op in semantics["ops"] if op["name"] == "canonical")
                         ["dtypes"][1]["status"])

        complete_states = {key: ("NO_ROW" if key[0] == "missing" else
                                 "NO_SHARED_PROGRAM" if key[0] == "no-program" else "SHARED_PROGRAM")
                           for key in states}
        exact = oc.build_model([census("cpu", ids, ["cpu_mlir"],
                                        central_program=central_program(ids, complete_states))], [])
        exact_semantics = exact["coverageLayers"]["semantics"]
        self.assertEqual("VERIFIED", exact_semantics["status"])
        self.assertEqual(2, exact_semantics["implementedBySharedKernelSpecOps"])
        self.assertEqual(1, exact_semantics["rowWithoutSharedProgramOps"])

    def test_native_producer_evidence_requires_complete_dtype_matrix_and_exact_counts(self):
        ids = [identity("op", "row-op")]
        export = central_program(ids, {("op", "F32"): "SHARED_PROGRAM", ("op", "F64"): "NO_SHARED_PROGRAM"})
        broken = dict(export, entries=export["entries"][:1], entryCount=1)
        with self.assertRaises(oc.CoverageError):
            oc.build_model([census("cpu", ids, ["cpu_mlir"], central_program=broken)], [])
        broken = dict(export, unknownCount=1)
        with self.assertRaises(oc.CoverageError):
            oc.build_model([census("cpu", ids, ["cpu_mlir"], central_program=broken)], [])

    def test_central_program_evidence_is_artifact_scoped_and_not_merged_when_results_vary(self):
        ids = [identity("op", "row-op")]
        cpu = central_program(ids, {("op", "F32"): "SHARED_PROGRAM", ("op", "F64"): "SHARED_PROGRAM"})
        cuda = central_program(ids, {("op", "F32"): "NO_SHARED_PROGRAM", ("op", "F64"): "NO_SHARED_PROGRAM"})
        model = oc.build_model([census("cpu", ids, ["cpu_mlir"], central_program=cpu),
                               census("cuda", ids, ["cuda"], central_program=cuda)], [])
        semantics = model["coverageLayers"]["semantics"]
        self.assertEqual("VARIES", semantics["status"])
        self.assertIsNone(semantics["implementedBySharedKernelSpecOps"])
        self.assertEqual({"cpu": 1, "cuda": 0},
                         {row["artifact"]: row["knownImplementedOps"] for row in semantics["perArtifact"]})

    def test_central_program_absence_is_unavailable_and_manual_claim_cannot_override_raw_export(self):
        ids = [identity("op", "row-op")]
        legacy = oc.build_model([census("cpu", ids, ["cpu_mlir"])], [])
        self.assertEqual("UNAVAILABLE", legacy["coverageLayers"]["semantics"]["status"])
        raw = central_program(ids, {("op", "F32"): "SHARED_PROGRAM", ("op", "F64"): "SHARED_PROGRAM"})
        with self.assertRaises(oc.CoverageError):
            oc.build_coverage_layers([census("cpu", ids, ["cpu_mlir"], central_program=raw)],
                                    {"op": ids[0]}, {"nativeOps": {"complete": False, "source": "manual",
                                     "ops": [{"identity": "op", "hasSharedKernelSpecProgram": False,
                                              "evidence": "wrong"}]}})

    def test_semantics_deduplicates_aliases_and_separates_missing_row_from_no_program(self):
        ids = [identity("alias-a", "shared-row", "canonical"),
               identity("alias-b", "shared-row", "canonical"),
               identity("without-row", None), identity("without-program", "row-no-program")]
        cells = [native_cell("cpu_mlir", "alias-a", "FLOAT32", "CENTRAL_TYPED_ADMISSION"),
                 native_cell("cpu_mlir", "alias-b", "FLOAT64", "CENTRAL_TYPED_ADMISSION")]
        model = oc.build_model([census("cpu", ids, ["cpu_mlir"], cells,
                                       lane_kinds={"cpu_mlir": "LOWERING"})], [], layer_inventory={
            "nativeOps": {"complete": True, "source": "KernelSpec inventory export",
                          "ops": [{"identity": "alias-a", "hasSharedKernelSpecProgram": True, "evidence": "KernelSpec.cpp:10"},
                                  {"identity": "without-row", "hasSharedKernelSpecProgram": True, "evidence": "KernelSpec.cpp:20"},
                                  {"identity": "without-program", "hasSharedKernelSpecProgram": False,
                                   "evidence": "row declaration lacks program export"}]}
        })
        result = model["coverageLayers"]["semantics"]
        self.assertEqual("VERIFIED", result["status"])
        self.assertEqual(3, result["registeredNativeOps"])
        self.assertEqual(1, result["declarableAliasIdentitiesDeduplicated"])
        self.assertEqual(2, result["implementedBySharedKernelSpecOps"])
        self.assertEqual(1, result["missingKernelSpecRowOps"])
        self.assertEqual(1, result["rowWithoutSharedProgramOps"])

    def test_lowering_is_per_artifact_and_reports_primitive_gaps(self):
        ids = [identity("op", "row-op")]
        sources = [census("cpu", ids, ["triton"], lane_kinds={"triton": "LOWERING"}),
                   census("cuda", ids, ["triton"], lane_kinds={"triton": "LOWERING"})]
        inventory = {"lowering": {
            "tokenUniverse": {"complete": True, "source": "framework token catalog",
                              "tokens": [{"token": "Expr.Add", "family": "Expr", "evidence": "catalog:1"},
                                         {"token": "Program.Loop", "family": "Program/control-flow", "evidence": "catalog:2"}]},
            "targets": [
                {"artifact": "cpu", "lane": "triton", "complete": True, "source": "CPU Triton emitter audit",
                 "tokenStatuses": [{"token": "Expr.Add", "status": "EMIT", "evidence": "CpuEmitter.cpp:1"},
                                   {"token": "Program.Loop", "status": "UNSUPPORTED", "evidence": "CPU lowering gap",
                                    "affectedOps": ["op"]}]},
                {"artifact": "cuda", "lane": "triton", "complete": True, "source": "CUDA Triton emitter audit",
                 "tokenStatuses": [{"token": "Expr.Add", "status": "EXPAND", "evidence": "CudaEmitter.cpp:1"},
                                   {"token": "Program.Loop", "status": "EMIT", "evidence": "CudaEmitter.cpp:2"}]},
            ]}}
        targets = {(target["artifact"], target["lane"]): target
                   for target in oc.build_model(sources, [], layer_inventory=inventory)["coverageLayers"]["lowering"]["targets"]}
        self.assertEqual("VERIFIED", targets[("cpu", "triton")]["status"])
        self.assertEqual(1, targets[("cpu", "triton")]["tokenCounts"]["UNSUPPORTED"])
        self.assertEqual("VERIFIED", targets[("cuda", "triton")]["status"])
        self.assertEqual(1, targets[("cuda", "triton")]["tokenCounts"]["EXPAND"])
        self.assertEqual(["op"], targets[("cpu", "triton")]["gapsByMissingPrimitive"][0]["affectedOps"])

    def test_absent_inventory_is_unknown_and_supply_is_not_vendor_implementation(self):
        ids = [identity("op", "row-op")]
        cells = [native_cell("onednn_graph", "op", "FLOAT32", "SUPPLY"),
                 native_cell("onednn_graph", "op", "FLOAT64", "SUPPLY"),
                 native_cell("onednn_graph", "op", "BFLOAT16", "CENTRAL_TYPED_ADMISSION",
                             "MAPPED_TRANSLATE")]
        report_routes = {"kind": "DELEGATION", "counts": {"translated": 0, "mapped_translate": 1,
                                                               "delegated": 0, "native": 2, "declined": 0}}
        layers = oc.build_model([census("cpu", ids, ["onednn_graph"], cells,
                                       lane_kinds={"onednn_graph": "DELEGATION"},
                                       lane_routes={"onednn_graph": report_routes})], [])["coverageLayers"]
        self.assertIsNone(layers["semantics"]["implementedBySharedKernelSpecOps"])
        self.assertNotIn("DEVICE_UNVERIFIED", oc.ADMITTED_STATUSES)
        self.assertEqual("UNAVAILABLE", layers["lowering"]["status"])
        backend = layers["delegation"][0]
        self.assertIsNone(backend["vendorLibraryInventory"]["operationCount"])
        self.assertEqual(2, backend["registeredCensusEvidence"]["verdicts"]["SUPPLY"]["dtypeCells"])
        self.assertEqual(1, backend["registeredCensusEvidence"]["verdicts"]["CENTRAL_TYPED_ADMISSION"]["dtypeCells"])
        self.assertEqual(1, backend["routeAggregate"]["counts"]["mapped_translate"])
        self.assertEqual("AVAILABLE", backend["perIdentityRoutes"]["status"])
        self.assertEqual({"MAPPED_TRANSLATE": 1}, backend["perIdentityRoutes"]["counts"])
        self.assertIsNone(backend["auditedMappings"])
        rendered = oc.render_summary(oc.build_model(
            [census("cpu", ids, ["onednn_graph"], cells,
                    lane_kinds={"onednn_graph": "DELEGATION"}, lane_routes={"onednn_graph": report_routes})], []), 10)
        self.assertIn("route aggregate (artifact × lane × dtype cell", rendered)
        self.assertIn("mapped_translate=1", rendered)
        self.assertIn("CENTRAL_TYPED_ADMISSION=1 cells", rendered)
        self.assertIn("SUPPLY=2 cells", rendered)
        self.assertNotIn("DELEGATE=0 cells", rendered)

    def test_exact_vendor_inventory_keeps_native_supply_out_of_vendor_mapping_count(self):
        ids = [identity("op", "row-op")]
        backend = {"artifact": "cpu", "lane": "onednn_graph", "library": "oneDNN Graph", "version": "fixture-1",
                   "inventory": {"complete": True, "source": "vendor API implementation manifest",
                                 "operations": [{"operation": "binary_add", "implemented": True, "evidence": "manifest:implementation:1"},
                                                {"operation": "binary_mul", "implemented": True, "evidence": "manifest:implementation:2"}]},
                   "mappingDefinition": "native identity to exact vendor operation mapping",
                   "mappingCountUnit": "unique native identity × mode × vendor operation × dtype",
                   "mappings": [{"nativeIdentity": "op", "mode": "DELEGATE", "vendorOperation": "binary_add",
                                 "dtype": "FLOAT32", "evidence": "mapping.cpp:1"},
                                {"nativeIdentity": "op", "mode": "SUPPLY", "evidence": "slot-table:1"}]}
        layers = oc.build_model([census("cpu", ids, ["onednn_graph"],
                                        lane_kinds={"onednn_graph": "DELEGATION"})], [],
                                layer_inventory={"delegation": [backend]})["coverageLayers"]
        result = layers["delegation"][0]
        self.assertEqual(2, result["vendorLibraryInventory"]["operationCount"])
        self.assertEqual(1, result["auditedMappings"]["uniqueVendorOperations"])
        self.assertEqual(1, result["auditedMappings"]["nativeSupplyOps"])
        self.assertEqual("unique native identity × mode × vendor operation × dtype", result["mappingCountUnit"])

    def test_real_report_grammar_kinds_routes_and_legacy_unknown(self):
        report = "\n".join(("COVERAGE_LANES onednn_graph,mlx",
                              "COVERAGE_LANE_KIND onednn_graph DELEGATION",
                              "COVERAGE_LANE_KIND mlx LOWERING",
                              "COVERAGE_LANE_ROUTES onednn_graph DELEGATION translated=4 mapped_translate=16 delegated=0 native=2863 declined=2150",
                              "COVERAGE_LANE_ROUTES mlx LOWERING translated=7 mapped_translate=0 delegated=0 native=2 declined=1"))
        parsed = oc.parse_report_text(report, "fixture")
        self.assertEqual("DELEGATION", parsed["laneKinds"]["onednn_graph"])
        self.assertEqual(16, parsed["laneRoutes"]["onednn_graph"]["counts"]["mapped_translate"])
        self.assertEqual({}, oc.parse_report_text("COVERAGE_LANES mlx", "legacy")["laneKinds"])

    def test_conflicting_lane_kind_or_route_declaration_fails_closed(self):
        for report in (
                "COVERAGE_LANES onednn_graph\nCOVERAGE_LANE_KIND onednn_graph LOWERING\n"
                "COVERAGE_LANE_KIND onednn_graph DELEGATION",
                "COVERAGE_LANES onednn_graph\nCOVERAGE_LANE_KIND onednn_graph LOWERING\n"
                "COVERAGE_LANE_ROUTES onednn_graph DELEGATION translated=0 mapped_translate=0 delegated=0 native=0 declined=0"):
            with self.assertRaises(oc.CoverageError):
                oc.parse_report_text(report, "contradiction")

    def test_mlx_supply_does_not_make_lowering_lane_delegation(self):
        ids = [identity("op", "row-op")]
        cell = native_cell("mlx", "op", "FLOAT32", "SUPPLY")
        layers = oc.build_model([census("cpu", ids, ["mlx"], [cell],
                                        lane_kinds={"mlx": "LOWERING"})], [])["coverageLayers"]
        self.assertEqual("LOWERING", layers["laneKinds"][0]["kind"])
        self.assertEqual([], layers["delegation"])
        self.assertEqual("UNAVAILABLE", layers["lowering"]["status"])

    def test_legacy_lane_kind_is_unknown_not_assumed_lowering_or_delegation(self):
        layers = oc.build_model([census("cpu", [identity("op", "row-op")], ["onednn_graph"])], [])["coverageLayers"]
        self.assertEqual("UNKNOWN", layers["laneKinds"][0]["kind"])
        self.assertEqual("UNAVAILABLE", layers["lowering"]["status"])
        self.assertEqual([], layers["delegation"])

    def test_primitive_declaration_report_is_ingested_per_artifact_and_lane(self):
        raw = "\n".join((
            "PRIMITIVE_DECL triton EXPR ADD TRANSLATED",
            "PRIMITIVE_DECL triton EXPR SUB COMPOSED",
            "PRIMITIVE_DECL triton EXPR DIV NOT_TRANSLATED",
            "PRIMITIVE_DECL triton TENSOR REDUCE_SUM NOT_TRANSLATED",
            "PRIMITIVE_DECL triton DTYPE F32 SUPPLIED",
            "PRIMITIVE_DECL triton DTYPE F64 DECLINED",
            "PRIMITIVE_DECL_TOTALS COMPOSED 1",
            "PRIMITIVE_DECL_TOTALS DECLINED 1",
            "PRIMITIVE_DECL_TOTALS NOT_TRANSLATED 2",
            "PRIMITIVE_DECL_TOTALS SUPPLIED 1",
            "PRIMITIVE_DECL_TOTALS TRANSLATED 1",
            "PRIMITIVE_DECL_UNIVERSE triton EXPR 3",
            "PRIMITIVE_DECL_UNIVERSE triton TENSOR 1",
        ))
        other = raw.replace("triton", "vulkan")
        censuses = [census("cpu", [identity("op", "row-op")], ["triton"],
                           lane_kinds={"triton": "LOWERING"}, primitive_declarations=raw),
                    census("cuda", [identity("op", "row-op")], ["vulkan"],
                           lane_kinds={"vulkan": "LOWERING"}, primitive_declarations=other)]
        layers = oc.build_model(censuses, [])["coverageLayers"]["primitiveDeclarations"]
        expr = next(item for item in layers if item["artifact"] == "cpu" and item["family"] == "EXPR")
        self.assertEqual("DECLARATION_ONLY", expr["status"])
        self.assertEqual({"TRANSLATED": 1, "COMPOSED": 1, "NOT_TRANSLATED": 1, "NOT_RUN": 0}, expr["counts"])
        self.assertEqual(3, expr["familyDenominator"])
        self.assertAlmostEqual(2 / 3, expr["declarationCoverage"])
        self.assertIsNone(expr["frameworkDenominator"])
        dtype = next(item for item in layers if item["artifact"] == "cpu" and item["family"] == "DTYPE")
        self.assertEqual({"SUPPLIED": 1, "DECLINED": 1, "NOT_RUN": 0}, dtype["counts"])
        self.assertIsNone(expr["frameworkDenominator"])
        self.assertEqual("vulkan", next(item for item in layers
                                          if item["artifact"] == "cuda" and item["family"] == "EXPR")["lane"])
        cuda_expr = next(item for item in layers if item["artifact"] == "cuda" and item["family"] == "EXPR")
        self.assertEqual(3, cuda_expr["familyDenominator"])
        self.assertEqual("cpu", expr["artifact"])

    def test_primitive_family_universe_marker_mismatch_duplicates_and_not_run_fail_closed(self):
        rows = "\n".join(("PRIMITIVE_DECL lane EXPR ADD TRANSLATED",
                           "PRIMITIVE_DECL_TOTALS TRANSLATED 1"))
        parsed = oc.parse_primitive_declaration_report(
            rows + "\nPRIMITIVE_DECL_UNIVERSE lane EXPR 2", "mismatched universe")
        layers = oc.build_model([census("cpu", [identity("op", "row")], ["lane"],
                                        lane_kinds={"lane": "LOWERING"},
                                        primitive_declarations=rows + "\nPRIMITIVE_DECL_UNIVERSE lane EXPR 2")], [])[
                                            "coverageLayers"]["primitiveDeclarations"]
        expr = next(item for item in layers if item["family"] == "EXPR")
        self.assertEqual("PARTIAL", expr["status"])
        self.assertIsNone(expr["familyDenominator"])
        self.assertIsNone(expr["declarationCoverage"])
        with self.assertRaises(oc.CoverageError):
            oc.parse_primitive_declaration_report(
                rows + "\nPRIMITIVE_DECL_UNIVERSE lane EXPR 1\nPRIMITIVE_DECL_UNIVERSE lane EXPR 1",
                "duplicate universe")
        not_run = "\n".join(("PRIMITIVE_DECL lane EXPR NOT_RUN:no-exprPrimitive-hook",
                              "PRIMITIVE_DECL_TOTALS NOT_RUN 1",
                              "PRIMITIVE_DECL_UNIVERSE lane EXPR 1"))
        not_run_layer = oc.build_model([census("cpu", [identity("op", "row")], ["lane"],
                                               lane_kinds={"lane": "LOWERING"},
                                               primitive_declarations=not_run)], [])[
                                                   "coverageLayers"]["primitiveDeclarations"]
        expr = next(item for item in not_run_layer if item["family"] == "EXPR")
        self.assertEqual("PARTIAL", expr["status"])
        self.assertIsNone(expr["declarationCoverage"])

    def test_primitive_declaration_not_run_is_unknown_and_report_totals_must_match(self):
        raw = "\n".join(("PRIMITIVE_DECL cpu_mlir EXPR NOT_RUN:no-exprPrimitive-hook",
                          "PRIMITIVE_DECL cpu_mlir TENSOR NOT_RUN:no-tensorPrimitive-hook",
                          "PRIMITIVE_DECL cpu_mlir DTYPE NOT_RUN:no-suppliesType-hook",
                          "PRIMITIVE_DECL_TOTALS NOT_RUN 3"))
        layers = oc.build_model([census("cpu", [identity("op", "row-op")], ["cpu_mlir"],
                                        lane_kinds={"cpu_mlir": "LOWERING"},
                                        primitive_declarations=raw)], [])["coverageLayers"]
        expr = next(item for item in layers["primitiveDeclarations"] if item["family"] == "EXPR")
        self.assertEqual("PARTIAL", expr["status"])
        self.assertEqual(1, expr["counts"]["NOT_RUN"])
        with self.assertRaises(oc.CoverageError):
            oc.parse_primitive_declaration_report(raw.replace("NOT_RUN 3", "NOT_RUN 2"), "bad totals")
        with self.assertRaises(oc.CoverageError):
            oc.parse_primitive_declaration_report(raw.replace(
                "PRIMITIVE_DECL cpu_mlir EXPR NOT_RUN:no-exprPrimitive-hook",
                "PRIMITIVE_DECL cpu_mlir EXPR ADD EMIT"), "invalid verdict")

    def test_rule_summary_deduplicates_dtype_cells_and_artifacts_by_native_identity(self):
        model = {"findings": [
            {"severity": "gap", "rule": "GPU_PARITY", "identity": "op-a", "artifact": "cpu", "dtype": "F32"},
            {"severity": "gap", "rule": "GPU_PARITY", "identity": "op-a", "artifact": "cpu", "dtype": "F64"},
            {"severity": "gap", "rule": "GPU_PARITY", "identity": "op-a", "artifact": "cuda", "dtype": "F32"},
            {"severity": "gap", "rule": "GPU_PARITY", "identity": "op-b", "artifact": "cpu", "dtype": "F32"},
        ]}
        counts = oc.rule_counts(model)[("gap", "GPU_PARITY")]
        self.assertEqual(4, counts["findings"])
        self.assertEqual(2, counts["uniqueNativeOps"])
        self.assertEqual(2, counts["knownUniqueNativeOps"])
        self.assertEqual(0, counts["unattributedFindings"])

    def test_unattributed_rule_findings_keep_unique_op_count_unavailable(self):
        model = {"generatedAt": "fixture", "artifacts": {}, "runs": [], "rulesNotEvaluated": [],
                 "coverageLayers": {}, "cells": [], "findings": [
                     {"severity": "error", "rule": "CENSUS_ERROR", "detail": "not identity scoped"},
                     {"severity": "error", "rule": "CENSUS_ERROR", "identity": "known-op"},
                 ]}
        counts = oc.rule_counts(model)[("error", "CENSUS_ERROR")]
        self.assertEqual(2, counts["findings"])
        self.assertIsNone(counts["uniqueNativeOps"])
        self.assertEqual(1, counts["knownUniqueNativeOps"])
        self.assertEqual(1, counts["unattributedFindings"])
        summary = oc.render_summary(model, 10)
        self.assertIn("| error | CENSUS_ERROR | 2 | UNAVAILABLE (known lower bound: 1) | 1 |", summary)

    def test_observations_command_filters_raw_artifact_evidence_and_reports_truncation(self):
        records = []
        with tempfile.TemporaryDirectory() as directory:
            records = []
            for artifact, dtype in (("cpu", "I16"), ("cuda", "I16"), ("cpu", "F32")):
                observation = {"lane": "cpu_mlir", "identity": "legacy:RANDOM:0", "dtype": dtype,
                          "row": "random_row", "inputs": "I16,I64", "outputs": "I16",
                          "compute": "I32", "generated": True, "compiled": False,
                          "executed": False, "cached": False, "artifact": ""}
                document = {"schema": oc.CENSUS_SCHEMA, "schemaVersion": 1, "artifact": artifact,
                            "catalogIssueCount": 0, "report": "COVERAGE_LANES cpu_mlir",
                            "native": {"denominator": 1,
                                       "identities": [identity("legacy:RANDOM:0", "random_row", kind="LEGACY")],
                                       "cells": [], "observations": [observation]}}
                path = Path(directory) / f"census-{artifact}-{dtype}.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                records.append(path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = oc.main(["observations", *(str(path) for path in records),
                                "--identity", "legacy:RANDOM:0", "--lane", "cpu_mlir", "--dtype", "I16",
                                "--limit", "1"])
        self.assertEqual(0, code)
        result = json.loads(output.getvalue())
        self.assertEqual(2, result["matchingObservationCount"])
        self.assertEqual(1, result["returnedObservationCount"])
        self.assertEqual(1, result["truncatedObservationCount"])
        selected = result["observations"][0]
        self.assertEqual("cpu", selected["artifact"])
        self.assertEqual("legacy:RANDOM:0", selected["observation"]["identity"])
        self.assertEqual("I16,I64", selected["observation"]["inputs"])
        self.assertEqual("I16", selected["observation"]["outputs"])
        self.assertEqual("I32", selected["observation"]["compute"])
        self.assertEqual({"generated": True, "compiled": False, "executed": False, "cached": False},
                         {key: selected["observation"][key] for key in
                          ("generated", "compiled", "executed", "cached")})

    def test_observations_command_rejects_invalid_limit_and_census_schema(self):
        with self.assertRaises(oc.argparse.ArgumentTypeError):
            oc.positive_limit("0")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(oc.CoverageError):
                oc.collect_inputs([str(path)])


if __name__ == "__main__":
    unittest.main()

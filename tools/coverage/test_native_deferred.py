#!/usr/bin/env python3
"""ADR-0169: centralProgramEvidence carries NATIVE_DEFERRED / FIXTURE_NOT_PRODUCT_OP as conclusive statuses.

The cell-level statuses are covered in test_op_coverage.py (CensusOnlyTest); this module covers the per-op
semantic layer built from native.centralProgramEvidence.

Run: python3 -m unittest tools/coverage/test_native_deferred.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import op_coverage as oc  # noqa: E402
from test_op_coverage import identity  # noqa: E402


def central_program_doc(identities, status_of_identity, profiles=1):
    """A native.centralProgramEvidence document covering every (identity, dtype) of `identities`."""
    entries = []
    for ident in identities:
        mask = ident["nativeDtypeMask"]
        for dtype in ([d for d in mask.split(",") if d] if mask not in ("", "-") else ["NONE"]):
            entries.append({"identity": ident["identity"], "kind": ident["kind"], "primary": ident["primary"],
                            "dtype": dtype, "status": status_of_identity[ident["identity"]],
                            "dispatchProfiles": profiles, "reason": ""})
    return {"schemaVersion": 1, "source": oc.CENTRAL_PROGRAM_SOURCE,
            "unit": "native identity x native descriptor dtype", "enumeratedComplete": True, "fullyClassified": True,
            "entryCount": len(entries), "unknownCount": 0, "entries": entries}


def loaded_census(identities, central):
    native = {"denominator": len(identities), "identities": identities, "cells": [],
              "centralProgramEvidence": central}
    return {"path": "cpu.json", "artifact": "cpu",
            "meta": {"nativeOpsClass": "Nd4jcpu", "backendClass": "fixture", "buildFingerprint": "fixture",
                     "createdAt": "2026-11-10T00:00:00Z"},
            "catalogIssueCount": 0, "native": native,
            "report": {"lanes": [], "laneKinds": {}, "laneRoutes": {}, "errors": [], "backendOnly": [], "build": []},
            "primitiveDeclarations": None}


def semantics_of(identities, statuses):
    census_doc = loaded_census(identities, central_program_doc(identities, statuses))
    return oc.build_model([census_doc], [])["coverageLayers"]["semantics"]


class NativeDeferredCentralProgramTest(unittest.TestCase):
    def test_deferred_and_fixture_ops_are_resolved_and_counted_separately(self):
        fixture = identity("noop", "-", ["FLOAT32"])
        fixture.update(exemption="FIXTURE_NOT_PRODUCT_OP")
        string = identity("split_string", "-", ["UTF8"])
        string.update(exemption="OPAQUE_NATIVE")
        ids = [identity("add", "add", ["FLOAT32"]), identity("Switch", "Switch", ["FLOAT32"], category="CONTROL"),
               fixture, string, identity("unique", "-", ["FLOAT32"])]
        semantics = semantics_of(ids, {"add": "SHARED_PROGRAM", "Switch": "NATIVE_DEFERRED",
                                       "noop": "FIXTURE_NOT_PRODUCT_OP", "split_string": "NATIVE_DEFERRED",
                                       "unique": "NO_ROW"})
        self.assertEqual("VERIFIED", semantics["status"])
        self.assertEqual(1, semantics["knownImplementedOps"])
        self.assertEqual(2, semantics["nativeDeferredOps"])
        self.assertEqual(1, semantics["fixtureNotProductOps"])
        self.assertEqual(1, semantics["missingKernelSpecRowOps"])       # only the genuine NO_ROW
        self.assertEqual(0, semantics["unresolvedUniqueNativeOps"])     # deferred / fixture are resolved
        self.assertEqual(1, semantics["knownWithoutSharedProgramOps"])  # only the genuine NO_ROW

    def test_status_must_agree_with_the_identity(self):
        plain = identity("noop", "-", ["FLOAT32"])  # no exemption declared
        with self.assertRaises(oc.CoverageError):
            semantics_of([plain], {"noop": "FIXTURE_NOT_PRODUCT_OP"})
        exempt = identity("noop", "-", ["FLOAT32"])
        exempt.update(exemption="FIXTURE_NOT_PRODUCT_OP")
        with self.assertRaises(oc.CoverageError):  # an exempt op cannot also be a missing row
            semantics_of([exempt], {"noop": "NO_ROW"})
        with self.assertRaises(oc.CoverageError):  # NATIVE_DEFERRED needs a row or an OPAQUE_NATIVE exemption
            semantics_of([plain], {"noop": "NATIVE_DEFERRED"})
        bogus = identity("noop", "-", ["FLOAT32"])
        bogus.update(exemption="SOMETHING_ELSE")
        with self.assertRaises(oc.CoverageError):
            semantics_of([bogus], {"noop": "FIXTURE_NOT_PRODUCT_OP"})

    def test_conclusive_status_requires_a_dispatch_profile(self):
        ids = [identity("Switch", "Switch", ["FLOAT32"], category="CONTROL")]
        census_doc = loaded_census(ids, central_program_doc(ids, {"Switch": "NATIVE_DEFERRED"}, profiles=0))
        with self.assertRaises(oc.CoverageError):
            oc.build_model([census_doc], [])


if __name__ == "__main__":
    unittest.main()

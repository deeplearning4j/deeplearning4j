#!/usr/bin/env python3
"""Unit tests for coverage_trend.py on synthetic coverage models.

Run: python3 -m unittest tools/coverage/test_coverage_trend.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage_trend as ct  # noqa: E402


def op_cell(artifact, lane, status, identity="add", dtype="FLOAT32"):
    return {"artifact": artifact, "lane": lane, "identity": identity, "dtype": dtype, "status": status}


def primitive_cell(artifact, lane, state, family="EXPR", primitive="Add"):
    return {"artifact": artifact, "lane": lane, "family": family, "primitive": primitive, "state": state,
            "key": f"{artifact}:{lane}:{family}:{primitive}"}


def model_of(cells, primitive_cells=(), git_commit="abc123", git_dirty=False, generated_at="2026-11-10T00:00:00+00:00"):
    return {
        "schema": "dl4j.op-coverage.model", "schemaVersion": 1, "generatedAt": generated_at,
        "runs": [{"gitCommit": git_commit, "gitDirty": git_dirty, "collectedAt": generated_at, "path": "/tmp/run"}],
        "cells": list(cells),
        "primitives": {"cells": list(primitive_cells)},
    }


class HeadlineCountsTest(unittest.TestCase):
    def test_buckets_every_tracked_status(self):
        model = model_of([
            op_cell("cpu", "native", "EXECUTED_PASS"),
            op_cell("cpu", "native", "ADMITTED_UNTESTED", identity="sub"),
            op_cell("cpu", "native", "REGISTERED_UNTESTED", identity="mul"),
            op_cell("cpu", "native", "EXECUTED_FAIL", identity="div"),
            op_cell("cpu", "native", "EXECUTED_TEST_FAILED", identity="mod"),
            op_cell("cpu", "native", "DECLINED", identity="pow"),
            op_cell("cpu", "native", "DEVICE_UNVERIFIED", identity="exp"),
            op_cell("cpu", "native", "NO_ROW", identity="untracked"),  # not one of the six tracked buckets
        ], [
            primitive_cell("cpu", "native", "LANE_VERIFIED"),
            primitive_cell("cpu", "native", "LANE_DEFECT", primitive="Sub"),
        ])
        counts = ct.headline_counts(model)
        self.assertEqual(counts, {"cpu:native": {
            "verified": 1, "admittedUntested": 2, "failed": 2, "declined": 1, "notRunnable": 1,
            "primitivesVerified": 1,
        }})

    def test_distinct_artifact_lane_pairs_are_independent(self):
        model = model_of([
            op_cell("cpu", "native", "EXECUTED_PASS"),
            op_cell("cuda", "triton", "EXECUTED_PASS"),
            op_cell("cuda", "triton", "EXECUTED_PASS", identity="sub"),
        ])
        counts = ct.headline_counts(model)
        self.assertEqual(counts["cpu:native"]["verified"], 1)
        self.assertEqual(counts["cuda:triton"]["verified"], 2)

    def test_no_cells_yields_empty_counts(self):
        self.assertEqual(ct.headline_counts(model_of([])), {})


class HistoryRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.history_path = Path(self.tmp.name) / "history.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_history_missing_file_is_empty(self):
        self.assertEqual(ct.load_history(self.history_path), [])

    def test_append_then_load_round_trips(self):
        model = model_of([op_cell("cpu", "native", "EXECUTED_PASS")])
        record = ct.append_history(model, self.history_path)
        self.assertEqual(record["schema"], ct.HISTORY_SCHEMA)
        self.assertEqual(record["gitCommit"], "abc123")
        self.assertEqual(record["headline"], {"cpu:native": {
            "verified": 1, "admittedUntested": 0, "failed": 0, "declined": 0, "notRunnable": 0,
            "primitivesVerified": 0,
        }})
        loaded = ct.load_history(self.history_path)
        self.assertEqual(loaded, [record])

    def test_append_is_append_only_across_calls(self):
        ct.append_history(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        ct.append_history(model_of([op_cell("cpu", "native", "EXECUTED_PASS"),
                                     op_cell("cpu", "native", "EXECUTED_PASS", identity="sub")]),
                           self.history_path)
        history = ct.load_history(self.history_path)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["headline"]["cpu:native"]["verified"], 1)
        self.assertEqual(history[1]["headline"]["cpu:native"]["verified"], 2)

    def test_load_history_rejects_malformed_line(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text("not json\n", encoding="utf-8")
        with self.assertRaises(ct.TrendError):
            ct.load_history(self.history_path)

    def test_load_history_rejects_foreign_schema(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(json.dumps({"schema": "something.else"}) + "\n", encoding="utf-8")
        with self.assertRaises(ct.TrendError):
            ct.load_history(self.history_path)


class DeltasForTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.history_path = Path(self.tmp.name) / "history.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_history_yields_all_none(self):
        d = ct.deltas_for("cpu", "native", history_path=self.history_path)
        self.assertEqual(d, {"current": None, "previous": None, "first": None, "vsPrevious": None, "vsFirst": None})

    def test_first_run_has_no_previous_but_zero_vs_first(self):
        ct.append_history(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        d = ct.deltas_for("cpu", "native", history_path=self.history_path)
        self.assertIsNone(d["previous"])
        self.assertIsNone(d["vsPrevious"])
        self.assertEqual(d["vsFirst"], {f: 0 for f in ct.HEADLINE_FIELDS})

    def test_second_run_deltas_against_previous_and_first(self):
        ct.append_history(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        ct.append_history(model_of([
            op_cell("cpu", "native", "EXECUTED_PASS"),
            op_cell("cpu", "native", "EXECUTED_PASS", identity="sub"),
            op_cell("cpu", "native", "EXECUTED_FAIL", identity="div"),
        ]), self.history_path)
        d = ct.deltas_for("cpu", "native", history_path=self.history_path)
        self.assertEqual(d["current"]["verified"], 2)
        self.assertEqual(d["vsPrevious"]["verified"], 1)
        self.assertEqual(d["vsPrevious"]["failed"], 1)
        self.assertEqual(d["vsFirst"]["verified"], 1)

    def test_pair_absent_from_a_run_is_not_counted_as_regression_for_that_run(self):
        ct.append_history(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        ct.append_history(model_of([op_cell("cuda", "triton", "EXECUTED_PASS")]), self.history_path)
        d = ct.deltas_for("cpu", "native", history_path=self.history_path)
        # cpu:native's only recorded run is still run #1: "current" reflects that run, not a
        # fabricated zero for run #2 where the artifact simply was not part of the model.
        self.assertEqual(d["current"]["verified"], 1)
        self.assertIsNone(d["previous"])


class RecordAndDeltaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.history_path = Path(self.tmp.name) / "history.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_appends_and_renders_markdown_with_current_run_included(self):
        section = ct.record_and_delta(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        self.assertIn("## Trend", section)
        self.assertIn("cpu:native", section)
        self.assertIn("1 (Δprev n/a, Δfirst +0)", section)
        self.assertEqual(len(ct.load_history(self.history_path)), 1)

    def test_second_call_shows_nonzero_delta(self):
        ct.record_and_delta(model_of([op_cell("cpu", "native", "EXECUTED_PASS")]), self.history_path)
        section = ct.record_and_delta(model_of([
            op_cell("cpu", "native", "EXECUTED_PASS"),
            op_cell("cpu", "native", "EXECUTED_PASS", identity="sub"),
        ]), self.history_path)
        self.assertIn("2 (Δprev +1, Δfirst +1)", section)
        self.assertEqual(len(ct.load_history(self.history_path)), 2)


if __name__ == "__main__":
    unittest.main()

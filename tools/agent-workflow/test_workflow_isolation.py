"""Tests for what concurrent (shared-lane) batches must not mix: the evidence a tally reads
(--run-dir) and the ledger file they all append to (append_entry).

Run from tools/agent-workflow:  python3 -B -m unittest -v test_workflow_isolation
Every file written is in a temporary directory."""
import argparse
import contextlib
import io
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

import coverage_ledger as ledger

SWEEP_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativeDeclarableDtypeSweepTest"


def sweep_line(name, status, error=None, backend="nd4j-native"):
    record = {"type": "test", "testClass": SWEEP_CLASS, "testMethod": "sweep", "displayName": name,
              "status": status, "backend": backend}
    if error is not None:
        record["error"] = error
    return json.dumps(record)


def write_results(directory, name, lines):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def namespace(**overrides):
    values = dict(results_file=[], results_dir="/nonexistent-results-dir", results_glob="results-*.jsonl",
                  results_days=1, run_dir=None)
    values.update(overrides)
    return argparse.Namespace(**values)


class SelectResultsPathsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="workflow-isolation-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_shared_store_newest_file_by_default_all_with_days_zero(self):
        shared = self.dir / "shared"
        old = write_results(shared, "results-2026-11-13.jsonl", [])
        new = write_results(shared, "results-2026-11-14.jsonl", [])
        self.assertEqual([new], ledger.select_results_paths(namespace(results_dir=str(shared))))
        self.assertEqual([old, new], ledger.select_results_paths(namespace(results_dir=str(shared), results_days=0)))

    def test_run_dir_reads_its_own_store_only_every_day(self):
        run = self.dir / "run-a"
        a = write_results(run / "test-results", "results-2026-11-13.jsonl", [])
        b = write_results(run / "test-results", "results-2026-11-14.jsonl", [])
        shared = self.dir / "shared"
        write_results(shared, "results-2026-11-14.jsonl", [])   # another batch's evidence: must not be read
        write_results(self.dir / "run-b" / "test-results", "results-2026-11-14.jsonl", [])
        chosen = ledger.select_results_paths(namespace(run_dir=str(run), results_dir=str(shared)))
        self.assertEqual([a, b], chosen)

    def test_run_dir_without_a_store_has_no_evidence_and_is_not_an_error(self):
        self.assertEqual([], ledger.select_results_paths(namespace(run_dir=str(self.dir / "never-ran"))))

    def test_explicit_results_file_wins(self):
        explicit = write_results(self.dir, "explicit.jsonl", [])
        write_results(self.dir / "run" / "test-results", "results-1.jsonl", [])
        self.assertEqual([explicit], ledger.select_results_paths(
            namespace(run_dir=str(self.dir / "run"), results_file=[str(explicit)])))


class RunScopedTestsEntryTest(unittest.TestCase):
    ENTRIES = [
        {"kind": "tests", "backend": "nd4j-native", "log": "/tmp/dl4j-test-batch-x.AAAAAA/01-correctness.log", "id": "a"},
        {"kind": "tests", "backend": "nd4j-native", "log": "/tmp/dl4j-test-batch-x.AAAAAA0/01-correctness.log", "id": "b"},
        {"kind": "tests", "backend": "nd4j-cuda-12.9", "log": "/tmp/dl4j-test-batch-x.AAAAAA/02-correctness.log", "id": "c"},
        {"kind": "tests", "backend": "nd4j-native", "log": "/tmp/dl4j-test-batch-y.BBBBBB/01-correctness.log", "id": "d"},
        {"kind": "ops", "tag": "t", "id": "e", "timestamp": "2026-11-14T00:00:00Z"},
    ]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="workflow-isolation-")
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "ledger.jsonl"
        self.path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in self.ENTRIES), encoding="utf-8")

    def lookups(self, entries):
        pick = lambda backend, log_dir=None: (ledger.previous_entry(entries, "tests", backend, log_dir=log_dir) or {}).get("id")
        return {
            "newest": pick("nd4j-native"),
            "run x": pick("nd4j-native", "/tmp/dl4j-test-batch-x.AAAAAA"),
            "run x, other backend": pick("nd4j-cuda-12.9", "/tmp/dl4j-test-batch-x.AAAAAA"),
            "run x0 (a longer name with the same prefix)": pick("nd4j-native", "/tmp/dl4j-test-batch-x.AAAAAA0"),
            "run y": pick("nd4j-native", "/tmp/dl4j-test-batch-y.BBBBBB"),
            "a prefix that is not a directory of any run": pick("nd4j-native", "/tmp/dl4j-test-batch-x"),
            "run y, backend it never ran": pick("nd4j-cuda-12.9", "/tmp/dl4j-test-batch-y.BBBBBB"),
        }

    def test_entry_of_this_run_not_the_newest_of_the_backend(self):
        expected = {"newest": "d", "run x": "a", "run x, other backend": "c",
                    "run x0 (a longer name with the same prefix)": "b", "run y": "d",
                    "a prefix that is not a directory of any run": None, "run y, backend it never ran": None}
        parsed = [dict(e) for e in self.ENTRIES]
        self.assertEqual(expected, self.lookups(parsed))

    def test_ledger_view_gives_the_same_answers_as_the_list(self):
        parsed = [dict(e) for e in self.ENTRIES]
        self.assertEqual(self.lookups(parsed), self.lookups(ledger.LedgerView(self.path)))


class RunDirCommandsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="workflow-isolation-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_four_evidence_commands_accept_run_dir(self):
        parser = ledger.build_parser()
        for command in ("ops", "delegation-grid", "primitives", "native-sweep"):
            args = parser.parse_args([command, "--run-dir", "/x/run"])
            self.assertEqual("/x/run", args.run_dir, command)
            self.assertIsNone(parser.parse_args([command]).run_dir, command)

    def test_native_sweep_of_one_run_ignores_a_concurrent_runs_evidence_and_the_shared_store(self):
        run_a, run_b, shared = self.dir / "run-a", self.dir / "run-b", self.dir / "shared"
        write_results(run_a / "test-results", "results-2026-11-14.jsonl",
                      [sweep_line("a1", "FAIL", "NO_KERNELSPEC_ROW: declarable/foo dtype=FLOAT")])
        write_results(run_b / "test-results", "results-2026-11-14.jsonl",
                      [sweep_line("b1", "FAIL", "NO_KERNELSPEC_ROW: declarable/bar dtype=FLOAT"),
                       sweep_line("b2", "FAIL", "NO_KERNELSPEC_ROW: declarable/baz dtype=FLOAT")])
        write_results(shared, "results-2026-11-14.jsonl",
                      [sweep_line("s%d" % k, "FAIL", "OUTPUT_DTYPE_IGNORED: declarable/op%d dtype=INT8" % k)
                       for k in range(5)])
        ledger_dir = self.dir / "ledger"
        for run, want_cells, want_file in ((run_a, 1, run_a), (run_b, 2, run_b)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(0, ledger.main(["native-sweep", "--run-dir", str(run), "--results-dir", str(shared),
                                                  "--tag", "iso", "--ledger-dir", str(ledger_dir)]))
            self.assertIn("failing_cells=%d" % want_cells, out.getvalue())
            entry = ledger.read_entries(ledger_dir / "ledger.jsonl")[-1]
            self.assertEqual([str(want_file / "test-results" / "results-2026-11-14.jsonl")], entry["results_files"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(0, ledger.main(["native-sweep", "--results-dir", str(shared), "--tag", "iso",
                                              "--ledger-dir", str(ledger_dir)]))
        self.assertIn("failing_cells=5", out.getvalue())   # without --run-dir: the shared store, as before


def _append_many(args):
    path, tag, count, pad = args
    for k in range(count):
        ledger.append_entry(Path(path), {"kind": "tests", "tag": tag, "n": k, "pad": "x" * pad})


class AppendEntryTest(unittest.TestCase):
    def test_concurrent_appenders_never_interleave_a_line(self):
        with tempfile.TemporaryDirectory(prefix="workflow-isolation-") as tmp:
            path = Path(tmp) / "ledger.jsonl"
            jobs = [(str(path), "p%d" % k, 25, 300000) for k in range(4)]
            with multiprocessing.get_context("fork").Pool(4) as pool:
                pool.map(_append_many, jobs)
            lines = path.read_bytes().split(b"\n")
            self.assertEqual(b"", lines.pop())
            self.assertEqual(100, len(lines))
            seen = {}
            for line in lines:
                entry = json.loads(line)          # a torn or interleaved line fails here
                seen[entry["tag"]] = seen.get(entry["tag"], 0) + 1
            self.assertEqual({"p0": 25, "p1": 25, "p2": 25, "p3": 25}, seen)


if __name__ == "__main__":
    unittest.main(verbosity=2)

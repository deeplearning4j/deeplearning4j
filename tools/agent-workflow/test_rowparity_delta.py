#!/usr/bin/env python3
"""Stdlib fixture checks for rowparity_delta.py and the --delta logic of run_test_batch.sh.

Synthetic catalog reports and per-case results live in a temporary directory; nothing reads the
real results store, runs Maven or takes the workflow lane. The bash logic is the blocks between
the "delta helpers" and "delta stages" markers of run_test_batch.sh, executed on their own in a
throwaway shell: the helpers directly, the stages (the delta computation, the correctness stage
loop and the baseline promotion) with stand-ins for the Maven stage and the coverage ledger.
"""
import calendar
import contextlib
import datetime
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coverage_tables
import rowparity_delta as delta

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SAMEDIFF_TESTS = REPO / "platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff"
CASE_CLASS = "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelSpecLaneRowParityTest"
BASE = datetime.datetime(2026, 11, 14, 12, 0, 0)
ROW_PARITY = "KernelSpecLaneRowParityTest"
CONSISTENCY = "KernelSpecCatalogConsistencyTest"

# Stand-ins for the gate, the Maven stage and the coverage ledger. The gate stand-in (the block runs
# the gate once the shared report's sections are known) prints GATE_DEFINE <word> for every word of
# GATE_SHARED_DEFINES and, when STUB_GATE_WRITES is set and it was handed the file, leaves the batch's
# shared report there as the gate's JVM does. The stage stand-in prints the selector, the
# expected count and every -D define it was handed, appends the records of STUB_RECORDS to the
# results file when it is the row-parity stage (the run's own results), and fails for
# STUB_FAIL_SELECTOR with status STUB_FAIL_STATUS (1 when unset). The ledger stand-in prints
# RECORDED <log> and returns STUB_RECORDER_STATUS.
STAGE_STUBS = """
run_gate() {
  local define
  for define in "${GATE_SHARED_DEFINES[@]}"; do printf 'GATE_DEFINE %s\\n' "$define"; done
  if [[ -n $STUB_GATE_WRITES ]] && (( ${#GATE_SHARED_DEFINES[@]} )); then
    printf '# dl4j-shared-catalog-report\\n' > "$GATE_SHARED_FILE"
  fi
}
workflow_test_stage() {
  local selector=$2 expected=${3-} define
  printf 'STAGE selector=%s expected=[%s]\\n' "$selector" "$expected"
  for define in "${WORKFLOW_TEST_DEFINES[@]}"; do printf 'DEFINE %s\\n' "$define"; done
  if [[ $selector == "$STUB_RECORD_SELECTOR" && -n $STUB_RECORDS ]]; then
    cat -- "$STUB_RECORDS" >> "$STUB_RESULTS_FILE"
  fi
  if [[ $selector == "$STUB_FAIL_SELECTOR" ]]; then return "${STUB_FAIL_STATUS:-1}"; fi
}
record_test_ledger() { printf 'RECORDED %s\\n' "$1"; return "$STUB_RECORDER_STATUS"; }
"""


def stamp(hours):
    """TestResultStore's instant spelling (nine fractional digits) of BASE plus `hours`."""
    moment = BASE + datetime.timedelta(hours=hours)
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + ".123456789Z"


def record(name, status, hours, backend="nd4j-native", method="laneRowParity", test_class=CASE_CLASS):
    return json.dumps({"type": "test", "ts": stamp(hours), "backend": backend, "testClass": test_class,
                       "testMethod": method, "displayName": name, "status": status, "durationMs": 1})


def cell(engine, row, dtype="F32", verdict="CENTRAL_TYPED_ADMISSION", cause=""):
    return ("COVERAGE %s %s %s %s %s" % (engine, row, dtype, verdict, cause)).rstrip()


def call_form(engine, row, dtype, form, assignments):
    return "COVERAGE_CALL_FORM %s %s %s %s %s" % (engine, row, dtype, form, assignments)


def stage_calls(stdout):
    """The calls the stage stand-in logged: [{"line": "STAGE ...", "defines": [-D arguments]}]."""
    calls = []
    for line in stdout.splitlines():
        if line.startswith("STAGE "):
            calls.append({"line": line, "defines": []})
        elif line.startswith("DEFINE "):
            calls[-1]["defines"].append(line[len("DEFINE "):])
    return calls


def string_end(text, start):
    """Index after the Java string literal that opens at text[start]."""
    i = start + 1
    while text[i] != '"':
        i += 2 if text[i] == "\\" else 1
    return i + 1


def java_enum_constants(source):
    """{constant: argument list} of LaneUnderTest's enum constants, read up to the first top-level semicolon."""
    marker = "public enum LaneUnderTest {"
    i = source.index(marker) + len(marker)
    constants = {}
    token = ""
    name = None
    depth = 0
    args = []
    current = []
    while True:
        c = source[i]
        if source.startswith("/*", i):
            i = source.index("*/", i + 2) + 2
            continue
        if source.startswith("//", i):
            i = source.index("\n", i)
            continue
        if c == '"':
            j = string_end(source, i)
            if depth:
                current.append(source[i:j])
            i = j
            continue
        if depth == 0:
            if c == ";":
                return constants
            if c.isalnum() or c == "_":
                token += c
            else:
                if c == "(" and token[:1].isupper():
                    name, depth, args, current = token, 1, [], []
                token = ""
        elif c in "([{":
            depth += 1
            current.append(c)
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(current).strip())
                constants[name] = args
            else:
                current.append(c)
        elif c == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(c)
        i += 1


def java_lane_engines(source):
    """{constant: coverageEngineName}. The two constructors differ in where the engine sits: the
    RanInLaneStrategy argument is the seventh with the engine third, the eighth with a segment
    backend name before the engine."""
    engines = {}
    for name, args in java_enum_constants(source).items():
        strategy = next(index for index, arg in enumerate(args) if arg.startswith("RanInLaneStrategy."))
        engine_index = {6: 2, 7: 3}[strategy]
        engines[name] = args[engine_index].strip('"')
    return engines


class RowParityDeltaTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rowparity-delta-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.results_dir = self.dir / "results"
        self.results_dir.mkdir()

    def report(self, name, lines, hours=0.0):
        path = self.dir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        moment = calendar.timegm((BASE + datetime.timedelta(hours=hours)).timetuple())
        os.utime(path, (moment, moment))
        return path

    def results(self, name, *records):
        path = self.results_dir / name
        path.write_text("\n".join(records) + "\n", encoding="utf-8")
        return path

    def delta(self, current, previous=None, backend="nd4j-native", window=None, lanes=None, files=(),
              results_dir=True, since_days=None, batch_store_root=None):
        argv = ["--backend", backend, "--current", str(current)]
        if previous is not None:
            argv += ["--previous", str(previous)]
        if results_dir:
            argv += ["--results-dir", str(self.results_dir)]
        if batch_store_root is not None:
            argv += ["--batch-store-root", batch_store_root]
        if window is not None:
            argv += ["--run-window-hours", str(window)]
        if lanes is not None:
            argv += ["--lanes", lanes]
        if since_days is not None:
            argv += ["--since-days", str(since_days)]
        argv += [str(path) for path in files]
        out = io.StringIO()
        result = delta.run(delta.build_parser().parse_args(argv), today=BASE.date(), out=out)
        return result, out.getvalue()

    # ---- the three reasons and what is skipped ----

    def test_failing_untested_changed_and_known_green(self):
        current = self.report("current.txt", [
            cell("cpu_mlir", "green"),
            cell("cpu_mlir", "broken"),
            cell("openvino", "fresh"),
            cell("onednn_graph", "moved"),
            cell("mlx", "retested"),
            cell("triton", "native_only", verdict="DECLINE", cause="TYPE:FLOAT"),
        ])
        previous = self.report("previous.txt", [
            cell("cpu_mlir", "green"),
            cell("cpu_mlir", "broken"),
            cell("openvino", "fresh"),
            cell("onednn_graph", "moved", verdict="SUPPLY", cause="NATIVE_SLOT:moved"),
            cell("mlx", "retested", verdict="SUPPLY", cause="NATIVE_SLOT:retested"),
            cell("triton", "native_only", verdict="DECLINE", cause="TYPE:FLOAT"),
        ], hours=-30)
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
            record("CPU_MLIR/broken/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1),
            record("ONEDNN_GRAPH/moved/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -5),
            record("MLX/retested/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", 1))
        result, text = self.delta(current, previous)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["broken"]})
        self.assertEqual(result["reasons"]["untested"], {"OPENVINO": ["fresh"]})
        self.assertEqual(result["reasons"]["changed"], {"ONEDNN_GRAPH": ["moved"]})
        self.assertEqual(result["rows"], ["broken", "fresh", "moved"])
        self.assertEqual(result["rows_csv"], "broken,fresh,moved")
        self.assertEqual(result["match"], "^(CPU_MLIR/broken|ONEDNN_GRAPH/moved|OPENVINO/fresh)/")
        self.assertFalse(result["empty"])
        self.assertEqual(result["counts"], {"admitted": 5, "supplied": 0, "failing": 1, "changed": 1,
                                            "untested": 1, "skipped": 2, "run": 3})
        self.assertEqual(result["lanes"]["CPU_MLIR"],
                         {"admitted": 2, "supplied": 0, "failing": 1, "changed": 0, "untested": 0, "skipped": 1,
                          "run": 1})
        self.assertEqual(result["lanes"]["MLX"]["skipped"], 1)
        self.assertNotIn("TRITON", result["lanes"], "a lane that only declines has no admitted pair")
        self.assertEqual(text.splitlines()[-3:], [
            "DELTA_ROWS: broken,fresh,moved",
            "DELTA_MATCH: ^(CPU_MLIR/broken|ONEDNN_GRAPH/moved|OPENVINO/fresh)/",
            "DELTA_EMPTY=false"])
        self.assertIn("  failing (1): broken", text)
        self.assertIn("## MLX: admitted=1, skip (known green/abort, census unchanged)=1  -> run 0 rows", text)

    def test_changed_is_judged_against_the_report_time(self):
        current = self.report("current.txt", [cell("cpu_mlir", "moved")], hours=0)
        previous = self.report("previous.txt", [cell("cpu_mlir", "moved", verdict="SUPPLY")], hours=-30)
        self.results("results-2026-11-14.jsonl",
                     record("CPU_MLIR/moved/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -0.5))
        result, _ = self.delta(current, previous)
        self.assertEqual(result["reasons"]["changed"], {"CPU_MLIR": ["moved"]},
                         "a result older than the current report describes the old census")
        self.results("results-2026-11-14.jsonl",
                     record("CPU_MLIR/moved/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -0.5),
                     record("CPU_MLIR/moved/HALF/CENTRAL_TYPED_ADMISSION", "PASS", 0.5))
        result, _ = self.delta(current, previous)
        self.assertTrue(result["empty"], "a run after the current report already covers its census")

    def test_without_a_baseline_changed_is_not_evaluated(self):
        current = self.report("current.txt", [cell("cpu_mlir", "known"), cell("cpu_mlir", "unknown")])
        self.results("results-2026-11-14.jsonl", record("CPU_MLIR/known/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -50))
        result, text = self.delta(current)
        self.assertEqual(result["reasons"]["untested"], {"CPU_MLIR": ["unknown"]})
        self.assertEqual(result["reasons"]["changed"], {})
        self.assertIn('previous=none (no baseline: "changed" is not evaluated)', text)

    def test_pair_that_is_new_in_the_current_report_counts_as_changed(self):
        current = self.report("current.txt", [cell("cpu_mlir", "old"), cell("cpu_mlir", "added")])
        previous = self.report("previous.txt", [cell("cpu_mlir", "old")], hours=-30)
        self.results("results-2026-11-14.jsonl",
                     record("CPU_MLIR/old/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("CPU_MLIR/added/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        result, _ = self.delta(current, previous)
        self.assertEqual(result["reasons"]["changed"], {"CPU_MLIR": ["added"]})

    def test_call_forms_are_part_of_the_cells(self):
        base = [cell("onednn_graph", "bitcast"), cell("onednn_graph", "plain")]
        previous = self.report("previous.txt", base + [call_form("onednn_graph", "plain", "F32", "form", "0=5")],
                               hours=-30)
        current = self.report("current.txt", base + [
            call_form("onednn_graph", "bitcast", "F32", "newType=F32", "0=5"),
            call_form("onednn_graph", "plain", "F32", "form", "0=6")])
        self.results("results-2026-11-14.jsonl",
                     record("ONEDNN_GRAPH/bitcast/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -5),
                     record("ONEDNN_GRAPH/plain/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -5))
        result, _ = self.delta(current, previous)
        self.assertEqual(result["reasons"]["changed"], {"ONEDNN_GRAPH": ["bitcast", "plain"]})

    def test_cause_counts_for_a_decline_but_not_for_an_admission(self):
        previous = self.report("previous.txt", [
            cell("openvino", "supplied", verdict="SUPPLY", cause="NATIVE_SLOT:supplied"),
            cell("openvino", "declined", dtype="F64", verdict="DECLINE", cause="TYPE:FLOAT"),
            cell("openvino", "declined"),
        ], hours=-30)
        current = self.report("current.txt", [
            cell("openvino", "supplied", verdict="SUPPLY", cause="NATIVE_SLOT:other_text"),
            cell("openvino", "declined", dtype="F64", verdict="DECLINE", cause="TYPE:DOUBLE"),
            cell("openvino", "declined"),
        ])
        self.results("results-2026-11-14.jsonl",
                     record("OPENVINO/supplied/FLOAT/SUPPLY", "PASS", -5),
                     record("OPENVINO/declined/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -5))
        result, _ = self.delta(current, previous)
        self.assertEqual(result["reasons"]["changed"], {"OPENVINO": ["declined"]})

    def test_every_served_verdict_makes_a_pair_a_candidate(self):
        current = self.report("current.txt", [
            cell("cpu_mlir", "central"), cell("cpu_mlir", "supplied", verdict="SUPPLY"),
            cell("cpu_mlir", "emitted", verdict="EMIT"), cell("cpu_mlir", "declined", verdict="DECLINE"),
            cell("cpu_mlir", "deferred", verdict="NATIVE_DEFERRED"),
            cell("cpu_mlir", "unbuilt", verdict="DEVICE_BUILD_UNVERIFIED")])
        result, text = self.delta(current)
        self.assertEqual(result["rows"], ["central", "emitted", "supplied"])
        # The class serves a SUPPLY cell but SUPPLY is never admitted: the pair is selected for a run and
        # counted as supplied, while only an admitted cell (CENTRAL_TYPED_ADMISSION, or EMIT as older
        # reports spell it) makes a pair admitted.
        self.assertEqual(result["lanes"]["CPU_MLIR"]["admitted"], 2)
        self.assertEqual(result["lanes"]["CPU_MLIR"]["supplied"], 1)
        counts = result["counts"]
        self.assertEqual(counts["admitted"] + counts["supplied"], counts["skipped"] + counts["run"])
        self.assertIn("## CPU_MLIR: admitted=2, supplied=1, untested=3  -> run 3 rows", text)

    def test_a_pair_with_an_admitted_cell_is_admitted_whatever_else_it_supplies(self):
        current = self.report("current.txt", [
            cell("cpu_mlir", "mixed"), cell("cpu_mlir", "mixed", dtype="F64", verdict="SUPPLY"),
            cell("cpu_mlir", "native_only", dtype="F64", verdict="SUPPLY"),
            cell("cpu_mlir", "native_only", verdict="DECLINE", cause="TYPE:FLOAT")])
        result, _ = self.delta(current)
        self.assertEqual(result["lanes"]["CPU_MLIR"]["admitted"], 1)
        self.assertEqual(result["lanes"]["CPU_MLIR"]["supplied"], 1)
        self.assertEqual(result["rows"], ["mixed", "native_only"])

    def test_served_verdicts_are_the_admitted_set_and_supply_like_the_java_class(self):
        parity = (SAMEDIFF_TESTS / "KernelSpecLaneRowParityTest.java").read_text(encoding="utf-8")
        body = re.search(r"boolean served\(\)\s*\{\s*return ([^;]+);", parity).group(1)
        java_served = set(re.findall(r'"([A-Z_]+)"\.equals\(verdict\)', body))
        self.assertEqual(java_served, {"CENTRAL_TYPED_ADMISSION", "SUPPLY"}, body)
        # EMIT is the original spelling of the admission: older reports carry it, the census never writes it.
        self.assertEqual(delta.SERVED - {"EMIT"}, java_served,
                         "CoverageCell.served() and rowparity_delta.SERVED disagree")
        self.assertEqual(delta.SERVED, delta.ADMIT | {"SUPPLY"})
        self.assertNotIn("SUPPLY", delta.ADMIT, "a SUPPLY cell is served, never admitted")
        self.assertIs(delta.ADMIT, coverage_tables.ADMIT, "the delta tool imports the one admitted set")

    def test_the_tool_starts_in_isolated_mode_as_the_batch_wrapper_runs_it(self):
        # run_test_batch.sh runs `python3 -I rowparity_delta.py`; isolated mode leaves the script's own
        # directory off sys.path, so the import of the shared verdict definitions must not rely on it.
        started = subprocess.run([sys.executable, "-I", str(HERE / "rowparity_delta.py"), "--help"],
                                 capture_output=True, text=True, cwd=str(self.dir))
        self.assertEqual(started.returncode, 0, started.stderr)
        self.assertIn("usage:", started.stdout)

    # ---- how results are read ----

    def test_stale_fail_of_a_renamed_case_is_outside_the_run_window(self):
        current = self.report("current.txt", [cell("cpu_mlir", "renamed"), cell("cpu_mlir", "near")])
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/renamed/FLOAT/SUPPLY", "FAIL", -20),
            record("CPU_MLIR/renamed/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
            record("CPU_MLIR/near/FLOAT/SUPPLY", "FAIL", -3),
            record("CPU_MLIR/near/HALF/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        result, _ = self.delta(current)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["near"]},
                         "the FAIL 20h before the pair's newest record is a stale name, the one 2h before still counts")
        wide, _ = self.delta(current, window=24)
        self.assertEqual(wide["reasons"]["failing"], {"CPU_MLIR": ["near", "renamed"]})
        narrow, _ = self.delta(current, window=1)
        self.assertEqual(narrow["reasons"]["failing"], {})

    def test_newest_record_of_a_case_wins(self):
        current = self.report("current.txt", [cell("cpu_mlir", "fixed"), cell("cpu_mlir", "broke")])
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/fixed/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -2),
            record("CPU_MLIR/fixed/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
            record("CPU_MLIR/broke/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -2),
            record("CPU_MLIR/broke/FLOAT/CENTRAL_TYPED_ADMISSION", "ERROR", -1))
        result, _ = self.delta(current)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["broke"]})

    def test_backend_filter(self):
        current = self.report("current.txt", [cell("nvrtc", "both"), cell("nvrtc", "native_only")])
        self.results(
            "results-2026-11-14.jsonl",
            record("NVRTC/both/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1, backend="nd4j-native"),
            record("NVRTC/both/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1, backend="nd4j-cuda-12.9"),
            record("NVRTC/native_only/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1, backend="nd4j-native"))
        native, _ = self.delta(current)
        self.assertEqual(native["reasons"]["failing"], {"NVRTC": ["both"]})
        self.assertEqual(native["reasons"]["untested"], {})
        cuda, _ = self.delta(current, backend="nd4j-cuda-12.9")
        self.assertEqual(cuda["reasons"]["failing"], {})
        self.assertEqual(cuda["reasons"]["untested"], {"NVRTC": ["native_only"]},
                         "another backend's PASS is no result for this one")
        other, _ = self.delta(current, backend="nd4j-vulkan")
        self.assertEqual(other["rows"], ["both", "native_only"])

    def test_only_the_row_parity_method_of_its_class_counts(self):
        current = self.report("current.txt", [cell("cpu_mlir", "only")])
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/only/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1, method="otherParity"),
            record("CPU_MLIR/only/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1,
                   test_class="org.example.KernelSpecOtherTest"))
        result, _ = self.delta(current)
        self.assertEqual(result["reasons"]["untested"], {"CPU_MLIR": ["only"]})

    def test_skip_records_carry_no_result(self):
        current = self.report("current.txt", [cell("cpu_mlir", "shadowed"), cell("cpu_mlir", "filtered_out"),
                                              cell("cpu_mlir", "aborted")])
        previous = self.report("previous.txt", [cell("cpu_mlir", "shadowed", verdict="SUPPLY"),
                                                cell("cpu_mlir", "filtered_out"), cell("cpu_mlir", "aborted")],
                               hours=-30)
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/shadowed/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -2),
            record("CPU_MLIR/shadowed/FLOAT/CENTRAL_TYPED_ADMISSION", "SKIP", -1),
            record("CPU_MLIR/shadowed/HALF/CENTRAL_TYPED_ADMISSION", "SKIP", 1),
            record("CPU_MLIR/filtered_out/FLOAT/CENTRAL_TYPED_ADMISSION", "SKIP", -1),
            record("CPU_MLIR/aborted/FLOAT/CENTRAL_TYPED_ADMISSION", "ABORT", -1))
        result, text = self.delta(current, previous)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["shadowed"]},
                         "a later SKIP does not hide the FAIL")
        self.assertEqual(result["reasons"]["changed"], {"CPU_MLIR": ["shadowed"]},
                         "a SKIP after the report is no run of the pair")
        self.assertEqual(result["reasons"]["untested"], {"CPU_MLIR": ["filtered_out"]},
                         "a case that only ever had SKIP records never ran")
        self.assertNotIn("aborted", result["rows"], "ABORT is a recorded outcome")
        self.assertEqual(result["results"]["ignored"], {"SKIP": 3})
        self.assertIn("ignored statuses: SKIP=3", text)

    def test_case_names_with_slashes_in_the_row(self):
        current = self.report("current.txt", [cell("cpu_mlir", "scalar/Op"), cell("cpu_mlir", "scalar")])
        self.results(
            "results-2026-11-14.jsonl",
            record("CPU_MLIR/scalar/Op/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1),
            record("CPU_MLIR/scalar/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
            record("CPU_MLIR/short/FLOAT", "FAIL", -1))
        result, _ = self.delta(current)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["scalar/Op"]})
        self.assertEqual(result["results"]["unparsed_names"], 1)
        self.assertEqual(delta.case_pair("hexagon/broadcast/AMax/FLOAT/SUPPLY"), ("hexagon", "broadcast/AMax"))
        self.assertIsNone(delta.case_pair("a/b/c"))

    def test_malformed_lines_are_counted_and_control_characters_tolerated(self):
        current = self.report("current.txt", [cell("cpu_mlir", "tabbed")])
        good = record("CPU_MLIR/tabbed/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1)
        with_tab = good[:-1] + ', "error": "first\tsecond"}'
        self.results("results-2026-11-14.jsonl", '{"testMethod":"laneRowParity" KernelSpecLaneRowParityTest', with_tab,
                     record("CPU_MLIR/tabbed/FLOAT/HALF", "PASS", -1).replace(stamp(-1), "not a time"))
        result, _ = self.delta(current)
        self.assertEqual(result["results"]["malformed"], 2)
        self.assertEqual(result["reasons"]["failing"], {"CPU_MLIR": ["tabbed"]},
                         "a record with a raw control character in a string is still read")

    def test_timestamps_with_any_fraction(self):
        for text, microseconds in (("2026-11-14T05:08:37.801187028Z", 801187), ("2026-11-14T05:08:37.801187Z", 801187),
                                   ("2026-11-14T05:08:37.801Z", 801000), ("2026-11-14T05:08:37.8Z", 800000),
                                   ("2026-11-14T05:08:37Z", 0), ("2026-11-14T05:08:37", 0)):
            moment = delta.parse_timestamp(text)
            self.assertEqual((moment.hour, moment.second, moment.microsecond), (5, 37, microseconds), text)
        for bad in (None, "", "yesterday", "2026-13-40T00:00:00Z", 5):
            self.assertIsNone(delta.parse_timestamp(bad), repr(bad))

    # ---- the case regex and the rows ----

    def test_regex_is_exactly_the_pairs_and_escapes_row_names(self):
        rows = ["a.b+c", "scalar/Op", "x(y)", "plain"]
        current = self.report("current.txt", [cell("cpu_mlir", row) for row in rows] + [cell("openvino", "other")])
        result, _ = self.delta(current)
        pattern = re.compile(result["match"])
        for row in rows:
            self.assertTrue(pattern.search("CPU_MLIR/%s/FLOAT/CENTRAL_TYPED_ADMISSION" % row), row)
        self.assertTrue(pattern.search("OPENVINO/other/HALF/SUPPLY"))
        self.assertIsNone(pattern.search("CPU_MLIR/aXb+c/FLOAT/SUPPLY"), "the dot and the plus are literal")
        self.assertIsNone(pattern.search("CPU_MLIR/scalar_Op/FLOAT/SUPPLY"))
        self.assertIsNone(pattern.search("CPU_MLIR/xy/FLOAT/SUPPLY"), "the parentheses are literal")
        self.assertIsNone(pattern.search("CPU_MLIR/plainer/FLOAT/SUPPLY"), "the row name ends at the slash")
        self.assertIsNone(pattern.search("OPENVINO/plain/FLOAT/SUPPLY"), "a pair, not the lanes times the rows")
        self.assertIsNone(pattern.search("CPU_MLIR/other/FLOAT/SUPPLY"))
        self.assertIsNone(pattern.search("MLX/plain/FLOAT/SUPPLY"))
        self.assertEqual(result["rows_csv"], "a.b+c,other,plain,scalar/Op,x(y)")
        self.assertEqual(result["match"], "^(" + "|".join(
            "%s/%s" % (re.escape(lane), re.escape(row)) for lane, row in sorted(
                [("CPU_MLIR", row) for row in rows] + [("OPENVINO", "other")])) + ")/")

    def test_a_row_with_a_comma_cannot_be_passed_and_fails_loudly(self):
        current = self.report("current.txt", [cell("cpu_mlir", "a,b")])
        with self.assertRaises(delta.InputError):
            self.delta(current)

    def test_oversize_match_is_flagged(self):
        current = self.report("current.txt", [cell("cpu_mlir", "row%d" % i) for i in range(20)])
        with patch.object(delta, "MATCH_BYTE_BUDGET", 40):
            result, text = self.delta(current)
        self.assertTrue(result["match_oversize"])
        self.assertEqual(result["match_bytes"], len(result["match"].encode("utf-8")))
        self.assertIn("DELTA_MATCH_OVERSIZE=true", text)
        small, _ = self.delta(current)
        self.assertFalse(small["match_oversize"])

    def test_empty_delta(self):
        current = self.report("current.txt", [cell("cpu_mlir", "green"), cell("mlx", "green")])
        previous = self.report("previous.txt", [cell("cpu_mlir", "green"), cell("mlx", "green")], hours=-30)
        self.results("results-2026-11-14.jsonl",
                     record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("MLX/green/FLOAT/CENTRAL_TYPED_ADMISSION", "ABORT", -1))
        result, text = self.delta(current, previous)
        self.assertTrue(result["empty"])
        self.assertEqual((result["rows"], result["rows_csv"], result["match"], result["pairs"]), ([], "", "", []))
        self.assertEqual(result["counts"]["run"], 0)
        lines = text.splitlines()
        self.assertIn("DELTA_ROWS:", lines, "an empty DELTA_ROWS has no trailing space")
        self.assertIn("DELTA_EMPTY=true", lines)
        self.assertFalse([line for line in lines if line.startswith("DELTA_MATCH")],
                         "an empty test.cases.match selects every case, so none is printed")
        self.assertIn("## CPU_MLIR: admitted=1, skip (known green/abort, census unchanged)=1  -> run 0 rows", text)

    def test_lanes_option_restricts_the_pairs(self):
        current = self.report("current.txt", [cell("cpu_mlir", "a"), cell("openvino", "b")])
        result, _ = self.delta(current, lanes="OPENVINO, ")
        self.assertEqual(result["rows"], ["b"])
        self.assertEqual(list(result["lanes"]), ["OPENVINO"])

    # ---- lanes and engines ----

    def test_lane_map_matches_the_java_enum(self):
        source = (SAMEDIFF_TESTS / "LaneUnderTest.java").read_text(encoding="utf-8")
        engines = java_lane_engines(source)
        self.assertEqual(len(engines), 13, engines)
        self.assertEqual(engines, {lane: engine for engine, lane in delta.ENGINE_TO_LANE.items()},
                         "LaneUnderTest.coverageEngineName and rowparity_delta.ENGINE_TO_LANE disagree")
        parity = (SAMEDIFF_TESTS / "KernelSpecLaneRowParityTest.java").read_text(encoding="utf-8")
        self.assertEqual(tuple(sorted(re.findall(r'engines\.put\("([a-z_]+)"', parity))),
                         tuple(sorted(delta.CENSUS_ONLY_ENGINES)),
                         "KernelSpecLaneRowParityTest.CENSUS_ONLY_ENGINES and rowparity_delta disagree")

    def test_census_only_engines_are_labelled_as_the_java_case_is(self):
        # CoverageCell.label(): the LaneUnderTest constant when one carries the engine, else the engine.
        current = self.report("current.txt", [cell("metal", "dual"), cell("hexagon", "npu"),
                                              cell("stablehlo", "tpu_row"), cell("mystery", "odd")])
        self.results("results-2026-11-14.jsonl",
                     record("metal/dual/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("HEXAGON/npu/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("TPU/tpu_row/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        result, text = self.delta(current)
        self.assertEqual(result["reasons"]["untested"], {"mystery": ["odd"]})
        self.assertEqual(result["unknown_engines"], ["mystery"])
        self.assertEqual(sorted(result["lanes"]), ["HEXAGON", "TPU", "metal", "mystery"])
        self.assertIn("engines the catalog names that LaneUnderTest and the census-only list do not know: mystery",
                      text)
        self.assertEqual(delta.lane_of("onednn_graph"), "ONEDNN_GRAPH")
        self.assertEqual(delta.lane_of("levelzero"), "LEVEL_ZERO")
        self.assertEqual(delta.lane_of("metal"), "metal")

    def test_report_without_coverage_lines_is_refused(self):
        empty = self.report("empty.txt", ["COVERAGE_BUILD add add CANONICAL BINARY_ELEMENTWISE 2 1 READY"])
        with self.assertRaises(delta.InputError):
            delta.read_report(empty)

    # ---- inputs, outputs and the command line ----

    def test_results_directory_discovery(self):
        for name in ("results-2026-11-14.jsonl", "results-2026-11-12.jsonl", "results-2026-11-01.jsonl",
                     "results-2026-11-14.jsonl.bak", "notes.txt"):
            (self.results_dir / name).write_text("\n", encoding="utf-8")
        def names(files):
            return [Path(path).name for path in files]

        today = BASE.date()
        self.assertEqual(names(delta.result_files(str(self.results_dir), [], None, today)),
                         ["results-2026-11-01.jsonl", "results-2026-11-12.jsonl", "results-2026-11-14.jsonl"])
        self.assertEqual(names(delta.result_files(str(self.results_dir), [], 2, today)),
                         ["results-2026-11-12.jsonl", "results-2026-11-14.jsonl"])
        self.assertEqual(names(delta.result_files(str(self.results_dir), [], 0, today)), ["results-2026-11-14.jsonl"])
        explicit = self.dir / "named.jsonl"
        explicit.write_text("\n", encoding="utf-8")
        self.assertEqual(delta.result_files(None, [str(explicit)], 0, today), [str(explicit)])
        self.assertEqual(names(delta.result_files(str(self.results_dir), [str(self.results_dir / "results-2026-11-12.jsonl"),
                                                                           str(explicit)], 0, today)),
                         ["results-2026-11-14.jsonl", "results-2026-11-12.jsonl", "named.jsonl"])

    def test_results_come_from_the_directory_and_named_files(self):
        current = self.report("current.txt", [cell("cpu_mlir", "in_dir"), cell("cpu_mlir", "named"),
                                              cell("cpu_mlir", "nowhere")])
        self.results("results-2026-11-14.jsonl", record("CPU_MLIR/in_dir/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        named = self.dir / "named.jsonl"
        named.write_text(record("CPU_MLIR/named/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1) + "\n", encoding="utf-8")
        both, _ = self.delta(current, files=[named])
        self.assertEqual(both["rows"], ["nowhere"])
        named_only, _ = self.delta(current, files=[named], results_dir=False)
        self.assertEqual(named_only["rows"], ["in_dir", "nowhere"], "named files alone replace the default directory")
        no_batches = self.dir / "no-batches"
        no_batches.mkdir()
        with patch.object(delta, "DEFAULT_RESULTS_DIR", str(self.results_dir)), \
                patch.object(delta, "default_batch_store_root", return_value=str(no_batches)):
            default, text = self.delta(current, results_dir=False)
        self.assertEqual(default["rows"], ["named", "nowhere"])
        self.assertIn("from %s" % self.results_dir, text)
        with patch.object(delta, "DEFAULT_RESULTS_DIR", str(self.dir / "absent")), \
                patch.object(delta, "default_batch_store_root", return_value=str(no_batches)):
            absent, text = self.delta(current, results_dir=False)
        self.assertEqual(absent["rows"], ["in_dir", "named", "nowhere"])
        self.assertIn("no results directory", text)

    def test_default_results_include_every_batch_store(self):
        # workflow_common.sh gives each batch's test JVMs -Ddl4j.test.results.dir=$WORKFLOW_LOG_DIR/test-results,
        # so a batch's results exist only there: the default read must see them, a named source must not.
        current = self.report("current.txt", [cell("cpu_mlir", "in_home"), cell("cpu_mlir", "in_batch"),
                                              cell("cpu_mlir", "in_gate"), cell("cpu_mlir", "elsewhere"),
                                              cell("cpu_mlir", "nowhere")])
        self.results("results-2026-11-14.jsonl", record("CPU_MLIR/in_home/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        root = self.dir / "logroot"
        for name, row in (("dl4j-test-batch-x.AbCdEf", "in_batch"), ("dl4j-kernelspec-gate-y.GhIjKl", "in_gate"),
                          ("not-a-batch", "elsewhere")):
            store = root / name / "test-results"
            store.mkdir(parents=True)
            (store / "results-2026-11-14.jsonl").write_text(
                record("CPU_MLIR/%s/FLOAT/CENTRAL_TYPED_ADMISSION" % row, "PASS", -1) + "\n", encoding="utf-8")
        (root / "dl4j-no-store.MnOpQr").mkdir()
        with patch.object(delta, "DEFAULT_RESULTS_DIR", str(self.results_dir)), \
                patch.object(delta, "default_batch_store_root", return_value=str(root)):
            default, text = self.delta(current, results_dir=False)
        self.assertEqual(default["rows"], ["elsewhere", "nowhere"])
        self.assertEqual(default["results"]["batch_stores"], 2)
        self.assertIn("and 2 batch store(s) under %s" % root, text)
        with patch.object(delta, "DEFAULT_RESULTS_DIR", str(self.results_dir)):
            explicit_root, _ = self.delta(current, results_dir=False, batch_store_root=str(self.dir / "absent-root"))
        self.assertEqual(explicit_root["results"]["batch_stores"], 0, "an absent root holds no store")
        named, text = self.delta(current)
        self.assertEqual(named["rows"], ["elsewhere", "in_batch", "in_gate", "nowhere"],
                         "a named --results-dir is exactly what is read")
        self.assertNotIn("batch store", text)

    def test_since_days_limits_the_files_read(self):
        current = self.report("current.txt", [cell("cpu_mlir", "old"), cell("cpu_mlir", "new")])
        self.results("results-2026-11-01.jsonl", record("CPU_MLIR/old/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -300))
        self.results("results-2026-11-14.jsonl", record("CPU_MLIR/new/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        everything, _ = self.delta(current)
        self.assertEqual(everything["rows"], [])
        recent, _ = self.delta(current, since_days=3)
        self.assertEqual(recent["rows"], ["old"])
        self.assertEqual(recent["results"]["files"], 1)

    def test_json_output_matches_the_text(self):
        current = self.report("current.txt", [cell("cpu_mlir", "a"), cell("openvino", "b")])
        self.results("results-2026-11-14.jsonl", record("CPU_MLIR/a/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1))
        out_path = self.dir / "delta.json"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = delta.main(["--backend", "nd4j-native", "--current", str(current),
                                 "--results-dir", str(self.results_dir), "--json", str(out_path)])
        self.assertEqual(status, 0)
        written = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(written["rows"], ["a", "b"])
        self.assertEqual(written["rows_csv"], "a,b")
        self.assertEqual(written["match"], "^(CPU_MLIR/a|OPENVINO/b)/")
        self.assertIn("DELTA_MATCH: " + written["match"], stdout.getvalue())
        self.assertEqual(written["reasons"], {"failing": {"CPU_MLIR": ["a"]}, "changed": {},
                                              "untested": {"OPENVINO": ["b"]}})
        self.assertEqual(written["pairs"], [{"lane": "CPU_MLIR", "row": "a", "reasons": ["failing"]},
                                            {"lane": "OPENVINO", "row": "b", "reasons": ["untested"]}])
        self.assertEqual(written["lanes"]["OPENVINO"]["untested"], 1)
        self.assertEqual((written["backend"], written["previous"], written["empty"]), ("nd4j-native", None, False))
        self.assertEqual(sorted(os.listdir(self.dir)), ["current.txt", "delta.json", "results"],
                         "the JSON is written through a temporary file that is renamed")

    def test_command_line_errors_exit_two(self):
        current = self.report("current.txt", [cell("cpu_mlir", "a")])
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(delta.main(["--backend", "b", "--current", str(self.dir / "missing.txt")]), 2)
            self.assertEqual(delta.main(["--backend", "b", "--current", str(current),
                                         "--previous", str(self.dir / "missing.txt")]), 2)
            self.assertEqual(delta.main(["--backend", "b", "--current", str(current),
                                         "--results-dir", str(self.dir / "missing")]), 2)
            self.assertEqual(delta.main(["--backend", "b", "--current", str(current),
                                         str(self.dir / "missing.jsonl")]), 2)
            self.assertEqual(delta.main(["--backend", "b", "--current", str(current), "--results-dir",
                                         str(self.results_dir), "--json", str(self.dir / "no" / "such" / "out.json")]), 2)
            for argv in ([], ["--backend", "b"], ["--current", str(current)],
                         ["--backend", "b", "--current", str(current), "--run-window-hours", "0"],
                         ["--backend", "b", "--current", str(current), "--run-window-hours", "nan"],
                         ["--backend", "b", "--current", str(current), "--since-days", "-1"]):
                with self.assertRaises(SystemExit) as raised:
                    delta.main(argv)
                self.assertEqual(raised.exception.code, 2, argv)
        self.assertIn("rowparity_delta:", stderr.getvalue())


class WrapperHelpersTest(unittest.TestCase):
    """The helper block of run_test_batch.sh, executed alone: nothing here starts the wrapper itself."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rowparity-delta-wrapper-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        text = (HERE / "run_test_batch.sh").read_text(encoding="utf-8")
        begin = text.index("# delta helpers: begin")
        end = text.index("# delta helpers: end")
        self.block = text[begin:end]
        self.validation_block = text[text.index("# delta validation: begin"):text.index("# delta validation: end")]

    def validate(self, selectors, defines=(), delta=True, env=None):
        """Runs the option validation of the wrapper (the part before it takes the lane) on its own."""
        body = "\n".join([
            "DELTA=" + ("true" if delta else "false"),
            "SELECTORS=(%s)" % " ".join(shlex.quote(selector) for selector in selectors),
            "DEFINES=(%s)" % " ".join(shlex.quote(define) for define in defines),
            self.validation_block,
            "printf 'STAGES=%s RESULTS=%s STATE=%s\\n' \"$DELTA_STAGES\" \"$DELTA_RESULTS_DIR\" \"${DELTA_STATE_ROOT-}\""])
        return self.bash(body, env)

    def bash(self, body, env=None, args=()):
        script = "set -euo pipefail\nsource %s\n%s\n%s\n" % (shlex.quote(str(HERE / "workflow_common.sh")), self.block, body)
        environment = {key: value for key, value in os.environ.items() if not key.startswith("WORKFLOW_")}
        environment.update(env or {})
        return subprocess.run(["bash", "-c", script, "bash"] + list(args), env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, timeout=120)

    def test_selector_classification(self):
        expected = {
            "KernelSpecLaneRowParityTest": 0,
            "KernelSpecLaneRowParityTest#laneRowParity*": 0,
            "KernelSpecLaneRowParityTest#a+b": 0,
            "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelSpecLaneRowParityTest#laneRowParity*": 0,
            "KernelSpecCatalogConsistencyTest": 1,
            "KernelSpecLaneRowParityTestHelper": 1,
            "AKernelSpecLaneRowParityTest": 1,
            "DspConcurrentPlanSharingTest#testOutputBufferIsolation": 1,
            "KernelSpecLaneRowParityTest,KernelSpecCatalogConsistencyTest": 2,
            "KernelSpecCatalogConsistencyTest,KernelSpecLaneRowParityTest": 2,
            "KernelSpecLaneRowParityTest#a,KernelSpecCatalogConsistencyTest": 2,
            "KernelSpecLaneRowParityTest*": 2,
            "!KernelSpecLaneRowParityTest": 2,
            "%regex[.*KernelSpecLaneRowParityTest.*]": 2,
        }
        for selector, status in expected.items():
            result = self.bash('delta_selector_kind "$1"', args=[selector])
            self.assertEqual(result.returncode, status, "%s -> %s %s" % (selector, result.returncode, result.stderr))

    def test_state_directory_validation(self):
        home = self.dir / "home"
        home.mkdir()
        show = 'delta_state_root; printf "%s" "$DELTA_STATE_ROOT"'
        result = self.bash(show, {"WORKFLOW_DELTA_STATE_DIR": str(self.dir / "state")})
        self.assertEqual((result.returncode, result.stdout), (0, str(self.dir / "state")), result.stderr)
        deep = self.bash(show, {"WORKFLOW_DELTA_STATE_DIR": str(self.dir / "a" / "b" / "c")})
        self.assertEqual((deep.returncode, deep.stdout), (0, str(self.dir / "a" / "b" / "c")), deep.stderr)
        slashes = self.bash(show, {"WORKFLOW_DELTA_STATE_DIR": str(self.dir / "state") + "//"})
        self.assertEqual((slashes.returncode, slashes.stdout), (0, str(self.dir / "state")), slashes.stderr)
        default = self.bash(show, {"HOME": str(home)})
        self.assertEqual((default.returncode, default.stdout), (0, str(home / ".dl4j" / "rowparity-baseline")),
                         default.stderr)
        a_file = self.dir / "a_file"
        a_file.write_text("x", encoding="utf-8")
        for bad in ("relative/state", "", "/tmp/one\ntwo", str(a_file / "below")):
            result = self.bash(show, {"WORKFLOW_DELTA_STATE_DIR": bad})
            self.assertEqual(result.returncode, 2, repr(bad))
            self.assertIn("WORKFLOW_DELTA_STATE_DIR", result.stderr, repr(bad))
        no_home = {key: value for key, value in os.environ.items() if key != "HOME"}
        script = "set -euo pipefail\nsource %s\n%s\n%s\n" % (
            shlex.quote(str(HERE / "workflow_common.sh")), self.block, show)
        unset = subprocess.run(["env", "-u", "HOME", "-u", "WORKFLOW_DELTA_STATE_DIR", "bash", "-c", script],
                               env=no_home, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                               timeout=120)
        self.assertEqual(unset.returncode, 2)
        self.assertIn("HOME is unset", unset.stderr)

    def test_json_reader(self):
        path = self.dir / "delta.json"
        path.write_text(json.dumps({"empty": True, "full": False, "match": "^(A/b)/", "rows_csv": "b,c",
                                    "counts": {"changed": 3}}), encoding="utf-8")
        for key, expected in (("empty", "true"), ("full", "false"), ("match", "^(A/b)/"), ("rows_csv", "b,c"),
                              ("counts.changed", "3")):
            result = self.bash('delta_json "$1" "$2"', args=[str(path), key])
            self.assertEqual((result.returncode, result.stdout.strip()), (0, expected), result.stderr)
        self.assertNotEqual(self.bash('delta_json "$1" "$2"', args=[str(path), "absent"]).returncode, 0)

    def test_validation_counts_the_row_parity_selectors(self):
        state = str(self.dir / "state")
        result = self.validate([ROW_PARITY, CONSISTENCY, "org.example.KernelSpecLaneRowParityTest#laneRowParity*"],
                               defines=["-Dnd4j.coverage.dir=/cov", "-Ddl4j.test.results.dir=/abs/results"],
                               env={"WORKFLOW_DELTA_STATE_DIR": state})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "STAGES=2 RESULTS=/abs/results STATE=%s" % state)
        quoted = self.validate(["-Dtest=" + ROW_PARITY], env={"WORKFLOW_DELTA_STATE_DIR": state})
        self.assertEqual(quoted.stdout.strip(), "STAGES=1 RESULTS= STATE=%s" % state, quoted.stderr)

    def test_validation_refuses_what_a_delta_cannot_narrow(self):
        state = {"WORKFLOW_DELTA_STATE_DIR": str(self.dir / "state")}
        refused = (
            ([CONSISTENCY], (), "exactly KernelSpecLaneRowParityTest"),
            ([ROW_PARITY + "," + CONSISTENCY], (), "inside a list or pattern"),
            ([ROW_PARITY + "*"], (), "inside a list or pattern"),
            ([ROW_PARITY], ["-Dkernelspec.rowParity.rows=a"], "--delta owns -Dkernelspec.rowParity.rows"),
            ([ROW_PARITY], ["-Dtest.cases.match=^x"], "--delta owns -Dtest.cases.match"),
            ([ROW_PARITY], ["-Ddl4j.test.results.disabled=true"], "dl4j.test.results.disabled=true"),
            ([ROW_PARITY], ["-Ddl4j.test.results.disabled=TRUE"], "dl4j.test.results.disabled=true"),
            ([ROW_PARITY], ["-Ddl4j.test.results.dir=relative/dir"], "must be an absolute directory"),
        )
        for selectors, defines, message in refused:
            with self.subTest(selectors=selectors, defines=defines):
                result = self.validate(selectors, defines, env=state)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
        allowed = self.validate([ROW_PARITY], ["-Ddl4j.test.results.disabled=false"], env=state)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_validation_does_nothing_without_delta(self):
        result = self.validate([CONSISTENCY], ["-Dtest.cases.match=^x"], delta=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "STAGES=0 RESULTS= STATE=")


class WrapperDeltaStagesTest(unittest.TestCase):
    """delta_prepare, the correctness stage loop and delta_finish of run_test_batch.sh --delta. The gate log, the
    catalog report, the results and the baseline are real files and the delta tool is the real tool; only the
    gate, the Maven stage and the coverage ledger are stand-ins."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rowparity-delta-stages-")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.gate = self.dir / "gate"
        self.batch = self.dir / "batch"
        self.results_dir = self.dir / "results"
        self.state = self.dir / "state"
        for path in (self.gate, self.batch, self.results_dir):
            path.mkdir()
        self.baseline_path = self.state / "nd4j-native" / "catalog-report.txt"
        text = (HERE / "run_test_batch.sh").read_text(encoding="utf-8")
        self.helpers = text[text.index("# delta helpers: begin"):text.index("# delta helpers: end")]
        self.stages = text[text.index("# delta stages: begin"):text.index("# delta stages: end")]
        self.gate_log("workflow: gate started", "WORKFLOW_LOG_DIR=%s" % self.gate, "COMMAND_STATUS=0 TEE_STATUS=0")

    def gate_log(self, *lines):
        (self.batch / "00-gate.log").write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    def report(self, lines, hours=0.0):
        path = self.gate / "catalog-report.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        moment = calendar.timegm((BASE + datetime.timedelta(hours=hours)).timetuple())
        os.utime(path, (moment, moment))
        return path

    def baseline(self, lines):
        self.baseline_path.parent.mkdir(parents=True)
        self.baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def results(self, *records):
        (self.results_dir / "results-2026-11-14.jsonl").write_text("".join(r + "\n" for r in records), encoding="utf-8")

    def summary(self):
        """The first four columns (stage, status, selector, log) of the rows of stages.tsv after its header."""
        text = (self.batch / "stages.tsv").read_text(encoding="utf-8")
        return [line.split("\t")[:4] for line in text.splitlines()[1:]]

    def backend_column(self):
        """The backend column of the rows of stages.tsv after its header, as one-element lists."""
        text = (self.batch / "stages.tsv").read_text(encoding="utf-8")
        return [line.split("\t")[4:] for line in text.splitlines()[1:]]

    def run_stages(self, selectors, expected="", defines=(), continue_on_failure=False, fail_selector="",
                   recorder_status=0, stage_results=(), results_dir=None, home=None, fail_status=1, gate_writes=False):
        """Runs the stages block once. results_dir None is the prepared directory, "" leaves the tool's default.
        gate_writes: the gate stand-in leaves the shared report it is handed."""
        records = self.dir / "stage-results.jsonl"
        records.write_text("".join(line + "\n" for line in stage_results), encoding="utf-8")
        environment = {key: value for key, value in os.environ.items() if not key.startswith("WORKFLOW_")}
        # The tool's default read includes every batch store below the log root; an empty root keeps the
        # host's real batch stores out of these stage runs.
        log_root = self.dir / "logroot"
        log_root.mkdir(exist_ok=True)
        environment["WORKFLOW_LOG_ROOT"] = str(log_root)
        environment.update({
            "T_BATCH": str(self.batch), "T_STATE": str(self.state),
            "T_RESULTS": str(self.results_dir) if results_dir is None else str(results_dir),
            "STUB_RECORDS": str(records) if stage_results else "",
            "STUB_RECORD_SELECTOR": ROW_PARITY,
            "STUB_RESULTS_FILE": str(self.results_dir / "results-2026-11-14.jsonl"),
            "STUB_FAIL_SELECTOR": fail_selector, "STUB_FAIL_STATUS": str(fail_status),
            "STUB_RECORDER_STATUS": str(recorder_status), "STUB_GATE_WRITES": "1" if gate_writes else ""})
        if home is not None:
            environment["HOME"] = str(home)
        script = "\n".join([
            "set -euo pipefail",
            "source " + shlex.quote(str(HERE / "workflow_common.sh")),
            self.helpers,
            STAGE_STUBS,
            "WORKFLOW_BACKEND=nd4j-native",
            "BATCH_LOG_DIR=$T_BATCH",
            'SUMMARY="$BATCH_LOG_DIR/stages.tsv"',
            "printf 'stage\\tstatus\\tselector\\tlog\\tbackend\\n' > \"$SUMMARY\"",
            "DELTA=true",
            "DELTA_RESULTS_DIR=$T_RESULTS",
            "DELTA_STATE_ROOT=$T_STATE",
            "DELTA_STAGES=%d" % sum(1 for selector in selectors if selector == ROW_PARITY),
            "DELTA_STAGES_RUN=0",
            "DELTA_STAGES_SKIPPED=0",
            "SELECTORS=(%s)" % " ".join(shlex.quote(selector) for selector in selectors),
            "DEFINES=(%s)" % " ".join(shlex.quote(define) for define in defines),
            # --delta implies --gate; the defines are the user's.
            "GATE=true",
            # Declared before run_gate's definition, outside the extracted block (run_test_batch.sh).
            "GATE_SHARED_DEFINES=()",
            "USER_DEFINE_COUNT=%d" % len(defines),
            "EXPECTED=" + shlex.quote(expected),
            "CONTINUE=" + ("true" if continue_on_failure else "false"),
            self.stages,
            "printf 'AFTER FAILED=%s STAGE=%s\\n' \"$FAILED\" \"$STAGE\"",
        ])
        return subprocess.run(["bash", "-c", script, "bash"], env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, timeout=120)

    def test_first_run_narrows_only_the_row_parity_stage_and_seeds_the_baseline(self):
        report = self.report([cell("cpu_mlir", "green"), cell("cpu_mlir", "broken"), cell("openvino", "fresh")])
        self.results(record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("CPU_MLIR/broken/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", -1))
        outcome = self.run_stages(
            [ROW_PARITY, CONSISTENCY], expected="7", defines=["-Dnd4j.coverage.dir=/cov"],
            stage_results=[record("CPU_MLIR/broken/FLOAT/CENTRAL_TYPED_ADMISSION", "FAIL", 1),
                           record("OPENVINO/fresh/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", 1)])
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        for expected_line in ("DELTA_REPORT=%s" % report, "DELTA_BASELINE=none", "DELTA_PAIRS=2",
                              "DELTA_RESULT=%s" % (self.batch / "delta.json"),
                              "DELTA_STAGE=1 SELECTOR=KernelSpecLaneRowParityTest PAIRS=2",
                              "DELTA_BASELINE_PROMOTED=%s" % self.baseline_path, "AFTER FAILED=0 STAGE=2"):
            self.assertIn(expected_line, lines)
        self.assertNotIn("DELTA_EMPTY=true", lines)
        calls = stage_calls(outcome.stdout)
        self.assertEqual([call["line"] for call in calls], [
            "STAGE selector=KernelSpecLaneRowParityTest expected=[]",
            "STAGE selector=KernelSpecCatalogConsistencyTest expected=[7]"],
            "the narrowed stage drops the expected count, the other selector keeps it")
        self.assertEqual(calls[0]["defines"], ["-Dnd4j.coverage.dir=/cov", "-Dkernelspec.rowParity.rows=broken,fresh",
                                               "-Dtest.cases.match=^(CPU_MLIR/broken|OPENVINO/fresh)/"])
        self.assertEqual(calls[1]["defines"], ["-Dnd4j.coverage.dir=/cov"])
        self.assertEqual(self.baseline_path.read_text(encoding="utf-8"), report.read_text(encoding="utf-8"),
                         "a pair that still fails does not block the promotion")
        self.assertEqual(self.summary(), [
            ["delta", "0", "row-parity-delta", str(self.batch / "00-delta.log")],
            ["1", "0", ROW_PARITY, str(self.batch / "01-correctness.log")],
            ["2", "0", CONSISTENCY, str(self.batch / "02-correctness.log")]])
        self.assertTrue((self.batch / "delta.json").is_file())
        self.assertTrue((self.batch / "delta-after.json").is_file())

    def test_every_stage_row_carries_the_backend_column(self):
        self.report([cell("cpu_mlir", "green"), cell("openvino", "fresh")])
        self.results(record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        outcome = self.run_stages([ROW_PARITY])
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        header = (self.batch / "stages.tsv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header.split("\t"), ["stage", "status", "selector", "log", "backend"])
        # The stage stand-in verifies no backend, so the column keeps the "-" the stage loop resets it to.
        self.assertEqual(self.backend_column(), [["-"], ["-"]])
        source = (HERE / "run_test_batch.sh").read_text(encoding="utf-8")
        self.assertIn("printf 'stage\\tstatus\\tselector\\tlog\\tbackend\\n' > \"$SUMMARY\"", source)

    def test_empty_delta_skips_the_row_parity_stage_and_still_runs_the_other_selectors(self):
        cells = [cell("cpu_mlir", "green"), cell("mlx", "green")]
        self.report(cells)
        self.baseline(cells)
        self.results(record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1),
                     record("MLX/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        outcome = self.run_stages([ROW_PARITY, CONSISTENCY], expected="7")
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        for expected_line in ("DELTA_BASELINE=%s" % self.baseline_path, "DELTA_PAIRS=0", "DELTA_EMPTY=true",
                              "DELTA_STAGE_SKIPPED=1 SELECTOR=KernelSpecLaneRowParityTest",
                              "DELTA_BASELINE_PROMOTED=%s" % self.baseline_path):
            self.assertIn(expected_line, lines)
        calls = stage_calls(outcome.stdout)
        self.assertEqual([call["line"] for call in calls], ["STAGE selector=KernelSpecCatalogConsistencyTest expected=[7]"])
        self.assertEqual(calls[0]["defines"], [])
        self.assertEqual(self.summary(), [
            ["delta", "0", "row-parity-delta", str(self.batch / "00-delta.log")],
            ["1", "skipped-delta", ROW_PARITY, "-"],
            ["2", "0", CONSISTENCY, str(self.batch / "02-correctness.log")]])

    def test_baseline_is_kept_while_a_pair_is_still_untested(self):
        self.report([cell("cpu_mlir", "green"), cell("openvino", "fresh")])
        self.results(record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        outcome = self.run_stages([ROW_PARITY])
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        self.assertIn("DELTA_PAIRS=1", lines)
        self.assertIn("DELTA_BASELINE_KEPT=%s REMAINING_CHANGED=0 REMAINING_UNTESTED=1" % self.baseline_path, lines)
        self.assertFalse(self.baseline_path.exists(), "the stage left 'fresh' without a result")
        self.assertFalse([line for line in lines if line.startswith("DELTA_BASELINE_PROMOTED")])

    def test_baseline_is_kept_while_a_pair_is_still_changed_and_promoted_once_it_ran(self):
        old = [cell("cpu_mlir", "moved", verdict="SUPPLY")]
        report = self.report([cell("cpu_mlir", "moved")])
        self.baseline(old)
        self.results(record("CPU_MLIR/moved/FLOAT/SUPPLY", "PASS", -5))
        outcome = self.run_stages([ROW_PARITY])
        lines = outcome.stdout.splitlines()
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertIn("DELTA_PAIRS=1", lines)
        self.assertIn("DELTA_BASELINE_KEPT=%s REMAINING_CHANGED=1 REMAINING_UNTESTED=0" % self.baseline_path, lines)
        self.assertEqual(self.baseline_path.read_text(encoding="utf-8"), "\n".join(old) + "\n")
        ran = self.run_stages([ROW_PARITY], stage_results=[record("CPU_MLIR/moved/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", 1)])
        self.assertIn("DELTA_BASELINE_PROMOTED=%s" % self.baseline_path, ran.stdout.splitlines())
        self.assertEqual(self.baseline_path.read_text(encoding="utf-8"), report.read_text(encoding="utf-8"))

    def test_a_delta_batch_with_no_define_has_the_gate_write_the_shared_report_its_consumer_stage_reads(self):
        self.report([cell("cpu_mlir", "green"), cell("openvino", "fresh")])
        self.results(record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1))
        shared = self.batch / "shared-catalog-report.txt"
        shared_define = "-Dnd4j.kernelspec.sharedReportFile=%s" % shared
        outcome = self.run_stages([ROW_PARITY, CONSISTENCY], gate_writes=True)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        self.assertIn("GATE_DEFINE nd4j.kernelspec.sharedReportFile=%s" % shared, lines)
        # The consistency stage is the batch's one consumer class; the row-parity stage is a delta stage.
        self.assertIn("GATE_DEFINE nd4j.kernelspec.sharedReportSections=full,reference", lines)
        self.assertIn("SHARED_CATALOG_REPORT=%s CONSUMER_CLASSES=1 SECTIONS=full,reference WRITER=gate" % shared, lines)
        self.assertIn(["shared-report", "0", "gate:" + CONSISTENCY, str(self.batch / "00-gate.log")], self.summary())
        calls = {call["line"].split()[1]: call["defines"] for call in stage_calls(outcome.stdout)}
        self.assertIn(shared_define, calls["selector=" + CONSISTENCY])
        self.assertNotIn(shared_define, calls["selector=" + ROW_PARITY])
        self.assertNotIn("selector=SharedCatalogReportWriterTest", calls)
        # A user define: the gate gets none, so no gate file; one consumer class runs no writer stage either.
        shared.unlink()
        defined = self.run_stages([ROW_PARITY, CONSISTENCY], defines=["-Dnd4j.coverage.dir=/cov"], gate_writes=True)
        self.assertEqual(defined.returncode, 0, defined.stderr)
        self.assertFalse([line for line in defined.stdout.splitlines() if line.startswith("GATE_DEFINE ")], defined.stdout)
        self.assertFalse(shared.exists())
        for call in stage_calls(defined.stdout):
            self.assertNotIn(shared_define, call["defines"])

    def test_baseline_is_kept_when_the_row_parity_stage_never_started(self):
        self.report([cell("openvino", "fresh")])
        outcome = self.run_stages([CONSISTENCY, ROW_PARITY], fail_selector=CONSISTENCY)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        self.assertIn("AFTER FAILED=1 STAGE=1", lines)
        self.assertIn("DELTA_BASELINE_KEPT=%s REASON=row-parity-stage-not-run" % self.baseline_path, lines)
        self.assertEqual([call["line"] for call in stage_calls(outcome.stdout)],
                         ["STAGE selector=KernelSpecCatalogConsistencyTest expected=[]"])
        self.assertFalse(self.baseline_path.exists())
        self.assertEqual(self.summary()[-1], ["1", "1", CONSISTENCY, str(self.batch / "01-correctness.log")])

    def test_continue_on_failure_still_runs_the_row_parity_stage_and_finishes_the_baseline(self):
        self.report([cell("openvino", "fresh")])
        outcome = self.run_stages([CONSISTENCY, ROW_PARITY], fail_selector=CONSISTENCY, continue_on_failure=True,
                                  stage_results=[record("OPENVINO/fresh/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", 1)])
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        lines = outcome.stdout.splitlines()
        self.assertIn("AFTER FAILED=1 STAGE=2", lines)
        self.assertIn("DELTA_BASELINE_PROMOTED=%s" % self.baseline_path, lines)

    def test_a_recorder_failure_exits_three_before_any_baseline_is_written(self):
        self.report([cell("openvino", "fresh")])
        outcome = self.run_stages([ROW_PARITY], recorder_status=3,
                                  stage_results=[record("OPENVINO/fresh/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", 1)])
        self.assertEqual(outcome.returncode, 3, outcome.stderr)
        self.assertIn("BATCH_FAILED=recorder STAGE_STATUS=0", outcome.stderr)
        self.assertFalse(self.baseline_path.exists())
        self.assertEqual(self.summary()[-1], ["1", "3", ROW_PARITY, str(self.batch / "01-correctness.log")])

    def test_a_stage_terminated_from_outside_is_not_recorded_and_stops_the_batch(self):
        # SIGTERM (143) is an operator or harness stopping the run, not a test outcome: the ledger
        # must not file the class as failing, and no later stage runs, even under continue-on-failure.
        self.report([cell("openvino", "fresh")])
        outcome = self.run_stages([CONSISTENCY, ROW_PARITY], continue_on_failure=True,
                                  fail_selector=CONSISTENCY, fail_status=143)
        self.assertEqual(outcome.returncode, 143, outcome.stderr)
        self.assertNotIn("RECORDED", outcome.stdout)
        self.assertIn("BATCH_INTERRUPTED=true STAGE=1", outcome.stderr)
        self.assertEqual([call["line"].split()[1] for call in stage_calls(outcome.stdout)],
                         ["selector=" + CONSISTENCY])
        self.assertEqual(self.summary()[-1], ["1", "interrupted", CONSISTENCY, str(self.batch / "01-correctness.log")])
        self.assertFalse(self.baseline_path.exists())

    def test_a_sigkilled_stage_is_a_recorded_failure(self):
        # 137 (SIGKILL, the memcg OOM killer included) is a crash the run caused: recorded, batch continues.
        self.report([cell("openvino", "fresh")])
        outcome = self.run_stages([CONSISTENCY], continue_on_failure=True, fail_selector=CONSISTENCY, fail_status=137)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertIn("RECORDED %s" % (self.batch / "01-correctness.log"), outcome.stdout.splitlines())
        self.assertIn("AFTER FAILED=1 STAGE=1", outcome.stdout.splitlines())
        self.assertEqual(self.summary()[-1], ["1", "137", CONSISTENCY, str(self.batch / "01-correctness.log")])

    def test_a_missing_gate_report_stops_the_batch_with_exit_four(self):
        for lines in (("workflow: no log directory named",),
                      ("WORKFLOW_LOG_DIR=%s" % (self.dir / "absent"),),
                      ("WORKFLOW_LOG_DIR=%s" % self.gate,)):
            with self.subTest(gate_log=lines):
                self.gate_log(*lines)
                outcome = self.run_stages([ROW_PARITY])
                self.assertEqual(outcome.returncode, 4, outcome.stderr)
                self.assertIn("workflow: no catalog report", outcome.stderr)
                self.assertIn("BATCH_FAILED=delta SUMMARY=%s" % (self.batch / "stages.tsv"), outcome.stderr)
                self.assertEqual(self.summary(), [["delta", "1", "row-parity-delta", "-"]])
                self.assertEqual(stage_calls(outcome.stdout), [])

    def test_a_tool_failure_stops_the_batch_with_exit_four_and_the_tool_status(self):
        (self.gate / "catalog-report.txt").write_text("this is not a catalog report\n", encoding="utf-8")
        outcome = self.run_stages([ROW_PARITY])
        self.assertEqual(outcome.returncode, 4, outcome.stderr)
        self.assertIn("rowparity_delta.py failed with status 2", outcome.stderr)
        self.assertEqual(self.summary(), [["delta", "2", "row-parity-delta", str(self.batch / "00-delta.log")]])
        self.assertEqual(stage_calls(outcome.stdout), [])
        self.assertIn("not a catalog report", (self.batch / "00-delta.log").read_text(encoding="utf-8"))

    def test_a_match_regex_over_the_argument_limit_stops_the_batch_before_any_stage(self):
        self.report([cell("cpu_mlir", "row%05d" % index) for index in range(6000)])
        outcome = self.run_stages([ROW_PARITY])
        self.assertEqual(outcome.returncode, 4, outcome.stderr)
        self.assertIn("the delta selects 6000 pairs", outcome.stderr)
        self.assertIn("more than one command-line argument carries", outcome.stderr)
        self.assertEqual(self.summary(), [["delta", "1", "row-parity-delta", str(self.batch / "00-delta.log")]],
                         "a failed delta is one row, not a success row followed by a failure row")
        self.assertEqual(stage_calls(outcome.stdout), [])

    def test_results_default_to_the_home_store_and_a_named_directory_is_created(self):
        home = self.dir / "home"
        store = home / ".dl4j" / "test-results"
        store.mkdir(parents=True)
        (store / "results-2026-11-14.jsonl").write_text(
            record("CPU_MLIR/green/FLOAT/CENTRAL_TYPED_ADMISSION", "PASS", -1) + "\n", encoding="utf-8")
        self.report([cell("cpu_mlir", "green"), cell("cpu_mlir", "fresh")])
        outcome = self.run_stages([ROW_PARITY], results_dir="", home=home)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(stage_calls(outcome.stdout)[0]["defines"][0], "-Dkernelspec.rowParity.rows=fresh")
        created = self.dir / "new" / "results"
        outcome = self.run_stages([ROW_PARITY], results_dir=created)
        self.assertTrue(created.is_dir())
        self.assertIn("DELTA_PAIRS=2", outcome.stdout.splitlines(), "an empty directory holds no result")


if __name__ == "__main__":
    unittest.main(verbosity=2)

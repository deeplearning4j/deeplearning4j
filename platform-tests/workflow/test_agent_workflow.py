#!/usr/bin/env python3
"""Isolated tooling regressions: no Maven/native builds, GPUs or installed jars.
Run from platform-tests: python3 workflow/test_agent_workflow.py -Dbackend.artifactId=nd4j-native
No compiler runs: wrappers use fake Maven and overlay staging runs on temporary libnd4j trees.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools/agent-workflow"
sys.path.insert(0, str(TOOLS))
import class_tags
import coverage_summary
import overlay_staging

spec = importlib.util.spec_from_file_location("test_patch_template", TOOLS / "templates/test_patch_template.py")
patch_template = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch_template)


class WorkflowFixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="workflow fixtures ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def source(self, name="src/a.cpp", text="int fixture() { return 1; }\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def call(self, fn, args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            rc = fn(args)
        return rc, output.getvalue()

    def test_coverage_rejects_empty_conflicts_and_missing_lanes(self):
        log = self.source("coverage.log", "not a coverage report\n")
        self.assertNotEqual(0, self.call(coverage_summary.main, [str(log)])[0])
        log.write_text("COVERAGE cpu add F32 EMIT\nCOVERAGE cpu add F64 DECLINE TYPE nope\n")
        rc, output = self.call(coverage_summary.main, [str(log)])
        self.assertEqual(0, rc, output)
        self.assertIn("row/dtype cells", output)
        self.assertNotEqual(0, self.call(coverage_summary.main, [str(log), "--expect-lane", "vulkan"])[0])
        log.write_text(log.read_text() + "COVERAGE cpu add F32 DECLINE TYPE nope\n")
        self.assertNotEqual(0, self.call(coverage_summary.main, [str(log)])[0])

    def test_coverage_counts_device_build_unverified_separately_from_admit(self):
        # Real producer line: DEVICE_BUILD_UNVERIFIED keeps its own bucket, never folded
        # into ADMIT or DECLINE, and never drops cells from the per-lane denominator.
        log = self.source(
            "coverage-unverified.log",
            "COVERAGE cpu add F32 EMIT\n"
            "COVERAGE cpu add F64 DECLINE TYPE nope\n"
            "COVERAGE cpu listdiff F32 DEVICE_BUILD_UNVERIFIED DEVICE_BUILD_UNVERIFIED:listdiff "
            "PROBE_INVALID:SAMPLE listdiff: every output of the sample instance is empty, which proves no emission\n")
        rc, output = self.call(coverage_summary.main, [str(log)])
        self.assertEqual(0, rc, output)
        self.assertIn("UNVERIFIED", output)
        self.assertIn("DEVICE_BUILD_UNVERIFIED:listdiff(1)", output)
        rc, js = self.call(coverage_summary.main, [str(log), "--json"])
        self.assertEqual(0, rc, js)
        payload = json.loads(js)
        lane = next(l for l in payload["lanes"] if l["lane"] == "cpu")
        self.assertEqual(0, lane["admit"])
        self.assertEqual(1, lane["emit"])
        self.assertEqual(1, lane["decline"])
        self.assertEqual(1, lane["unverified"])
        self.assertEqual(3, lane["total"])
        self.assertEqual(lane["total"], sum(lane[state] for state in
                         ("admit", "emit", "supply", "natdef", "unverified", "decline")))
        # The canonical grammar is shared: the ledger parser accepts the same line
        # through the same VERDICT_RE object (no per-consumer copies).
        import coverage_ledger
        self.assertIs(coverage_summary.VERDICT_RE, coverage_ledger.VERDICT_RE)

    def patch_file(self, name="A.java", text="alpha beta\n"):
        return self.source("platform-tests/src/test/java/" + name, text)

    def test_patch_preflights_all_files_and_rejects_escape_and_duplicates(self):
        target = self.patch_file()
        cases = [ [("A.java", "alpha", "ALPHA", "ok"), ("missing.java", "x", "y", "missing")],
                  [("../../../../outside", "x", "y", "escape")],
                  [("A.java", "a", "new", "duplicate")],
                  [("A.java", "alpha", "intermediate", "first"),
                   ("A.java", "intermediate", "final", "dependent")] ]
        for patches in cases:
            with self.subTest(patches=patches), patch.object(patch_template, "PATCHES", patches):
                self.assertEqual(1, patch_template.apply_patches(repo_root=self.root))
                self.assertEqual("alpha beta\n", target.read_text())

    def test_shrinking_patch_is_applied_not_mistaken_for_completed(self):
        target = self.patch_file(text="alpha beta")
        with patch.object(patch_template, "PATCHES", [("A.java", "alpha beta", "alpha", "shrink")]):
            self.assertEqual(0, patch_template.apply_patches(False, self.root))
            self.assertEqual("alpha", target.read_text())
            self.assertEqual(0, patch_template.apply_patches(False, self.root))

    def test_patch_same_file_dry_run_and_idempotence_with_anchor_in_replacement(self):
        target = self.patch_file()
        edits = [("A.java", "alpha", "alpha extended", "extend"), ("A.java", "beta", "BETA", "rename")]
        with patch.object(patch_template, "PATCHES", edits):
            self.assertEqual(0, patch_template.apply_patches(True, self.root))
            self.assertEqual("alpha beta\n", target.read_text())
            self.assertEqual(0, patch_template.apply_patches(False, self.root))
            self.assertEqual(0, patch_template.apply_patches(False, self.root))
            self.assertEqual("alpha extended BETA\n", target.read_text())
            with self.assertRaises(SystemExit) as result:
                patch_template.main(["--help", "--apply"])
            self.assertEqual(0, result.exception.code)


class OverlayStagingFixtures(unittest.TestCase):
    """Overlay staging only stages, diffs and applies; checking is the kompile `lsp action=check` tool."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="overlay fixtures ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.include = self.root / "libnd4j/include"
        self.overlay = self.root / "overlay"
        self.overlay.mkdir()

    def tree(self, rel, text="int a;\n"):
        path = self.include / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def database(self, backend, entries):
        path = self.root / "libnd4j/blasbuild" / backend / "compile_commands.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries))
        return path

    def run_overlay(self, *argv):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            rc = overlay_staging.main(["--repo-root", str(self.root), *argv])
        return rc, output.getvalue()

    def test_seed_diff_and_apply_round_trip(self):
        tree_file = self.tree("graph/a.cpp")
        rc, output = self.run_overlay("seed", str(self.overlay), "graph/a.cpp")
        self.assertEqual(0, rc, output)
        self.assertIn("SEEDED   graph/a.cpp", output)
        self.assertEqual("int a;\n", (self.overlay / "graph/a.cpp").read_text())
        (self.overlay / "graph/a.cpp").write_text("int a = 1;\n")
        rc, output = self.run_overlay("diff", str(self.overlay))
        self.assertEqual(0, rc, output)
        self.assertIn("### graph/a.cpp  (+1 -1)", output)
        self.assertIn("+int a = 1;", output)
        rc, output = self.run_overlay("apply", str(self.overlay), "--check")
        self.assertEqual(0, rc, output)
        self.assertIn("READY        graph/a.cpp", output)
        self.assertEqual("int a;\n", tree_file.read_text())
        rc, output = self.run_overlay("apply", str(self.overlay))
        self.assertEqual(0, rc, output)
        self.assertEqual("int a = 1;\n", tree_file.read_text())
        # Applying never checks; it names the lsp check to run on the tree bytes before SAVED is posted.
        self.assertIn("lsp action=check file_paths=[libnd4j/include/graph/a.cpp]", output)
        self.assertEqual("SAVED", output.splitlines()[-1])

    def test_apply_refuses_drift_until_it_is_adopted(self):
        tree_file = self.tree("graph/a.cpp")
        self.run_overlay("seed", str(self.overlay), "graph/a.cpp")
        (self.overlay / "graph/a.cpp").write_text("int staged;\n")
        tree_file.write_text("int drifted;\n")
        rc, output = self.run_overlay("apply", str(self.overlay))
        self.assertEqual(1, rc, output)
        self.assertIn("DRIFT        graph/a.cpp", output)
        self.assertIn("REFUSED", output)
        self.assertEqual("int drifted;\n", tree_file.read_text())
        rc, output = self.run_overlay("apply", str(self.overlay), "--adopt", "graph/a.cpp")
        self.assertEqual(0, rc, output)
        self.assertEqual("int drifted;\n", tree_file.read_text())
        rc, output = self.run_overlay("apply", str(self.overlay))
        self.assertEqual(0, rc, output)
        self.assertEqual("int staged;\n", tree_file.read_text())

    def test_new_files_are_ready_until_the_tree_path_appears(self):
        rc, output = self.run_overlay("seed", str(self.overlay), "graph/new.cpp")
        self.assertEqual(1, rc, output)
        self.assertIn("pass --new", output)
        rc, output = self.run_overlay("seed", str(self.overlay), "--new", "graph/new.cpp")
        self.assertEqual(0, rc, output)
        (self.overlay / "graph").mkdir()
        (self.overlay / "graph/new.cpp").write_text("int fresh;\n")
        rc, output = self.run_overlay("apply", str(self.overlay), "--check")
        self.assertIn("NEW_READY    graph/new.cpp", output)
        self.tree("graph/new.cpp", "int raced;\n")
        rc, output = self.run_overlay("apply", str(self.overlay))
        self.assertEqual(1, rc, output)
        self.assertIn("NEW_CONFLICT graph/new.cpp", output)
        self.assertEqual("int raced;\n", (self.include / "graph/new.cpp").read_text())
        rc, output = self.run_overlay("seed", str(self.overlay), "/abs/path.cpp")
        self.assertEqual(1, rc, output)

    def test_which_backends_reads_each_entry_as_directory_and_file(self):
        self.tree("graph/a.cpp")
        b = self.tree("graph/b.cpp")
        self.database("cpu", [
            {"directory": str(self.include / "graph"), "file": "a.cpp", "arguments": ["c++", "-c", "a.cpp"]},
            {"directory": str(self.root), "file": str(b), "arguments": ["c++", "-c", str(b)]}])
        self.database("vulkan/linux-x86_64", [
            {"directory": str(self.root), "file": "libnd4j/include/graph/b.cpp", "arguments": ["c++", "-c"]}])
        self.database("broken", [])
        rc, output = self.run_overlay("which-backends", "graph/a.cpp", "graph/b.cpp")
        self.assertEqual(0, rc, output)
        rows = {line.split()[1]: line for line in output.splitlines()}
        self.assertIn("entries=2", rows["cpu"])
        self.assertIn("compiles=graph/a.cpp,graph/b.cpp", rows["cpu"])
        self.assertIn("entries=1", rows["vulkan/linux-x86_64"])
        self.assertIn("compiles=graph/b.cpp", rows["vulkan/linux-x86_64"])
        self.assertTrue(rows["broken"].startswith("UNREADABLE"), output)
        rc, output = self.run_overlay("which-backends", "graph/never.cpp")
        self.assertIn("compiles=-", {line.split()[1]: line for line in output.splitlines()}["cpu"])

    def test_resolve_backend_reaches_nested_and_trailing_ids_and_rejects_ambiguity(self):
        libnd4j = self.root / "libnd4j"
        entries = [{"directory": str(self.root), "file": "a.cpp", "arguments": ["c++", "-c", "a.cpp"]}]
        cpu = self.database("cpu", entries)
        vulkan = self.database("vulkan/linux-x86_64", entries)
        self.database("tpu/first", entries)
        self.database("tpu/second", entries)
        self.assertEqual(cpu.resolve(), overlay_staging.find_compile_db(cpu))
        self.assertEqual(cpu.resolve(), overlay_staging.resolve_backend(libnd4j, "cpu").resolve())
        self.assertEqual(vulkan.resolve(), overlay_staging.resolve_backend(libnd4j, "vulkan").resolve())
        self.assertEqual(vulkan.resolve(), overlay_staging.resolve_backend(libnd4j, "linux-x86_64").resolve())
        for backend in ("tpu", "missing"):
            with self.subTest(backend=backend), self.assertRaises(overlay_staging.OverlayError):
                overlay_staging.resolve_backend(libnd4j, backend)

    def test_check_dependents_and_recheck_are_not_overlay_commands(self):
        for argv in (["check", str(self.overlay), "cpu", "a.cpp"], ["dependents", "cpu=a.h"],
                     ["apply", str(self.overlay), "--recheck"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as raised:
                self.run_overlay(*argv)
            self.assertEqual(2, raised.exception.code)


FAKE_MAVEN = '''#!{python}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["FAKE_MAVEN_CALLS"], "a") as out:
    out.write(json.dumps({{"args": args, "cwd": os.getcwd(), "cache": os.environ.get("DL4J_COMPILER_CACHE"), "cmake": os.environ.get("CMAKE_ARGUMENTS"), "required": os.environ.get("SD_REQUIRE_COMPILER_CACHE")}}) + "\\n")
selector = next((a.split("=", 1)[1] for a in args if a.startswith("-Dtest=")), "")
if "surefire:test" not in args:
    print("fake compile/install success")
    sys.exit(int(os.environ.get("FAKE_BUILD_EXIT", "0")))
gate = selector.startswith("KernelSpecCatalogConsistencyTest#")
# The gate's JVM writes the batch's shared report when run_test_batch.sh hands it one (default), or leaves none.
shared_target = next((a.split("=", 1)[1] for a in args if a.startswith("-Dnd4j.kernelspec.sharedReportFile=")), None)
if gate and shared_target and os.environ.get("FAKE_GATE_SHARED", "write") == "write":
    Path(shared_target).write_text("# dl4j-shared-catalog-report\\n")
if gate:
    selector = os.environ.get("FAKE_GATE", "Pass")
if selector == "NoSummary":
    print("no summary")
    sys.exit(0)
n = 0 if selector == "Zero" else (int(os.environ.get("FAKE_GATE_TESTS", "3")) if gate else 1)
# run_test_batch.sh's shared-report writer stage: write the file it names (default), fail, or pass without writing.
writer = os.environ.get("FAKE_SHARED_REPORT", "write") if selector == "SharedCatalogReportWriterTest" else None
if writer == "write":
    target = next(a.split("=", 1)[1] for a in args if a.startswith("-Dnd4j.kernelspec.sharedReportFile="))
    Path(target).write_text("# dl4j-shared-catalog-report 3\\n")
f = 1 if selector == "Fail" or writer == "fail" else 0
s = 1 if selector == "Skip" else 0
backend = next((a.split("=", 1)[1] for a in args if a.startswith("-Dbackend.artifactId=")), "nd4j-native")
backend_classes = (("nd4j-native", "CpuBackend"), ("nd4j-cuda-", "JCublasBackend"), ("nd4j-zluda-", "JZludaBackend"),
                   ("nd4j-vulkan", "VulkanBackend"), ("nd4j-tpu", "JTpuBackend"))
backend_class = next((c for prefix, c in backend_classes if backend.startswith(prefix)), None)
for running in filter(None, os.environ.get("FAKE_RUNNING", "").split(",")):
    print(f"[INFO] Running {{running}}")
if backend_class and os.environ.get("FAKE_BACKEND_LINE", "1") == "1":
    print(f"Loaded [{{backend_class}}] backend")
print(f"[INFO] Tests run: {{n}}, Failures: {{f}}, Errors: 0, Skipped: {{s}}")
sys.exit(f)
'''


BACKEND_FREE = "backend-free"
TAG_NAMES = "nd4j/nd4j-common-tests/src/main/java/org/nd4j/common/tests/tags/TagNames.java"


def class_bytes(name, tags=(), super_name="java/lang/Object", source_file=None):
    """A minimal class file for `name` ("pkg/Cls") whose RuntimeVisibleAnnotations hold one
    org.junit.jupiter.api.Tag per value: a lone Tag, or javac's Tags container for several.
    `source_file` puts a SourceFile attribute before the annotations, as javac does, so the
    reader has to step over one class attribute to reach the next."""
    pool = []

    def utf8(text):
        encoded = text.encode("utf-8")
        pool.append(b"\x01" + struct.pack(">H", len(encoded)) + encoded)
        return len(pool)

    def class_ref(utf8_index):
        pool.append(b"\x07" + struct.pack(">H", utf8_index))
        return len(pool)

    def tag(value):
        return (struct.pack(">HHH", utf8("Lorg/junit/jupiter/api/Tag;"), 1, utf8("value")) + b"s"
                + struct.pack(">H", utf8(value)))

    this_class = class_ref(utf8(name))
    super_class = class_ref(utf8(super_name))
    attributes = b""
    if len(tags) == 1:
        annotations = tag(tags[0])
    elif tags:
        annotations = (struct.pack(">HHH", utf8("Lorg/junit/jupiter/api/Tags;"), 1, utf8("value")) + b"["
                       + struct.pack(">H", len(tags)) + b"".join(b"@" + tag(value) for value in tags))
    count = 0
    if source_file is not None:
        attributes += struct.pack(">HIH", utf8("SourceFile"), 2, utf8(source_file))
        count += 1
    if tags:
        attributes += (struct.pack(">HIH", utf8("RuntimeVisibleAnnotations"), 2 + len(annotations), 1)
                       + annotations)
        count += 1
    return (struct.pack(">IHHH", 0xCAFEBABE, 0, 61, len(pool) + 1) + b"".join(pool)
            + struct.pack(">HHHHHHH", 0x21, this_class, super_class, 0, 0, 0, count) + attributes)


class WrapperFixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="wrapper fixtures ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tools = self.root / "tools/agent-workflow"
        self.tools.mkdir(parents=True)
        (self.root / "platform-tests/src/test/java").mkdir(parents=True)
        (self.root / "platform-tests/src/test/java/A.java").write_text("class A {}\n")
        (self.root / "platform-tests/pom.xml").write_text("<project/>\n")
        (self.root / "pom.xml").write_text("<project/>\n")
        for source in TOOLS.glob("*.sh"):
            shutil.copy2(source, self.tools / source.name)
        shutil.copy2(TOOLS / "class_tags.py", self.tools / "class_tags.py")
        # The shell fixture exercises wrapper control flow, not the real ledger;
        # give the copied gate a recorder at the path it invokes.
        (self.tools / "coverage_ledger.py").write_text(
            "import json, os, sys\n"
            "with open(os.environ['FAKE_LEDGER_CALLS'], 'a') as calls:\n"
            "    calls.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "sys.exit(int(os.environ.get('FAKE_LEDGER_EXIT', '0')))\n")
        # Likewise the source census, which the wrappers run after a green build or a passing gate.
        (self.tools / "source_census.py").write_text(
            "import json, os, sys\n"
            "with open(os.environ['FAKE_CENSUS_CALLS'], 'a') as calls:\n"
            "    calls.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "sys.exit(int(os.environ.get('FAKE_CENSUS_EXIT', '0')))\n")
        self.fake = self.root / "fake mvn"
        self.fake.write_text(FAKE_MAVEN.format(python=sys.executable))
        self.fake.chmod(0o755)
        self.calls = self.root / "calls.jsonl"
        self.env = {**os.environ, "MVN": str(self.fake), "WORKFLOW_LOG_ROOT": str(self.root),
                    "FAKE_MAVEN_CALLS": str(self.calls), "FAKE_LEDGER_CALLS": str(self.root / "ledger calls.jsonl"),
                    "FAKE_CENSUS_CALLS": str(self.root / "census calls.jsonl"),
                    "DL4J_COMPILER_CACHE": "/bin/true",
                    # native_build.sh copies every run's evidence to a durable directory by default: keep
                    # the fixtures out of the real ~/.cache.
                    "WORKFLOW_EVIDENCE_ROOT": str(self.root / "evidence")}

    def run_wrapper(self, script, *args, env=None):
        return subprocess.run(["bash", str(self.tools / script), *args], env=env or self.env,
                              cwd=self.root / "platform-tests", text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=20)

    def all_invocations(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def invocations(self):
        # Everything but the platform-tests compiles (pt_test_compile.sh, its own launch).
        return [call for call in self.all_invocations() if "test-compile" not in call["args"]]

    def compiles(self):
        return [call for call in self.all_invocations() if "test-compile" in call["args"]]

    def compile_classes(self, tag="fixture"):
        result = self.run_wrapper("pt_test_compile.sh", "cpu", tag)
        self.assertEqual(0, result.returncode, result.stdout)

    def assert_stale_refused(self, *argv):
        before = len(self.all_invocations())
        result = self.run_wrapper(*argv)
        self.assertEqual(2, result.returncode, result.stdout)
        self.assertIn("platform-tests classes are stale", result.stdout)
        self.assertIn("pt_test_compile.sh", result.stdout)
        # A test wrapper never compiles and starts no Maven against stale classes.
        self.assertEqual(before, len(self.all_invocations()), result.stdout)

    def test_batches_refuse_stale_classes_and_never_compile(self):
        for argv in (("run_test_batch.sh", "cpu", "stale", "--", "Pass"),
                     ("kernelspec_gate.sh", "cpu", "stale"),
                     ("kernelspec_registration_gate.sh", "cpu", "stale")):
            with self.subTest(wrapper=argv[0]):
                self.assert_stale_refused(*argv)
        self.compile_classes()
        first = self.run_wrapper("run_test_batch.sh", "cpu", "one", "--", "Pass")
        self.assertEqual(0, first.returncode, first.stdout)
        self.assertIn("classes are current; no compile", first.stdout)
        second = self.run_wrapper("run_test_batch.sh", "cpu", "two", "--", "Pass")
        self.assertEqual(0, second.returncode, second.stdout)
        self.assertEqual(1, len(self.compiles()), second.stdout)
        self.assertIn("classes are current; no compile", second.stdout)
        for call in self.invocations():
            self.assertIn("surefire:test", call["args"])
            self.assertNotIn("test", call["args"])
            reports = [a for a in call["args"] if a.startswith("-Dplatform.tests.reportsDirectory=")]
            self.assertEqual(1, len(reports))
            self.assertTrue(reports[0].endswith("/surefire-reports"))
            self.assertFalse(any(a.startswith(("-Dplatform.tests.buildDirectory=", "-Dorg.bytedeco.javacpp.cachedir="))
                                 for a in call["args"]))
            # Every batch and gate keeps its own result store, so side-by-side batches never mix evidence.
            self.assertTrue(any(a.startswith("-Ddl4j.test.results.dir=") and a.endswith("/test-results")
                                for a in call["args"]), call["args"])
        self.assertNotIn("lane", first.stdout)
        # A source change makes the classes stale: batches refuse until pt_test_compile.sh runs again.
        (self.root / "platform-tests/src/test/java/B.java").write_text("class B {}\n")
        self.assert_stale_refused("run_test_batch.sh", "cpu", "three", "--", "Pass")
        self.assertEqual(1, len(self.compiles()))
        self.compile_classes()
        third = self.run_wrapper("run_test_batch.sh", "cpu", "three", "--", "Pass")
        self.assertEqual(0, third.returncode, third.stdout)
        self.assertEqual(2, len(self.compiles()), third.stdout)
        for define in ("platform.tests.buildDirectory=/abs/private", "org.bytedeco.javacpp.cachedir=/abs/private"):
            refused = self.run_wrapper("run_test_batch.sh", "cpu", "refused", "--define", define, "--", "Pass")
            self.assertEqual(2, refused.returncode, refused.stdout)
            self.assertIn("refused", refused.stdout)

    def test_shared_catalog_report_define_is_refused_and_writer_failure_fails_the_batch(self):
        self.compile_classes()
        consumers = ("KernelSpecLegacyIdentityParityTest", "KernelSpecContractTest")

        def selectors(calls):
            return [next(a.split("=", 1)[1] for a in call["args"] if a.startswith("-Dtest=")) for call in calls]

        def define(call, name):
            return [a.split("=", 1)[1] for a in call["args"] if a.startswith("-D" + name + "=")]

        # The batch owns both properties: --define of either is refused before any Maven starts.
        for owned in ("nd4j.kernelspec.sharedReportFile=/abs/report", "nd4j.kernelspec.sharedReportSections=coverage"):
            with self.subTest(owned=owned):
                refused = self.run_wrapper("run_test_batch.sh", "cpu", "refused", "--define", owned, "--", *consumers)
                self.assertEqual(2, refused.returncode, refused.stdout)
                self.assertIn("batch-owned property: " + owned.split("=", 1)[0], refused.stdout)
                self.assertEqual([], self.invocations(), refused.stdout)
        # The writer stage failing, or passing without writing the file, fails the batch before any consumer runs.
        for writer in ("fail", "empty"):
            with self.subTest(writer=writer):
                before = len(self.invocations())
                result = self.run_wrapper("run_test_batch.sh", "cpu", "writer-" + writer, "--", *consumers,
                                          env={**self.env, "FAKE_SHARED_REPORT": writer})
                self.assertNotEqual(0, result.returncode, result.stdout)
                self.assertIn("BATCH_FAILED=shared-report", result.stdout)
                self.assertEqual(["SharedCatalogReportWriterTest"], selectors(self.invocations()[before:]),
                                 result.stdout)
        # Written: the consumer stages, and only they, get the file.
        before = len(self.invocations())
        written = self.run_wrapper("run_test_batch.sh", "cpu", "writer-ok", "--", *consumers, "Pass")
        self.assertEqual(0, written.returncode, written.stdout)
        calls = self.invocations()[before:]
        self.assertEqual(["SharedCatalogReportWriterTest", *consumers, "Pass"], selectors(calls), written.stdout)
        shared = [a for a in calls[0]["args"] if a.startswith("-Dnd4j.kernelspec.sharedReportFile=")]
        self.assertEqual(1, len(shared), calls[0]["args"])
        self.assertTrue(Path(shared[0].split("=", 1)[1]).is_file(), shared[0])
        # The writer renders the union of what the named classes read, in SharedCatalogReport's order.
        self.assertEqual(["coverage,census,inventory"], define(calls[0], "nd4j.kernelspec.sharedReportSections"),
                         calls[0]["args"])
        self.assertIn("SECTIONS=coverage,census,inventory", written.stdout)
        for call in calls[1:3]:
            self.assertIn(shared[0], call["args"])
            self.assertEqual([], define(call, "nd4j.kernelspec.sharedReportSections"), call["args"])
        self.assertFalse(any(a.startswith("-Dnd4j.kernelspec.sharedReportFile=") for a in calls[3]["args"]),
                         calls[3]["args"])
        # Counted across stages and within a list: two consumer classes in one stage, or one class in two
        # stages, are two JVMs each, and both write once.
        for name, stages, sections in (
                ("one-stage", ["CoverageKeyBaselineTest,DelegationCatalogParityTest"], "coverage,census"),
                ("two-stages", ["KernelSpecLegacyIdentityParityTest", "KernelSpecLegacyIdentityParityTest"], "coverage"),
                ("union", ["KernelSpecLaneTableCoherenceTest", "CoverageKeyBaselineTest"],
                 "consistency,coverage,census,inventory"),
                ("export", ["KernelLaneCoverageTest", "ScopedCoverageReportWitnessTest"],
                 "full,export,coverage,census"),
                ("agreement", ["KernelLaneCoverageRuntimeInvariantTest", "KernelSpecLegacyIdentityParityTest"],
                 "coverage,runtime_agreement,census"),
                ("lane-census", ["KernelExprLaneDtypeParityTest", "TpuLaneCoverageListedTest"], "census")):
            with self.subTest(case=name):
                before = len(self.invocations())
                result = self.run_wrapper("run_test_batch.sh", "cpu", "shared-" + name, "--", *stages)
                self.assertEqual(0, result.returncode, result.stdout)
                calls = self.invocations()[before:]
                self.assertEqual(["SharedCatalogReportWriterTest", *stages], selectors(calls), result.stdout)
                self.assertEqual([sections], define(calls[0], "nd4j.kernelspec.sharedReportSections"),
                                 calls[0]["args"])
                file = define(calls[0], "nd4j.kernelspec.sharedReportFile")
                for call in calls[1:]:
                    self.assertEqual(file, define(call, "nd4j.kernelspec.sharedReportFile"), call["args"])
        # One consumer class: no writer stage and no shared file.
        before = len(self.invocations())
        single = self.run_wrapper("run_test_batch.sh", "cpu", "single", "--", consumers[0])
        self.assertEqual(0, single.returncode, single.stdout)
        calls = self.invocations()[before:]
        self.assertEqual([consumers[0]], selectors(calls), single.stdout)
        self.assertFalse(any(a.startswith("-Dnd4j.kernelspec.sharedReportFile=") for a in calls[0]["args"]),
                         calls[0]["args"])

    def test_the_gate_writes_the_shared_report_when_the_batch_has_no_define(self):
        self.compile_classes()
        consumers = ("KernelSpecLegacyIdentityParityTest", "KernelSpecContractTest")

        def selectors(calls):
            return [next(a.split("=", 1)[1] for a in call["args"] if a.startswith("-Dtest=")) for call in calls]

        def define(call, name):
            return [a.split("=", 1)[1] for a in call["args"] if a.startswith("-D" + name + "=")]

        # No user define: the gate's JVM writes the file, no writer stage runs, and the consumers read the gate's file.
        before = len(self.invocations())
        result = self.run_wrapper("run_test_batch.sh", "cpu", "gate-writes", "--gate", "--", *consumers)
        self.assertEqual(0, result.returncode, result.stdout)
        calls = self.invocations()[before:]
        self.assertTrue(selectors(calls)[0].startswith("KernelSpecCatalogConsistencyTest#"), result.stdout)
        self.assertEqual(list(consumers), selectors(calls)[1:], result.stdout)
        file = define(calls[0], "nd4j.kernelspec.sharedReportFile")
        self.assertEqual(1, len(file), calls[0]["args"])
        self.assertEqual(["coverage,census,inventory"], define(calls[0], "nd4j.kernelspec.sharedReportSections"),
                         calls[0]["args"])
        self.assertIn("WRITER=gate", result.stdout)
        for call in calls[1:]:
            self.assertEqual(file, define(call, "nd4j.kernelspec.sharedReportFile"), call["args"])
            self.assertEqual([], define(call, "nd4j.kernelspec.sharedReportSections"), call["args"])
        # A user define: the gate gets no define, so the writer stage renders under the stages' properties.
        # The gate passes without leaving a file (a reused pass starts no JVM): the writer stage runs too.
        for name, extra, env in (("gate-defined", ("--define", "nd4j.verbose=false"), {}),
                                 ("gate-no-file", (), {"FAKE_GATE_SHARED": "skip"})):
            with self.subTest(case=name):
                before = len(self.invocations())
                run = self.run_wrapper("run_test_batch.sh", "cpu", name, "--gate", *extra, "--", *consumers,
                                       env={**self.env, **env})
                self.assertEqual(0, run.returncode, run.stdout)
                calls = self.invocations()[before:]
                self.assertEqual(["SharedCatalogReportWriterTest", *consumers], selectors(calls)[1:], run.stdout)
                self.assertNotIn("WRITER=gate", run.stdout)
                if extra:
                    self.assertEqual([], define(calls[0], "nd4j.kernelspec.sharedReportFile"), calls[0]["args"])
                file = define(calls[1], "nd4j.kernelspec.sharedReportFile")
                self.assertEqual(1, len(file), calls[1]["args"])
                for call in calls[2:]:
                    self.assertEqual(file, define(call, "nd4j.kernelspec.sharedReportFile"), call["args"])

    def test_shared_fork_stage_only_when_every_class_is_listed(self):
        self.compile_classes()

        def define(call, name):
            return [a.split("=", 1)[1] for a in call["args"] if a.startswith("-D" + name + "=")]

        pair = "KernelPrimitiveConformanceTest,PoolRegionVocabularyTest"
        # The batch owns the switch: --define of it is refused before any Maven starts.
        refused = self.run_wrapper("run_test_batch.sh", "cpu", "refused", "--define", "surefire.reuseForks=true",
                                   "--", pair)
        self.assertEqual(2, refused.returncode, refused.stdout)
        self.assertIn("batch-owned property: surefire.reuseForks", refused.stdout)
        self.assertEqual([], self.invocations(), refused.stdout)
        # Shared only when two or more distinct classes are named and every one is listed; never a pattern.
        stages = [pair, "KernelPrimitiveConformanceTest,MiscMathLaneParityTest", "KernelPrimitive*Test",
                  "KernelPrimitiveLaneTierTest", "PoolRegionVocabularyTest,PoolRegionVocabularyTest",
                  "org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelPrimitiveLaneTierTest#a+b,"
                  "PoolRegionVocabularyTest"]
        shared = {0: pair, 5: "KernelPrimitiveLaneTierTest,PoolRegionVocabularyTest"}
        ledger_calls = self.root / "ledger calls.jsonl"
        for timeout, budget in ((None, 3600), ("100", 100)):
            with self.subTest(timeout=timeout):
                before = len(self.invocations())
                recorded_before = len(ledger_calls.read_text().splitlines()) if ledger_calls.exists() else 0
                user = ["--define", "test.fork.timeout.seconds=" + timeout] if timeout else []
                result = self.run_wrapper("run_test_batch.sh", "cpu", "fork-" + (timeout or "default"), *user,
                                          "--", *stages)
                self.assertEqual(0, result.returncode, result.stdout)
                calls = self.invocations()[before:]
                self.assertEqual(len(stages), len(calls), result.stdout)
                for index, call in enumerate(calls):
                    if index in shared:
                        self.assertEqual(["true"], define(call, "surefire.reuseForks"), call["args"])
                        # The per-class budget times the stage's classes; the batch's value is the last one.
                        self.assertEqual(str(budget * 2), define(call, "test.fork.timeout.seconds")[-1], call["args"])
                        self.assertIn("SHARED_FORK_STAGE=%d CLASSES=%s TIMEOUT=%d" % (index + 1, shared[index],
                                                                                   budget * 2), result.stdout)
                    else:
                        self.assertEqual([], define(call, "surefire.reuseForks"), call["args"])
                        self.assertEqual([timeout] if timeout else [], define(call, "test.fork.timeout.seconds"),
                                         call["args"])
                recorded = [json.loads(line) for line in ledger_calls.read_text().splitlines()[recorded_before:]]
                tests = [argv for argv in recorded if argv[:1] == ["tests"]]
                self.assertEqual(len(stages), len(tests), recorded)
                for index, argv in enumerate(tests):
                    forked = (argv[argv.index("--shared-fork-classes") + 1:][:1]
                              if "--shared-fork-classes" in argv else [])
                    self.assertEqual([shared[index]] if index in shared else [], forked, argv)
        bad = self.run_wrapper("run_test_batch.sh", "cpu", "bad-timeout", "--define",
                               "test.fork.timeout.seconds=soon", "--", pair)
        self.assertEqual(2, bad.returncode, bad.stdout)
        self.assertIn("test.fork.timeout.seconds must be a positive whole number", bad.stdout)
        # The per-class default is the pom's.
        pom = (REPO / "platform-tests/pom.xml").read_text()
        script = (TOOLS / "run_test_batch.sh").read_text()
        self.assertEqual(pom.split("<test.fork.timeout.seconds>", 1)[1].split("<", 1)[0],
                         script.split("\nSHARED_FORK_CLASS_TIMEOUT=", 1)[1].split("\n", 1)[0])

    def test_shell_wrappers_parse(self):
        for script in self.tools.glob("*.sh"):
            with self.subTest(script=script.name):
                result = subprocess.run(["bash", "-n", str(script)], text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
                self.assertEqual(0, result.returncode, result.stdout)

    def test_gate_counts_and_profiles(self):
        self.compile_classes()
        for mode, good in (("Pass", True), ("Zero", False), ("Skip", False), ("Fail", False), ("NoSummary", False)):
            with self.subTest(mode=mode):
                result = self.run_wrapper("kernelspec_gate.sh", "vulkan", "fixture", env={**self.env, "FAKE_GATE": mode})
                self.assertEqual(good, result.returncode == 0, result.stdout)
        for call in self.invocations():
            self.assertEqual(str(self.root / "platform-tests"), call["cwd"])
            self.assertIn("-Dbackend.artifactId=nd4j-vulkan", call["args"])
            self.assertIn("-Ptest-vulkan", call["args"])
            self.assertIn("-Dsurefire.failIfNoSpecifiedTests=true", call["args"])

        custom_count = self.run_wrapper("kernelspec_gate.sh", "cpu", "custom-count", "4",
                                        env={**self.env, "FAKE_GATE_TESTS": "4"})
        self.assertEqual(0, custom_count.returncode, custom_count.stdout)
        diagnostic_defines = ("nd4j.dsp.diagnostics=MEMORY", "nd4j.dsp.diagnostics.level=full",
                              "nd4j.dsp.diagnostics.file=/tmp/dsp-catalog-memory.json")
        args = [arg for define in diagnostic_defines for arg in ("--define", define)]
        diagnostic_gate = self.run_wrapper("kernelspec_gate.sh", "nd4j-cuda-12.9", "catalog-memory", *args)
        self.assertEqual(0, diagnostic_gate.returncode, diagnostic_gate.stdout)
        diagnostic_call = self.invocations()[-1]
        for define in diagnostic_defines:
            self.assertIn(f"-D{define}", diagnostic_call["args"])
        report_args = [arg for arg in diagnostic_call["args"] if arg.startswith("-Dnd4j.kernelspec.reportFile=")]
        self.assertEqual(1, len(report_args))
        self.assertTrue(report_args[0].endswith("/catalog-report.txt"))
        ledger_calls = [json.loads(line) for line in (self.root / "ledger calls.jsonl").read_text().splitlines()]
        # The gate's recorders run in a fixed order after it: record first, then the tallies.
        record_at = max(i for i, call in enumerate(ledger_calls) if call[0] == "record")
        self.assertEqual("delegation-src", ledger_calls[record_at + 1][0])
        report_index = ledger_calls[record_at].index("--report") + 1
        self.assertEqual(report_args[0].split("=", 1)[1], ledger_calls[record_at][report_index])

    def test_batch_keeps_failure_and_blocks_benchmarks(self):
        self.compile_classes()
        result = self.run_wrapper("run_test_batch.sh", "cpu", "fixture", "--continue-on-failure",
                                  "--benchmark-selector", "Benchmark", "--", "Fail", "Pass")
        self.assertNotEqual(0, result.returncode, result.stdout)
        selectors = [next(a for a in c["args"] if a.startswith("-Dtest=")) for c in self.invocations()]
        self.assertIn("-Dtest=Pass", selectors)
        self.assertNotIn("-Dtest=Benchmark", selectors)
        result = self.run_wrapper("run_test_batch.sh", "cpu", "ok", "--benchmark-selector", "Benchmark", "--", "Pass")
        self.assertEqual(0, result.returncode, result.stdout)

    def test_gate_failure_stops_even_continue_batch(self):
        self.compile_classes()
        result = self.run_wrapper("run_test_batch.sh", "cpu", "fixture", "--continue-on-failure", "--gate", "--", "Pass",
                                  env={**self.env, "FAKE_GATE": "Zero"})
        self.assertNotEqual(0, result.returncode, result.stdout)
        self.assertEqual(1, len(self.invocations()))

    def test_native_contract_unchanged_and_build_errors_propagate(self):
        for backend in ("cpu", "cuda", "vulkan"):
            result = self.run_wrapper("native_build.sh", backend, "fixture")
            self.assertEqual(0, result.returncode, result.stdout)
        for call in self.invocations():
            modules = call["args"][call["args"].index("-pl") + 1]
            self.assertNotIn(":nd4j-api", modules)
            self.assertIn("-Dassembly.skipAssembly=true", call["args"])
            self.assertEqual(str(self.root), call["cwd"])
            self.assertEqual("ON", call["required"])
            self.assertEqual("/bin/true", call["cache"])
            self.assertIn("-DCCACHE_PROGRAM:FILEPATH=/bin/true", call["cmake"])
            self.assertNotIn("COMPILER_LAUNCHER", call["cmake"])
            self.assertIn("-Dlibnd4j.buildthreads=12", call["args"])
            self.assertIn("-Dlibnd4j.log=libnd4j-build.log", call["args"])
            self.assertIn("install", call["args"])
            self.assertIn("-DskipTests", call["args"])
            self.assertNotIn("clean", call["args"])
        self.assertIn("-Dlibnd4j.triton=ON", self.invocations()[1]["args"])
        result = self.run_wrapper("native_build.sh", "cpu", "api", "--with-api")
        self.assertEqual(0, result.returncode, result.stdout)
        api_call = self.invocations()[-1]
        self.assertIn(":nd4j-api", api_call["args"][api_call["args"].index("-pl") + 1])
        self.assertNotIn("-Dassembly.skipAssembly=true", api_call["args"])
        result = self.run_wrapper("native_build.sh", "cuda", "fail", env={**self.env, "FAKE_BUILD_EXIT": "7"})
        self.assertEqual(7, result.returncode, result.stdout)

    def test_native_build_threads_override_is_validated(self):
        result = self.run_wrapper("native_build.sh", "cpu", "threads", env={**self.env, "DL4J_BUILD_THREADS": "16"})
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertIn("-Dlibnd4j.buildthreads=16", self.invocations()[-1]["args"])
        calls = len(self.invocations())
        for bad in ("0", "-4", "sixteen", ""):
            with self.subTest(threads=bad):
                result = self.run_wrapper("native_build.sh", "cpu", "threads", env={**self.env, "DL4J_BUILD_THREADS": bad})
                self.assertNotEqual(0, result.returncode, result.stdout)
                self.assertEqual(calls, len(self.invocations()))

    def census_calls(self):
        path = self.root / "census calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_source_census_follows_green_builds_and_passing_gates_and_fails_with_exit_5(self):
        built = self.run_wrapper("native_build.sh", "cuda", "census")
        self.assertEqual(0, built.returncode, built.stdout)
        self.assertEqual([["record", "--tag", "census", "--chip", "cuda"]], self.census_calls())
        # A red build never reaches the census.
        red = self.run_wrapper("native_build.sh", "vulkan", "census-red", env={**self.env, "FAKE_BUILD_EXIT": "7"})
        self.assertEqual(7, red.returncode, red.stdout)
        self.assertEqual(1, len(self.census_calls()))
        # A failing census leaves the build green but exits 5, after the evidence copy.
        broken = self.run_wrapper("native_build.sh", "cpu", "census-broken", env={**self.env, "FAKE_CENSUS_EXIT": "1"})
        self.assertEqual(5, broken.returncode, broken.stdout)
        self.assertIn("BUILD OK, SOURCE CENSUS FAILED", broken.stdout)
        self.assertIsNotNone(self.durable_evidence(broken)[0], broken.stdout)
        self.compile_classes()
        gate = self.run_wrapper("kernelspec_gate.sh", "cpu", "census-gate")
        self.assertEqual(0, gate.returncode, gate.stdout)
        self.assertEqual(["record", "--tag", "census-gate", "--carry-artifacts"], self.census_calls()[-1])
        # A failed gate keeps its own status and records no census; a failing census is exit 5 on a passing gate.
        before = len(self.census_calls())
        failed = self.run_wrapper("kernelspec_gate.sh", "cpu", "census-red-gate", env={**self.env, "FAKE_GATE": "Fail"})
        self.assertNotEqual(0, failed.returncode, failed.stdout)
        self.assertNotEqual(5, failed.returncode, failed.stdout)
        self.assertEqual(before, len(self.census_calls()))
        broken_gate = self.run_wrapper("kernelspec_gate.sh", "cpu", "census-broken-gate",
                                       env={**self.env, "FAKE_CENSUS_EXIT": "1"})
        self.assertEqual(5, broken_gate.returncode, broken_gate.stdout)
        self.assertIn("GATE PASSED, SOURCE CENSUS FAILED", broken_gate.stdout)

    def durable_evidence(self, result):
        lines = result.stdout.splitlines()
        directory = next((Path(line.split("=", 1)[1]) for line in lines if line.startswith("DURABLE_EVIDENCE=")), None)
        size = next((line.split("=", 1)[1] for line in lines if line.startswith("DURABLE_EVIDENCE_BYTES=")), None)
        return directory, size

    def test_native_build_keeps_its_evidence_durably_by_default(self):
        for backend in ("cpu", "cuda", "vulkan"):
            with self.subTest(backend=backend):
                result = self.run_wrapper("native_build.sh", backend, "durable")
                self.assertEqual(0, result.returncode, result.stdout)
                directory, size = self.durable_evidence(result)
                self.assertIsNotNone(directory, result.stdout)
                self.assertEqual(self.root / "evidence" / f"{backend}-build", directory.parent)
                self.assertIn("durable", directory.name)
                self.assertTrue((directory / "build.log").is_file(), result.stdout)
                self.assertTrue(size is not None and size.isdigit() and int(size) > 0, result.stdout)
        # A failed build keeps its exit code AND its evidence.
        failed = self.run_wrapper("native_build.sh", "cuda", "failed", env={**self.env, "FAKE_BUILD_EXIT": "7"})
        self.assertEqual(7, failed.returncode, failed.stdout)
        directory, _ = self.durable_evidence(failed)
        self.assertIsNotNone(directory, failed.stdout)
        self.assertTrue((directory / "build.log").is_file(), failed.stdout)
        # The same tag again never clobbers the first run's directory.
        again = self.run_wrapper("native_build.sh", "cuda", "failed", env={**self.env, "FAKE_BUILD_EXIT": "7"})
        self.assertNotEqual(directory, self.durable_evidence(again)[0])

    def test_native_build_evidence_root_must_be_usable(self):
        blocker = self.root / "blocker"
        blocker.write_text("not a directory\n")
        blocked = self.run_wrapper("native_build.sh", "cpu", "blocked",
                                   env={**self.env, "WORKFLOW_EVIDENCE_ROOT": str(blocker / "evidence")})
        self.assertNotEqual(0, blocked.returncode, blocked.stdout)
        self.assertIn(str(blocker), blocked.stdout)
        before = len(self.all_invocations())
        relative = self.run_wrapper("native_build.sh", "cpu", "relative",
                                    env={**self.env, "WORKFLOW_EVIDENCE_ROOT": "relative/evidence"})
        self.assertNotEqual(0, relative.returncode, relative.stdout)
        self.assertIn("WORKFLOW_EVIDENCE_ROOT", relative.stdout)
        self.assertEqual(before, len(self.all_invocations()), "a relative evidence root must refuse before Maven runs")

    def test_invalid_args_and_relative_maven_fail_before_invocation(self):
        for argv in (("native_build.sh", "cpu", "tag", "--typo"),
                     ("native_build.sh", "cpu", "tag", "--warm"),
                     ("native_build.sh", "cuda", "tag", "--with-api"),
                     ("kernelspec_gate.sh", "cpu", "../escape"),
                     ("kernelspec_gate.sh", "cpu", "tag", "0"),
                     ("kernelspec_gate.sh", "cpu", "tag", "--define"),
                     ("kernelspec_gate.sh", "cpu", "tag", "--define", "malformed"),
                     ("kernelspec_gate.sh", "cpu", "tag", "--define", "backend.artifactId=nd4j-vulkan"),
                     ("kernelspec_gate.sh", "cpu", "tag", "--define", "test=Other"),
                     ("kernelspec_gate.sh", "cpu", "tag", "--define", "nd4j.kernelspec.reportFile=/tmp/override")):
            result = self.run_wrapper(*argv)
            self.assertNotEqual(0, result.returncode, result.stdout)
        result = self.run_wrapper("pt_test_compile.sh", "cpu", env={**self.env, "MVN": "mvn"})
        self.assertNotEqual(0, result.returncode)
        self.assertFalse(self.calls.exists())
        self.assertEqual([], list(self.root.glob("dl4j-kernelspec-gate-*")))

    def test_count_mismatch_and_log_sink_failure_propagate(self):
        self.compile_classes()
        result = self.run_wrapper("kernelspec_gate.sh", "cpu", "fixture", "3", env={**self.env, "FAKE_GATE_TESTS": "2"})
        self.assertNotEqual(0, result.returncode, result.stdout)
        self.assertIn("expected 3 tests, got 2", result.stdout)
        binaries = self.root / "bin"
        binaries.mkdir()
        tee = binaries / "tee"
        tee.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.read()\nsys.exit(5)\n")
        tee.chmod(0o755)
        result = self.run_wrapper("pt_test_compile.sh", "cpu", env={**self.env, "PATH": str(binaries) + os.pathsep + self.env["PATH"]})
        self.assertEqual(5, result.returncode, result.stdout)

    def test_unique_log_dirs_for_repeated_compile(self):
        first = self.run_wrapper("pt_test_compile.sh", "cpu", "same")
        second = self.run_wrapper("pt_test_compile.sh", "cpu", "same")
        self.assertEqual(0, first.returncode, first.stdout)
        self.assertEqual(0, second.returncode, second.stdout)
        self.assertEqual(2, len(list(self.root.glob("dl4j-pt-test-compile-same.*"))))

    def write_class(self, name, tags, super_name="java/lang/Object"):
        path = self.root / "platform-tests/target/test-classes" / (name + ".class")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(class_bytes(name, tags, super_name))

    def run_tag_stage(self, running, backend_line, constant=BACKEND_FREE):
        """One run_test_batch.sh stage whose fake Surefire log lists the `running` classes and,
        when `backend_line`, a backend line. Returns the wrapper result and the rows of stages.tsv.
        `constant` is TagNames.BACKEND_FREE's value in the fixture's TagNames.java (None: undeclared)."""
        self.compile_classes()
        names = self.root / TAG_NAMES
        names.parent.mkdir(parents=True, exist_ok=True)
        names.write_text("public class TagNames {\n"
                         + (f'    public final static String BACKEND_FREE = "{constant}";\n' if constant else "")
                         + "}\n")
        env = {**self.env, "FAKE_RUNNING": ",".join(running), "FAKE_BACKEND_LINE": "1" if backend_line else "0"}
        result = self.run_wrapper("run_test_batch.sh", "cpu", "tagged", "--", "Pass", env=env)
        directory = next(line.split("=", 1)[1] for line in result.stdout.splitlines()
                         if line.startswith("WORKFLOW_LOG_DIR="))
        rows = [line.split("\t") for line in (Path(directory) / "stages.tsv").read_text().splitlines()]
        return result, rows

    def test_backend_free_stage_must_log_no_backend_and_records_none(self):
        for tags in ([BACKEND_FREE], ["source-lint", BACKEND_FREE]):
            with self.subTest(tags=tags):
                self.write_class("org/x/Pin", tags)
                result, rows = self.run_tag_stage(["org.x.Pin"], backend_line=False)
                self.assertEqual(0, result.returncode, result.stdout)
                self.assertIn("VERIFIED_BACKEND=none", result.stdout)
                self.assertEqual(["stage", "status", "selector", "log", "backend"], rows[0])
                self.assertEqual(["1", "0", "Pass"], rows[-1][:3])
                self.assertEqual("none", rows[-1][4])

    def test_mixed_stage_fails_naming_both_kinds(self):
        self.write_class("org/x/Pin", [BACKEND_FREE])
        self.write_class("org/x/Plain", ["source-lint"])
        for backend_line in (False, True):
            with self.subTest(backend_line=backend_line):
                result, rows = self.run_tag_stage(["org.x.Pin", "org.x.Plain"], backend_line)
                self.assertNotEqual(0, result.returncode, result.stdout)
                self.assertIn("stage mixes backend-free classes (org.x.Pin) with classes that are not (org.x.Plain)",
                              result.stdout)
                self.assertEqual("mixed", rows[-1][4])

    def test_backend_free_class_that_loads_a_backend_fails_naming_the_class(self):
        self.write_class("org/x/Pin", [BACKEND_FREE])
        result, rows = self.run_tag_stage(["org.x.Pin"], backend_line=True)
        self.assertNotEqual(0, result.returncode, result.stdout)
        self.assertIn("backend-free stage (org.x.Pin) initialized a backend", result.stdout)
        self.assertIn("after class org.x.Pin starts", result.stdout)
        self.assertEqual("none", rows[-1][4])
        self.assertNotEqual("0", rows[-1][1])

    def test_untagged_class_without_a_backend_line_still_fails_closed(self):
        self.write_class("org/x/Plain", ["source-lint"])
        result, rows = self.run_tag_stage(["org.x.Plain"], backend_line=False)
        self.assertNotEqual(0, result.returncode, result.stdout)
        self.assertIn('no "Loaded [...] backend"', result.stdout)
        self.assertEqual("nd4j-native", rows[-1][4])
        result, rows = self.run_tag_stage(["org.x.Plain"], backend_line=True)
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertIn("VERIFIED_BACKEND=CpuBackend", result.stdout)
        self.assertEqual("nd4j-native", rows[-1][4])

    def test_only_the_class_or_an_enclosing_class_carries_the_tag(self):
        self.write_class("org/x/Pin", [BACKEND_FREE])
        self.write_class("org/x/Pin$Inner", [])
        # No tag of its own: a tagged superclass is not read, so the stage stays on the backend-line check.
        self.write_class("org/x/Child", [], super_name="org/x/Pin")
        result, rows = self.run_tag_stage(["org.x.Pin", "org.x.Pin$Inner"], backend_line=False)
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertEqual("none", rows[-1][4])
        result, rows = self.run_tag_stage(["org.x.Child"], backend_line=False)
        self.assertNotEqual(0, result.returncode, result.stdout)
        # A class with no class file under test-classes is untagged as well.
        result, rows = self.run_tag_stage(["org.x.Gone"], backend_line=False)
        self.assertNotEqual(0, result.returncode, result.stdout)
        result, rows = self.run_tag_stage(["org.x.Gone"], backend_line=True)
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertEqual("nd4j-native", rows[-1][4])

    def test_tag_value_comes_from_tag_names_not_the_wrapper(self):
        self.write_class("org/x/Pin", ["fixture-tag"])
        self.write_class("org/x/Old", [BACKEND_FREE])
        result, rows = self.run_tag_stage(["org.x.Pin"], backend_line=False, constant="fixture-tag")
        self.assertEqual(0, result.returncode, result.stdout)
        result, rows = self.run_tag_stage(["org.x.Old"], backend_line=False, constant="fixture-tag")
        self.assertNotEqual(0, result.returncode, result.stdout)
        result, rows = self.run_tag_stage(["org.x.Pin"], backend_line=False, constant=None)
        self.assertNotEqual(0, result.returncode, result.stdout)
        self.assertIn("TagNames.BACKEND_FREE is not declared", result.stdout)
        self.assertEqual("unreadable", rows[-1][4])

    def test_class_tags_reads_lone_and_repeated_tag_annotations(self):
        self.assertEqual(set(), class_tags.tags_of(class_bytes("org/x/A", [])))
        self.assertEqual({"a"}, class_tags.tags_of(class_bytes("org/x/A", ["a"])))
        self.assertEqual({"a", "b"}, class_tags.tags_of(class_bytes("org/x/A", ["a", "b"])))
        with self.assertRaises(class_tags.ClassFileError):
            class_tags.tags_of(class_bytes("org/x/A", ["a"])[:-3])
        with self.assertRaises(class_tags.ClassFileError):
            class_tags.tags_of(b"not a class file")

    def test_class_tags_steps_over_a_preceding_class_attribute(self):
        # javac writes SourceFile before RuntimeVisibleAnnotations. The attribute's end is its
        # body start plus its u4 length; measuring from the length field instead lands 4 bytes
        # short and reads the next name index out of that field (index 2 here, a Class entry).
        self.assertEqual({"a"}, class_tags.tags_of(class_bytes("org/x/A", ["a"], source_file="A.java")))
        self.assertEqual({"a", "b"},
                         class_tags.tags_of(class_bytes("org/x/A", ["a", "b"], source_file="A.java")))
        self.assertEqual(set(), class_tags.tags_of(class_bytes("org/x/A", [], source_file="A.java")))


if __name__ == "__main__":
    backend = "-Dbackend.artifactId=nd4j-native"
    if backend not in sys.argv:
        raise SystemExit("explicit tooling-test backend required: " + backend)
    sys.argv.remove(backend)
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Tests for worker_gate.py's STUB rule.

The rule flags an added line that throws an unsupported-operation exception, says an operation is
unimplemented, or carries an open-work or placeholder-body marker. A line that constructs the
exception is a stub; a catch clause, an `@throws` tag or a sentence that merely names the type is not.

The trigger vocabulary below is assembled from parts: a line of this file that spelled a trigger out
would itself be a finding of the gate this file tests, so the gate holds for its own sources too.
"""
import sys

sys.dont_write_bytecode = True

import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import worker_gate as gate  # noqa: E402

UNSUPPORTED = "Unsupported" "OperationException"
THROW = "thr" "ow"
NEW = "n" "ew"
NOT_IMPLEMENTED = "not " "implemented"
NOT_YET_IMPLEMENTED = "not yet " "implemented"
OPEN_WORK = "TO" "DO"
NEEDS_FIXING = "FIX" "ME"
PLACEHOLDER_BODY = "placeholder " "body"
STUB_IMPLEMENTATION = "stub " "implementation"


def is_stub(line):
    return bool(gate.STUB.search(line))


def throw_new(type_name, arguments=""):
    return "%s %s %s(%s)" % (THROW, NEW, type_name, arguments)


class StubThrowSitesTest(unittest.TestCase):
    def test_java_throw_of_the_type_is_a_stub(self):
        self.assertTrue(is_stub("        " + throw_new(UNSUPPORTED, '"no path"') + ";"))
        self.assertTrue(is_stub(throw_new(UNSUPPORTED) + ";"))

    def test_a_qualified_construction_is_a_stub(self):
        self.assertTrue(is_stub(throw_new("java.lang." + UNSUPPORTED, "message") + ";"))

    def test_construction_inside_a_supplier_or_method_reference_is_a_stub(self):
        self.assertTrue(is_stub("Supplier<RuntimeException> unsupported = () -> " + NEW + " " + UNSUPPORTED + "();"))
        self.assertTrue(is_stub("orElseThrow(" + UNSUPPORTED + "::" + NEW + ");"))

    def test_kotlin_throw_without_new_is_a_stub(self):
        self.assertTrue(is_stub("    " + THROW + " " + UNSUPPORTED + '("no path")'))


class StubMentionsAreNotThrowsTest(unittest.TestCase):
    def test_a_catch_clause_is_not_a_stub(self):
        self.assertFalse(is_stub("        } catch (" + UNSUPPORTED + " notMapped) {"))

    def test_a_javadoc_sentence_naming_the_type_is_not_a_stub(self):
        self.assertFalse(is_stub("     * {@code " + UNSUPPORTED + "} from that resolver, same as every other family"))

    def test_a_throws_tag_is_not_a_stub(self):
        self.assertFalse(is_stub("     * @" + THROW + "s " + UNSUPPORTED + " when no Java class runs the native number"))

    def test_a_type_that_only_starts_with_the_name_is_not_a_stub(self):
        self.assertFalse(is_stub(NEW + " " + UNSUPPORTED + "Handler(listener);"))


class OtherStubMarkersStayFlaggedTest(unittest.TestCase):
    def test_unimplemented_text(self):
        self.assertTrue(is_stub('fail("' + NOT_IMPLEMENTED + '");'))
        self.assertTrue(is_stub("// " + NOT_YET_IMPLEMENTED))

    def test_open_work_and_fix_markers(self):
        self.assertTrue(is_stub("// " + OPEN_WORK + " wire the lane"))
        self.assertTrue(is_stub("/* " + NEEDS_FIXING + " */"))

    def test_placeholder_bodies(self):
        self.assertTrue(is_stub("// " + PLACEHOLDER_BODY))
        self.assertTrue(is_stub("// " + STUB_IMPLEMENTATION))

    def test_ordinary_code_is_clean(self):
        self.assertFalse(is_stub("return lane.map(ExprOp::FMA, kexprFma);"))


class GateHoldsForItsOwnSourcesTest(unittest.TestCase):
    def test_the_gate_and_its_test_pass_the_gate(self):
        for name in ("worker_gate.py", "test_worker_gate.py"):
            path = os.path.join(HERE, name)
            findings = []
            for lineno, text in gate.added_lines(path, "HEAD"):
                for rule, pattern in (("STUB", gate.STUB), ("DEFERRAL", gate.DEFERRAL), ("TASK_TAG", gate.TASK_TAG)):
                    if pattern.search(text):
                        findings.append("%s %s:%d: %s" % (rule, name, lineno, text.strip()[:120]))
                if (gate.COMMENT_LINE.match(text) or "//" in text) and gate.HISTORY.search(text):
                    findings.append("HISTORY %s:%d: %s" % (name, lineno, text.strip()[:120]))
            self.assertEqual([], findings)


if __name__ == "__main__":
    unittest.main()

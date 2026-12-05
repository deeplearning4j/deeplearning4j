#!/usr/bin/env python3
"""Tests for the lane-primitive exemptions and the lane walk of kernelspec_single_source_audit.py.

A lane's statement for an ExprOp the target has a single instruction for (FMA, SELECT) is the lane's translation of that op, not a
second copy of a shared composition; a lane's index/value plumbing named after a composition word (`valueFromIndex`) carries no
formula either.  The audit's `transcribe` metric exempts exactly those definitions, per file and per name
(TRANSCRIBE_NATIVE_PRIMITIVE_EXEMPT, TRANSCRIBE_DISPATCH_PLUMBING_EXEMPT), and `inlinecompose` exempts the three BOOL-compute
compositions' own tail step (INLINECOMPOSE_OWN_CORE).  Every other definition of the same name -- in another file, or with another
name -- stays counted.  The lane walk reads lane implementations by file name, so the per-backend environment/option classes under
system/config/ (they carry a backend's name and no op math) are outside it.

Fixture tests feed one inline definition to the audit's own evidence functions; the real-tree tests assert facts that hold by
construction (the exempted names are composition keys today; no system/config file is a scanned lane file).
"""
import sys

sys.dont_write_bytecode = True

import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kernelspec_single_source_audit as audit  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))

# (file, name): a lane-owned primitive the transcribe metric must not count in that file.
NATIVE_PRIMITIVES = (
    ('graph/kernelspec/SpirvExprLane.h', 'kexprFma'),
    ('graph/gpu/TritonReproducibleArithmetic.cpp', 'rnFma'),
    ('graph/vulkan/VulkanF64Math.cpp', 'fma'),
    ('graph/vulkan/VulkanF64Math.cpp', 'fromBits'),
    ('graph/vulkan/VulkanF64Math.cpp', 'select'),
    ('graph/tpu/StableHloKernelExprEmitter.cpp', 'select'),
    ('graph/tpu/StableHloKernelExprEmitter.cpp', 'emitSelect'),
    ('graph/tpu/StableHloKernelExprEmitter.cpp', 'stableHloSelect'),
)
# (file, name): index/value or format plumbing named after a composition word.
PLUMBING = (
    ('graph/vulkan/VulkanLaneMetadata.h', 'valueFromIndex'),
    ('graph/vulkan/VulkanLaneMetadata.h', 'indexFromValue'),
    ('graph/tpu/StableHloKernelExprEmitter.cpp', 'isFp8Format'),
)
NEUTRAL_FILE = 'graph/gpu/ExampleKernelExprLane.h'


def definition(name):
    """One lane function of that name whose body consumes no shared composition."""
    return 'Value %s(Lane& lane, Value a) {\n  return lane.emit(a);\n}\n' % name


class TranscribeExemptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys = audit.composition_keys()

    def _transcribed(self, rel, name):
        evidence = audit.file_evidence(rel, definition(name), set(), set(), self.keys, set())
        return [flagged for _line, flagged in evidence['transcribe']]

    def _check(self, rel, name):
        self.assertTrue(audit.name_matches(name, self.keys), '%s names no composition any more: the exemption is dead' % name)
        self.assertEqual(self._transcribed(NEUTRAL_FILE, name), [name], 'the same definition in another file is counted')
        self.assertEqual(self._transcribed(rel, name), [], '%s in %s is the lane\'s own primitive' % (name, rel))
        other = name + 'Copy'
        self.assertEqual(self._transcribed(rel, other), [other],
                         'an exemption is per name: a differently named definition in the same file is judged like any other')

    def test_a_lane_primitive_that_is_the_targets_one_instruction_is_not_a_copy(self):
        for rel, name in NATIVE_PRIMITIVES:
            with self.subTest(file=rel, name=name):
                self._check(rel, name)

    def test_index_and_format_plumbing_named_after_a_composition_word_is_not_a_copy(self):
        for rel, name in PLUMBING:
            with self.subTest(file=rel, name=name):
                self._check(rel, name)

    def test_a_definition_that_consumes_the_shared_composition_is_never_counted(self):
        source = 'Value kexprFma(Lane& lane, Value a) {\n  return composeFmaStep(lane, a);\n}\n'
        evidence = audit.file_evidence(NEUTRAL_FILE, source, set(), set(), self.keys, set())
        self.assertEqual(evidence['transcribe'], [])


class InlineComposeOwnCoreTest(unittest.TestCase):
    """exprBoolComputeComposition's three meanings of an op computed in BOOL (ADD/MAX = OR, SUB = !=, MUL/DIV/MIN = AND) each end
    in boolComputeValue, the family's own one-node numeric 0/1 step: the shared tail of one meaning table, not another primitive's
    polynomial borrowed into a different primitive."""

    REGISTRY = {'composeBoolComputeOr': {'ADD'}, 'composeBoolComputeAnd': {'MUL'}, 'composeBoolComputeNe': {'SUB'}}
    SOURCE = (
        'Value boolComputeValue(Graph& g, Value truth) {\n  return g.select(truth, g.one(), g.zero());\n}\n'
        'Value composeBoolComputeOr(Graph& g, Value a, Value b) {\n  return boolComputeValue(g, g.logicalOr(a, b));\n}\n'
        'Value composeBoolComputeAnd(Graph& g, Value a, Value b) {\n  return boolComputeValue(g, g.logicalAnd(a, b));\n}\n'
        'Value composeBoolComputeNe(Graph& g, Value a, Value b) {\n  return boolComputeValue(g, g.ne(a, b));\n}\n'
        'Value composeUnrelated(Graph& g, Value a) {\n  return boolComputeValue(g, a);\n}\n')

    def test_the_three_meanings_may_reach_the_tail_step_and_no_other_caller_may(self):
        found = audit.inlinecompose_evidence(audit.strip_comments(self.SOURCE), self.REGISTRY)
        self.assertEqual([edge for _line, edge in found], ['composeUnrelated->boolComputeValue'])

    def test_the_exemption_is_per_edge(self):
        for caller in ('composeBoolComputeOr', 'composeBoolComputeAnd', 'composeBoolComputeNe'):
            with self.subTest(caller=caller):
                self.assertEqual(audit.INLINECOMPOSE_OWN_CORE[caller], {'boolComputeValue'})
        self.assertNotIn('composeUnrelated', audit.INLINECOMPOSE_OWN_CORE)


class LaneWalkTest(unittest.TestCase):
    """system/config/** holds the backends' environment/option classes (TritonConfig, VulkanConfig, PjrtConfig ...): they carry a
    backend's name but no op math, and every one defines initFromEnvironment, whose `From` word is also the bare head of the shared
    from* compositions.  The lane rules are keyed by file name, so without the walk's own skip each would be read as a lane file."""

    CONFIG_DIR = os.path.join(REPO, 'libnd4j', 'include', 'system', 'config')

    @classmethod
    def setUpClass(cls):
        cls.rows = audit.scan()
        cls.configs = []
        for root, _dirs, files in os.walk(cls.CONFIG_DIR):
            for name in files:
                cls.configs.append(os.path.relpath(os.path.join(root, name), os.path.join(REPO, 'libnd4j', 'include')))

    def test_the_premise_a_lane_rule_claims_a_backend_config_file_by_its_name(self):
        claimed = [rel for rel in self.configs if audit.lane_of(rel)]
        self.assertTrue(claimed, 'no system/config file carries a lane name: the skip is unneeded and this test says nothing')

    def test_no_system_config_file_is_a_scanned_lane_file(self):
        self.assertEqual([rel for rel in self.rows if rel.startswith('system/config/')], [])

    def test_the_lane_files_themselves_are_still_scanned(self):
        scanned = set(self.rows)
        for rel in ('graph/gpu/TritonKernelExprLane.cpp', 'graph/vulkan/VulkanOpLowerings.cpp', 'graph/tpu/StableHloKernelExprEmitter.cpp'):
            self.assertIn(rel, scanned)


if __name__ == '__main__':
    unittest.main()

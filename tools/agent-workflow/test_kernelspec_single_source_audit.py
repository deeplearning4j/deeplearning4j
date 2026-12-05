#!/usr/bin/env python3
"""Tests for kernelspec_single_source_audit.py's compositeoutcome rule on a vendor op list.

ADR-0184: a DELEGATION lane's expression table is the list of what its vendor implements, and it states the ops the
vendor does not implement with reject(), composite ops included (KernelExprEmitter.h `delegatingVendorOps()`: seal()
would otherwise derive COMPOSE for an unstated composite op whose shared composition reaches only mapped primitives).
The compositeoutcome rule must therefore leave an explicit reject() inside a table that declares delegatingVendorOps()
alone, and keep counting everything else: the same line in a lowering table, supply() in a vendor list, the
translation X-macro entry form and a reject() in a table whose delegatingVendorOps() call sits in another table
definition of the same file.

Fixture tests feed tiny inline sources to compositeoutcome_evidence; the one real-tree test asserts a structural fact
that holds by construction (the OpenVINO table is a vendor op list that rejects TRUNC).
"""
import sys

sys.dont_write_bytecode = True

import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kernelspec_single_source_audit as audit  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
OPENVINO_LANE = os.path.join(REPO, 'libnd4j', 'include', 'graph', 'cpu', 'OpenVinoKernelExprLane.cpp')

# The ExprOp values the shared composition registry reports as composed (the audit parses it from the tree; the
# fixtures state the two this test is about).
COMPOSED = {'TRUNC', 'REMAINDER'}

VENDOR_LIST_REJECT = """
const ExprLaneTable<Lane>& vendorTable() {
  static const ExprLaneTable<Lane> table = [] {
    ExprLaneTable<Lane> lane;
    lane.delegatingVendorOps();
    lane.map(ExprOp::ADD, kexprAdd, nullptr, "vendor::Add");
    lane.reject(ExprOp::TRUNC, "the vendor has no truncation op");
    lane.seal(kEngineVendor);
    return lane;
  }();
  return table;
}
"""

LOWERING_REJECT = """
const ExprLaneTable<Lane>& loweringTable() {
  static const ExprLaneTable<Lane> table = [] {
    ExprLaneTable<Lane> lane;
    lane.map(ExprOp::ADD, kexprAdd);
    lane.reject(ExprOp::TRUNC, "the target has no truncation op");
    lane.seal(kEngineLowering);
    return lane;
  }();
  return table;
}
"""


def evidence(source, composed=COMPOSED):
    return audit.compositeoutcome_evidence(audit.strip_comments(source), composed)


class VendorOpListCompositeOutcomeTest(unittest.TestCase):
    def test_reject_in_a_vendor_op_list_is_not_a_finding(self):
        self.assertEqual(evidence(VENDOR_LIST_REJECT), [])

    def test_same_line_in_a_lowering_table_is_a_finding(self):
        found = evidence(LOWERING_REJECT)
        self.assertEqual([what for _, what in found], ['reject(ExprOp::TRUNC)'])

    def test_the_declaration_is_read_from_the_same_table_definition_not_the_file(self):
        found = evidence(VENDOR_LIST_REJECT + LOWERING_REJECT)
        self.assertEqual([what for _, what in found], ['reject(ExprOp::TRUNC)'])
        self.assertGreater(found[0][0], VENDOR_LIST_REJECT.count('\n'),
                           'the finding must be the lowering table line, not the vendor list line')

    def test_supply_in_a_vendor_op_list_is_still_a_finding(self):
        source = VENDOR_LIST_REJECT.replace('lane.reject(ExprOp::TRUNC, "the vendor has no truncation op");',
                                            'lane.supply(ExprOp::TRUNC);')
        found = evidence(source)
        self.assertEqual([what for _, what in found], ['supply(ExprOp::TRUNC)'])

    def test_an_op_without_a_shared_composition_is_never_a_finding(self):
        self.assertEqual(evidence(LOWERING_REJECT, composed={'REMAINDER'}), [])

    def test_loop_form_is_exempt_in_a_vendor_list_and_counted_elsewhere(self):
        loop = 'for (ExprOp op : {ExprOp::TRUNC, ExprOp::REMAINDER}) lane.reject(op, "no op");'
        vendor = VENDOR_LIST_REJECT.replace('lane.reject(ExprOp::TRUNC, "the vendor has no truncation op");', loop)
        lowering = LOWERING_REJECT.replace('lane.reject(ExprOp::TRUNC, "the target has no truncation op");', loop)
        self.assertEqual(evidence(vendor), [])
        self.assertEqual(sorted(what for _, what in evidence(lowering)),
                         ['reject(ExprOp::REMAINDER)', 'reject(ExprOp::TRUNC)'])

    def test_a_closing_brace_inside_a_literal_does_not_end_the_table_definition(self):
        # The literal sits between the delegatingVendorOps() call and the reject(): read as code, its `}` would close
        # the block early and leave the reject() outside the vendor op list.
        string_literal = VENDOR_LIST_REJECT.replace(
            'lane.map(ExprOp::ADD, kexprAdd, nullptr, "vendor::Add");',
            'lane.map(ExprOp::ADD, kexprAdd, nullptr, "vendor::}");')
        char_literal = VENDOR_LIST_REJECT.replace(
            'lane.map(ExprOp::ADD, kexprAdd, nullptr, "vendor::Add");',
            "lane.map(ExprOp::ADD, kexprAdd, nullptr, \"vendor::Add\"); const char close = '}';")
        raw_literal = VENDOR_LIST_REJECT.replace(
            'lane.map(ExprOp::ADD, kexprAdd, nullptr, "vendor::Add");',
            'lane.map(ExprOp::ADD, kexprAdd, nullptr, R"x(vendor::})x");')
        for source in (string_literal, char_literal, raw_literal):
            self.assertEqual(evidence(source), [])

    def test_a_delegating_call_in_an_inner_block_does_not_cover_the_rest_of_the_table(self):
        source = """
        const ExprLaneTable<Lane>& table() {
          static const ExprLaneTable<Lane> table = [] {
            ExprLaneTable<Lane> lane;
            if (declare) {
              lane.delegatingVendorOps();
            }
            lane.reject(ExprOp::TRUNC, "no op");
            lane.seal(kEngineVendor);
            return lane;
          }();
          return table;
        }
        """
        self.assertEqual([what for _, what in evidence(source)], ['reject(ExprOp::TRUNC)'])

    def test_translation_macro_entry_form_stays_counted(self):
        source = VENDOR_LIST_REJECT + """
        #define SD_VENDOR_EXPR_TRANSLATIONS(MAP, REJECT, SUPPLY, COMPOSE) \\
          REJECT(TRUNC, "no op")
        """
        found = evidence(source)
        self.assertEqual([what for _, what in found], ['reject(ExprOp::TRUNC)'])

    def test_a_comment_naming_the_call_does_not_declare_a_vendor_list(self):
        source = LOWERING_REJECT.replace('ExprLaneTable<Lane> lane;',
                                         'ExprLaneTable<Lane> lane;  // lane.delegatingVendorOps() would exempt it')
        self.assertEqual([what for _, what in evidence(source)], ['reject(ExprOp::TRUNC)'])

    @unittest.skipUnless(os.path.exists(OPENVINO_LANE), 'the OpenVINO lane is not in this tree')
    def test_the_openvino_table_is_a_vendor_list_that_rejects_trunc(self):
        with open(OPENVINO_LANE, encoding='utf-8') as handle:
            text = handle.read()
        stripped = audit.strip_comments(text)
        self.assertTrue(audit.DELEGATING_VENDOR_OPS.search(stripped), 'the OpenVINO table declares delegatingVendorOps()')
        self.assertRegex(stripped, r'\.\s*reject\s*\(\s*ExprOp::TRUNC\b')
        self.assertEqual(audit.compositeoutcome_evidence(stripped, COMPOSED), [])


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Tests for coverage_source.py.

Fixture tests build tiny inline sources for each table idiom.  Real-tree tests
assert only structural facts that hold by construction; they never hard-code
per-lane verdict counts.
"""
import sys

sys.dont_write_bytecode = True

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import coverage_source as cs  # noqa: E402

# v8: DL4J_COVSRC_TEST_REPO lets the suite run from a copy outside the repository (the default is unchanged)
REPO = os.path.abspath(os.environ.get("DL4J_COVSRC_TEST_REPO") or os.path.join(HERE, "..", ".."))


def make_facts(expr=("A", "B", "C", "D", "E", "F", "G"), libm=("C", "D"), composite=("E",), central=("F",),
               tensor=("WIDEN", "PERMUTE", "PAD", "READ"), presentation=None, optional=("PAD",)):
    f = cs.Facts()
    f.expr = list(expr)
    f.tensor = list(tensor)
    f.monoid = ["SUM", "MOMENTS"]
    f.libm = {o: "fixture:1" for o in libm}
    f.composite = {o: "fixture:2" for o in composite}
    f.central = {o: "fixture:3" for o in central}
    f.engine_consts = {"kEngineFoo": "foo"}
    f.engines = ["foo"]
    f.presentation = presentation if presentation is not None else {
        "presentsPositions": (["PERMUTE"], "KernelTemplates.h:9")}
    f.presentation_helpers = {"rejectPositional": "presentsPositions"}
    f.tensor_optional = {o: "KernelTemplates.h:10" for o in optional}
    return f


def read_fixture(files, kind="expr", facts=None, main="lane.cpp"):
    """Scan the first table of `kind` sealed for engine 'foo' in files[main]."""
    facts = facts or make_facts()
    sources = {name: cs.SourceFile(name, text) for name, text in files.items()}
    macros = cs.Macros(list(sources.values()))
    regions = [r for r in cs.find_regions(sources[main], kind, facts.engine_consts) if r.engine == "foo"]
    assert regions, "fixture has no sealed region"
    sc = cs.scan_region(regions[0], macros, facts, kind)
    table, unnamed = cs.build_table(sc, kind, facts)
    return table, sc, regions[0], unnamed


class StripCommentsTest(unittest.TestCase):
    def test_comments_removed_lines_kept(self):
        text = 'a // lane.map(ExprOp::FAKE, x)\nb /* lane.compose(ExprOp::FAKE2)\n  still */ c\n"// keep" \'x\'\n'
        out = cs.strip_comments(text)
        self.assertEqual(len(out), len(text))
        self.assertEqual(out.count("\n"), text.count("\n"))
        self.assertNotIn("FAKE", out)
        self.assertIn('"// keep"', out)
        self.assertIn("a ", out)
        self.assertIn("c", out.splitlines()[2])

    def test_line_continuation_in_line_comment(self):
        text = "x // one \\\n lane.map(ExprOp::FAKE, f)\ny\n"
        self.assertNotIn("FAKE", cs.strip_comments(text))

    def test_raw_string_body_blanked(self):
        text = 'auto s = R"x(\n#if BOGUS\nlane.map(ExprOp::FAKE, f)\n)x";\nint k;\n'
        out = cs.strip_comments(text)
        self.assertEqual(len(out), len(text))
        self.assertNotIn("FAKE", out)
        self.assertNotIn("BOGUS", out)
        self.assertIn("int k;", out)


class StatementCallTest(unittest.TestCase):
    def test_calls_across_lines_and_chains(self):
        text = """
        void f() {
          ExprLaneTable<L> lane;
          lane.map(ExprOp::A,
                   kexprA,
                   admitA)
              .compose(ExprOp::B);
          lane.seal(kernelspec::kEngineFoo);
        }
        """
        table, sc, region, unnamed = read_fixture({"lane.cpp": text})
        a, b = table["A"], table["B"]
        self.assertEqual(a["verdict"], cs.TRANSLATED)
        self.assertEqual(a["statement"], "kexprA")
        self.assertEqual(a["admission"], "admitA")
        self.assertEqual(b["verdict"], cs.COMPOSED)
        self.assertTrue(a["line"].startswith("lane.cpp:"))
        self.assertEqual(a["line"], "lane.cpp:4")  # the line of the `.map(` call itself
        self.assertEqual(b["line"], "lane.cpp:7")

    def test_comments_with_fake_calls_ignored(self):
        text = """
        ExprLaneTable<L> lane;
        // lane.map(ExprOp::C, fake);
        /* lane.compose(ExprOp::C);
           lane.supply(ExprOp::D); */
        lane.map(ExprOp::A, real);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, _sc, _r, unnamed = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED)
        # C and D are libm ops the table never named: they are unnamed, not translated by the fake comments
        self.assertIn("C", unnamed)
        self.assertIn("D", unnamed)
        self.assertNotEqual(table["C"]["verdict"], cs.COMPOSED)

    def test_unassigned_derived_central(self):
        text = """
        ExprLaneTable<L> lane;
        lane.map(ExprOp::A, f);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, _sc, _r, unnamed = read_fixture({"lane.cpp": text})
        self.assertEqual(table["E"]["verdict"], cs.DERIVED_BY_SEAL)
        self.assertEqual(table["F"]["verdict"], cs.CENTRAL)
        self.assertEqual(table["G"]["verdict"], cs.UNASSIGNED)
        self.assertEqual(table["B"]["verdict"], cs.UNASSIGNED)
        self.assertEqual(sorted(unnamed), ["B", "C", "D", "E", "F", "G"])

    def test_central_wins_over_a_table_naming(self):
        text = """
        ExprLaneTable<L> lane;
        lane.supply(ExprOp::F);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["F"]["verdict"], cs.CENTRAL)
        self.assertEqual(table["F"]["table_verdict"], cs.SUPPLIED)

    def test_supply_on_admission_decline(self):
        text = """
        ExprLaneTable<L> lane;
        lane.map(ExprOp::A, stmt, admit).supplyOnAdmissionDecline(ExprOp::A);
        lane.map(ExprOp::B, stmt, admit);
        lane.supply(ExprOp::G);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED_OR_SUPPLIED)
        self.assertEqual(table["B"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["G"]["verdict"], cs.SUPPLIED)

    def test_decline_in_a_separate_statement(self):
        text = """
        ExprLaneTable<L> lane;
        lane.map(ExprOp::A, stmt, admit);
        lane.supplyOnAdmissionDecline(ExprOp::A);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED_OR_SUPPLIED)


class LoopTest(unittest.TestCase):
    def test_range_for_over_braced_list_and_named_array(self):
        text = """
        ExprLaneTable<L> lane;
        constexpr ExprOp exact[] = {ExprOp::A, ExprOp::B};
        for (ExprOp op : exact) lane.map(op, kexprExact);
        for (ExprOp op : {ExprOp::G, ExprOp::E}) { lane.compose(op); }
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["statement"], "kexprExact")
        self.assertEqual(table["B"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["G"]["verdict"], cs.COMPOSED)
        self.assertEqual(table["E"]["verdict"], cs.COMPOSED)

    def test_libm_loop_with_exclusion_array_and_continue(self):
        text = """
        ExprLaneTable<L> lane;
        constexpr ExprOp skip[] = {ExprOp::D};
        for (int ordinal = 0; ordinal < sd::kernelspec::kExprOpCount; ++ordinal) {
          const auto op = static_cast<ExprOp>(ordinal);
          if (!sd::kernelspec::exprMathFunction(op) ||
              std::find(std::begin(skip), std::end(skip), op) != std::end(skip))
            continue;
          lane.map(op, libmStatement);
        }
        lane.map(ExprOp::D, explicitD);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["C"]["verdict"], cs.LIBM)
        self.assertEqual(table["C"]["via"], "libm loop")
        self.assertEqual(table["C"]["statement"], "libmStatement")
        self.assertFalse(table["C"]["conditional"])
        self.assertEqual(table["D"]["verdict"], cs.TRANSLATED)  # excluded from the loop, mapped explicitly
        self.assertEqual(table["D"]["statement"], "explicitD")
        self.assertEqual(table["A"]["verdict"], cs.UNASSIGNED)

    def test_libm_loop_in_if_form(self):
        text = """
        ExprLaneTable<L> lane;
        for (int op = 0; op < kernelspec::kExprOpCount; ++op)
          if (kernelspec::exprMathFunction(static_cast<ExprOp>(op))) lane.map(static_cast<ExprOp>(op), S);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["C"]["verdict"], cs.LIBM)
        self.assertEqual(table["D"]["verdict"], cs.LIBM)
        self.assertEqual(table["A"]["verdict"], cs.UNASSIGNED)

    def test_conditional_branches_keep_verdict_and_record_alternatives(self):
        text = """
        ExprLaneTable<L> lane;
        if (device().type == Device::cpu) {
          lane.map(ExprOp::A, cpuStmt);
        } else {
          lane.compose(ExprOp::A);
          lane.supply(ExprOp::B);
        }
        lane.seal(kernelspec::kEngineFoo);
        """
        table, *_ = read_fixture({"lane.cpp": text})
        # branches that land in different verdict classes make the cell CONDITIONAL; the verdict of the main branch is
        # kept as main_verdict (an op registered under one condition only has the complement branch UNASSIGNED)
        a = table["A"]
        self.assertEqual(a["verdict"], cs.CONDITIONAL)
        self.assertEqual(a["main_verdict"], cs.TRANSLATED)
        self.assertTrue(a["conditional"])
        self.assertTrue(a["via"].startswith("conditional: device().type == Device::cpu"))
        self.assertEqual([x["verdict"] for x in a["alternatives"]], [cs.COMPOSED])
        self.assertEqual([b["verdict"] for b in a["branches"]], [cs.TRANSLATED, cs.COMPOSED])
        b = table["B"]
        self.assertEqual(b["verdict"], cs.CONDITIONAL)
        self.assertEqual(b["main_verdict"], cs.SUPPLIED)
        self.assertTrue(b["conditional"])
        self.assertEqual([x["verdict"] for x in b["branches"]], [cs.SUPPLIED, cs.UNASSIGNED])


class TableDrivenDeclarationTest(unittest.TestCase):
    """A lane declares a vendor op list from a TABLE OF ROWS (OpenVinoKernelExprLane.cpp: `static const VendorExprOp
    kDirect[] = {{ExprOp::NEG, "ov::op::v0::Negative"}, ...}; for (const VendorExprOp& entry : kDirect)
    lane.map(entry.op, kexprDirect, nullptr, entry.vendorOp);`) or from a standard container (MlxKernelExprLane.cpp:
    `const std::vector<ExprOp> direct = {...}`).  A reader that cannot name the operations of such a loop reports them as
    unassigned -- "the lane does not implement them" -- so the OpenVINO lane read 483 -> 59 implemented rows; the forms
    are read, and a form the reader still cannot read refuses the lane instead of reporting its operations unassigned."""

    ROWS = """
        ExprLaneTable<L> lane;
        struct VendorExprOp {
          ExprOp op;
          const char* vendorOp;
        };
        static const VendorExprOp kDirect[] = {
            {ExprOp::A, "ov::op::A"}, {ExprOp::B, "ov::op::B"},
            // a row after a comment
            {ExprOp::G, "ov::op::G"}};
        for (const VendorExprOp& entry : kDirect) lane.map(entry.op, kexprDirect, nullptr, entry.vendorOp);
        lane.seal(kernelspec::kEngineFoo);
        """

    def test_a_loop_over_a_table_of_rows_declares_every_row(self):
        table, sc, *_ = read_fixture({"lane.cpp": self.ROWS})
        for op in ("A", "B", "G"):
            self.assertEqual(table[op]["verdict"], cs.TRANSLATED, op)
            self.assertEqual(table[op]["statement"], "kexprDirect", op)
            self.assertEqual(table[op]["via"], "for-loop: lane.map", op)
            self.assertIsNone(table[op]["admission"], op)
        self.assertEqual(table["C"]["verdict"], cs.UNASSIGNED)
        self.assertEqual(sc.unread, [])
        self.assertEqual(sc.unresolved, [])

    def test_every_member_the_call_names_is_that_rows_own(self):
        text = """
        ExprLaneTable<L> lane;
        struct Row { ExprOp op; Admit admission; };
        static const Row kRows[] = {{ExprOp::A, admitA}, {ExprOp::B, nullptr}};
        for (const auto& entry : kRows) lane.map(entry.op, kexprRow, entry.admission);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["admission"], "admitA")
        self.assertIsNone(table["B"]["admission"])  # nullptr: no admission predicate
        self.assertEqual(sc.unread, [])

    def test_a_row_loop_under_a_condition_keeps_the_condition(self):
        text = """
        ExprLaneTable<L> lane;
        struct Row { ExprOp op; const char* vendorOp; };
        static const Row kRows[] = {{ExprOp::A, "x"}, {ExprOp::B, "y"}};
        if (deviceIsGpu()) {
          for (const Row& entry : kRows) lane.map(entry.op, kexprGpu, nullptr, entry.vendorOp);
        }
        lane.map(ExprOp::A, kexprCpu);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["B"]["verdict"], cs.CONDITIONAL)  # registered under the condition only
        self.assertEqual(table["B"]["main_verdict"], cs.TRANSLATED)
        self.assertEqual(table["B"]["conds"], ["deviceIsGpu()"])
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED)  # translated under the row loop's condition and without
        self.assertEqual(len(table["A"]["alternatives"]), 1)
        self.assertEqual(sc.unread, [])

    def test_standard_containers_of_operations_are_op_lists(self):
        text = """
        ExprLaneTable<L> lane;
        const std::vector<ExprOp> direct = {ExprOp::A, ExprOp::B};
        const std::array<ExprOp, 1> composed = {ExprOp::G};
        for (ExprOp op : direct) lane.map(op, kexprDirect);
        for (ExprOp op : composed) lane.compose(op);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["B"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["G"]["verdict"], cs.COMPOSED)
        self.assertEqual(sc.unread, [])

    def test_a_sized_c_array_is_an_op_list(self):
        text = """
        ExprLaneTable<L> lane;
        static const ExprOp kOps[3] = {ExprOp::A, ExprOp::B, ExprOp::G};
        for (ExprOp op : kOps) lane.map(op, kexprDirect);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual([table[op]["verdict"] for op in ("A", "B", "G")], [cs.TRANSLATED] * 3)
        self.assertEqual(sc.unread, [])

    def test_a_loop_over_a_table_the_reader_cannot_read_is_recorded_as_unread(self):
        text = """
        ExprLaneTable<L> lane;
        for (const auto& entry : kDeclaredElsewhere) lane.map(entry.op, kexprDirect);
        lane.seal(kernelspec::kEngineFoo);
        """
        table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(len(sc.unread), 2, sc.unread)
        self.assertIn("kDeclaredElsewhere", sc.unread[0][1])
        self.assertIn("entry.op", sc.unread[1][1])
        self.assertEqual(table["A"]["verdict"], cs.UNASSIGNED)  # nothing was read for it: read_lane refuses the lane

    def test_a_row_naming_no_operation_literal_is_unread(self):
        text = """
        ExprLaneTable<L> lane;
        struct Row { ExprOp op; const char* vendorOp; };
        static const Row kRows[] = {{ExprOp::A, "x"}, {computedOp(), "y"}};
        for (const Row& entry : kRows) lane.map(entry.op, kexprRow, nullptr, entry.vendorOp);
        lane.seal(kernelspec::kEngineFoo);
        """
        _table, sc, *_ = read_fixture({"lane.cpp": text})
        self.assertEqual(len(sc.unread), 1, sc.unread)
        self.assertIn("entry.op", sc.unread[0][1])

    def test_struct_members_and_rows(self):
        self.assertEqual(cs.struct_members(" ExprOp op; const char* vendorOp; bool flag = false; "),
                         ["op", "vendorOp", "flag"])
        self.assertEqual(cs.struct_members("ExprOp a, b; bool before(const Row& other) const; int n{3};"),
                         ["a", "b", "n"])  # a member function declaration is no column
        rows = cs.read_rows(["op", "vendorOp"], '{ExprOp::A, "x, y"}, {ExprOp::B},')
        self.assertEqual(rows, [{"op": "ExprOp::A", "vendorOp": '"x, y"'}, {"op": "ExprOp::B"}])
        self.assertIsNone(cs.read_rows(["op"], "ExprOp::A, ExprOp::B"))
        self.assertEqual(cs.row_arguments(["entry.op", "k", "entry . vendorOp", "other.op"], "entry",
                                          {"op": "ExprOp::A", "vendorOp": '"v"'}),
                         ["ExprOp::A", "k", '"v"', "other.op"])

    def test_a_lane_with_an_unread_declaration_is_not_read(self):
        real = cs.scan_region

        def scan_with_an_unread_declaration(region, macros, facts, kind):
            sc = real(region, macros, facts, kind)
            if kind == "expr":
                sc.unread.append(("cpu/MlxKernelExprLane.cpp:1", "range-for over unreadable list: kInjected"))
            return sc

        with mock.patch.object(cs, "scan_region", side_effect=scan_with_an_unread_declaration):
            with self.assertRaises(cs.LocatorError) as ctx:
                cs.read_lane(REPO, "mlx")
        self.assertIn("mlx", str(ctx.exception))
        self.assertIn("kInjected", str(ctx.exception))
        self.assertIn("cannot be read", str(ctx.exception))


class TableDrivenRealTreeTest(unittest.TestCase):
    """Over the real tree: every lane's tables are read in full -- no declaration names its operation through a form the
    reader cannot resolve (read_lane raises for one, so reading all of them is the assertion)."""

    def test_no_lane_declares_an_operation_the_reader_cannot_name(self):
        lanes = cs.read_all_lanes(REPO)
        self.assertTrue(lanes)
        for engine, lane in lanes.items():
            self.assertNotEqual(lane["status"], cs.NOT_READ, engine)
            unread = [w for w in lane["unresolved"] if "operation argument not resolvable" in w
                      or "range-for over unreadable list" in w]
            self.assertEqual(unread, [], engine)


class XMacroTest(unittest.TestCase):
    HEADER = r"""
    #ifndef FIXTURE_H
    #define FIXTURE_H
    // MAP(op, statement) COMPOSE(op) LIBM(statement)   MAP(FAKE, nope)
    #define XTABLE(LANE, MAP, COMPOSE, LIBM) \
      MAP(A, typedPrimitive<kexprA>, admit<LANE>) \
      /* MAP(G, hidden) */ \
      COMPOSE(B) COMPOSE(E) \
      LIBM(typedPrimitive<kexprLibm>) \
      MAP(G, kexprG, nullptr)
    #define XTENSOR(EMIT, EXPAND) EMIT(WIDEN, kexprWiden) EXPAND(READ)
    #endif
    """
    CPP = r"""
    #include "x.h"
    void build() {
      ExprLaneTable<Lane> lane;
    #define M_MAP(OP, STATEMENT, ADMISSION) lane.map(ExprOp::OP, STATEMENT, ADMISSION);
    #define M_COMPOSE(OP) lane.compose(ExprOp::OP);
    #define M_LIBM(STATEMENT) \
        for (int op = 0; op < kernelspec::kExprOpCount; ++op) \
          if (kernelspec::exprMathFunction(static_cast<ExprOp>(op))) \
            lane.map(static_cast<ExprOp>(op), STATEMENT);
        XTABLE(RealLane, M_MAP, M_COMPOSE, M_LIBM)
    #undef M_MAP
    #undef M_COMPOSE
    #undef M_LIBM
      lane.seal(kernelspec::kEngineFoo);
    }
    """

    def test_xmacro_with_continuations_comments_and_libm(self):
        table, sc, region, unnamed = read_fixture({"lane.cpp": self.CPP, "x.h": self.HEADER})
        self.assertEqual(table["A"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["A"]["statement"], "typedPrimitive<kexprA>")
        self.assertEqual(table["A"]["admission"], "admit<RealLane>")
        self.assertEqual(table["A"]["line"], "x.h:6")  # the entry's own line in the header
        self.assertEqual(table["A"]["via"], "MAP entry of XTABLE")
        self.assertEqual(table["B"]["verdict"], cs.COMPOSED)
        self.assertEqual(table["E"]["verdict"], cs.COMPOSED)
        self.assertEqual(table["C"]["verdict"], cs.LIBM)
        self.assertTrue(table["C"]["via"].startswith("libm loop"))
        self.assertEqual(table["G"]["statement"], "kexprG")
        self.assertIsNone(table["G"]["admission"])
        self.assertEqual(table["G"]["line"], "x.h:10")
        self.assertEqual(sc.macro_sites.get("XTABLE"), 1)

    def test_tensor_xmacro_and_helper_presentation(self):
        cpp = r"""
        void build() {
          TensorLaneTable<Lane> t;
        #define M_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, STATEMENT);
        #define M_EXPAND(OP) t.expand(TensorOp::OP);
          XTENSOR(M_EMIT, M_EXPAND)
        #undef M_EMIT
        #undef M_EXPAND
          kernelspec::rejectPositional(t, "a", "b");
          t.seal(kernelspec::kEngineFoo);
        }
        """
        table, sc, region, unnamed = read_fixture({"lane.cpp": cpp, "x.h": self.HEADER}, kind="tensor")
        self.assertEqual(table["WIDEN"]["verdict"], cs.TRANSLATED)
        self.assertEqual(table["READ"]["verdict"], cs.COMPOSED)
        # presentation helper read from the (fixture) KernelTemplates facts, not hard-coded in the reader
        self.assertEqual(table["PERMUTE"]["verdict"], cs.COMPOSED)
        self.assertIn("presentation-bound", table["PERMUTE"]["via"])
        self.assertEqual(table["PAD"]["verdict"], cs.REJECTED)

    def test_guard_and_twin_atoms(self):
        text = "#ifdef HAVE_A\n#if HAVE_B && X\nint a;\n#endif\nint b;\n#else\nint c;\n#endif\nint d;\n"
        src = cs.SourceFile("g.cpp", text)
        off_a = text.index("int a;")
        off_b = text.index("int b;")
        off_c = text.index("int c;")
        off_d = text.index("int d;")
        self.assertEqual(src.guard_at(off_a), ("defined(HAVE_A)", "HAVE_B && X"))
        self.assertEqual(src.guard_at(off_b), ("defined(HAVE_A)",))
        self.assertEqual(src.guard_at(off_c), ("!(defined(HAVE_A))",))
        self.assertEqual(src.guard_at(off_d), ())

    def test_macro_undef_and_scoping(self):
        text = "#define M(X) one(X)\nint a;\n#undef M\nint b;\n"
        src = cs.SourceFile("m.cpp", text)
        macros = cs.Macros([src])
        self.assertIsNotNone(macros.lookup("M", src, text.index("int a;")))
        self.assertIsNone(macros.lookup("M", src, text.index("int b;")))


class UniverseFixtureTest(unittest.TestCase):
    def test_enum_reader_strips_comments_and_initializers(self):
        text = "enum class T : int {\n  A = 0,  // first\n  /* c */ B,\n  C = 5,\n};\n"
        self.assertEqual(cs.read_enum(cs.SourceFile("e.h", text), "T"), ["A", "B", "C"])

    def test_parse_decl_lines_and_census_json(self):
        text = "x\nPRIMITIVE_DECL acl EXPR add TRANSLATED\nPRIMITIVE_DECL acl TENSOR WIDEN COMPOSED\n"
        d = cs.parse_decl_lines(text)
        self.assertEqual(d["acl"]["EXPR"]["add"], "TRANSLATED")
        self.assertEqual(d["acl"]["TENSOR"]["WIDEN"], "COMPOSED")
        blob = json.dumps({"primitiveDeclarationReport": text})
        self.assertEqual(cs.parse_decl_lines(blob), d)


class RealTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = cs.read_facts(REPO)
        cls.lanes = cs.read_all_lanes(REPO)

    def _read(self, rel):
        with open(os.path.join(REPO, "libnd4j", "include", "graph", rel), encoding="utf-8", errors="replace") as f:
            return f.read()

    def test_universe_sizes_equal_enumerator_counts(self):
        uni = cs.read_universe(REPO)

        def independent_count(rel, name):
            text = re.sub(r"//[^\n]*|/\*.*?\*/", "", self._read(rel), flags=re.S)
            body = re.search(r"enum\s+class\s+" + name + r"\b[^{;]*\{(.*?)\}", text, re.S).group(1)
            return len(re.findall(r"(?:^|,)\s*([A-Z][A-Z0-9_]*)\s*(?:=[^,]*)?(?=,|$)", body.strip()))

        self.assertEqual(len(uni["expr"]), independent_count("kernelspec/KernelExpr.h", "ExprOp"))
        # TensorOp is defined with the lane tables (KernelLaneTables.h, which KernelTemplates.h includes)
        self.assertEqual(len(uni["tensor"]), independent_count("kernelspec/KernelLaneTables.h", "TensorOp"))
        self.assertEqual(len(uni["monoid"]), independent_count("kernelspec/ReduceContract.h", "ReduceMonoid"))
        for k in ("expr", "tensor", "monoid"):
            self.assertGreater(len(uni[k]), 0)
            self.assertEqual(len(set(uni[k])), len(uni[k]))

    def test_every_engine_named_in_the_emitter_header_is_returned(self):
        header = re.sub(r"//[^\n]*", "", self._read("kernelspec/KernelExprEmitter.h"))
        named = re.findall(r'\bkEngine\w+\s*=\s*"([^"]+)"', header)
        self.assertGreaterEqual(len(named), 1)
        self.assertEqual(list(self.lanes.keys()), named)
        for engine in named:
            self.assertEqual(self.lanes[engine]["engine"], engine)

    def test_no_empty_expr_table_unless_not_read(self):
        for engine, lane in self.lanes.items():
            if lane.get("status") == cs.NOT_READ:
                self.assertTrue(all(c["verdict"] == cs.NOT_READ for c in lane["expr"].values()), engine)
                continue
            named = [c for c in lane["expr"].values() if c["verdict"] in
                     (cs.TRANSLATED, cs.COMPOSED, cs.SUPPLIED, cs.TRANSLATED_OR_SUPPLIED, cs.LIBM)]
            self.assertTrue(named, "engine %s has an empty expr table" % engine)
            self.assertTrue(lane["sources"], engine)

    def test_every_op_in_every_table_is_a_universe_member_and_tables_are_total(self):
        for engine, lane in self.lanes.items():
            self.assertEqual(set(lane["expr"]), set(self.facts.expr), engine)
            self.assertEqual(set(lane["tensor"]), set(self.facts.tensor), engine)
            self.assertTrue(set(lane["unassigned_expr"]) <= set(self.facts.expr), engine)
            self.assertTrue(set(lane.get("monoids", {}).get("verdicts", {})) <= set(self.facts.monoid), engine)
            for cell in list(lane["expr"].values()) + list(lane["tensor"].values()):
                self.assertIn(cell["verdict"], cs.VERDICT_LETTER)
                for alt in cell["alternatives"]:
                    self.assertIn(alt["verdict"], cs.VERDICT_LETTER)

    def test_every_monoid_carries_the_accumulator_free_verdict(self):
        """legality(REDUCE, monoid) -- the question of a call whose own REDUCE expands (ProgramFold::accumulatorAsked
        false) -- is answered under ANY for every monoid of every lane with a monoid section, next to the dtype keys."""
        for engine, lane in self.lanes.items():
            verdicts = (lane.get("monoids") or {}).get("verdicts") or {}
            for monoid, by_acc in verdicts.items():
                self.assertIn(cs.ANY_ACC, by_acc, "%s %s" % (engine, monoid))
                self.assertNotIn(cs.ANY_ACC, lane["monoids"]["accumulators"], engine)

    def test_accumulator_free_verdict_is_the_two_argument_legality(self):
        """On an unconditional lane that EMITs or EXPANDs REDUCE, ANY is TRANSLATED / COMPOSED exactly when the lane does
        not supplyMonoid(m) (KernelLaneTables.h legality(TensorOp, ReduceMonoid)), and SUPPLIED:MONOID otherwise: the
        accumulator-keyed clauses (coversMonoid, the coupled-state decline, the float-comparison flush) are not asked."""
        seen = 0
        for engine, lane in self.lanes.items():
            mon = lane.get("monoids") or {}
            reduce_cells = mon.get("reduce") or []
            if mon.get("atoms") or len(reduce_cells) != 1 or reduce_cells[0]["mode"] not in ("emit", "expand"):
                continue
            supplied = set(d["monoid"] for d in mon["declarations"]["supplyMonoid"] if not d["when"])
            want = cs.TRANSLATED if reduce_cells[0]["mode"] == "emit" else cs.COMPOSED
            for monoid, by_acc in mon["verdicts"].items():
                got = by_acc[cs.ANY_ACC]["verdict"]
                self.assertEqual(got, "SUPPLIED:MONOID" if monoid in supplied else want, "%s %s" % (engine, monoid))
                seen += 1
        self.assertGreater(seen, 0, "no unconditional EMIT/EXPAND REDUCE lane was read")

    def test_every_decided_cell_carries_an_existing_file_and_line(self):
        for engine, lane in self.lanes.items():
            if lane.get("status") == cs.NOT_READ:
                continue
            for key in ("expr", "tensor"):
                for op, cell in lane[key].items():
                    if cell["verdict"] == cs.UNASSIGNED:
                        continue
                    m = re.match(r"(.+?):(\d+)", cell["line"] or "")
                    self.assertIsNotNone(m, "%s %s %s has no file:line" % (engine, key, op))
                    path = os.path.join(REPO, m.group(1))
                    self.assertTrue(os.path.isfile(path), path)
                    with open(path, encoding="utf-8", errors="replace") as f:
                        n = sum(1 for _ in f)
                    self.assertTrue(1 <= int(m.group(2)) <= n + 1, "%s:%s" % (m.group(1), m.group(2)))

    def test_lane_kind_comes_from_lanekind_cpp(self):
        text = self._read("kernelspec/impl/LaneKind.cpp")
        for engine, lane in self.lanes.items():
            self.assertIn(lane["kind"], ("LOWERING", "DELEGATION", "UNDECLARED"))
        self.assertIn("kEngineAcl", text)
        self.assertEqual(self.lanes["acl"]["kind"], "DELEGATION")
        self.assertEqual(self.lanes["triton"]["kind"], "LOWERING")

    def test_hexagon_is_confirmed_to_reuse_cpu_mlir_tables(self):
        hexa, cpu = self.lanes["hexagon"], self.lanes["cpu_mlir"]
        self.assertEqual(hexa.get("same_as"), "cpu_mlir")
        self.assertEqual({o: c["verdict"] for o, c in hexa["expr"].items()},
                         {o: c["verdict"] for o, c in cpu["expr"].items()})

    def test_central_and_libm_sets_come_from_text(self):
        for engine, lane in self.lanes.items():
            for op in self.facts.central:
                self.assertEqual(lane["expr"][op]["verdict"], cs.CENTRAL, (engine, op))
            for op, cell in lane["expr"].items():
                if cell["verdict"] == cs.LIBM:
                    self.assertIn(op, self.facts.libm, (engine, op))
                if cell["verdict"] == cs.DERIVED_BY_SEAL:
                    self.assertIn(op, self.facts.composite, (engine, op))

    def test_render_mentions_every_engine_and_op(self):
        text = cs.render_lanes(self.facts, self.lanes)
        for engine in self.lanes:
            self.assertIn(engine, text)
        for op in self.facts.expr + self.facts.tensor:
            self.assertIn("`%s`" % op, text)
        self.assertIn("Not decidable from text", text)
        self.assertIn("Primitive -> vendor statement", text)

    def test_compare_against_its_own_declarations_has_no_disagreement(self):
        lines = []
        names = self.facts.expr_names
        for engine, lane in self.lanes.items():
            for op, cell in lane["expr"].items():
                if cell["verdict"] in (cs.DERIVED_BY_SEAL, cs.CONDITIONAL):
                    continue   # compare_lanes counts both apart from agree / disagree
                native = {cs.TRANSLATED: "TRANSLATED", cs.LIBM: "TRANSLATED", cs.TRANSLATED_OR_SUPPLIED: "TRANSLATED",
                          cs.COMPOSED: "COMPOSED", cs.CENTRAL: "COMPOSED", cs.SUPPLIED: "SUPPLIED",
                          cs.UNASSIGNED: "NOT_TRANSLATED", cs.REJECTED: "NOT_TRANSLATED"}[cell["verdict"]]
                lines.append("PRIMITIVE_DECL %s EXPR %s %s" % (engine, names[op], native))
        report = cs.compare_decl(REPO, "\n".join(lines))
        self.assertRegex(report, r"TOTAL agree \d+, disagree 0,")
        self.assertNotIn("| text verdict |", report)
        # one injected disagreement is reported with engine, primitive, text verdict and native verdict
        bad = "\n".join(lines + ["PRIMITIVE_DECL triton EXPR add NOT_TRANSLATED"]).replace(
            "PRIMITIVE_DECL triton EXPR add TRANSLATED\n", "")
        report = cs.compare_decl(REPO, bad)
        self.assertIn("| triton | EXPR add | TRANSLATED | NOT_TRANSLATED |", report)

    def test_expr_name_map_is_read_from_the_exprOpName_switch(self):
        self.assertEqual(self.facts.expr_names["SCALAR_PARAM"], "scalar")
        self.assertEqual(self.facts.expr_names["CONST_F"], "const")
        self.assertEqual(self.facts.expr_names["CMP_LT"], "lt")
        self.assertEqual(set(self.facts.expr_names), set(self.facts.expr))

    def test_cli_writes_markdown_and_json_atomically(self):
        with tempfile.TemporaryDirectory() as d:
            md = os.path.join(d, "out", "lanes.md")
            js = os.path.join(d, "out", "lanes.json")
            self.assertEqual(cs.main(["lanes", "--out", md, "--json", js, "--repo", REPO]), 0)
            self.assertTrue(os.path.getsize(md) > 0)
            with open(js, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(list(data["lanes"].keys()), data["engines"])
            self.assertEqual([f for f in os.listdir(os.path.dirname(md)) if f.startswith(".tmp-")], [])


class NonScalarProofTest(unittest.TestCase):
    """v8: one-way proofs that a spelled vendor type is not an arithmetic scalar (_NonScalarProof, reached through _ref_cmp and
    _f_bridge).  A proof may only turn UNDECIDABLE into "different types"; it never proves "same" and never decides HOLDS."""

    def _lr(self, files):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = os.path.join(td.name, "libnd4j", "include", "graph")
        for rel, text in files.items():
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return cs._LaneReader(td.name)

    @staticmethod
    def _at(rel, text, needle):
        return "libnd4j/include/graph/%s:%d" % (rel, text[:text.index(needle)].count("\n") + 1)

    def _cmp(self, lr, value_text, index_text="LongType"):
        """_ref_cmp(Value, Index) and _ref_cmp(Index, Value): both orders must agree."""
        a = lr.res.resolve_text(value_text, None, None, 0, "")
        b = lr.res.resolve_text(index_text, None, None, 0, "")
        r1, r2 = lr._ref_cmp(a, b), lr._ref_cmp(b, a)
        self.assertIs(r1[0], r2[0])
        return r1

    def _bridge(self, files, lane_src):
        files = dict(files)
        files["lane.cpp"] = lane_src
        lr = self._lr(files)
        decl = lr.idx.decls("Lane")[0]
        inst = lr.res.instantiate(decl, None, None, None, 0, "").inst
        lane = {"Value": lr.lane_type(inst, "Value"), "Index": lr.lane_type(inst, "Index")}
        return lr, lr._f_bridge(inst, lane)

    LANE = "struct Lane {\n  using Value = vend::tensor;\n  using Index = LongType;\n};\n"
    USE = "void g(const vend::tensor& t) {\n  t.size();\n}\n"

    # ---- (a) nested-name-specifier ----------------------------------------------------------------------------------------
    def test_a_nested_name_specifier_through_a_namespace_alias(self):
        # v9 (deliberate change of a v8 test): v8 put the use in ANOTHER file (b.cpp) and the namespace alias counted tree-wide.  The alias
        # now counts only in its own file after its definition, so the use moves into the header, after the definition.
        hdr = "namespace vend = ext::graph;\nusing V = vend::tensor;\n"
        use = "void f() {\n  auto k = vend::tensor::kind::f32;\n}\n"
        r, why, where = self._cmp(self._lr({"h.h": hdr + use}), "V")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("h.h", hdr + use, "vend::tensor::kind"))
        self.assertIn("`vend::tensor::kind` at " + where, why)
        self.assertIn("nested-name-specifier", why)
        self.assertIn("namespace alias vend = ext::graph at " + self._at("h.h", hdr, "namespace vend"), why)
        # the type alias V is not what the cited site is written with, so it is not in the detail (v8 listed every alias)
        self.assertNotIn("type alias V", why)
        # a site written with V in its own file after its definition cites the type alias
        r, why, where = self._cmp(self._lr({"h.h": hdr + "V::kind k;\n"}), "V")
        self.assertIs(r, False)
        self.assertIn("type alias V = vend::tensor at " + self._at("h.h", hdr, "using V"), why)

    def test_a_the_fully_qualified_spelling_is_the_same_evidence_as_the_namespace_alias(self):
        hdr = "namespace vend = ext::graph;\n"
        use = "void f() {\n  auto k = ext :: graph::tensor::kind::f32;\n}\n"
        r, why, where = self._cmp(self._lr({"h.h": hdr, "b.cpp": use}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "ext :: graph"))

    def test_a_a_type_alias_of_the_spelling_qualifying_a_name_is_evidence(self):
        use = "using V = vend::tensor;\nV::size_type n;\n"
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "V")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "V::size_type"))

    def test_a_a_vendor_template_id_qualifying_a_name_is_evidence(self):
        use = "using V = ext::Out<ext::Node>;\nvoid f() { ext::Out<ext::Node>::type x; }\n"
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "V")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "ext::Out<ext::Node>::type"))

    # ---- (b) member access ------------------------------------------------------------------------------------------------
    def test_b_parameter_used_with_dot_in_the_same_body(self):
        r, why, where = self._cmp(self._lr({"b.cpp": self.USE}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", self.USE, "t.size"))
        self.assertIn("`t` is declared `const vend::tensor& t` at " + self._at("b.cpp", self.USE, "const vend"), why)
        self.assertIn("used as `t.size` at " + where, why)

    def test_b_local_pointer_used_with_arrow(self):
        use = "void g() {\n  vend::tensor* p = make();\n  p->size();\n}\n"
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "p->size"))

    def test_b_constructor_parameter_through_an_alias_and_an_initialiser_list(self):
        use = ("using V = vend::tensor;\nstruct S {\n  S(const V& value, int k) : base({value}), k_(k) {\n"
               "    if (value.dtype() != 1) {}\n  }\n};\n")
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "value.dtype"))

    def test_b_range_for_variable(self):
        use = "void g(const std::vector<vend::tensor>& ts) {\n  for (const vend::tensor& t : ts) {\n    t.size();\n  }\n}\n"
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "t.size"))

    def test_b_ordinary_uses_of_the_name_do_not_count_as_declarations(self):
        use = ("int g(const vend::tensor& t, int a) {\n  if (!t.empty()) return t.size();\n  h(a, t);\n  x = *t;\n"
               "  return a * 2;\n}\n")
        r, why, where = self._cmp(self._lr({"b.cpp": use}), "vend::tensor")
        self.assertIs(r, False)
        self.assertEqual(where, self._at("b.cpp", use, "t.empty"))

    # ---- negatives: the answer stays UNDECIDABLE ---------------------------------------------------------------------------
    def test_no_evidence_stays_undecidable(self):
        r, why, where = self._cmp(self._lr({"b.cpp": "using Value = ext::scalar_t;\next::scalar_t x = 1;\n"}), "ext::scalar_t")
        self.assertIsNone(r)
        self.assertIn("cannot prove to be different types", why)

    def test_an_arithmetic_alias_without_member_use_stays_undecidable(self):
        src = "using Idx = ext::index_t;\nvoid f(Idx n) { Idx m = n + 1; g(m); }\n"
        r, why, where = self._cmp(self._lr({"b.cpp": src}), "Idx")
        self.assertIsNone(r)
        # control: the same alias, now with a member access on a variable of the spelled type, is proven
        src += "void h(const ext::index_t& q) { q.count(); }\n"
        self.assertIs(self._cmp(self._lr({"b.cpp": src}), "Idx")[0], False)

    def test_an_alias_template_expanding_to_long_type_stays_undecidable(self):
        src = ("template <class T> using Idx = LongType;\nvoid f(const Idx<int>& v) { v.x(); }\n"
               "int k = Idx<int>::value;\n")
        r, why, where = self._cmp(self._lr({"b.cpp": src}), "Idx<int>")
        self.assertIsNone(r)
        self.assertIn("alias template", why)

    # Each refusal below is paired with a CONTROL: the same text with the blocker removed does prove "different", so the refusal is
    # the blocker's doing and not a proof that never fires.
    def test_a_same_named_variable_of_another_type_does_not_count(self):
        src = ("void a(const vend::tensor& value) { int n = 0; }\nvoid b(const Other& value) { value.size(); }\n"
               "void c() { Other value; value.size(); }\n")
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "vend::tensor")[0])
        control = src.replace("{ int n = 0; }", "{ value.size(); }")
        self.assertIs(self._cmp(self._lr({"b.cpp": control}), "vend::tensor")[0], False)

    def test_a_second_declaration_of_the_name_in_the_body_refuses_the_proof(self):
        for shadow in ("{ Other t; }", "auto f = [t = 1]() { return t; };", "auto [a, t] = p;", "for (int t = 0; t < 3; ++t) {}",
                       "int a, t;"):
            src = "void g(const vend::tensor& t) {\n  %s\n  t.size();\n}\n" % shadow
            self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "vend::tensor")[0], shadow)
        control = "void g(const vend::tensor& t) {\n  int a = 1;\n  t.size();\n}\n"
        self.assertIs(self._cmp(self._lr({"b.cpp": control}), "vend::tensor")[0], False)

    def test_a_use_in_another_function_does_not_count(self):
        src = "void a(const vend::tensor& t) {}\nvoid b() { t.size(); }\n"
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "vend::tensor")[0])
        self.assertIs(self._cmp(self._lr({"b.cpp": src.replace("{}", "{ t.size(); }")}), "vend::tensor")[0], False)

    def test_a_declaration_with_no_function_body_does_not_count(self):
        src = "void a(const vend::tensor& t);\nstruct S { vend::tensor t; };\nvoid b(S& s) { s.t.size(); }\n"
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "vend::tensor")[0])
        self.assertIs(self._cmp(self._lr({"b.cpp": src.replace("t);", "t) { t.size(); }")}), "vend::tensor")[0], False)

    def test_a_namespace_qualifier_is_not_a_nested_name_specifier_of_a_type(self):
        src = "namespace Foo { int x; }\nint y = Foo::x;\nusing V = Foo;\n"
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "V")[0])
        # control: Foo is not a namespace, so `Foo::x` qualifies a type
        self.assertIs(self._cmp(self._lr({"b.cpp": "int y = Foo::x;\nusing V = Foo;\n"}), "V")[0], False)
        src2 = "namespace ext { namespace Foo { int x; } }\nint y = ext::Foo::x;\n"
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src2}), "ext::Foo")[0])
        self.assertIs(self._cmp(self._lr({"b.cpp": "int y = ext::Foo::x;\n"}), "ext::Foo")[0], False)

    def test_a_template_parameter_name_is_not_evidence(self):
        src = "template <class T> struct W { typename T::value_type v; };\n"
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "T")[0])
        self.assertIs(self._cmp(self._lr({"b.cpp": "struct W { typename T::value_type v; };\n"}), "T")[0], False)

    def test_comments_and_string_literals_are_not_evidence(self):
        src = '// vend::tensor::kind in a comment\nconst char* s = "vend::tensor::x";\n/* void g(const vend::tensor& t) { t.f(); } */\n'
        self.assertIsNone(self._cmp(self._lr({"b.cpp": src}), "vend::tensor")[0])
        self.assertIs(self._cmp(self._lr({"b.cpp": src + "int k = vend::tensor::kind;\n"}), "vend::tensor")[0], False)

    def test_a_namespace_alias_with_two_targets_names_no_single_type(self):
        # v9 (deliberate change of a v8 test): the control's use moves from b.cpp into h1.h, after the one definition it keeps
        files = {"h1.h": "namespace vend = a::b;\nauto k = vend::tensor::kind::f;\n", "h2.h": "namespace vend = c::d;\n"}
        self.assertIsNone(self._cmp(self._lr(files), "vend::tensor")[0])
        del files["h2.h"]
        self.assertIs(self._cmp(self._lr(files), "vend::tensor")[0], False)

    def test_pointer_and_reference_spellings_are_left_alone(self):
        lr = self._lr({"b.cpp": self.USE})
        a = lr.res.resolve_text("vend::tensor*", None, None, 0, "")
        self.assertIsNone(lr._ref_cmp(a, lr.res.resolve_text("LongType", None, None, 0, ""))[0])

    def test_two_vendor_spellings_and_the_same_spelling_are_not_changed(self):
        lr = self._lr({"b.cpp": self.USE})
        mk = lambda t: lr.res.resolve_text(t, None, None, 0, "")
        self.assertIsNone(lr._ref_cmp(mk("vend::tensor"), mk("ext::other"))[0])
        self.assertIs(lr._ref_cmp(mk("LongType"), mk("LongType"))[0], True)
        self.assertIs(lr._ref_cmp(mk("vend::tensor"), mk("vend::tensor"))[0], True)

    def test_a_resolved_class_template_is_already_decided_without_a_proof(self):
        # (c) has no proof: a class template declared in the sources is a user class, decided by v7 with no evidence text
        r, why, where = self._cmp(self._lr({"b.cpp": "template <class T> struct Box {};\n"}), "Box<int>")
        self.assertIs(r, False)
        self.assertEqual(why, "")

    # ---- v9: an alias counts only in its own file, after its single definition, where no other entity has its name -------------
    # Every refusal is paired with a CONTROL (the same text with the blocker removed does prove "different"), so no refusal is vacuous.
    def _proven(self, files, spelling="vend::tensor"):
        """True when the proof fires (_ref_cmp says "different types"); False when the cell would stay UNDECIDABLE."""
        r = self._cmp(self._lr(files), spelling)[0]
        self.assertIn(r, (False, None))
        return r is False

    def test_v9_a_type_alias_used_in_another_file_is_no_proof(self):
        use = "void f() { V::size_type n; }\n"
        for defn in ("using V = vend::tensor;\n", "namespace {\nusing V = vend::tensor;\n}\n"):  # a header; an anonymous namespace
            name = "a.cpp" if defn.startswith("namespace") else "a.h"
            self.assertFalse(self._proven({name: defn, "b.cpp": use}, "V"), defn)
            # control 1: the same use in the alias's own file, after the definition
            self.assertTrue(self._proven({name: defn + use}, "V"), defn)
            # control 2: the fully qualified spelling needs no alias and counts in the other file
            r, why, where = self._cmp(self._lr({name: defn, "b.cpp": "void f() { vend::tensor::size_type n; }\n"}), "V")
            self.assertIs(r, False)
            self.assertEqual(where, "libnd4j/include/graph/b.cpp:1")

    def test_v9_a_type_alias_used_before_its_definition_is_no_proof(self):
        use, defn = "void f() { V::size_type n; }\n", "using V = vend::tensor;\n"
        self.assertFalse(self._proven({"b.cpp": use + defn}, "V"))
        self.assertTrue(self._proven({"b.cpp": defn + use}, "V"))  # control: the same two lines, definition first

    def test_v9_a_type_alias_in_a_file_that_declares_another_entity_of_the_name_is_no_proof(self):
        text = "using V = vend::tensor;\n%s\nvoid f() { V::size_type n; }\n"
        for other in ("namespace V {}", "struct V;", "enum class V { a };", "template <class V> struct T {};", "using other::V;",
                      "Other V;", "Other& V = g();"):
            self.assertFalse(self._proven({"b.cpp": text % other}, "V"), other)
        self.assertTrue(self._proven({"b.cpp": text % ""}, "V"))  # control: no other entity called V
        # an ordinary use of V as a type (const V&, a template argument, a base class, a cast) is not another entity
        uses = "void g(const V& a, std::vector<V> b); struct S : public V {}; int k = static_cast<V>(1);"
        self.assertTrue(self._proven({"b.cpp": text % uses}, "V"))

    def test_v9_a_namespace_alias_used_in_an_includer_file_is_no_proof_but_the_fully_qualified_spelling_is(self):
        hdr = "namespace vend = ext::graph;\n"
        use = "void f() {\n  auto k = vend::tensor::kind::f32;\n}\n"
        self.assertFalse(self._proven({"h.h": hdr, "b.cpp": use}))
        self.assertTrue(self._proven({"h.h": hdr + use}))  # control: the alias's own file, after its definition
        r, why, where = self._cmp(self._lr({"h.h": hdr, "b.cpp": use.replace("vend::", "ext::graph::")}), "vend::tensor")
        self.assertIs(r, False)  # control: written fully qualified in the includer
        self.assertEqual(where, self._at("b.cpp", use, "vend::tensor::kind"))
        self.assertIn("`ext::graph::tensor::kind` at " + where, why)

    def test_v9_a_namespace_alias_used_before_its_definition_is_no_proof(self):
        hdr, use = "namespace vend = ext::graph;\n", "void f() { auto k = vend::tensor::kind::f32; }\n"
        self.assertFalse(self._proven({"h.h": use + hdr}))
        self.assertTrue(self._proven({"h.h": hdr + use}))

    def test_v9_a_namespace_alias_in_a_file_that_declares_another_entity_of_the_name_is_no_proof(self):
        text = "namespace vend = ext::graph;\n%s\nvoid f() { auto k = vend::tensor::kind::f32; }\n"
        for other in ("struct vend;", "class vend {};", "Other vend;", "using other::vend;"):
            self.assertFalse(self._proven({"h.h": text % other}), other)
        self.assertTrue(self._proven({"h.h": text % ""}))

    def test_v9_an_alias_needs_a_single_definition(self):
        # two definitions (the same right-hand side, two files): the name is not one alias, so it names nothing anywhere
        use = "void f() { V::size_type n; }\n"
        self.assertFalse(self._proven({"h1.h": "using V = vend::tensor;\n" + use, "h2.h": "using V = vend::tensor;\n"}, "V"))
        self.assertTrue(self._proven({"h1.h": "using V = vend::tensor;\n" + use}, "V"))
        ns = "namespace vend = ext::graph;\n"
        use2 = "void f() { auto k = vend::tensor::kind::f32; }\n"
        self.assertFalse(self._proven({"h1.h": ns + use2, "h2.h": ns}))
        self.assertTrue(self._proven({"h1.h": ns + use2}))

    def test_v9_an_alias_chain_is_followed_only_through_aliases_visible_at_each_definition(self):
        # V = vend::tensor is written in b.cpp, but `vend` is defined in h.h: not visible at V's definition, so V names nothing
        ns, v, use = "namespace vend = ext::graph;\n", "using V = vend::tensor;\n", "V::size_type n;\n"
        self.assertFalse(self._proven({"h.h": ns, "b.cpp": v + use}, "V"))
        self.assertTrue(self._proven({"b.cpp": ns + v + use}, "V"))  # control: the namespace alias is in V's own file
        # a chain inside one file: W = V, V = vend::tensor
        self.assertTrue(self._proven({"b.cpp": ns + v + "using W = V;\nW::size_type m;\n"}, "W"))

    # ---- v9: rule (b) refuses a region in which the name is inside a function-like macro invocation -------------------------
    def test_v9_a_non_bare_macro_argument_that_may_declare_the_name_refuses_the_region(self):
        src = "void g(const vend::tensor& t) {\n  %s(Other, t);\n  t.size();\n}\n"
        self.assertFalse(self._proven({"b.cpp": src % "DECLARE"}))
        self.assertTrue(self._proven({"b.cpp": src % "declare"}))  # control: a plain lower-case function call
        # v8's declaration scan already caught a name that is a whole argument; these forms it does not (the name is not a bare argument)
        for form in ("DECLARE(name = 1)", "DECLARE(Other, name = 1)", "DECLARE(name, 0)(1)"):
            body = form.replace("name", "t")
            self.assertFalse(self._proven({"b.cpp": "void g(const vend::tensor& t) {\n  %s;\n  t.size();\n}\n" % body}), form)
            self.assertTrue(self._proven({"b.cpp": "void g(const vend::tensor& t) {\n  %s;\n  t.size();\n}\n" % body.lower()}), form)

    def test_v9_a_name_inside_an_expression_argument_of_an_all_caps_macro_refuses_the_region(self):
        src = "void g(const vend::tensor& t) {\n  int x = 1;\n  %s(x + t);\n  t.size();\n}\n"
        self.assertFalse(self._proven({"b.cpp": src % "FOO"}))
        self.assertFalse(self._proven({"b.cpp": src % "FOO_BAR2"}))
        self.assertFalse(self._proven({"b.cpp": src.replace("(x + t)", " (x + t)") % "FOO"}))  # a space before the parenthesis
        self.assertTrue(self._proven({"b.cpp": src % "foo"}))
        self.assertTrue(self._proven({"b.cpp": src % "Foo"}))  # not all-caps, not defined as a macro in the tree

    def test_v9_a_tree_defined_lower_case_function_like_macro_refuses_the_region(self):
        src = "void g(const vend::tensor& t) {\n  declare_it(Other, t);\n  t.size();\n}\n"
        self.assertFalse(self._proven({"m.h": "#define declare_it(a, b) a b\n", "b.cpp": src}))
        self.assertFalse(self._proven({"m.h": "#  define declare_it(a, b) \\\n  a b\n", "b.cpp": src}))  # spaced / continued define
        self.assertTrue(self._proven({"b.cpp": src}))  # control: nothing #defines it
        self.assertTrue(self._proven({"m.h": "#define declare_it 1\n", "b.cpp": src}))  # control: an object-like macro
        self.assertTrue(self._proven({"m.h": "#define other_macro(a) a\n", "b.cpp": src}))  # control: another macro

    def test_v9_the_use_inside_a_macro_argument_and_nested_macros_refuse_the_region(self):
        src = "void g(const vend::tensor& t) {\n  %s\n}\n"
        self.assertFalse(self._proven({"b.cpp": src % "CHECK(t.size() > 0);"}))
        self.assertFalse(self._proven({"b.cpp": src % "t.size(); wrap(1, OUTER(a, inner(t)));"}))
        self.assertTrue(self._proven({"b.cpp": src % "check(t.size() > 0);"}))
        self.assertTrue(self._proven({"b.cpp": src % "t.size(); wrap(1, outer(a, inner(t)));"}))

    def test_v9_a_local_variable_region_is_refused_too(self):
        src = "void g() {\n  vend::tensor* p = make();\n  %s(p);\n  p->size();\n}\n"
        self.assertFalse(self._proven({"b.cpp": src % "USE"}))
        self.assertTrue(self._proven({"b.cpp": src % "use"}))
        # the only member use is inside the macro's argument list (v8 accepted that)
        only = "void g() {\n  vend::tensor* p = make();\n  %s(p->size());\n}\n"
        self.assertFalse(self._proven({"b.cpp": only % "USE"}))
        self.assertTrue(self._proven({"b.cpp": only % "use"}))

    def test_v9_a_macro_that_does_not_mention_the_name_or_sits_in_another_function_does_not_refuse(self):
        src = "void g(const vend::tensor& t) {\n  LOG(\"t\");\n  OTHER(1 + 2);\n  t.size();\n}\n"
        self.assertTrue(self._proven({"b.cpp": src}))  # a string literal is not an identifier use
        src = "void a(const vend::tensor& t) { t.size(); }\nvoid b(int t) { FOO(t); }\n"
        self.assertTrue(self._proven({"b.cpp": src}))
        # identifiers that only CONTAIN the name (`tt`, `t2`) are other identifiers; the name only after the macro's closing parenthesis
        src = "void g(const vend::tensor& t) {\n  FOO(tt, t2)(1);\n  t.size();\n}\n"
        self.assertTrue(self._proven({"b.cpp": src}))
        # but any whole-identifier occurrence inside the argument list refuses, even a member named like the variable (conservative)
        src = "void g(const vend::tensor& t) {\n  FOO(x.t);\n  t.size();\n}\n"
        self.assertFalse(self._proven({"b.cpp": src}))
        self.assertTrue(self._proven({"b.cpp": src.replace("FOO", "foo")}))

    # ---- the lane fact ----------------------------------------------------------------------------------------------------
    def test_bridge_cell_is_absent_and_cites_the_evidence(self):
        lr, cell = self._bridge({"b.cpp": self.USE}, self.LANE)
        self.assertEqual(cell[0], cs.ABSENT)
        self.assertIn("Value is vend::tensor, Index is LongType; 'vend::tensor' is not an arithmetic type", cell[1])
        self.assertIn(self._at("b.cpp", self.USE, "t.size"), cell[1])
        self.assertIn("split bridge: valueFromIndex: no member function valueFromIndex", cell[1])
        self.assertIn("libnd4j/include/graph/b.cpp", lr.idx.cache.files)  # the cited file is listed (the join's inputs)

    def test_bridge_cell_without_evidence_is_undecidable(self):
        lr, cell = self._bridge({"b.cpp": "int unrelated;\n"}, self.LANE)
        self.assertEqual(cell[0], cs.UNDECIDABLE)
        self.assertIn("cannot prove to be different types", cell[1])

    def test_a_proof_never_changes_a_split_bridge_into_anything_but_holds(self):
        lane = self.LANE.replace("};\n", "  Value valueFromIndex(const Index& i) const;\n"
                                         "  Index indexFromValue(const Value& v) const;\n};\n")
        lr, cell = self._bridge({"b.cpp": self.USE}, lane)
        self.assertEqual(cell[0], cs.HOLDS)
        self.assertIn("split bridge", cell[1])

    def test_a_proof_is_memoised_per_spelling(self):
        lr = self._lr({"b.cpp": self.USE})
        a = lr.res.resolve_text("vend::tensor", None, None, 0, "")
        b = lr.res.resolve_text("LongType", None, None, 0, "")
        first = lr._ref_cmp(a, b)
        again = lr._ref_cmp(b, a)
        self.assertEqual(first, again)
        self.assertEqual(len(lr._nsp._memo), 1)


class RealTreeVendorBridgeTest(unittest.TestCase):
    """v8: the two vendor lanes whose Value is not an arithmetic type are decided ABSENT, with evidence that exists."""

    def test_onednn_and_openvino_index_bridge_is_absent_with_cited_evidence(self):
        facts = cs.read_all_lane_facts(REPO)
        for engine in ("onednn_graph", "openvino"):
            cells = [lane["LANE_INDEX_BRIDGE"] for lane in facts[engine].values() if "LANE_INDEX_BRIDGE" in lane]
            self.assertTrue(cells, engine)
            for verdict, detail, where in cells:
                self.assertEqual(verdict, cs.ABSENT, (engine, detail))
                self.assertIn("is not an arithmetic type", detail)
                cites = re.findall(r"(libnd4j/include/graph/[\w/.]+):(\d+)", detail)
                self.assertGreaterEqual(len(cites), 2, detail)
                for rel, line in cites:
                    path = os.path.join(REPO, rel)
                    self.assertTrue(os.path.isfile(path), path)
                    with open(path, encoding="utf-8", errors="replace") as f:
                        self.assertTrue(1 <= int(line) <= sum(1 for _ in f) + 1, "%s:%s" % (rel, line))

    def test_v9_the_cited_evidence_site_is_written_with_a_spelling_that_counts_there(self):
        """v9: a site written with an alias counts only in the alias's own file after its definition; anything else must be written fully
        qualified.  The real cells' cited sites obey that: no `dg::` outside OneDnnGraphBackend.h and no `OvValue`/`OdValue` elsewhere."""
        facts = cs.read_all_lane_facts(REPO)
        # the alias spellings of the two types and the ONLY file each counts in (the file that defines it)
        own_file = {"dg": "libnd4j/include/graph/cpu/OneDnnGraphBackend.h", "OvValue": "libnd4j/include/graph/cpu/OpenVinoKernelExprLane.cpp"}
        qualified = {"onednn_graph": "dnnl::graph::", "openvino": "ov::Output<ov::Node>"}
        checked = 0
        for engine in qualified:
            for lane in facts[engine].values():
                if "LANE_INDEX_BRIDGE" not in lane:
                    continue
                verdict, detail, _where = lane["LANE_INDEX_BRIDGE"]
                self.assertEqual(verdict, cs.ABSENT)
                sites = re.findall(r"`([^`]+)` at (libnd4j/include/graph/[\w/.]+):\d+ uses it as a nested-name-specifier", detail)
                sites += re.findall(r"is declared `([^`]+)` at (libnd4j/include/graph/[\w/.]+):\d+ and used as", detail)
                self.assertTrue(sites, detail)
                for spelled, rel in sites:
                    checked += 1
                    compact = re.sub(r"\s+", "", spelled)
                    if qualified[engine] in compact:
                        continue  # fully qualified: counts in any file
                    aliases = [a for a in own_file if re.search(r"(?<![\w:])%s(?![\w])" % re.escape(a), spelled)]
                    self.assertTrue(aliases, (spelled, rel))
                    for a in aliases:
                        self.assertEqual(rel, own_file[a], (a, spelled, rel))
        self.assertGreaterEqual(checked, 2)

    def test_no_lane_fact_is_undecidable_for_the_index_bridge(self):
        facts = cs.read_all_lane_facts(REPO)
        for engine, lanes in facts.items():
            for label, cells in lanes.items():
                if "LANE_INDEX_BRIDGE" in cells:
                    self.assertNotEqual(cells["LANE_INDEX_BRIDGE"][0], cs.UNDECIDABLE, (engine, label))


class LocatorFailureTest(unittest.TestCase):
    def test_broken_locator_raises_naming_engine_and_file(self):
        old = cs.LOCATORS["mlx"]
        cs.LOCATORS["mlx"] = {"expr": ["cpu/OpenVinoKernelExprLane.cpp"], "tensor": ["cpu/OpenVinoKernelExprLane.cpp"]}
        try:
            with self.assertRaises(cs.LocatorError) as ctx:
                cs.read_lane(REPO, "mlx")
            self.assertIn("mlx", str(ctx.exception))
            self.assertIn("OpenVinoKernelExprLane.cpp", str(ctx.exception))
        finally:
            cs.LOCATORS["mlx"] = old

    def test_missing_file_raises(self):
        old = cs.LOCATORS["mlx"]
        cs.LOCATORS["mlx"] = {"expr": ["cpu/NoSuchLane.cpp"], "tensor": ["cpu/NoSuchLane.cpp"]}
        try:
            with self.assertRaises(cs.LocatorError):
                cs.read_lane(REPO, "mlx")
        finally:
            cs.LOCATORS["mlx"] = old

    def test_engine_without_locator_is_not_read(self):
        old = cs.LOCATORS.pop("mlx")
        try:
            lane = cs.read_lane(REPO, "mlx")
            self.assertEqual(lane["status"], cs.NOT_READ)
            self.assertTrue(all(c["verdict"] == cs.NOT_READ for c in lane["expr"].values()))
        finally:
            cs.LOCATORS["mlx"] = old


class ResultCacheSelfIdentityTest(unittest.TestCase):
    """v9 fix 3.  The result-cache key names the code that computed an answer by the sha256 of the reader's own file.  That digest is
    taken when the module is LOADED, together with the file's (st_ino, st_size, st_mtime_ns); every cache read and write re-stats the file,
    and a process whose file was replaced since it loaded neither reads nor writes the cache.

    Each test loads a COPY of the reader from a temp directory (so a deploy can be simulated by replacing the copy BY RENAME) and calls
    `_cached_products`, the one function every cached product (admission, lane-facts, all-lane-facts) goes through, on an empty repo."""

    _n = 0

    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="covsrc-selfid-")
        self.addCleanup(shutil.rmtree, self.td, True)
        self.repo = os.path.join(self.td, "repo")
        os.makedirs(self.repo)
        self.cachedir = os.path.join(self.td, "cache")
        self.reader_dir = os.path.join(self.td, "reader")
        os.makedirs(self.reader_dir)
        self.path = os.path.join(self.reader_dir, "coverage_source.py")
        shutil.copyfile(cs.__file__, self.path)
        for var in (cs.CACHE_ENV_DIR, cs.CACHE_ENV_OFF):
            if var in os.environ:
                self.addCleanup(os.environ.__setitem__, var, os.environ[var])
            else:
                self.addCleanup(os.environ.pop, var, None)
        os.environ[cs.CACHE_ENV_DIR] = self.cachedir
        os.environ.pop(cs.CACHE_ENV_OFF, None)
        self.old_bytes = open(self.path, "rb").read()

    def load(self, path=None):
        """Import the reader file at `path` (default: the copy) as a fresh module, the way a long-lived process would."""
        ResultCacheSelfIdentityTest._n += 1
        name = "covsrc_selfid_copy_%d" % ResultCacheSelfIdentityTest._n
        spec = importlib.util.spec_from_file_location(name, path or self.path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(mod)
        return mod

    def deploy(self, new_bytes=None):
        """Replace the reader file BY RENAME (a new inode), as the deploy did, with different bytes.  Returns the new bytes."""
        new_bytes = new_bytes if new_bytes is not None else self.old_bytes + b"\n# a deploy replaced this file\n"
        staging = self.path + ".staging"
        with open(staging, "wb") as f:
            f.write(new_bytes)
        os.replace(staging, self.path)
        return new_bytes

    def entries(self):
        return sorted(fn for fn in (os.listdir(self.cachedir) if os.path.isdir(self.cachedir) else []) if fn.endswith(".cov"))

    @staticmethod
    def kinds(mod):
        return [e[0] for e in mod.CACHE_EVENTS if e[0] != "warn"]

    @staticmethod
    def counter(tag="v"):
        calls = []

        def compute():
            calls.append(1)
            return {tag: len(calls)}
        return calls, compute

    def call(self, mod, compute, args=()):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            value = mod._cached_products(self.repo, "probe", args, compute)
        return value, err.getvalue()

    # ---- control: nothing replaced -> the cache is used as before ---------------------------------------------------------
    def test_control_without_a_rename_reads_and_writes_the_cache(self):
        mod = self.load()
        self.assertEqual(mod._self_digest(), hashlib.sha256(self.old_bytes).hexdigest())
        calls, compute = self.counter()
        v1, err1 = self.call(mod, compute)
        self.assertEqual(self.kinds(mod), ["miss", "store"])
        self.assertEqual(len(self.entries()), 1)
        v2, err2 = self.call(mod, compute)
        self.assertEqual(self.kinds(mod), ["miss", "store", "hit"])
        self.assertEqual((v1, v2), ({"v": 1}, {"v": 1}))
        self.assertEqual(len(calls), 1)                       # the second call was served from the cache
        self.assertEqual(len(self.entries()), 1)
        self.assertEqual((err1, err2), ("", ""))
        self.assertFalse([e for e in mod.CACHE_EVENTS if e[0] == "off"])
        # a second process over the same file and the same cache hits the first one's entry
        other = self.load()
        calls2, compute2 = self.counter("other")
        v3, _ = self.call(other, compute2)
        self.assertEqual(v3, {"v": 1})
        self.assertEqual((calls2, self.kinds(other)), ([], ["hit"]))

    # ---- the defect: the file is replaced BY RENAME after the module was loaded ---------------------------------------------
    def test_a_file_replaced_by_rename_after_load_is_neither_read_from_nor_written_to(self):
        mod = self.load()
        calls, compute = self.counter("old")
        self.call(mod, compute)                               # warm entry, keyed by the digest taken at load
        self.assertEqual(self.kinds(mod), ["miss", "store"])
        before = self.entries()
        self.assertEqual(len(before), 1)
        ino_before = os.stat(self.path).st_ino
        new_bytes = self.deploy()
        self.assertNotEqual(os.stat(self.path).st_ino, ino_before)       # a rename really did give the path a new file
        # NO READ: the very same product would hit the entry stored above; this process must compute it fresh instead
        v, err = self.call(mod, compute)
        self.assertEqual(v, {"old": 2})
        self.assertEqual(len(calls), 2)
        self.assertNotIn("hit", self.kinds(mod)[2:])
        # NO WRITE: a product the cache has not seen would be stored; nothing may appear in the cache directory
        v2, _ = self.call(mod, compute, args=("another",))
        self.assertEqual(v2, {"old": 3})
        self.assertEqual(self.entries(), before)
        self.assertEqual(self.kinds(mod), ["miss", "store", "off", "off"])
        offs = [e for e in mod.CACHE_EVENTS if e[0] == "off"]
        for _k, product, why in offs:
            self.assertEqual(product, "probe")
            self.assertIn("no cache read", why)
            self.assertIn("no longer the one this process loaded", why)
            self.assertIn("st_ino/st_size/st_mtime_ns", why)
        self.assertIn("result cache: the reader's own file is no longer the one this process loaded", err)
        # the digest is the one taken at LOAD: it does not follow the bytes now on disk
        self.assertEqual(mod._self_digest(), hashlib.sha256(self.old_bytes).hexdigest())
        self.assertNotEqual(mod._self_digest(), hashlib.sha256(new_bytes).hexdigest())
        self.assertIsNotNone(mod._self_identity_problem())

    def test_a_process_that_loaded_the_old_file_does_not_poison_the_cache_for_the_new_one(self):
        """The 03:31 failure: the old code, first cached call after the deploy, stored ITS answer under the NEW file's key."""
        old = self.load()
        new_bytes = self.deploy()
        calls_old, compute_old = self.counter("from-the-old-process")
        self.call(old, compute_old)                           # the first cached call of the old process comes AFTER the deploy
        self.assertEqual(calls_old, [1])
        self.assertEqual(self.entries(), [])
        new = self.load()
        self.assertEqual(new._self_digest(), hashlib.sha256(new_bytes).hexdigest())
        calls_new, compute_new = self.counter("from-the-new-process")
        v, _ = self.call(new, compute_new)
        self.assertEqual(v, {"from-the-new-process": 1})      # never the old process's answer
        self.assertEqual(self.kinds(new), ["miss", "store"])
        self.assertEqual(len(self.entries()), 1)

    def test_a_same_size_in_place_rewrite_is_seen_too(self):
        mod = self.load()
        data = bytearray(self.old_bytes)
        data[-1:] = b"#" if data[-1:] != b"#" else b"!"       # same size, different bytes, same inode
        st = os.stat(self.path)
        with open(self.path, "r+b") as f:
            f.write(bytes(data))
        os.utime(self.path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        now = os.stat(self.path)
        self.assertEqual((now.st_ino, now.st_size), (st.st_ino, st.st_size))
        calls, compute = self.counter()
        self.call(mod, compute)
        self.assertEqual(self.kinds(mod), ["off"])
        self.assertEqual(self.entries(), [])

    def test_a_deploy_during_the_computation_refuses_the_write(self):
        mod = self.load()
        calls = []

        def compute():
            calls.append(1)
            self.deploy()                                     # the 10 s computation is when a deploy lands
            return {"v": 1}
        v, err = self.call(mod, compute)
        self.assertEqual(v, {"v": 1})
        self.assertEqual(self.kinds(mod), ["miss", "off"])    # the read before the deploy was legitimate; the write is refused
        self.assertIn("no cache write", [e for e in mod.CACHE_EVENTS if e[0] == "off"][0][2])
        self.assertEqual(self.entries(), [])
        self.assertIn("no longer the one this process loaded", err)

    def test_the_low_level_reader_and_writer_refuse_by_themselves(self):
        mod = self.load()
        key = "ab" * 32
        self.assertTrue(mod._cache_store(self.cachedir, "probe", key, {"v": 1}))
        self.assertEqual(mod._cache_load(self.cachedir, "probe", key)[0], {"v": 1})
        self.deploy()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(mod._cache_store(self.cachedir, "probe", "cd" * 32, {"v": 2}))
            self.assertIs(mod._cache_load(self.cachedir, "probe", key), mod._MISS)
        self.assertEqual(self.entries(), ["probe-%s.cov" % key])
        self.assertEqual([e[2].split(":")[0] for e in mod.CACHE_EVENTS if e[0] == "off"], ["no cache write", "no cache read"])

    # ---- the load itself failed -> the cache is off ------------------------------------------------------------------------
    def _exec_copy(self, file_attr):
        import types
        mod = types.ModuleType("covsrc_selfid_exec_%s" % ("nofile" if file_attr is None else "gone"))
        if file_attr is not None:
            mod.__file__ = file_attr
        sys.modules[mod.__name__] = mod
        self.addCleanup(sys.modules.pop, mod.__name__, None)
        exec(compile(self.old_bytes, self.path, "exec"), mod.__dict__)
        return mod

    def test_a_reader_whose_file_could_not_be_read_at_load_does_not_use_the_cache(self):
        mod = self._exec_copy(os.path.join(self.td, "no-such-dir", "coverage_source.py"))
        self.assertIsNone(mod._self_digest())
        calls, compute = self.counter()
        v, err = self.call(mod, compute)
        self.assertEqual(v, {"v": 1})
        self.assertEqual(self.kinds(mod), ["off"])
        why = [e for e in mod.CACHE_EVENTS if e[0] == "off"][0][2]
        self.assertIn("cannot be read at load", why)
        self.assertIn("result cache:", err)
        self.assertEqual(self.entries(), [])
        self.assertFalse(os.path.isdir(self.cachedir))

    def test_a_reader_with_no_file_does_not_use_the_cache(self):
        mod = self._exec_copy(None)
        self.assertIsNone(mod._self_digest())
        calls, compute = self.counter()
        self.call(mod, compute)
        self.assertEqual(self.kinds(mod), ["off"])
        self.assertIn("has no __file__", [e for e in mod.CACHE_EVENTS if e[0] == "off"][0][2])
        self.assertEqual(self.entries(), [])

    # ---- every other input of the key is read per call, not at first use ---------------------------------------------------------
    def test_no_other_input_of_the_cache_key_is_taken_lazily_from_a_replaceable_file(self):
        """The key is (format, python, product, args, repo, the reader digest, the content hashes of the input listing).  The listing is
        re-hashed at every call; everything else is a constant, an argument or the process.  The reader imports only the standard library
        (nothing next to it that a deploy could replace) and the module holds no list that is filled at first use."""
        src = self.old_bytes.decode("utf-8")
        self.assertIsNone(re.search(r"^\s*(?:from|import)\s+(?:coverage_|delegation_|kernelspec_|overlay_|edit_history)\w*", src, re.M))
        self.assertNotIn("open(__file__", src)                 # no read of the own file at first use
        self.assertIsNone(re.search(r"^_SELF_DIGEST\s*=\s*\[\]", src, re.M))       # no list filled lazily
        mod = self.load()
        self.assertIsInstance(mod._SELF_DIGEST, str)
        self.assertIsInstance(mod._SELF_STAT, tuple)
        calls, compute = self.counter()
        self.call(mod, compute)
        # a changed input file is a different key (the listing is hashed per call): two stores, two entries
        os.makedirs(os.path.join(self.repo, mod.GRAPH_REL))
        with open(os.path.join(self.repo, mod.GRAPH_REL, "x.cpp"), "w") as f:
            f.write("int x;\n")
        self.call(mod, compute)
        self.assertEqual(self.kinds(mod), ["miss", "store", "miss", "store"])
        self.assertEqual(len(self.entries()), 2)


class DeviceFlushFactFunctionTest(unittest.TestCase):
    """v10: DEVICE_COMPARISONS_FLUSH follows a function whose parameter is the profile BY REFERENCE (the `apply*DeviceFacts(DeviceProfile&,
    ...)` functions the builders call) and applies its writes to the builder's engine, in call order; `floatEnvironment = FloatEnvironment();`
    is a reset to the struct's declared defaults; a parameter taken by value is a copy and its writes do not apply."""

    STRUCT = ("struct FloatEnvironment {\n  bool arithmeticPreservesSubnormals = true;\n  bool comparisonsPreserveSubnormals = true;\n"
              "  bool preservesInfNan = true;\n};\nstruct DeviceProfile {\n  FloatEnvironment floatEnvironment;\n};\n")
    FLUSH = ("bool activeDeviceComparisonsFlush() {\n  const DeviceProfile* device = activeDevice();\n"
             "  return device != nullptr && (!device->floatEnvironment.comparisonsPreserveSubnormals || "
             "!device->floatEnvironment.preservesInfNan);\n}\n")
    BUILDER = ("DeviceProfile buildFoo(int kind) {\n  DeviceProfile profile;\n  profile.engine = kEngineFoo;\n%s\n  return profile;\n}\n"
               "const bool kRegistered = registerDeviceProfile(kEngineFoo, buildFoo(1));\n")
    RESET = "void resetFacts(DeviceProfile& profile) {\n  profile.floatEnvironment = FloatEnvironment();\n}\n"
    FLUSHES = "void flushFacts(DeviceProfile& profile) {\n  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n}\n"

    def _tree(self, builder_body, facts="", struct=None, extra=None):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = os.path.join(td.name, "libnd4j", "include", "graph")
        files = {"kernelspec/DeviceProfile.h": struct if struct is not None else self.STRUCT,
                 "kernelspec/impl/DeviceProfile.cpp": self.FLUSH,
                 "cpu/backend.cpp": self.BUILDER % builder_body,
                 "kernelspec/impl/facts.cpp": facts}
        files.update(extra or {})
        for rel, text in files.items():
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return cs._LaneReader(td.name)

    def _cell(self, builder_body, facts="", **kw):
        reader = self._tree(builder_body, facts, **kw)
        return cs._device_cell(reader, {"kEngineFoo": "foo"}, "foo")

    @staticmethod
    def _line(text, needle, nth=1):
        pos = -1
        for _ in range(nth):
            pos = text.index(needle, pos + 1)
        return text[:pos].count("\n") + 1

    def test_a_builder_that_calls_a_fact_function_writing_the_field(self):
        facts = self.FLUSHES
        verdict, detail, where = self._cell("  flushFacts(profile);", facts)
        self.assertEqual(verdict, cs.HOLDS)
        self.assertEqual(where, "libnd4j/include/graph/kernelspec/impl/facts.cpp:%d" % self._line(facts, "comparisonsPreserveSubnormals"))
        self.assertIn("flushFacts", detail)

    def test_the_control_without_the_call_does_not_flush(self):
        verdict, detail, _w = self._cell("  profile.hostMemory = true;", self.FLUSHES)
        self.assertEqual(verdict, cs.ABSENT)
        # the defaults it cites are the fixture struct's own (read from its member initialisers, not hard-coded)
        self.assertIn("comparisonsPreserveSubnormals = true at libnd4j/include/graph/kernelspec/DeviceProfile.h:%d" % self._line(
            self.STRUCT, "comparisonsPreserveSubnormals"), detail)

    def test_a_reset_to_the_declared_defaults_is_a_write_of_every_flush_field(self):
        for spelling in ("FloatEnvironment()", "FloatEnvironment{}", "kernelspec::FloatEnvironment()"):
            facts = "void resetFacts(DeviceProfile& profile) {\n  profile.floatEnvironment = %s;\n}\n" % spelling
            # alone: still the defaults -> ABSENT, and the detail names the reset
            verdict, detail, _w = self._cell("  resetFacts(profile);", facts)
            self.assertEqual(verdict, cs.ABSENT, spelling)
            self.assertIn("a reset to the defaults", detail)
            self.assertIn("facts.cpp:%d" % self._line(facts, "profile.floatEnvironment"), detail)
            # after a builder write that flushes: the reset puts the defaults back (last write wins)
            verdict, _d, _w = self._cell("  profile.floatEnvironment.preservesInfNan = false;\n  resetFacts(profile);", facts)
            self.assertEqual(verdict, cs.ABSENT, spelling)
            # before it: the builder's own later write stands
            verdict, _d, _w = self._cell("  resetFacts(profile);\n  profile.floatEnvironment.preservesInfNan = false;", facts)
            self.assertEqual(verdict, cs.HOLDS, spelling)

    def test_any_other_assignment_of_the_whole_struct_is_undecidable(self):
        facts = "void setFacts(DeviceProfile& profile, const FloatEnvironment& e) {\n  profile.floatEnvironment = e;\n}\n"
        verdict, detail, _w = self._cell("  setFacts(profile, kSomething);", facts)
        self.assertEqual(verdict, cs.UNDECIDABLE)
        self.assertIn("floatEnvironment = <struct>", detail)

    def test_a_default_that_flushes_is_refused_not_misread(self):
        """The reset reads each default from the struct; the reader's reasoning is 'away from a default that does not flush', so a struct
        whose default is false cannot be answered from the text (the real tree has both true)."""
        struct = self.STRUCT.replace("bool preservesInfNan = true;", "bool preservesInfNan = false;")
        verdict, detail, _w = self._cell("  resetFacts(profile);", self.RESET, struct=struct)
        self.assertEqual(verdict, cs.UNDECIDABLE)
        self.assertIn("preservesInfNan", detail)

    def test_a_guarded_write_behind_an_early_return_is_per_device(self):
        facts = ("void applyFacts(DeviceProfile& profile, int kind) {\n  if (kind == 0) {\n    profile.hostMemory = true;\n    return;\n  }\n"
                 "  profile.floatEnvironment = FloatEnvironment();\n  if (kind == 2) {\n"
                 "    profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n  }\n}\n")
        verdict, detail, where = self._cell("  applyFacts(profile, kind);", facts)
        self.assertEqual(verdict, cs.PER_DEVICE)
        self.assertEqual(where, "libnd4j/include/graph/kernelspec/impl/facts.cpp:%d" % self._line(facts, "comparisonsPreserveSubnormals"))
        self.assertIn("the early return `if (kind == 0)`", detail)
        self.assertIn("the `if (kind == 2)` block", detail)

    def test_a_write_after_an_early_return_alone_is_still_not_unconditional(self):
        facts = ("void applyFacts(DeviceProfile& profile, int kind) {\n  if (kind == 0) {\n    return;\n  }\n"
                 "  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n}\n")
        verdict, detail, _w = self._cell("  applyFacts(profile, kind);", facts)
        self.assertEqual(verdict, cs.PER_DEVICE)
        self.assertIn("early return", detail)

    def test_a_guarded_reset_does_not_clear_an_earlier_flush(self):
        facts = "void applyFacts(DeviceProfile& profile, int kind) {\n  if (kind == 1) {\n    profile.floatEnvironment = FloatEnvironment();\n  }\n}\n"
        verdict, _d, _w = self._cell("  profile.floatEnvironment.preservesInfNan = false;\n  applyFacts(profile, kind);", facts)
        self.assertEqual(verdict, cs.PER_DEVICE)
        # ... and with no earlier flush the guarded reset changes nothing
        verdict, _d, _w = self._cell("  applyFacts(profile, kind);", facts)
        self.assertEqual(verdict, cs.ABSENT)

    def test_a_write_under_an_if_region_in_a_fact_function_is_per_device(self):
        facts = "void applyFacts(DeviceProfile& profile) {\n#if defined(FOO)\n  profile.floatEnvironment.preservesInfNan = false;\n#endif\n}\n"
        verdict, detail, _w = self._cell("  applyFacts(profile);", facts)
        self.assertEqual(verdict, cs.PER_DEVICE)
        self.assertIn("FOO", detail)

    def test_a_write_under_a_guard_at_the_call_site_is_per_device(self):
        verdict, _d, _w = self._cell("  if (kind == 3) {\n    flushFacts(profile);\n  }", self.FLUSHES)
        self.assertEqual(verdict, cs.PER_DEVICE)

    def test_a_fact_function_called_twice_last_write_wins(self):
        facts = self.FLUSHES + self.RESET
        cases = (("flushFacts(profile);\n  resetFacts(profile);", cs.ABSENT),
                 ("resetFacts(profile);\n  flushFacts(profile);", cs.HOLDS),
                 ("flushFacts(profile);\n  resetFacts(profile);\n  flushFacts(profile);", cs.HOLDS),  # the SECOND call of flushFacts counts
                 ("resetFacts(profile);\n  flushFacts(profile);\n  resetFacts(profile);", cs.ABSENT),
                 ("flushFacts(profile);\n  flushFacts(profile);", cs.HOLDS))
        for body, want in cases:
            verdict, detail, _w = self._cell("  " + body, facts)
            self.assertEqual(verdict, want, body + "\n" + detail)

    def test_a_fact_function_called_twice_is_followed_at_both_calls_without_any_reset(self):
        """Literal writes only (no reset): v9 followed each function once per registration, so the second call of flushFacts was
        skipped and the builder's `= true` in between stood -> ABSENT.  The second call runs, so the last write is the flush."""
        body = ("  flushFacts(profile);\n  profile.floatEnvironment.comparisonsPreserveSubnormals = true;\n  flushFacts(profile);")
        verdict, detail, where = self._cell(body, self.FLUSHES)
        self.assertEqual(verdict, cs.HOLDS, detail)
        self.assertIn("flushFacts", detail)

    def test_a_later_builder_write_overrides_the_fact_function(self):
        verdict, _d, _w = self._cell("  flushFacts(profile);\n  profile.floatEnvironment.comparisonsPreserveSubnormals = true;", self.FLUSHES)
        self.assertEqual(verdict, cs.ABSENT)
        # ... and an earlier builder write is overridden by the function
        verdict, _d, _w = self._cell("  profile.floatEnvironment.comparisonsPreserveSubnormals = true;\n  flushFacts(profile);", self.FLUSHES)
        self.assertEqual(verdict, cs.HOLDS)

    def test_a_fact_function_calling_another_applies_in_call_order(self):
        facts = self.FLUSHES + self.RESET + "void both(DeviceProfile& profile) {\n  flushFacts(profile);\n  resetFacts(profile);\n}\n"
        verdict, _d, _w = self._cell("  both(profile);", facts)
        self.assertEqual(verdict, cs.ABSENT)
        facts = self.FLUSHES + self.RESET + "void both(DeviceProfile& profile) {\n  resetFacts(profile);\n  flushFacts(profile);\n}\n"
        verdict, _d, _w = self._cell("  both(profile);", facts)
        self.assertEqual(verdict, cs.HOLDS)

    def test_a_fact_function_taking_the_profile_by_value_does_not_apply(self):
        facts = "void flushCopy(DeviceProfile profile) {\n  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n}\n"
        verdict, _d, _w = self._cell("  flushCopy(profile);", facts)
        self.assertEqual(verdict, cs.ABSENT)
        # the same function with the parameter by reference applies (the control: only the declarator differs)
        verdict, _d, _w = self._cell("  flushCopy(profile);", facts.replace("DeviceProfile profile", "DeviceProfile& profile"))
        self.assertEqual(verdict, cs.HOLDS)
        # a by-value reset does not clear an earlier flush either
        facts = "void resetCopy(DeviceProfile profile) {\n  profile.floatEnvironment = FloatEnvironment();\n}\n"
        verdict, _d, _w = self._cell("  profile.floatEnvironment.preservesInfNan = false;\n  resetCopy(profile);", facts)
        self.assertEqual(verdict, cs.HOLDS)

    def test_a_pointer_parameter_applies_and_a_moved_by_value_argument_does_not(self):
        facts = "void flushPtr(DeviceProfile* p) {\n  p->floatEnvironment.comparisonsPreserveSubnormals = false;\n}\n"
        verdict, _d, _w = self._cell("  flushPtr(&profile);", facts)
        self.assertEqual(verdict, cs.HOLDS)
        facts = "void flushCopy(DeviceProfile p) {\n  p.floatEnvironment.comparisonsPreserveSubnormals = false;\n}\n"
        verdict, _d, _w = self._cell("  flushCopy(std::move(profile));", facts)
        self.assertEqual(verdict, cs.ABSENT)

    def test_a_by_value_call_whose_result_is_assigned_back_is_undecidable(self):
        facts = ("DeviceProfile withFlush(DeviceProfile profile) {\n  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n"
                 "  return profile;\n}\n")
        verdict, detail, _w = self._cell("  profile = withFlush(profile);", facts)
        self.assertEqual(verdict, cs.UNDECIDABLE)
        self.assertIn("BY VALUE", detail)

    def test_a_recursive_fact_function_terminates(self):
        facts = ("void loopFacts(DeviceProfile& profile, int n) {\n  if (n > 0) {\n    loopFacts(profile, n - 1);\n  }\n"
                 "  profile.floatEnvironment.preservesInfNan = false;\n}\n")
        verdict, _d, _w = self._cell("  loopFacts(profile, 3);", facts)
        self.assertEqual(verdict, cs.HOLDS)


class DeviceFlushRealTreeTest(unittest.TestCase):
    """v10: the real tree's apply*DeviceFacts functions (DeviceClassFacts.cpp) are followed."""

    @classmethod
    def setUpClass(cls):
        cls.facts = cs.read_all_lane_facts(REPO)

    def _cells(self, engine):
        out = [lane["DEVICE_COMPARISONS_FLUSH"] for lane in self.facts[engine].values() if "DEVICE_COMPARISONS_FLUSH" in lane]
        self.assertTrue(out, engine)
        return out

    def test_the_engines_that_apply_a_device_class_fact_function_are_decided(self):
        for engine in ("acl", "cpu_mlir", "mlx", "nnapi", "onednn_graph", "openvino", "triton"):
            for cell in self._cells(engine):
                self.assertNotEqual(cell[0], cs.UNDECIDABLE, "%s: %s" % (engine, cell[1]))

    def test_the_reset_engines_are_absent_and_mlx_metal_is_per_device(self):
        for engine in ("acl", "cpu_mlir", "nnapi", "onednn_graph", "openvino", "triton"):
            for cell in self._cells(engine):
                self.assertEqual(cell[0], cs.ABSENT, "%s: %s" % (engine, cell[1]))
        for cell in self._cells("mlx"):
            self.assertEqual(cell[0], cs.PER_DEVICE, cell[1])
            self.assertIn("kernelspec/impl/DeviceClassFacts.cpp:", cell[2])
            self.assertIn("MlxBackendKind::METAL", cell[1])


def _graph_tree(test, files):
    """A throwaway repository whose libnd4j/include/graph holds `files` ({rel: text}); a _LaneReader over it."""
    td = tempfile.TemporaryDirectory()
    test.addCleanup(td.cleanup)
    root = os.path.join(td.name, "libnd4j", "include", "graph")
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return cs._LaneReader(td.name)


class IndexRegionTypesReaderTest(unittest.TestCase):
    """LANE_INDEX_REGION_INT32 / _INT64: one fact per member of the list-valued LaneTableTraits::indexRegionTypes, read from the
    registration's `.withIndexRegionTypes({...})` (a setter that moves its parameter in); no call is the empty default."""

    TRAITS = ("struct LaneTableTraits {\n  bool dataDependentExtents = false;\n  std::vector<DataType> indexRegionTypes;\n"
              "  LaneTableTraits withIndexRegionTypes(std::vector<DataType> types) const {\n"
              "    LaneTableTraits result = *this;\n    result.indexRegionTypes = std::move(types);\n    return result;\n  }\n"
              "  bool holdsIndexRegion(DataType type) const {\n    for (DataType declared : indexRegionTypes)\n"
              "      if (declared == type) return true;\n    return false;\n  }\n};\n")

    def _cells(self, traits_expr):
        reg = "KernelLane<FooLane> fooLane{exprTable(), tensorTable(), %s};\n" % traits_expr
        reader = _graph_tree(self, {"kernelspec/KernelLaneTables.h": self.TRAITS, "cpu/FooLane.cpp": reg})
        state = reader.traits_member("indexRegionTypes", "FooLane", [])
        out = {}
        for fact, (field, member) in cs._FACT_TRAIT_LIST_MEMBER.items():
            out[fact] = cs._trait_list_member_cell(field, member, state)
        return out

    def test_a_declared_pair_holds_both_facts(self):
        cells = self._cells("LaneTableTraits{}.withIndexRegionTypes({DataType::INT64, DataType::INT32})")
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT32][0], cs.HOLDS)
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT64][0], cs.HOLDS)
        self.assertIn("{INT32,INT64}", cells[cs.LF_INDEX_REGION_INT64][1])

    def test_an_int32_only_declaration_lacks_the_int64_region(self):
        cells = self._cells("LaneTableTraits{}.withIndexRegionTypes({sd::DataType::INT32})")
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT32][0], cs.HOLDS)
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT64][0], cs.ABSENT)

    def test_no_declaration_is_the_empty_default(self):
        cells = self._cells("LaneTableTraits{}")
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT32][0], cs.ABSENT)
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT64][0], cs.ABSENT)

    def test_a_list_the_text_does_not_spell_is_undecidable_never_a_guess(self):
        cells = self._cells("LaneTableTraits{}.withIndexRegionTypes(laneRegionTypes())")
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT32][0], cs.UNDECIDABLE)
        self.assertEqual(cells[cs.LF_INDEX_REGION_INT64][0], cs.UNDECIDABLE)


class PerLaneHookWalkTest(unittest.TestCase):
    """A member call from shared kernelspec code (`lane.loadTensor(`) reaches the method of whichever lane type the code is
    instantiated with.  The per-lane walk (hook_ok) lets it enter only that lane's own methods, so a metadata twin that defines no
    loadTensor does not reach a read its emitting twin's loadTensor makes (TRAIT_ facts read there are NOT_READ_ON_LANE)."""

    SHARED = ("template <typename Lane>\nint offsetOf(Lane& lane) {\n  if constexpr (HasArgumentBase<Lane>::value) return lane.argumentBase(0);\n"
              "  return 0;\n}\n"
              "template <typename Lane>\nint readValue(Lane& lane) {\n  return lane.loadTensor(0);\n}\n"
              "template <typename Lane>\nbool admitThing(Lane& lane) {\n  return readValue(lane) > 0;\n}\n")
    LANES = ("#include \"kernelspec/Shared.h\"\n"
             "struct EmitLane {\n  int argumentBase(int argument);\n  int loadTensor(int input) {\n    return offsetOf(*this);\n  }\n};\n"
             "struct MetaLane {\n  int width(int input);\n};\n")

    def _walk(self, own):
        reader = _graph_tree(self, {"kernelspec/Shared.h": self.SHARED, "cpu/Lanes.h": self.LANES})
        ci = cs._call_index(reader)
        code = reader.idx.source("kernelspec/Shared.h").code
        start = ci.enclosing("kernelspec/Shared.h", code.index("HasArgumentBase<Lane>"))
        self.assertIsNotNone(start)
        self.assertEqual(start.name, "offsetOf")
        path, _ex = cs._caller_walk(ci, start, cs._is_admission_root, lambda c: False,
                                    hook_ok=None if own is None else (lambda callee: callee.owner in own))
        return [nd.name for nd in path] if path else None

    def test_the_lane_agnostic_walk_reaches_admission(self):
        self.assertEqual(self._walk(None), ["offsetOf", "loadTensor", "readValue", "admitThing"])

    def test_the_emitting_lane_reaches_admission_through_its_own_method(self):
        self.assertEqual(self._walk({"EmitLane"}), ["offsetOf", "loadTensor", "readValue", "admitThing"])

    def test_a_twin_without_the_method_does_not(self):
        self.assertIsNone(self._walk({"MetaLane"}))


class _FakeCache(object):
    """The two members read_seal_rules uses of a SourceCache: .repo (the memo key) and .get(rel)."""

    def __init__(self, repo, files):
        self.repo = repo
        self.files = files

    def get(self, rel):
        return self.files[rel]


class SealDerivationTest(unittest.TestCase):
    """T1 (ADR-0184 join tooling): a composite op a lane table leaves unassigned reads DERIVED_BY_SEAL out of build_table.  The lane
    reader resolves it (resolve_seal_derivations) to the outcome ExprLaneTable::seal() is forced to derive, read from
    KernelExprEmitter.h (ensureCompositeOutcome / seal): COMPOSE for a table that declares no hosting, CONDITIONAL on the named
    condition SEAL_DERIVATION for one that does.  The unresolved verdict reached the join as a missing op (43 false N rows)."""

    HEAD = "ExprLaneTable<L> lane;\nlane.map(ExprOp::A, f);\n"
    TAIL = "lane.seal(kernelspec::kEngineFoo);\n"
    HELPER_HOSTING = "inline void applyHosting(ExprLaneTable<L>& table) {\n  table.hostsNativeRegions(true);\n}\n"
    HELPER_PLAIN = "inline void applyPlain(ExprLaneTable<L>& table) {\n  table.assumeNothing();\n}\n"

    @staticmethod
    def _facts():
        return make_facts(composite=("E",))

    def _resolve(self, body, files=None, facts=None, before=cs.DERIVED_BY_SEAL):
        """(table, lane) of the fixture table `HEAD + body + TAIL` after resolve_seal_derivations; `before` is the verdict
        build_table alone gives the composite op E (what the join used to read)."""
        facts = facts or self._facts()
        sources = {"lane.cpp": cs.SourceFile("lane.cpp", self.HEAD + body + self.TAIL)}
        for name, text in (files or {}).items():
            sources[name] = cs.SourceFile(name, text)
        macros = cs.Macros(list(sources.values()))
        region = [r for r in cs.find_regions(sources["lane.cpp"], "expr", facts.engine_consts) if r.engine == "foo"][0]
        sc = cs.scan_region(region, macros, facts, "expr")
        table, _unnamed = cs.build_table(sc, "expr", facts)
        self.assertEqual(table["E"]["verdict"], before)
        lane = {"notes": [], "unresolved": [], "lifted": None}
        cs.resolve_seal_derivations(cs._cache(REPO), facts, lane, table, sc, sources)
        return table, lane

    # ---- a table that declares no hosting: seal() can only derive COMPOSE ----------------------------------------------------
    def test_a_table_without_hosting_derives_compose(self):
        table, lane = self._resolve("")
        e = table["E"]
        self.assertEqual(e["verdict"], cs.COMPOSED)
        self.assertIn("seal() derives COMPOSE", e["via"])
        self.assertRegex(e["via"], r"KernelExprEmitter\.h:\d+")   # the verified statements are cited by file:line
        self.assertTrue(any("derived outcome replaces DERIVED_BY_SEAL" in n for n in e["notes"]))
        info = lane["seal_derivation"]
        self.assertEqual((info["hosting"], info["derived"], info["proved"], info["conditional"]),
                         (cs.NO_HOSTING, ["E"], ["E"], []))
        self.assertEqual(lane["unresolved"], [])
        self.assertTrue(any(n.startswith("seal derivation (NO_HOSTING") for n in lane["notes"]))

    def test_nothing_is_derived_when_every_composite_op_is_named(self):
        table, lane = self._resolve("lane.map(ExprOp::E, g);\n", before=cs.TRANSLATED)
        self.assertEqual(table["E"]["verdict"], cs.TRANSLATED)
        self.assertEqual(lane["seal_derivation"]["derived"], [])
        self.assertIsNone(lane["seal_derivation"]["hosting"])
        self.assertEqual(lane["notes"], [])

    def test_hosting_declared_false_is_no_hosting(self):
        table, lane = self._resolve("lane.hostsNativeRegions(false);\n")
        self.assertEqual(lane["seal_derivation"]["hosting"], cs.NO_HOSTING)
        self.assertEqual(table["E"]["verdict"], cs.COMPOSED)

    # ---- a table that declares hosting: the outcome depends on the composition's reach ----------------------------------------
    def test_a_hosting_table_is_conditional_on_the_named_derivation_condition(self):
        table, lane = self._resolve("lane.hostsNativeRegions(true);\n")
        e = table["E"]
        self.assertEqual(e["verdict"], cs.CONDITIONAL)
        self.assertEqual(e["condition"], cs.SEAL_DERIVATION_ATOM)
        self.assertEqual([(b["when"], b["verdict"]) for b in e["branches"]],
                         [(cs.SEAL_DERIVATION_ATOM, cs.COMPOSED),
                          ("!(%s)" % cs.SEAL_DERIVATION_ATOM, cs.DERIVED_BY_SEAL)])
        self.assertIn("SUPPLY", e["branches"][1]["via"])
        info = lane["seal_derivation"]
        self.assertEqual(info["hosting"], cs.HOSTS_NATIVE_REGIONS)
        self.assertRegex(info["hostingWhere"][0], r"^lane\.cpp:\d+$")
        self.assertEqual((info["proved"], info["conditional"]), ([], ["E"]))

    def test_a_conditional_hosting_declaration_is_still_a_hosting_declaration(self):
        table, lane = self._resolve("if (kHasRegions) { lane.hostsNativeRegions(true); }\n")
        info = lane["seal_derivation"]
        self.assertEqual(info["hosting"], cs.HOSTS_NATIVE_REGIONS)
        self.assertIn("[under: kHasRegions]", info["hostingWhere"][0])
        self.assertEqual(table["E"]["verdict"], cs.CONDITIONAL)

    def test_a_vendor_op_list_is_conditional_on_the_derivation(self):
        table, lane = self._resolve("lane.delegatingVendorOps();\n")
        self.assertEqual(lane["seal_derivation"]["hosting"], cs.VENDOR_OP_LIST)
        e = table["E"]
        self.assertEqual(e["verdict"], cs.CONDITIONAL)
        self.assertEqual(e["branches"][0]["verdict"], cs.COMPOSED)
        self.assertIn("vendor op list", e["branches"][1]["via"])

    def test_a_run_time_hosting_argument_is_undecided_never_guessed(self):
        table, lane = self._resolve("lane.hostsNativeRegions(flag);\n")
        self.assertEqual(lane["seal_derivation"]["hosting"], cs.HOSTING_UNDECIDABLE)
        self.assertTrue(any(u.startswith("seal derivation:") and "run-time argument" in u for u in lane["unresolved"]),
                        lane["unresolved"])
        self.assertEqual(table["E"]["verdict"], cs.CONDITIONAL)

    # ---- a free helper applied to the table ------------------------------------------------------------------------------------
    def test_a_helper_that_declares_hosting_is_undecided(self):
        table, lane = self._resolve("applyHosting(lane);\n", files={"helpers.h": self.HELPER_HOSTING})
        info = lane["seal_derivation"]
        self.assertEqual(info["hosting"], cs.HOSTING_UNDECIDABLE)
        self.assertIn("declares hosting itself", info["hostingWhy"])
        self.assertEqual(table["E"]["verdict"], cs.CONDITIONAL)

    def test_a_helper_without_a_hosting_declaration_leaves_the_table_without_hosting(self):
        table, lane = self._resolve("applyPlain(lane);\n", files={"helpers.h": self.HELPER_PLAIN})
        self.assertEqual(lane["seal_derivation"]["hosting"], cs.NO_HOSTING)
        self.assertEqual(table["E"]["verdict"], cs.COMPOSED)

    def test_a_helper_defined_where_the_reader_cannot_see_it_is_undecided(self):
        table, lane = self._resolve("applyFixtureNowhere(lane);\n")
        info = lane["seal_derivation"]
        self.assertEqual(info["hosting"], cs.HOSTING_UNDECIDABLE)
        self.assertIn("is in none of the lane's files", info["hostingWhy"])
        self.assertEqual(table["E"]["verdict"], cs.CONDITIONAL)

    def test_a_helper_defined_in_a_header_the_lane_includes_is_read(self):
        # declareCarriedStorageDtypeDomain (LaneDtypeDomain.h) is applied to the NVRTC, PTX and Triton tables and is in no list of
        # files the reader knows: the lane file's own #include names it.  Its body declares no hosting, so the table derives COMPOSE
        # (before, the three lanes' 11 + 11 + 1 composite ops read CONDITIONAL on SEAL_DERIVATION).
        table, lane = self._resolve("#include <graph/kernelspec/LaneDtypeDomain.h>\n"
                                    "kernelspec::declareCarriedStorageDtypeDomain(lane, domain);\n")
        info = lane["seal_derivation"]
        self.assertEqual(info["hosting"], cs.NO_HOSTING)
        self.assertEqual(table["E"]["verdict"], cs.COMPOSED)
        self.assertEqual(lane["unresolved"], [])

    def test_an_include_that_names_no_file_leaves_the_helper_undecided(self):
        table, lane = self._resolve("#include <graph/kernelspec/NoSuchHeaderFixture.h>\n"
                                    "kernelspec::declareCarriedStorageDtypeDomain(lane, domain);\n")
        self.assertEqual(lane["seal_derivation"]["hosting"], cs.HOSTING_UNDECIDABLE)
        self.assertIn("graph/ headers they include", lane["seal_derivation"]["hostingWhy"])
        self.assertEqual(table["E"]["verdict"], cs.CONDITIONAL)

    class _Files(_FakeCache):
        """A SourceCache over named files: a path with no file is FileNotFoundError, as SourceFile.load raises it."""

        def get(self, rel):
            if rel not in self.files:
                raise FileNotFoundError(rel)
            return self.files[rel]

    def _declares(self, files, lane_text, name="applyDeep"):
        cache = self._Files("fixture-includes", dict((rel, cs.SourceFile(rel, text)) for rel, text in files.items()))
        return cs._helper_definition_declares(cache, {"lane.cpp": cs.SourceFile("lane.cpp", lane_text)}, name)

    def test_the_include_walk_is_transitive_nearest_first_and_ends_on_a_cycle(self):
        deep = "inline void applyDeep(ExprLaneTable<L>& table) {\n  table.%s;\n}\n"
        lane = "#include <graph/a.h>\n"
        chain = {"graph/a.h": '#include "graph/b.h"\n', "graph/b.h": "#include <graph/a.h>\n#include <graph/c.h>\n"}
        self.assertTrue(self._declares(dict(chain, **{"graph/c.h": deep % "hostsNativeRegions(true)"}), lane))
        self.assertFalse(self._declares(dict(chain, **{"graph/c.h": deep % "assumeNothing()"}), lane))
        self.assertIsNone(self._declares(dict(chain, **{"graph/c.h": "// no definition\n"}), lane))    # a cycle a <-> b still ends
        near = dict(chain, **{"graph/c.h": deep % "hostsNativeRegions(true)", "graph/b.h": "#include <graph/c.h>\n" + deep % "assumeNothing()"})
        self.assertFalse(self._declares(near, lane), "the nearest definition is the one read")

    def test_an_include_outside_graph_and_a_commented_include_are_not_followed(self):
        deep = "inline void applyDeep(ExprLaneTable<L>& table) {\n  table.assumeNothing();\n}\n"
        files = {"graph/a.h": deep, "system/a.h": deep}
        self.assertIsNone(self._declares(files, "#include <system/a.h>\n"))
        self.assertIsNone(self._declares(files, "// #include <graph/a.h>\n/* #include <graph/a.h> */\n"))
        self.assertFalse(self._declares(files, "#include <graph/a.h>\n"))

    def test_the_include_walk_is_bounded(self):
        files = dict(("graph/h%d.h" % i, "#include <graph/h%d.h>\n" % (i + 1)) for i in range(cs.HELPER_SEARCH_LIMIT + 8))
        files["graph/h%d.h" % (cs.HELPER_SEARCH_LIMIT + 8)] = "inline void applyDeep(ExprLaneTable<L>& t) { t.assumeNothing(); }\n"
        self.assertIsNone(self._declares(files, "#include <graph/h0.h>\n"))

    # ---- a registration under a condition the text cannot decide -------------------------------------------------------------
    def test_a_conditional_cell_resolves_its_complement_branch(self):
        table, lane = self._resolve("if (kSomething) { lane.map(ExprOp::E, g); }\n", before=cs.CONDITIONAL)
        e = table["E"]
        self.assertEqual(e["verdict"], cs.CONDITIONAL)
        self.assertEqual([b["verdict"] for b in e["branches"]], [cs.TRANSLATED, cs.COMPOSED])
        self.assertEqual(e["branches"][1]["when"], "!(%s)" % e["branches"][0]["when"])
        self.assertEqual((lane["seal_derivation"]["derived"], lane["seal_derivation"]["conditional"]), (["E"], ["E"]))

    def test_a_conditional_cell_of_a_hosting_table_splits_its_complement_branch(self):
        table, _lane = self._resolve("lane.hostsNativeRegions(true);\nif (kSomething) { lane.map(ExprOp::E, g); }\n",
                                     before=cs.CONDITIONAL)
        e = table["E"]
        self.assertEqual([b["verdict"] for b in e["branches"]], [cs.TRANSLATED, cs.COMPOSED, cs.DERIVED_BY_SEAL])
        self.assertTrue(e["branches"][1]["when"].endswith(" && " + cs.SEAL_DERIVATION_ATOM), e["branches"][1]["when"])
        self.assertTrue(e["branches"][2]["when"].endswith(" && !(%s)" % cs.SEAL_DERIVATION_ATOM), e["branches"][2]["when"])

    # ---- the verified seal() rules -------------------------------------------------------------------------------------------
    def test_the_seal_rules_are_cited_with_lines_and_cross_checked_against_the_header(self):
        lines = cs.read_seal_rules(cs._cache(REPO))["lines"]
        self.assertEqual(sorted(lines), ["compose", "derive", "reject", "supply", "throw"])
        for rule, where in lines.items():
            self.assertRegex(where, r"KernelExprEmitter\.h:\d+(?:-\d+)?$", rule)
        number = lambda rule: int(re.search(r":(\d+)", lines[rule]).group(1))  # noqa: E731
        self.assertLess(number("compose"), number("supply"))
        self.assertLess(number("supply"), number("reject"))
        self.assertLess(number("derive"), number("throw"))
        path = os.path.join(REPO, "libnd4j", "include", "graph", "kernelspec", "KernelExprEmitter.h")
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read().split("\n")
        for rule, snippet in (("compose", "assign(op).composed = true;"), ("supply", "assign(op).supplied = true;"),
                              ("reject", "derivedRejectReasons_"), ("derive", "ensureCompositeOutcome(")):
            self.assertIn(snippet, text[number(rule) - 1], rule)

    def test_a_changed_derivation_statement_is_a_locator_error_not_a_guess(self):
        real = cs._cache(REPO).get(cs.EMIT_REL).raw
        for old, new in (("assign(op).composed = true;", "assign(op).composed = false;"),
                         ("else if (hostsNativeRegions_) {", "else if (hostsRegions_) {"),
                         (" does not implement:", " is incomplete:")):
            self.assertIn(old, real, old)
            repo = "fixture-seal-drift-%s" % re.sub(r"\W", "", old)
            self.addCleanup(cs._SEAL_RULES.pop, (repo, cs.EMIT_REL), None)
            cache = _FakeCache(repo, {cs.EMIT_REL: cs.SourceFile(cs.EMIT_REL, real.replace(old, new, 1))})
            with self.subTest(changed=old):
                with self.assertRaises(cs.LocatorError):
                    cs.read_seal_rules(cache)


class SealDerivationRealTreeTest(unittest.TestCase):
    """The lane reader over the real tree: no derived composite op is left as the unresolved verdict."""

    @classmethod
    def setUpClass(cls):
        cls.lanes = cs.read_all_lanes(REPO)

    def _read_lanes(self):
        return [(e, l) for e, l in self.lanes.items() if l.get("status") != cs.NOT_READ and l.get("seal_derivation")]

    def test_every_expr_lane_carries_the_derivation_record(self):
        read = self._read_lanes()
        self.assertTrue(read)
        for engine, lane in read:
            info = lane["seal_derivation"]
            self.assertTrue(set(info["derived"]) <= set(lane["expr"]), engine)
            self.assertEqual(sorted(info["proved"] + info["conditional"]), sorted(info["derived"]), engine)

    def test_no_cell_is_left_as_the_unresolved_verdict(self):
        for engine, lane in self._read_lanes():
            for op, cell in lane["expr"].items():
                self.assertNotEqual(cell["verdict"], cs.DERIVED_BY_SEAL, "%s %s" % (engine, op))

    def test_a_table_without_hosting_leaves_no_derived_branch_unresolved(self):
        seen = 0
        for engine, lane in self._read_lanes():
            info = lane["seal_derivation"]
            if info["hosting"] != cs.NO_HOSTING:
                continue
            for op in info["derived"]:
                seen += 1
                for b in lane["expr"][op].get("branches") or []:
                    self.assertNotEqual(b["verdict"], cs.DERIVED_BY_SEAL, "%s %s %s" % (engine, op, b["when"]))
        self.assertGreater(seen, 0, "no lane declares no hosting")

    def test_a_hosting_table_is_never_proved_either_way(self):
        seen = 0
        for engine, lane in self._read_lanes():
            info = lane["seal_derivation"]
            if info["hosting"] in (None, cs.NO_HOSTING):
                continue
            for op in info["derived"]:
                seen += 1
                cell = lane["expr"][op]
                self.assertEqual(cell["verdict"], cs.CONDITIONAL, "%s %s" % (engine, op))
                self.assertTrue(any(cs.SEAL_DERIVATION_ATOM in (b["when"] or "") for b in cell["branches"]),
                                "%s %s" % (engine, op))
        self.assertGreater(seen, 0, "no lane declares hosting")

    def test_nvrtc_and_ptx_min_max_are_not_read_as_unimplemented(self):
        """H1 'implement MIN/MAX on NVRTC/PTX' was a false verdict: both are composite ops the lane's seal() derives."""
        for engine in ("nvrtc", "ptx"):
            for op in ("MIN", "MAX"):
                cell = self.lanes[engine]["expr"][op]
                self.assertNotIn(cell["verdict"], (cs.DERIVED_BY_SEAL, cs.UNASSIGNED, cs.REJECTED), "%s %s" % (engine, op))

    def test_the_gpu_lanes_declare_no_hosting_so_every_op_they_leave_unassigned_derives_compose(self):
        """The NVRTC, PTX and Triton tables apply declareCarriedStorageDtypeDomain (LaneDtypeDomain.h), a helper whose body declares no
        hosting; the reader followed the lane files' #include to it only after it was added to a list of files, so the three lanes
        read HOSTING_UNDECIDABLE and their 11 + 11 + 1 derived composite ops CONDITIONAL on SEAL_DERIVATION.  With no hosting seal() can
        derive nothing but COMPOSE (or throw), so each of them is composed."""
        for engine in ("nvrtc", "ptx", "triton"):
            with self.subTest(engine=engine):
                info = self.lanes[engine]["seal_derivation"]
                self.assertEqual(info["hosting"], cs.NO_HOSTING, info.get("hostingWhy"))
                self.assertTrue(info["derived"], "the lane leaves a composite op unassigned")
                self.assertEqual((info["conditional"], sorted(info["proved"])), ([], sorted(info["derived"])))
                for op in info["derived"]:
                    self.assertEqual(self.lanes[engine]["expr"][op]["verdict"], cs.COMPOSED, op)


class TokenExpandedFactTest(unittest.TestCase):
    """W11: BELOW_EXPANDED (ProgramCondition::BELOW_EXPANDED: the lane's BELOW token is EXPAND, TensorLaneTable::mode(TensorOp::BELOW)
    == EXPAND) is read from the BELOW cell exactly as OFFSET_EXPANDED is from OFFSET's.  No reader answered it, so it was UNDECIDABLE
    for every lane and every row that names it was CONDITIONAL."""

    TENSORS = ("WIDEN", "PERMUTE", "PAD", "READ", "OFFSET", "BELOW")

    def _table(self, body):
        facts = make_facts(tensor=self.TENSORS)
        text = "TensorLaneTable<Lane> t;\n" + body + "t.seal(kernelspec::kEngineFoo);\n"
        table, _sc, _region, _unnamed = read_fixture({"lane.cpp": text}, kind="tensor", facts=facts)
        return table

    def test_the_fact_is_registered_with_a_column_and_a_definition(self):
        self.assertIn(cs.LF_BELOW_EXPANDED, cs.LANE_FACT_NAMES)
        self.assertEqual(cs.LANE_FACT_SHORT[cs.LF_BELOW_EXPANDED], "BELOW_EXP")
        self.assertLess(cs.LANE_FACT_NAMES.index(cs.LF_OFFSET_EXPANDED), cs.LANE_FACT_NAMES.index(cs.LF_BELOW_EXPANDED))
        self.assertNotIn(cs.LF_BELOW_EXPANDED, cs.PENDING_ENUMERATOR_FACTS)   # the tree names it: ProgramCondition::BELOW_EXPANDED

    def test_an_expand_declaration_holds_and_the_siblings_read_their_own_cells(self):
        table = self._table("t.expand(TensorOp::BELOW);\nt.emit(TensorOp::OFFSET, kexprOffset);\n")
        below, offset = cs._f_below(table), cs._f_offset(table)
        self.assertEqual((below[0], offset[0]), (cs.HOLDS, cs.ABSENT))
        self.assertIn("TensorLaneTable::mode(BELOW) == EXPAND (", below[1])
        self.assertRegex(below[2], r"^lane\.cpp:\d+$")
        self.assertIn("OFFSET is TRANSLATED", offset[1])
        # and the other way round (the stablehlo shape: OFFSET expands, BELOW is emitted)
        table = self._table("t.emit(TensorOp::BELOW, kexprBelow);\nt.expand(TensorOp::OFFSET);\n")
        self.assertEqual((cs._f_below(table)[0], cs._f_offset(table)[0]), (cs.ABSENT, cs.HOLDS))

    def test_emit_supply_reject_and_an_unassigned_token_are_absent(self):
        for body, want in (("t.emit(TensorOp::BELOW, kexprBelow);\n", "TRANSLATED"), ("t.supply(TensorOp::BELOW);\n", "SUPPLIED"),
                           ("t.reject(TensorOp::BELOW, \"no\");\n", "REJECTED"), ("", "UNASSIGNED")):
            with self.subTest(body=body):
                below = cs._f_below(self._table(body))
                self.assertEqual(below[0], cs.ABSENT)
                self.assertIn("BELOW is %s" % want, below[1])

    def test_a_registration_under_a_run_time_condition_is_undecidable_never_a_guess(self):
        table = self._table("if (kRuntimeFlag) { t.expand(TensorOp::BELOW); } else { t.emit(TensorOp::BELOW, kexprBelow); }\n")
        below = cs._f_below(table)
        self.assertEqual(below[0], cs.UNDECIDABLE)
        self.assertIn("BELOW registration is conditional", below[1])

    def test_a_table_without_the_cell_is_undecidable(self):
        for table in (None, {}, {"OFFSET": {"verdict": cs.COMPOSED, "verb": "expand", "via": "x", "line": "a.cpp:1"}}):
            below = cs._f_below(table)
            self.assertEqual(below[0], cs.UNDECIDABLE)
            self.assertEqual(below[1], "the lane's TensorOp table has no BELOW cell")

    def test_the_offset_reader_keeps_its_wording(self):
        cell = {"verdict": cs.COMPOSED, "verb": "expand", "via": "lane.expand", "line": "a.cpp:3", "conditional": False}
        self.assertEqual(cs._f_offset({"OFFSET": cell}), (cs.HOLDS, "TensorLaneTable::mode(OFFSET) == EXPAND (lane.expand)", "a.cpp:3"))
        self.assertEqual(cs._f_offset({})[1], "the lane's TensorOp table has no OFFSET cell")


class BelowExpandedRealTreeTest(unittest.TestCase):
    """W11 over the real tree: every engine answers BELOW_EXPANDED from its own BELOW cell."""

    @classmethod
    def setUpClass(cls):
        cls.adm = cs.read_all_lane_admission(REPO)
        cls.lanes = cs.read_all_lanes(REPO)

    def test_the_vocabulary_names_it_as_a_tree_enumerator(self):
        vocab, _n = cs.read_lane_vocabulary(REPO)
        entry = vocab[cs.LF_BELOW_EXPANDED]
        self.assertEqual((entry["scope"], entry["enumerator"], entry["status"]), ("TYPE", True, "ENUMERATOR"))

    def test_no_engine_is_left_undecided_for_want_of_a_reader(self):
        seen = 0
        for engine, rec in self.adm.items():
            cell = rec["facts"][cs.LF_BELOW_EXPANDED]
            offset = rec["facts"][cs.LF_OFFSET_EXPANDED]["verdict"]
            if offset in (cs.HOLDS, cs.ABSENT):
                seen += 1
                self.assertIn(cell["verdict"], (cs.HOLDS, cs.ABSENT), "%s: %s" % (engine, cell["detail"]))
        self.assertGreater(seen, 0)

    def test_the_answer_is_the_lanes_own_below_cell(self):
        seen = 0
        for engine, rec in self.adm.items():
            cell = (self.lanes[engine].get("tensor") or {}).get("BELOW")
            fact = rec["facts"][cs.LF_BELOW_EXPANDED]["verdict"]
            if cell is None or cell.get("conditional") or cell["verdict"] in (cs.CONDITIONAL, cs.UNDECIDABLE):
                continue
            seen += 1
            want = cs.HOLDS if (cell["verdict"] == cs.COMPOSED and cell.get("verb") == "expand") else cs.ABSENT
            self.assertEqual(fact, want, "%s BELOW cell %s/%s" % (engine, cell["verdict"], cell.get("verb")))
        self.assertGreater(seen, 0)


def _repo_tree(test, files):
    """A throwaway repository holding `files` ({repository-relative path: text}); returns its root."""
    td = tempfile.TemporaryDirectory()
    test.addCleanup(td.cleanup)
    for rel, text in files.items():
        path = os.path.join(td.name, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return td.name


class ArtifactGuardEvaluationTest(unittest.TestCase):
    """T2: eval_artifact_guard evaluates the `#if` condition of nativeArtifactFoldOrder() three-valued over the macros one chip's
    build stamps.  state(name) -> (defined True | False | None, integer value | None)."""

    THREE_ARM = "defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)"

    @staticmethod
    def _state(table):
        return lambda name: table.get(name, (False, None))

    def _eval(self, expr, table):
        return cs.eval_artifact_guard(expr, self._state(table))

    def test_defined_and_value_tests(self):
        self.assertIs(self._eval("defined(A)", {"A": (True, 1)}), True)
        self.assertIs(self._eval("defined(A)", {}), False)
        self.assertIs(self._eval("defined A", {"A": (True, None)}), True)       # the `defined X` spelling
        self.assertIs(self._eval("A", {"A": (True, 1)}), True)
        self.assertIs(self._eval("A", {"A": (True, 0)}), False)                  # -DA=0: defined, false in an #if
        self.assertIs(self._eval("A", {"A": (True, None)}), None)                # a value the build files do not spell
        self.assertIs(self._eval("A", {}), False)                                # an undefined name is 0 in an #if
        self.assertIs(self._eval("1", {}), True)
        self.assertIs(self._eval("0", {}), False)

    def test_connectives_are_three_valued(self):
        undecided = {"A": (None, None)}
        self.assertIs(self._eval("defined(A) || defined(B)", dict(undecided, B=(True, 1))), True)   # None || True
        self.assertIsNone(self._eval("defined(A) || defined(B)", undecided))                          # None || False
        self.assertIs(self._eval("defined(A) && defined(B)", undecided), False)                       # None && False
        self.assertIsNone(self._eval("defined(A) && defined(B)", dict(undecided, B=(True, 1))))     # None && True
        self.assertIsNone(self._eval("!defined(A)", undecided))
        self.assertIs(self._eval("!defined(A)", {}), True)
        self.assertIs(self._eval("!(defined(A) && defined(B))", {"A": (True, 1)}), True)

    def test_the_three_arm_guard_over_each_kind_of_build(self):
        cuda = {"SD_CUDA": (True, 1)}
        tpu = {"SD_TPU": (True, 1)}
        vulkan = {"SD_VULKAN": (True, 1), "HAVE_VULKAN": (True, 1)}
        self.assertIs(self._eval(self.THREE_ARM, cuda), True)
        self.assertIs(self._eval(self.THREE_ARM, tpu), True)
        self.assertIs(self._eval(self.THREE_ARM, vulkan), True)
        self.assertIs(self._eval(self.THREE_ARM, {}), False)                               # the CPU artifact
        self.assertIs(self._eval(self.THREE_ARM, {"SD_VULKAN": (True, 1), "HAVE_VULKAN": (True, 0)}), False)
        self.assertIs(self._eval(self.THREE_ARM, {"SD_VULKAN": (True, 1)}), False)          # no HAVE_VULKAN: arm is false
        # the arm a conditional stamp could decide stays undecided; another decided arm still wins
        self.assertIsNone(self._eval(self.THREE_ARM, {"SD_VULKAN": (True, 1), "HAVE_VULKAN": (None, None)}))
        self.assertIs(self._eval(self.THREE_ARM, {"SD_VULKAN": (True, 1), "HAVE_VULKAN": (None, None),
                                                  "SD_TPU": (True, 1)}), True)

    def test_a_token_outside_the_grammar_is_undecidable_never_guessed(self):
        for expr in ("A == 1", "defined(A", "defined(A) defined(B)", "", "A &&", "defined()", "A ? B : C", "&& A"):
            with self.subTest(expr=expr):
                with self.assertRaises(cs._Undecidable):
                    self._eval(expr, {})


class ChipStampsTest(unittest.TestCase):
    """T2: read_chip_stamps / artifact_fold_by_chip read which macros each chip's native artifact defines from libnd4j/CMakeLists.txt
    and libnd4j/cmake/*.cmake, never from a list in the reader."""

    TOP = ("cmake_minimum_required(VERSION 3.15)\n"
           "# the identity chain: each chip stamps its own macro, the else is the cpu artifact\n"
           "if(SD_TPU)\n    add_compile_definitions(SD_TPU=1)\n"
           "elseif(SD_VULKAN)\n    add_compile_definitions(SD_VULKAN=1)\n"
           "elseif(SD_CUDA)\n    add_compile_definitions(SD_CUDA=1)\n"
           "else()\n    add_compile_definitions(SD_CPU=1)\nendif()\n"
           "# the chain that calls the chip's build function\n"
           "if(SD_CUDA)\n    setup_cuda_build()\n"
           "elseif(SD_VULKAN)\n    setup_vulkan_build()\n"
           "elseif(SD_TPU)\n    setup_tpu_build()\n"
           "else()\n    setup_cpu_build()\nendif()\n")
    FUNCTIONS = ("function(setup_cuda_build)\n    add_compile_definitions(SD_CUDA=true)\nendfunction()\n"
                 "function(setup_vulkan_build)\n%s\nendfunction()\n"
                 "function(setup_tpu_build)\n    add_compile_definitions(SD_TPU=1)\nendfunction()\n"
                 "function(setup_cpu_build)\n    add_compile_definitions(SD_CPU=true)\nendfunction()\n")
    VULKAN_BUILD = "    add_compile_definitions(SD_VULKAN=1 HAVE_VULKAN=1)"
    THREE_ARM = ArtifactGuardEvaluationTest.THREE_ARM

    def _repo(self, vulkan_build=VULKAN_BUILD, top=TOP):
        return _repo_tree(self, {"libnd4j/CMakeLists.txt": top,
                                 "libnd4j/cmake/Chips.cmake": self.FUNCTIONS % vulkan_build})

    def test_each_chip_gets_the_definitions_its_own_build_stamps(self):
        stamps = cs.read_chip_stamps(self._repo())
        self.assertEqual(stamps["buildFunctions"], {"setup_cuda_build": "cuda", "setup_vulkan_build": "vulkan",
                                                    "setup_tpu_build": "tpu"})
        chips = stamps["chips"]
        self.assertEqual(sorted(chips), sorted(cs.ARTIFACT_CHIPS))
        self.assertEqual(sorted(chips["vulkan"]), ["HAVE_VULKAN", "SD_VULKAN"])
        self.assertEqual(sorted(chips["cuda"]), ["SD_CUDA"])
        self.assertEqual(sorted(chips["tpu"]), ["SD_TPU"])
        self.assertEqual(sorted(chips["cpu"]), ["SD_CPU"])                  # the else of the identity chain
        self.assertEqual((chips["hexagon"], chips["levelzero"]), ({}, {}))  # a chip whose build stamps nothing
        self.assertTrue(all(d["unconditional"] for c in chips.values() for d in c.values()))
        self.assertRegex(chips["vulkan"]["HAVE_VULKAN"]["where"], r"^libnd4j/cmake/Chips\.cmake:\d+$")

    def test_the_three_arm_guard_over_each_chip(self):
        table, undecided = cs.artifact_fold_by_chip(self._repo(), self.THREE_ARM, "DEVICE_BLOCK", "HOST_CHUNKS")
        self.assertEqual(table, {"cpu": "HOST_CHUNKS", "cuda": "DEVICE_BLOCK", "tpu": "DEVICE_BLOCK",
                                 "hexagon": "HOST_CHUNKS", "vulkan": "DEVICE_BLOCK", "levelzero": "HOST_CHUNKS"})
        self.assertEqual(undecided, {})

    def test_the_value_conjunct_of_the_vulkan_arm_is_honoured(self):
        """`defined(HAVE_VULKAN) && HAVE_VULKAN`: a Vulkan build that stamps HAVE_VULKAN=0 runs the host fold."""
        table, undecided = cs.artifact_fold_by_chip(
            self._repo("    add_compile_definitions(SD_VULKAN=1 HAVE_VULKAN=0)"), self.THREE_ARM, "DEVICE_BLOCK", "HOST_CHUNKS")
        self.assertEqual(table["vulkan"], "HOST_CHUNKS")
        self.assertEqual(table["cuda"], "DEVICE_BLOCK")
        self.assertEqual(undecided, {})

    def test_a_conditional_stamp_leaves_that_chip_undecided_not_defaulted(self):
        build = "    add_compile_definitions(SD_VULKAN=1)\n    if(Vulkan_FOUND)\n        add_compile_definitions(HAVE_VULKAN=1)\n    endif()"
        table, undecided = cs.artifact_fold_by_chip(self._repo(build), self.THREE_ARM, "DEVICE_BLOCK", "HOST_CHUNKS")
        self.assertIsNone(table["vulkan"])
        self.assertEqual(list(undecided), ["vulkan"])
        self.assertIn("HAVE_VULKAN", undecided["vulkan"])
        self.assertEqual((table["cpu"], table["cuda"]), ("HOST_CHUNKS", "DEVICE_BLOCK"))   # the other chips are still decided

    def test_a_definition_no_chain_attributes_to_a_chip_leaves_the_other_chips_undecided(self):
        """SD_CPU is also stamped by setup_cpu_build(), which no chain calls under a chip option: any chip's build could reach it."""
        table, undecided = cs.artifact_fold_by_chip(self._repo(), "defined(SD_CPU)", "DEVICE_BLOCK", "HOST_CHUNKS")
        self.assertEqual(table["cpu"], "DEVICE_BLOCK")                      # the cpu chip stamps it unconditionally
        self.assertTrue(all(table[c] is None for c in cs.ARTIFACT_CHIPS if c != "cpu"), table)
        self.assertEqual(sorted(undecided), sorted(c for c in cs.ARTIFACT_CHIPS if c != "cpu"))
        self.assertIn("SD_CPU is stamped only conditionally or by a definition the build chains do not attribute", undecided["cuda"])

    def test_a_global_definition_applies_to_every_chip(self):
        top = "cmake_minimum_required(VERSION 3.15)\nadd_compile_definitions(SD_TPU=1)\n"
        repo = _repo_tree(self, {"libnd4j/CMakeLists.txt": top})
        table, _undecided = cs.artifact_fold_by_chip(repo, "defined(SD_TPU)", "DEVICE_BLOCK", "HOST_CHUNKS")
        self.assertEqual(set(table.values()), {"DEVICE_BLOCK"})

    def test_a_tree_without_the_top_cmake_file_is_a_locator_error(self):
        with self.assertRaises(cs.LocatorError):
            cs.read_chip_stamps(_repo_tree(self, {"libnd4j/cmake/Chips.cmake": self.FUNCTIONS % self.VULKAN_BUILD}))

    def test_the_chip_build_files_are_inputs_of_the_result_cache(self):
        """A file the reader opens that is not in reader_input_files makes the cached computation skip its store (`read outside
        the enumerated input set`), so lane facts would be recomputed (~10 s) on every run; and a build-file edit must change
        the cache key."""
        repo = self._repo()
        listed = dict(cs.reader_input_files(repo))
        read = cs.read_chip_stamps(repo)["files"]
        self.assertEqual(read, ["libnd4j/CMakeLists.txt", "libnd4j/cmake/Chips.cmake"])
        for rel in read:
            self.assertIn(rel, listed)
        before = dict(cs._hash_inputs(repo))
        with open(os.path.join(repo, "libnd4j", "cmake", "Chips.cmake"), "a", encoding="utf-8") as f:
            f.write("add_compile_definitions(SD_EXTRA=1)\n")
        after = dict(cs._hash_inputs(repo))
        self.assertNotEqual(after["libnd4j/cmake/Chips.cmake"], before["libnd4j/cmake/Chips.cmake"])
        self.assertEqual(after["libnd4j/CMakeLists.txt"], before["libnd4j/CMakeLists.txt"])

    def test_a_missing_top_cmake_file_is_part_of_the_key(self):
        repo = _repo_tree(self, {"libnd4j/cmake/Chips.cmake": self.FUNCTIONS % self.VULKAN_BUILD})
        self.assertEqual(dict(cs._hash_inputs(repo))["libnd4j/CMakeLists.txt"], "-")


class ArtifactFoldReaderTest(unittest.TestCase):
    """T2: _LaneReader.artifact_fold reads nativeArtifactFoldOrder() as ONE `#if` condition and its `#else` (whatever the condition
    is) and decides each chip from the build files.  It used to accept only the one-token `defined(SD_CUDA)` shape, so the
    three-arm guard of the real tree made every Triton fold order UNDECIDABLE."""

    THREE_ARM = ArtifactGuardEvaluationTest.THREE_ARM
    CMAKE = {"libnd4j/CMakeLists.txt": ChipStampsTest.TOP, "libnd4j/cmake/Chips.cmake": ChipStampsTest.FUNCTIONS % ChipStampsTest.VULKAN_BUILD}
    KLT = "kernelspec/KernelLaneTables.h"

    @staticmethod
    def _function(body):
        return "enum class LaneFoldOrder { HOST_CHUNKS, DEVICE_BLOCK };\nconstexpr LaneFoldOrder nativeArtifactFoldOrder() {\n%s}\n" % body

    def _reader(self, body, cmake=True):
        files = {"libnd4j/include/graph/%s" % self.KLT: self._function(body)}
        if cmake:
            files.update(self.CMAKE)
        return cs._LaneReader(_repo_tree(self, files))

    ARMS = "  return LaneFoldOrder::DEVICE_BLOCK;\n#else\n  return LaneFoldOrder::HOST_CHUNKS;\n#endif\n"

    def test_the_three_arm_guard_is_read_per_chip(self):
        tag, if_value, else_value, where, guard, chips, undecided = self._reader("#if %s\n%s" % (self.THREE_ARM, self.ARMS)).artifact_fold()
        self.assertEqual((tag, if_value, else_value, guard), ("ARTIFACT", "DEVICE_BLOCK", "HOST_CHUNKS", self.THREE_ARM))
        self.assertEqual(chips, {"cpu": "HOST_CHUNKS", "cuda": "DEVICE_BLOCK", "tpu": "DEVICE_BLOCK", "hexagon": "HOST_CHUNKS",
                                 "vulkan": "DEVICE_BLOCK", "levelzero": "HOST_CHUNKS"})
        self.assertEqual(undecided, {})
        self.assertRegex(where, r"KernelLaneTables\.h:4, .*KernelLaneTables\.h:6$")

    def test_the_one_token_guard_still_reads(self):
        _tag, _i, _e, _w, guard, chips, _u = self._reader("#if defined(SD_CUDA)\n%s" % self.ARMS).artifact_fold()
        self.assertEqual(guard, "defined(SD_CUDA)")
        self.assertEqual((chips["cuda"], chips["cpu"], chips["vulkan"], chips["tpu"]),
                         ("DEVICE_BLOCK", "HOST_CHUNKS", "HOST_CHUNKS", "HOST_CHUNKS"))

    def test_the_ifdef_and_ifndef_spellings(self):
        _t, _i, _e, _w, guard, chips, _u = self._reader("#ifdef SD_TPU\n%s" % self.ARMS).artifact_fold()
        self.assertEqual((guard, chips["tpu"], chips["cuda"]), ("defined(SD_TPU)", "DEVICE_BLOCK", "HOST_CHUNKS"))
        _t, if_value, else_value, _w, guard, chips, _u = self._reader(
            "#ifndef SD_TPU\n%s" % self.ARMS).artifact_fold()
        self.assertEqual((guard, if_value, else_value), ("!defined(SD_TPU)", "DEVICE_BLOCK", "HOST_CHUNKS"))
        self.assertEqual((chips["tpu"], chips["cuda"], chips["cpu"]), ("HOST_CHUNKS", "DEVICE_BLOCK", "DEVICE_BLOCK"))

    def test_returns_not_under_one_condition_and_its_else_are_undecidable(self):
        for body, why in (("#if defined(SD_CUDA)\n  return LaneFoldOrder::DEVICE_BLOCK;\n#elif defined(SD_TPU)\n"
                           "  return LaneFoldOrder::DEVICE_BLOCK;\n#else\n  return LaneFoldOrder::HOST_CHUNKS;\n#endif\n",
                           "3 return statements"),
                          ("#if defined(SD_CUDA)\n  return LaneFoldOrder::DEVICE_BLOCK;\n#endif\n"
                           "#if defined(SD_TPU)\n  return LaneFoldOrder::HOST_CHUNKS;\n#endif\n",
                           "not guarded by one #if condition and its #else"),
                          ("  return LaneFoldOrder::DEVICE_BLOCK;\n  return LaneFoldOrder::HOST_CHUNKS;\n",
                           "not under a preprocessor condition")):
            with self.subTest(why=why):
                with self.assertRaises(cs._Undecidable) as ctx:
                    self._reader(body).artifact_fold()
                self.assertIn(why, ctx.exception.why)

    def test_a_guard_outside_the_grammar_is_undecidable(self):
        with self.assertRaises(cs._Undecidable) as ctx:
            self._reader("#if SD_VERSION >= 3\n%s" % self.ARMS).artifact_fold()
        self.assertIn("outside defined / identifiers", ctx.exception.why)

    def test_a_tree_whose_chip_builds_cannot_be_read_is_undecidable(self):
        with self.assertRaises(cs._Undecidable) as ctx:
            self._reader("#if %s\n%s" % (self.THREE_ARM, self.ARMS), cmake=False).artifact_fold()
        self.assertIn("chip build files", ctx.exception.why)

    def test_a_guard_no_chip_decides_is_undecidable_with_the_reason(self):
        unattributed = {"libnd4j/CMakeLists.txt": "cmake_minimum_required(VERSION 3.15)\n",
                        "libnd4j/cmake/Chips.cmake": "function(helper)\n    add_compile_definitions(SD_CUDA=1)\nendfunction()\n"}
        files = {"libnd4j/include/graph/%s" % self.KLT: self._function("#if defined(SD_CUDA)\n%s" % self.ARMS)}
        files.update(unattributed)
        with self.assertRaises(cs._Undecidable) as ctx:
            cs._LaneReader(_repo_tree(self, files)).artifact_fold()
        self.assertIn("no chip's build decides the condition", ctx.exception.why)


class ArtifactFoldRealTreeTest(unittest.TestCase):
    """T2 over the real tree: the Triton lane's fold order is PER_ARTIFACT with one `<chip>:<VALUE>` token per decided chip."""

    @classmethod
    def setUpClass(cls):
        cls.fold = cs.read_artifact_fold(REPO)

    def test_the_cpu_and_cuda_artifacts_take_their_own_arms(self):
        self.assertEqual(self.fold["chips"]["cpu"], "HOST_CHUNKS")       # was UNDECIDABLE with the three-arm guard
        self.assertEqual(self.fold["chips"]["cuda"], "DEVICE_BLOCK")
        self.assertEqual((self.fold["ifValue"], self.fold["elseValue"]), ("DEVICE_BLOCK", "HOST_CHUNKS"))

    def test_every_chip_is_decided_from_the_build_files(self):
        self.assertEqual(sorted(self.fold["chips"]), sorted(cs.ARTIFACT_CHIPS))
        self.assertEqual(self.fold["undecided"], {})
        self.assertTrue(all(v in ("DEVICE_BLOCK", "HOST_CHUNKS") for v in self.fold["chips"].values()), self.fold["chips"])
        self.assertIn("SD_CUDA", self.fold["guard"])

    def test_every_build_file_the_reader_opened_is_in_the_cache_input_set(self):
        listed = set(rel for rel, _path in cs.reader_input_files(REPO))
        read = cs.read_chip_stamps(REPO)["files"]
        self.assertIn(cs.CMAKE_TOP_REL, read)
        self.assertTrue(set(read) <= listed, sorted(set(read) - listed))

    def test_the_guard_is_the_one_the_header_spells(self):
        path = os.path.join(REPO, "libnd4j", "include", "graph", "kernelspec", "KernelLaneTables.h")
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = re.search(r"nativeArtifactFoldOrder\s*\(\s*\)\s*\{\s*#if\s+([^\n]+)\n", text)
        self.assertIsNotNone(m)
        self.assertEqual(self.fold["guard"], cs.collapse(m.group(1)))

    def test_the_triton_fold_order_facts_name_the_chips(self):
        facts = cs.read_all_lane_facts(REPO)["triton"]
        seen = 0
        for lane in facts.values():
            for fact in (cs.LF_FOLD_HOST, cs.LF_FOLD_DEVICE):
                if fact not in lane:
                    continue
                seen += 1
                verdict, detail, _where = lane[fact][0], lane[fact][1], lane[fact][2]
                self.assertEqual(verdict, cs.PER_ARTIFACT, detail)
                self.assertIn("cpu:HOST_CHUNKS", detail)
                self.assertIn("cuda:DEVICE_BLOCK", detail)
        self.assertGreater(seen, 0, "the triton lane carries no fold-order fact")


class TableRequireCellTest(unittest.TestCase):
    """W12: a lane table's require(op, DeviceCapability) (TensorLaneTable::require, KernelLaneTables.h:1404; ExprLaneTable::require,
    KernelExprEmitter.h:1575) is a device requirement of the op's cell.  The cell carries the capability text, the file:line of the
    require() statement and the run-time conditions it sits under, whether the statement is written directly or is one entry of a
    three-callback X-macro (EMIT, EXPAND, REQUIRE: VulkanLaneMetadata.h's SD_VULKAN_TENSOR_TRANSLATIONS, whose REQUIRE(POSITIONS,
    INT64) entry no reader had followed into the join)."""

    TENSORS = ("WIDEN", "PERMUTE", "PAD", "READ")
    HEADER_WITH = (
        "\n#define XTENSOR3(EMIT, EXPAND, REQUIRE) \\\n"
        "  EMIT(WIDEN, kexprWiden) EXPAND(READ) \\\n"
        "  /* WIDEN holds i64 position registers. */ \\\n"
        "  REQUIRE(WIDEN, INT64)\n")
    HEADER_WITHOUT = (
        "\n#define XTENSOR3(EMIT, EXPAND, REQUIRE) \\\n"
        "  EMIT(WIDEN, kexprWiden) EXPAND(READ)\n")
    # VulkanLaneMetadata.h's shape: a block comment spanning backslash-continued lines (with an apostrophe) before the entry
    HEADER_COMMENTED = (
        "\n#define XTENSOR3(EMIT, EXPAND, REQUIRE) \\\n"
        "  EMIT(WIDEN, kexprWiden) EXPAND(READ) \\\n"
        "  /* WIDEN holds i64 position registers. A device without it satisfies the requirement through the \\\n"
        "     engine's word-pair legalization (the lane's own declaration), \\\n"
        "     so the row is admitted exactly when the pipeline builds it. */ \\\n"
        "  REQUIRE(WIDEN, INT64)\n")
    CPP = (
        "void build() {\n"
        "  TensorLaneTable<Lane> t;\n"
        "#define M_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, STATEMENT);\n"
        "#define M_EXPAND(OP) t.expand(TensorOp::OP);\n"
        "#define M_REQUIRE(OP, CAPABILITY) t.require(TensorOp::OP, kernelspec::DeviceCapability::CAPABILITY);\n"
        "  XTENSOR3(M_EMIT, M_EXPAND, M_REQUIRE)\n"
        "#undef M_EMIT\n#undef M_EXPAND\n#undef M_REQUIRE\n"
        "  t.seal(kernelspec::kEngineFoo);\n}\n")

    def _tensor(self, text, header=None):
        files = {"lane.cpp": text}
        if header is not None:
            files["x.h"] = header
        table, _sc, _region, _unnamed = read_fixture(files, kind="tensor", facts=make_facts(tensor=self.TENSORS))
        return table

    def test_a_require_entry_of_a_three_callback_macro_is_the_cells_requirement(self):
        table = self._tensor(self.CPP, self.HEADER_WITH)
        cell = table["WIDEN"]
        self.assertEqual(cell["verdict"], cs.TRANSLATED)          # the requirement does not change what the cell is
        self.assertEqual(cell["requires"], ["kernelspec::DeviceCapability::INT64"])
        line = 1 + [i for i, text in enumerate(self.HEADER_WITH.split("\n")) if "REQUIRE(WIDEN, INT64)" in text][0]
        self.assertEqual(cell["requiresAt"], ["x.h:%d" % line])   # the REQUIRE entry's own line, not the EMIT entry's
        self.assertNotEqual(cell["requiresAt"], [cell["line"]])
        self.assertEqual(cell["requiresWhen"], [[]])
        self.assertEqual(table["READ"]["requires"], [])            # the other entries of the macro carry none
        self.assertEqual(table["READ"]["requiresAt"], [])

    def test_a_block_comment_that_spans_continued_lines_does_not_end_the_macro_before_the_require_entry(self):
        # line splicing (phase 2) precedes comment removal (phase 3): the backslashes inside the comment continue the #define,
        # so the REQUIRE entry after the comment is still the macro's own (it was dropped when only the stripped text was read)
        for header in (self.HEADER_COMMENTED, self.HEADER_COMMENTED.replace("\n", "\r\n")):
            with self.subTest(crlf="\r\n" in header):
                table = self._tensor(self.CPP, header)
                cell = table["WIDEN"]
                self.assertEqual(cell["requires"], ["kernelspec::DeviceCapability::INT64"])
                line = 1 + [i for i, text in enumerate(header.replace("\r\n", "\n").split("\n")) if "REQUIRE(WIDEN, INT64)" in text][0]
                self.assertEqual(cell["requiresAt"], ["x.h:%d" % line])
                self.assertEqual(table["READ"]["verdict"], cs.COMPOSED)     # the entries before the comment are intact

    def test_the_same_macro_without_the_require_entry_carries_no_requirement(self):
        table = self._tensor(self.CPP, self.HEADER_WITHOUT)
        for op in ("WIDEN", "READ"):
            with self.subTest(op=op):
                self.assertEqual((table[op]["requires"], table[op]["requiresAt"], table[op]["requiresWhen"]), ([], [], []))
        self.assertEqual(table["WIDEN"]["verdict"], cs.TRANSLATED)

    def test_a_chained_and_a_separate_require_statement_are_read_like_the_macro_entry(self):
        chained = self._tensor("TensorLaneTable<Lane> t;\n"
                               "t.emit(TensorOp::WIDEN, kexprWiden).require(TensorOp::WIDEN, kernelspec::DeviceCapability::MATRIX_UNIT);\n"
                               "t.seal(kernelspec::kEngineFoo);\n")
        self.assertEqual((chained["WIDEN"]["requires"], chained["WIDEN"]["requiresAt"]),
                         (["kernelspec::DeviceCapability::MATRIX_UNIT"], ["lane.cpp:2"]))
        separate = self._tensor("TensorLaneTable<Lane> t;\n"
                                "t.emit(TensorOp::WIDEN, kexprWiden);\n"
                                "t.require(TensorOp::WIDEN, kernelspec::DeviceCapability::INT64);\n"
                                "t.require(TensorOp::WIDEN, kernelspec::DeviceCapability::FP64);\n"
                                "t.seal(kernelspec::kEngineFoo);\n")
        self.assertEqual(separate["WIDEN"]["requires"],
                         ["kernelspec::DeviceCapability::INT64", "kernelspec::DeviceCapability::FP64"])
        self.assertEqual(separate["WIDEN"]["requiresAt"], ["lane.cpp:3", "lane.cpp:4"])

    def test_a_require_under_a_run_time_condition_records_the_condition(self):
        table = self._tensor("TensorLaneTable<Lane> t;\n"
                             "t.emit(TensorOp::WIDEN, kexprWiden);\n"
                             "if (kRuntimeFlag) { t.require(TensorOp::WIDEN, kernelspec::DeviceCapability::INT64); }\n"
                             "t.seal(kernelspec::kEngineFoo);\n")
        cell = table["WIDEN"]
        self.assertEqual(cell["requires"], ["kernelspec::DeviceCapability::INT64"])
        self.assertEqual(cell["requiresWhen"], [["kRuntimeFlag"]])

    def test_a_requirement_on_a_token_the_lane_rejects_is_kept_beside_the_rejection(self):
        table = self._tensor("TensorLaneTable<Lane> t;\n"
                             "t.reject(TensorOp::WIDEN, \"no\");\n"
                             "t.require(TensorOp::WIDEN, kernelspec::DeviceCapability::INT64);\n"
                             "t.seal(kernelspec::kEngineFoo);\n")
        self.assertEqual(table["WIDEN"]["verdict"], cs.REJECTED)
        self.assertEqual(table["WIDEN"]["requires"], ["kernelspec::DeviceCapability::INT64"])

    def test_an_expression_table_require_is_read_too(self):
        facts = make_facts()
        text = ("ExprLaneTable<Lane> lane;\n"
                "lane.map(ExprOp::A, kexprA);\n"
                "lane.require(ExprOp::A, kernelspec::DeviceCapability::FP64);\n"
                "lane.seal(kernelspec::kEngineFoo);\n")
        table, _sc, _region, _unnamed = read_fixture({"lane.cpp": text}, kind="expr", facts=facts)
        self.assertEqual((table["A"]["verdict"], table["A"]["requires"], table["A"]["requiresAt"]),
                         (cs.TRANSLATED, ["kernelspec::DeviceCapability::FP64"], ["lane.cpp:3"]))
        self.assertEqual(table["B"].get("requires", []), [])


class ReduceLegalityAnchorsTest(unittest.TestCase):
    """T3: the reader of the REDUCE legality rules (read_reduce_rules) locates the statements of TensorLaneTable::legality(op, monoid,
    accumulator, nanFirst) and monoidTypeRejection(monoid, accumulator, nanFirst) (ADR-0182: the trailing `bool nanFirst = false`, the
    `!foldsInNativeOrder_[monoid]` clause of the association rule).  Its anchors predated both, every lane read as `legality(TensorOp,
    ReduceMonoid, DataType) no longer contains ...`, and the generated KERNELSPEC_COVERAGE.md listed all 13 lanes under `Lanes not read`."""

    KT = "libnd4j/include/graph/kernelspec/KernelLaneTables.h"

    @classmethod
    def setUpClass(cls):
        cls.rules = cs.read_reduce_rules(REPO)
        with open(os.path.join(REPO, cls.KT), encoding="utf-8", errors="replace") as f:
            cls.kt_lines = f.read().split("\n")
        cls.lanes = cs.read_all_lanes(REPO)

    def _text(self, key):
        rel, _, line = self.rules.lines[key].rpartition(":")
        self.assertEqual(rel, self.KT, key)
        return " ".join(self.kt_lines[int(line) - 1].split())

    def test_the_anchors_cite_the_statements_of_the_current_legality_functions(self):
        for key, needle in (("association", "librarySemantics_ && !semantics_.nativeFoldOrder"),
                            ("monoidTypeRejection.call", "illegal = monoidTypeRejection(monoid, accumulator, nanFirst)"),
                            ("flush", "mode(TensorOp::REDUCE) == TensorTokenMode::EMIT"),
                            ("mtr.semantics", "reduceMonoidLegality(monoid, accumulator, semantics_, nanFirst)"),
                            ("op.requirements", "entry.requirements != 0"),
                            ("supplyMonoid", "suppliesMonoid(monoid)")):
            with self.subTest(anchor=key):
                self.assertIn(needle, self._text(key))

    def test_the_association_rule_the_reader_cites_is_the_reassociated_admission(self):
        # ADR-0180: a library-order floating SUM / PROD is never supplied; permitted, it is admitted tagged REASSOCIATED
        start = int(self.rules.lines["association"].rpartition(":")[2])
        statement = " ".join(" ".join(self.kt_lines[start - 1:start + 2]).split())
        self.assertIn("librarySemantics_ && !semantics_.nativeFoldOrder && "
                      "reduceMonoidAssociationSensitive(monoid, accumulator)", statement)
        self.assertIn("return RouteVerdict::admitReassociated()", statement)

    def test_every_lane_is_read(self):
        self.assertTrue(self.lanes)
        for engine, lane in self.lanes.items():
            with self.subTest(engine=engine):
                self.assertNotEqual(lane.get("status"), cs.NOT_READ, "; ".join(lane.get("notes", [])[:1]))

    def test_no_lane_declares_a_reduce_fact_the_reader_cannot_parse(self):
        # a monoidSemantics / coversMonoid / foldsThrough argument the reader does not follow turns every cell of the lane into
        # UNDECIDABLE:declaration not literal; the reader follows the declaration forms the tree writes.  A fact the lane
        # measures at run time (MeasuredFact) is read, and only the cells whose legality reads it are UNDECIDABLE:measured at runtime
        offenders = []
        for engine, lane in self.lanes.items():
            for monoid, by_acc in ((lane.get("monoids") or {}).get("verdicts") or {}).items():
                for acc, res in by_acc.items():
                    if res["verdict"].startswith("UNDECIDABLE:declaration not literal"):
                        offenders.append("%s %s %s: %s (%s)" % (engine, monoid, acc, res["detail"], ", ".join(res["facts"])))
        self.assertEqual(offenders[:5], [], "%d cell(s)" % len(offenders))

    def _read_with(self, mutate):
        """read_reduce_rules over the real tree with KernelLaneTables.h's text passed through `mutate` (a different repo key, so no
        cached result is reused)."""
        real_cache, real_facts = cs._cache(REPO), cs.read_facts(REPO)

        class Mutated(object):
            """The real cache, but KernelLaneTables.h is the mutated text; every other attribute is the real cache's."""

            def get(self, rel):
                src = real_cache.get(rel)
                # kt_source asks for the graph-relative path (cs.KLT_REL); the SourceFile keeps the real file's own rel
                return cs.SourceFile(src.rel, mutate(src.raw)) if rel == cs.KLT_REL else src

            def __getattr__(self, name):
                return getattr(real_cache, name)

        key = "%s-mutated-%s" % (REPO, os.urandom(4).hex())   # read_reduce_rules caches by repository path
        self.addCleanup(cs._RULES_CACHE.pop, os.path.abspath(key), None)
        with mock.patch.object(cs, "_cache", lambda repo: Mutated()), mock.patch.object(cs, "read_facts", lambda repo: real_facts):
            return cs.read_reduce_rules(key)

    def test_the_reader_fails_loudly_when_the_association_rule_changes_shape(self):
        clause = "!semantics_.nativeFoldOrder &&"
        self.assertIn(clause, "\n".join(self.kt_lines))
        with self.assertRaises(cs.LocatorError) as ctx:
            self._read_with(lambda text: text.replace(clause, ""))
        self.assertIn("legality(TensorOp, ReduceMonoid, DataType) no longer contains", str(ctx.exception))
        self.assertIn("!semantics_.nativeFoldOrder", str(ctx.exception))

    def test_the_nanfirst_parameter_is_optional_in_the_signature(self):
        # the census evaluates the default (nanFirst == false) call, so a tree without the parameter reads the same lines
        before = self._read_with(lambda text: text)
        after = self._read_with(lambda text: re.sub(r"(ReduceMonoid\s+monoid\s*,\s*DataType\s+accumulator)\s*,\s*bool\s+nanFirst\s*=\s*false",
                                                    r"\1", text))
        self.assertEqual(before.lines["association"], self.rules.lines["association"])
        self.assertEqual(after.lines, before.lines)

    def test_the_float_comparison_rule_the_reader_cites_carries_the_bit_compare_clause(self):
        # TensorLaneTable::comparesFloatFoldsOnBits() is the `!foldComparesOnBits_` operand of the float-comparison rule; the
        # reader cites the statement that holds it, after the EMIT / monoid-list statement the `flush` anchor cites
        start = int(self.rules.lines["foldComparesOnBits"].rpartition(":")[2])
        statement = " ".join(" ".join(self.kt_lines[start - 1:start + 1]).split())
        self.assertIn("comparesFloats && !foldComparesOnBits_ && activeDeviceComparisonsFlush()", statement)
        self.assertGreater(start, int(self.rules.lines["flush"].rpartition(":")[2]))

    def test_the_reader_fails_loudly_when_the_bit_compare_clause_is_removed(self):
        clause = "!foldComparesOnBits_ &&"
        self.assertEqual(sum(line.count(clause) for line in self.kt_lines), 1)
        with self.assertRaises(cs.LocatorError) as ctx:
            self._read_with(lambda text: text.replace(clause, ""))
        self.assertIn("legality(TensorOp, ReduceMonoid, DataType) no longer contains", str(ctx.exception))
        self.assertIn("!foldComparesOnBits_", str(ctx.exception))


class FloatFoldBitCompareDeclarationTest(unittest.TestCase):
    """TensorLaneTable::comparesFloatFoldsOnBits() (KernelLaneTables.h): a lane whose emitted MAX / MIN / ARGMAX / ARGMIN decides its
    float comparisons on bit patterns is not declined by legality(REDUCE, monoid, accumulator) for the device's float-comparison flush
    (the `!foldComparesOnBits_` operand of the rule).  The call takes no argument, so it is read as a lane-level declaration of its own;
    the reader modelled the rule without it, and the cell of such a lane still read CONDITIONAL:activeDeviceComparisonsFlush."""

    COMPARES = ("MAX", "MIN", "ARGMAX", "ARGMIN")

    @classmethod
    def setUpClass(cls):
        cls.rules = cs.read_reduce_rules(REPO)

    def _read(self, body):
        text = ("TensorLaneTable<Lane> t;\n"
                "t.emit(TensorOp::REDUCE, kexprReduce);\n" + body + "t.seal(kernelspec::kEngineFoo);\n")
        _table, sc, _region, _unnamed = read_fixture({"lane.cpp": text}, kind="tensor", facts=make_facts(tensor=("REDUCE",)))
        return sc

    def _verdict(self, sc, monoid, accumulator, assign=None):
        D = cs.lane_declarations(sc)
        W = cs.make_world(self.rules, D, assign or {}, [])
        return cs.evaluate_pair(self.rules, W, monoid, accumulator, {})

    def test_the_universe_the_cases_below_rely_on(self):
        self.assertEqual(self.rules.compare_monoids, list(self.COMPARES))
        self.assertIn("FLOAT32", self.rules.types)
        self.assertIn("INT32", self.rules.types)

    def test_the_zero_argument_call_is_read_as_a_lane_level_declaration(self):
        sc = self._read("t.comparesFloatFoldsOnBits();\n")
        declared = cs.lane_declarations(sc)["foldsOnBits"]
        self.assertEqual([(e.verb, e.op, e.args, e.enum, e.unknown) for e in declared],
                         [("comparesFloatFoldsOnBits", "*", [], "lane", [])])
        self.assertEqual(declared[0].where, "lane.cpp:3")

    def test_a_chained_call_is_read_like_a_separate_statement(self):
        sc = self._read("t.expand(TensorOp::WIDEN).comparesFloatFoldsOnBits();\n")
        self.assertEqual([e.where for e in cs.lane_declarations(sc)["foldsOnBits"]], ["lane.cpp:3"])

    def test_without_the_declaration_the_float_compares_are_conditional_on_the_device(self):
        sc = self._read("")
        self.assertEqual(cs.lane_declarations(sc)["foldsOnBits"], [])
        for monoid in self.COMPARES:
            for accumulator in ("FLOAT32", cs.UNKNOWN_ACC):
                with self.subTest(monoid=monoid, accumulator=accumulator):
                    self.assertEqual(self._verdict(sc, monoid, accumulator)["verdict"], "CONDITIONAL:activeDeviceComparisonsFlush")
            with self.subTest(monoid=monoid, accumulator="INT32"):
                self.assertEqual(self._verdict(sc, monoid, "INT32")["verdict"], cs.TRANSLATED)    # integers compare exactly

    def test_with_the_declaration_the_float_compares_are_translated_and_cite_the_declaration_and_the_clause(self):
        sc = self._read("t.comparesFloatFoldsOnBits();\n")
        for monoid in self.COMPARES:
            for accumulator in ("FLOAT32", cs.UNKNOWN_ACC, "INT32"):
                with self.subTest(monoid=monoid, accumulator=accumulator):
                    res = self._verdict(sc, monoid, accumulator)
                    self.assertEqual(res["verdict"], cs.TRANSLATED)
                    if accumulator != "INT32":
                        self.assertIn("lane.cpp:3", res["facts"])
                        self.assertIn(self.rules.lines["foldComparesOnBits"], res["facts"])
                        self.assertIn("comparesFloatFoldsOnBits", res["detail"])
                    else:
                        self.assertNotIn(self.rules.lines["foldComparesOnBits"], res["facts"])   # nothing was skipped

    def test_a_conditional_declaration_makes_the_cell_conditional_on_its_condition(self):
        sc = self._read("if (kBitFolds) t.comparesFloatFoldsOnBits();\n")
        self.assertEqual(cs.lane_declarations(sc)["foldsOnBits"][0].unknown, ["kBitFolds"])
        self.assertEqual(self._verdict(sc, "MAX", "FLOAT32", {"kBitFolds": True})["verdict"], cs.TRANSLATED)
        self.assertEqual(self._verdict(sc, "MAX", "FLOAT32", {"kBitFolds": False})["verdict"],
                         "CONDITIONAL:activeDeviceComparisonsFlush")

    def test_the_declaration_changes_the_twin_comparison_signature(self):
        self.assertNotEqual(cs.declaration_signature(self._read("t.comparesFloatFoldsOnBits();\n")),
                            cs.declaration_signature(self._read("")))

    def test_the_declaration_does_not_lift_any_other_decline(self):
        # only the device-flush operand is lifted: a monoid the lane's coverage list leaves out stays declined
        sc = self._read("t.comparesFloatFoldsOnBits();\nt.coversMonoid(ReduceMonoid::MAX, {DataType::INT32});\n")
        self.assertEqual(self._verdict(sc, "MAX", "FLOAT32")["verdict"], "DECLINED:ACCUMULATOR_NOT_COVERED")


class SemanticsObjectReaderTest(unittest.TestCase):
    """parse_semantics reads the argument of a lane's monoidSemantics(...).  The oneDNN, ACL and NNAPI lanes declare it as a
    default-constructed LibraryReduceSemantics filled by `object.field = literal;` statements, not a brace-init; the reader followed
    only the brace-init, so every REDUCE cell of such a lane read UNDECIDABLE:declaration not literal."""

    NAN = "kernelspec::LibraryNanRule::"
    TIE = "kernelspec::LibraryTieRule::"
    T = "kernelspec::LibraryReduceSemantics"

    @classmethod
    def setUpClass(cls):
        cls.rules = cs.read_reduce_rules(REPO)

    def _parse(self, text, nth=0, name="s", extra=()):
        src = cs.SourceFile("lane.cpp", text)
        at = -1
        for _ in range(nth + 1):
            at = text.index(".monoidSemantics(", at + 1)
        return cs.parse_semantics(self.rules, name, [src] + [cs.SourceFile(n, t) for n, t in extra], "lane.cpp:%d" % src.line(at))

    def test_a_default_constructed_object_filled_by_assignments(self):
        got = self._parse("void build() {\n  %s s;\n  s.nan = %sPROPAGATES;\n  s.tie = %sFIRST;\n  s.nativeFoldOrder = true;\n"
                          "  s.integerWraps = false;\n  lane.monoidSemantics(s);\n}\n" % (self.T, self.NAN, self.TIE))
        self.assertEqual(got, {"nan": "PROPAGATES", "tie": "FIRST", "nativeFoldOrder": True, "integerWraps": False})

    def test_a_field_the_lane_leaves_unassigned_keeps_the_struct_default(self):
        got = self._parse("void build() {\n  %s s;\n  s.nan = %sPROPAGATES;\n  lane.monoidSemantics(s);\n}\n" % (self.T, self.NAN))
        self.assertEqual(got, {"nan": "PROPAGATES", "tie": "UNPROVEN", "nativeFoldOrder": False, "integerWraps": True})

    def test_an_assignment_after_a_brace_init_overrides_the_field(self):
        for init in ("s{%sPROPAGATES}" % self.NAN, "s{}", "s = {%sPROPAGATES}" % self.NAN, "s = %s{%sPROPAGATES}" % (self.T, self.NAN)):
            with self.subTest(init=init):
                got = self._parse("void build() {\n  %s %s;\n  s.tie = %sLAST;\n  lane.monoidSemantics(s);\n}\n" % (self.T, init, self.TIE))
                self.assertEqual(got["tie"], "LAST")
                self.assertEqual(got["nan"], "UNPROVEN" if init == "s{}" else "PROPAGATES")

    def test_an_assignment_after_the_call_is_not_seen(self):
        got = self._parse("void build() {\n  %s s;\n  lane.monoidSemantics(s);\n  s.nan = %sPROPAGATES;\n}\n" % (self.T, self.NAN))
        self.assertEqual(got["nan"], "UNPROVEN")

    def test_the_definition_in_scope_at_the_call_is_the_one_read(self):
        text = ("void a() {\n  %(T)s s;\n  s.nan = %(N)sPROPAGATES;\n  one.monoidSemantics(s);\n}\n"
                "void b() {\n  %(T)s s;\n  s.nan = %(N)sFIRST_NAN_EXACT;\n  two.monoidSemantics(s);\n}\n") % {"T": self.T, "N": self.NAN}
        self.assertEqual(self._parse(text, nth=0)["nan"], "PROPAGATES")
        self.assertEqual(self._parse(text, nth=1)["nan"], "FIRST_NAN_EXACT")

    def test_an_enclosing_scope_definition_and_a_nested_call_are_read(self):
        text = ("void build() {\n  %s s;\n  s.nan = %sPROPAGATES;\n  {\n    lane.monoidSemantics(s);\n  }\n}\n" % (self.T, self.NAN))
        self.assertEqual(self._parse(text)["nan"], "PROPAGATES")

    def test_a_conditional_or_nested_assignment_is_not_a_literal_declaration(self):
        for body in ("if (kFlag) s.nan = %sPROPAGATES;\n" % self.NAN, "{ s.nan = %sPROPAGATES; }\n" % self.NAN,
                     "else s.nan = %sPROPAGATES;\n" % self.NAN):
            with self.subTest(body=body):
                self.assertIsNone(self._parse("void build() {\n  %s s;\n  %s  lane.monoidSemantics(s);\n}\n" % (self.T, body)))

    def test_a_value_or_field_that_is_not_a_literal_is_not_read(self):
        for body in ("s.nan = pickRule();\n", "s.bogus = true;\n", "s.nativeFoldOrder = kFlag;\n", "s.tie = 3;\n"):
            with self.subTest(body=body):
                self.assertIsNone(self._parse("void build() {\n  %s s;\n  %s  lane.monoidSemantics(s);\n}\n" % (self.T, body)))

    def test_a_field_read_off_a_measuring_helper_is_a_measured_fact(self):
        # the oneDNN Graph lane: `s.nan = oneDnnReduceMaxMinFacts().nan;` (a run-time probe) -- read, but as no value
        got = self._parse("void build() {\n  %s s;\n  s.nan = ns::probeFacts().nan;\n  s.nativeFoldOrder = true;\n"
                          "  lane.monoidSemantics(s);\n}\n" % self.T)
        self.assertIsInstance(got["nan"], cs.MeasuredFact)
        self.assertEqual(got["nativeFoldOrder"], True)
        # another field of the helper's result is not that fact
        self.assertIsNone(self._parse("void build() {\n  %s s;\n  s.nan = probeFacts().tie;\n  lane.monoidSemantics(s);\n}\n"
                                      % self.T))

    def test_a_condition_on_a_measured_fact_is_undecided_and_one_that_ignores_it_is_decided(self):
        sem = {"nan": cs.MeasuredFact("probe().nan"), "tie": "UNPROVEN", "nativeFoldOrder": True, "integerWraps": True}
        nan = "info.isFloat() && semantics.nan == kernelspec::LibraryNanRule::UNPROVEN"
        self.assertIsNone(cs.eval_sem_cond(nan, "FLOAT", sem))
        # the measured atom cannot change the answer when the other conjunct is false
        self.assertFalse(cs.eval_sem_cond(nan, "SIGNED", sem))
        self.assertTrue(cs.eval_sem_cond("info.isFloat() && semantics.nativeFoldOrder", "FLOAT", sem))

    def test_a_comparison_is_not_an_assignment(self):
        got = self._parse("void build() {\n  %s s;\n  check(s.nativeFoldOrder == true);\n  lane.monoidSemantics(s);\n}\n" % self.T)
        self.assertEqual(got["nativeFoldOrder"], False)

    def test_a_brace_init_written_in_place_and_a_constant_defined_in_another_file_are_still_read(self):
        self.assertEqual(cs.parse_semantics(self.rules, "%s{%sPROPAGATES, %sLAST, true, false}" % (self.T, self.NAN, self.TIE), [], None),
                         {"nan": "PROPAGATES", "tie": "LAST", "nativeFoldOrder": True, "integerWraps": False})
        got = self._parse("void build() {\n  lane.monoidSemantics(kShared);\n}\n", name="kShared",
                          extra=[("x.h", "const %s kShared{%sSKIPS_TO_IDENTITY};\n" % (self.T, self.NAN))])
        self.assertEqual(got["nan"], "SKIPS_TO_IDENTITY")

    def test_a_declaration_of_the_object_form_decides_the_reduce_cells_of_its_lane(self):
        def verdict(fold_order):
            text = ("TensorLaneTable<Lane> t;\nt.emit(TensorOp::REDUCE, kexprReduce);\n"
                    "t.coversMonoid(ReduceMonoid::SUM, {DataType::FLOAT32});\n"
                    "%s s;\ns.nativeFoldOrder = %s;\nt.monoidSemantics(s);\nt.seal(kernelspec::kEngineFoo);\n" % (self.T, fold_order))
            _table, sc, _region, _unnamed = read_fixture({"lane.cpp": text}, kind="tensor", facts=make_facts(tensor=("REDUCE",)))
            world = cs.make_world(self.rules, cs.lane_declarations(sc), {}, [cs.SourceFile("lane.cpp", text)])
            return cs.evaluate_pair(self.rules, world, "SUM", "FLOAT32", {})["verdict"]
        self.assertEqual(verdict("false"), "DECLINED:LIBRARY_SEMANTICS")     # a floating SUM that does not fold in native's order
        self.assertEqual(verdict("true"), cs.TRANSLATED)


class DirectiveContinuationTest(unittest.TestCase):
    """A #define continues over every line whose RAW text ends in a backslash.  Translation phase 2 (line splicing) precedes phase 3
    (comment removal), so a backslash inside a comment continues the directive too; the stripped text has blanked that backslash."""

    @staticmethod
    def _macro(text, name="M"):
        src = cs.SourceFile("m.cpp", text)
        return src, cs.Macros([src]).lookup(name, src, len(text))

    def test_a_block_comment_over_continued_lines_keeps_the_define_going(self):
        text = "#define M(A) \\\n  one(A) /* a \\\n   b \\\n   c */ \\\n  two(A)\nint after;\n"
        src, mac = self._macro(text)
        self.assertIn("one(A)", mac.body)
        self.assertIn("two(A)", mac.body)
        self.assertNotIn("after", mac.body)
        self.assertIn("int after;", src.code)        # the line after the directive is code again
        self.assertNotIn("two(A)", src.code)         # and the directive's own lines are not
        self.assertEqual(src.line(mac.body_off + mac.body.index("two(A)")), 5)

    def test_a_line_comment_ending_in_a_backslash_swallows_the_next_line_and_the_define_ends_there(self):
        text = "#define M(A) one(A) // note \\\n  two(A)\nint after;\n"
        src, mac = self._macro(text)
        self.assertIn("one(A)", mac.body)
        self.assertNotIn("two(A)", mac.body)         # the comment, spliced over the next line, holds it
        self.assertIn("int after;", src.code)

    def test_a_define_whose_last_line_has_no_backslash_ends_there_even_when_a_comment_follows(self):
        text = "#define M(A) one(A) \\\n  two(A) /* tail */\nint after;\n"
        src, mac = self._macro(text)
        self.assertIn("two(A)", mac.body)
        self.assertNotIn("after", mac.body)

    def test_crlf_files_continue_the_same_way(self):
        text = "#define M(A) \\\r\n  one(A) /* a \\\r\n   b */ \\\r\n  two(A)\r\nint after;\r\n"
        src, mac = self._macro(text)
        self.assertIn("one(A)", mac.body)
        self.assertIn("two(A)", mac.body)
        self.assertNotIn("after", mac.body)


class TableRequireRealTreeTest(unittest.TestCase):
    """W12 over the real tree: the Vulkan and Level Zero tensor tables' REQUIRE(POSITIONS, INT64) entry (VulkanLaneMetadata.h) and the
    JIT lanes' t.require(POSITIONS, INT64) (JitSimtLane.h) are on their POSITIONS cells, at the line of the require() statement."""

    @classmethod
    def setUpClass(cls):
        cls.lanes = cs.read_all_lanes(REPO)

    @staticmethod
    def _line_of(rel, needle):
        with open(os.path.join(REPO, rel), encoding="utf-8", errors="replace") as f:
            for n, text in enumerate(f, 1):
                if needle in text:
                    return n
        raise AssertionError("%s has no line holding %r" % (rel, needle))

    def test_vulkan_and_levelzero_positions_require_int64_at_the_macro_entry(self):
        rel = "libnd4j/include/graph/vulkan/VulkanLaneMetadata.h"
        line = self._line_of(rel, "REQUIRE(POSITIONS, INT64)")
        for engine in ("vulkan", "levelzero"):
            with self.subTest(engine=engine):
                cell = self.lanes[engine]["tensor"]["POSITIONS"]
                self.assertEqual(cell["verdict"], cs.TRANSLATED)
                self.assertEqual(cell["requires"], ["kernelspec::DeviceCapability::INT64"])
                self.assertEqual(cell["requiresAt"], ["%s:%d" % (rel, line)])

    def test_the_jit_lanes_positions_require_int64_at_the_statement(self):
        rel = "libnd4j/include/graph/gpu/JitSimtLane.h"
        line = self._line_of(rel, "t.require(kernelspec::TensorOp::POSITIONS, kernelspec::DeviceCapability::INT64)")
        for engine in ("nvrtc", "ptx"):
            with self.subTest(engine=engine):
                cell = self.lanes[engine]["tensor"]["POSITIONS"]
                self.assertEqual(cell["requires"], ["kernelspec::DeviceCapability::INT64"])
                self.assertEqual(cell["requiresAt"], ["%s:%d" % (rel, line)])

    def test_every_requirement_any_lane_states_names_a_declared_device_capability(self):
        with open(os.path.join(REPO, "libnd4j/include/graph/kernelspec/DeviceProfile.h"), encoding="utf-8", errors="replace") as f:
            body = re.search(r"enum\s+class\s+DeviceCapability\b[^{;]*\{([^}]*)\}", cs.strip_comments(f.read())).group(1)
        declared = set(re.findall(r"\b([A-Z][A-Z0-9_]*)\b", body))
        seen = 0
        for engine, lane in self.lanes.items():
            for table in ("tensor", "expr"):
                for op, cell in (lane.get(table) or {}).items():
                    self.assertEqual(len(cell.get("requires", [])), len(cell.get("requiresAt", [])), "%s %s" % (engine, op))
                    for text in cell.get("requires", []):
                        seen += 1
                        m = re.fullmatch(r"(?:\w+::)*DeviceCapability::(\w+)", text)
                        self.assertIsNotNone(m, "%s %s %s: %r" % (engine, table, op, text))
                        self.assertIn(m.group(1), declared, "%s %s %s" % (engine, table, op))
        self.assertGreater(seen, 0)


class ShapeGateReaderTest(unittest.TestCase):
    """T8: read_shape_gates reads the SHAPE-gated token entries of the program-primitive table from the table itself
    (kernelspec/impl/ProgramPrimitives.cpp buildProgramPrimitiveTable), here over a mini tree of the same shape.  The row-facts file
    states one canonical dispatch's tokens, so an entry whose `allOf` names an extent condition (REDUCE_EXTENT_NOT_POWER_OF_TWO ->
    PAD, ...) was invisible to the join; a table the reader cannot walk is a LocatorError, never an empty list."""

    H_REL = "libnd4j/include/graph/kernelspec/ProgramPrimitives.h"
    CPP_REL = "libnd4j/include/graph/kernelspec/impl/ProgramPrimitives.cpp"
    HEADER = ("namespace sd {\nnamespace kernelspec {\n"
              "enum class ProgramConditionSource : uint8_t { ROW = 0, DTYPE, SHAPE, LANE };\n"
              "enum class ProgramCondition : uint8_t {\n"
              "  REDUCE_FOLDS = 0,\n  REDUCE_INDEX_MONOID,\n  FILL_COMPUTE_DIFFERS_FROM_STORAGE,\n  REDUCE_EXTENT_PADDED,\n"
              "  REDUCE_EXTENT_NOT_POWER_OF_TWO,\n  REDUCE_EXPANDED,\n  BELOW_EXPANDED\n};\n}\n}\n")
    PROLOGUE = "namespace sd {\nnamespace kernelspec {\nnamespace {\n"
    MACRO = ("#define PP_POSITION_KIND(KIND)                                        \\\n"
             "  {KIND, W, true, \"\", {T::OFFSET}, {}, {}, false,                    \\\n"
             "   {{{C::REDUCE_FOLDS}, {T::TAKE}, {}, {}}},                          \\\n"
             "   \"RDT:832\"},                                                       \\\n"
             "  {                                                                   \\\n"
             "    KIND, P, true, \"\", {T::OFFSET}, {}, {}, false, {}, \"RDT:832\"   \\\n"
             "  }\n")
    SOURCE_FUNCTION = ("ProgramConditionSource programConditionSource(ProgramCondition condition) {\n"
                       "  switch (condition) {\n"
                       "    case ProgramCondition::REDUCE_FOLDS:\n"
                       "    case ProgramCondition::REDUCE_INDEX_MONOID: return ProgramConditionSource::ROW;\n"
                       "    case ProgramCondition::FILL_COMPUTE_DIFFERS_FROM_STORAGE: return ProgramConditionSource::DTYPE;\n"
                       "    case ProgramCondition::REDUCE_EXTENT_PADDED:\n"
                       "    case ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO: return ProgramConditionSource::SHAPE;\n"
                       "    case ProgramCondition::REDUCE_EXPANDED:\n"
                       "    case ProgramCondition::BELOW_EXPANDED: return ProgramConditionSource::LANE;\n"
                       "  }\n"
                       "  return ProgramConditionSource::LANE;\n"
                       "}\n")
    TABLE_HEAD = ("std::vector<ProgramPrimitiveEntry> buildProgramPrimitiveTable() {\n"
                  "  using T = TensorOp;\n  using C = ProgramCondition;\n  using K = RowProgramKind;\n"
                  "  constexpr ProgramLanePresentation W = ProgramLanePresentation::WHOLE;\n"
                  "  constexpr ProgramLanePresentation P = ProgramLanePresentation::POSITION;\n"
                  "  std::vector<ProgramPrimitiveEntry> table = {\n")
    TABLE_TAIL = "  };\n  return table;\n}\n"
    COMMENT = "      // a comment that names C::REDUCE_EXTENT_PADDED and T::PAD is not an entry\n"
    PADDED = "{{C::REDUCE_EXTENT_PADDED}, {T::SELECT, T::BELOW}, {}, {}}"
    NPOT = "{{C::REDUCE_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}}"
    REDUCE_WHENS = ("{{C::REDUCE_FOLDS}, {T::REDUCE, T::FILL}, {}, {}}",
                    "{{C::REDUCE_FOLDS, C::REDUCE_EXPANDED}, {T::HALVES, T::SELECT, T::BELOW}, {}, {}}",
                    "{{C::REDUCE_INDEX_MONOID, C::REDUCE_EXPANDED}, {T::POSITIONS}, {}, {}}",
                    PADDED, NPOT)

    @staticmethod
    def _block(kind, presentation, whens, source="RDT:1680"):
        return ("      {K::%s,\n       %s,\n       true,\n       \"\",\n       {},\n       {},\n       {},\n       false,\n"
                "       {%s},\n       \"%s\"},\n" % (kind, presentation, ",\n        ".join(whens), source))

    @staticmethod
    def _line(text, needle):
        lines = [n for n, row in enumerate(text.splitlines(), 1) if needle in row]
        assert len(lines) == 1, "%r is on %d lines" % (needle, len(lines))
        return lines[0]

    def _build(self, blocks=None, header=None, macro=None, source_function=None, table_head=None, table_tail=None):
        """(repository root, text of the mini ProgramPrimitives.cpp)."""
        if blocks is None:
            blocks = (self.COMMENT + self._block("REDUCE", "W", self.REDUCE_WHENS) + "      PP_POSITION_KIND(K::EYE),\n"
                      + self._block("REDUCE", "P", ("{{C::REDUCE_FOLDS, C::REDUCE_EXPANDED}, {T::REDUCE}, {}, {}}",
                                                    "{{C::REDUCE_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {}, {}, {}}"), "RDT:1693"))
        cpp = (self.PROLOGUE + (self.MACRO if macro is None else macro)
               + (self.SOURCE_FUNCTION if source_function is None else source_function)
               + (self.TABLE_HEAD if table_head is None else table_head) + blocks
               + (self.TABLE_TAIL if table_tail is None else table_tail) + "}\n}\n}\n")
        repo = _repo_tree(self, {self.H_REL: self.HEADER if header is None else header, self.CPP_REL: cpp})
        key = os.path.abspath(repo)
        self.addCleanup(cs._SHAPE_GATES_CACHE.pop, key, None)
        self.addCleanup(cs._CACHES.pop, key, None)
        return repo, cpp

    def _locator_error(self, pattern, **parts):
        repo, _cpp = self._build(**parts)
        with self.assertRaisesRegex(cs.LocatorError, pattern):
            cs.read_shape_gates(repo)

    # ---- what is read ----
    def test_one_gate_per_shape_entry_that_adds_tokens_in_table_order(self):
        repo, cpp = self._build()
        out = cs.read_shape_gates(repo)
        self.assertEqual(out["file"], self.CPP_REL)
        self.assertEqual(out["blocks"], 2)                   # the PP_ macro invocation is no block of its own
        self.assertEqual(out["shape"], ["REDUCE_EXTENT_PADDED", "REDUCE_EXTENT_NOT_POWER_OF_TWO"])
        padded, npot = out["gates"]                          # the POSITION block's SHAPE entry adds no token: no gate
        companions = [["REDUCE_FOLDS"], ["REDUCE_INDEX_MONOID"]]
        self.assertEqual(padded, {"kind": "REDUCE", "presentation": "WHOLE", "shape": ["REDUCE_EXTENT_PADDED"], "row": [],
                                  "lane": [], "tokens": ["SELECT", "BELOW"], "companions": companions,
                                  "where": "%s:%d" % (self.CPP_REL, self._line(cpp, self.PADDED))})
        self.assertEqual(npot, {"kind": "REDUCE", "presentation": "WHOLE", "shape": ["REDUCE_EXTENT_NOT_POWER_OF_TWO"], "row": [],
                                "lane": ["REDUCE_EXPANDED"], "tokens": ["PAD"], "companions": companions,
                                "where": "%s:%d" % (self.CPP_REL, self._line(cpp, self.NPOT))})

    def test_a_gate_names_the_row_and_dtype_conditions_of_its_entry_and_only_the_companions_that_hold_its_lane_conditions(self):
        whens = ("{{C::REDUCE_FOLDS}, {T::REDUCE}, {}, {}}",
                 "{{C::REDUCE_INDEX_MONOID, C::REDUCE_EXPANDED}, {T::POSITIONS}, {}, {}}",
                 "{{C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::FILL}, {}, {}}",
                 "{{C::REDUCE_EXTENT_PADDED, C::REDUCE_FOLDS, C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::SELECT}, {}, {}}",
                 "{{C::REDUCE_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_INDEX_MONOID, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}}")
        repo, _cpp = self._build(blocks=self._block("REDUCE", "W", whens))
        padded, npot = cs.read_shape_gates(repo)["gates"]
        self.assertEqual(padded["row"], ["REDUCE_FOLDS", "FILL_COMPUTE_DIFFERS_FROM_STORAGE"])   # a ROW and a DTYPE condition
        self.assertEqual(padded["lane"], [])
        self.assertEqual(padded["companions"], [["REDUCE_FOLDS"], ["REDUCE_INDEX_MONOID"], ["FILL_COMPUTE_DIFFERS_FROM_STORAGE"]])
        self.assertEqual(npot["row"], ["REDUCE_INDEX_MONOID"])
        self.assertEqual(npot["lane"], ["REDUCE_EXPANDED"])
        self.assertEqual(npot["companions"], [["REDUCE_INDEX_MONOID"]])                         # names REDUCE_EXPANDED too

    def test_an_entry_with_no_row_condition_is_a_companion_that_applies_to_every_dispatch(self):
        whens = ("{{}, {T::READ}, {}, {}}", "{{C::REDUCE_EXTENT_PADDED}, {T::SELECT}, {}, {}}")
        repo, _cpp = self._build(blocks=self._block("NORM", "W", whens))
        (gate,) = cs.read_shape_gates(repo)["gates"]
        self.assertEqual((gate["kind"], gate["companions"]), ("NORM", [[]]))

    def test_the_kind_and_presentation_of_the_block_are_the_gates(self):
        blocks = self._block("MAP", "P", ("{{C::REDUCE_EXTENT_PADDED}, {T::SELECT}, {}, {}}",)) \
            + self._block("LOSS_REDUCTION", "W", ("{{C::REDUCE_EXTENT_PADDED}, {T::BELOW}, {}, {}}",))
        repo, _cpp = self._build(blocks=blocks)
        gates = cs.read_shape_gates(repo)["gates"]
        self.assertEqual([(g["kind"], g["presentation"], g["tokens"]) for g in gates],
                         [("MAP", "POSITION", ["SELECT"]), ("LOSS_REDUCTION", "WHOLE", ["BELOW"])])

    def test_a_table_with_no_shape_entry_has_no_gate(self):
        repo, _cpp = self._build(blocks=self._block("REDUCE", "W", (self.REDUCE_WHENS[0], self.REDUCE_WHENS[1])))
        out = cs.read_shape_gates(repo)
        self.assertEqual((out["blocks"], out["gates"]), (1, []))

    def test_the_result_is_read_once_per_repository(self):
        repo, _cpp = self._build()
        self.assertIs(cs.read_shape_gates(repo), cs.read_shape_gates(repo))

    # ---- a table the reader cannot walk is a LocatorError ----
    def test_a_macro_that_names_a_shape_condition_is_a_locator_error(self):
        macro = self.MACRO.replace("{{{C::REDUCE_FOLDS}, {T::TAKE}, {}, {}}},", "{{{C::REDUCE_EXTENT_PADDED}, {T::TAKE}, {}, {}}},")
        self.assertNotEqual(macro, self.MACRO)
        self._locator_error(r"macro PP_POSITION_KIND names the SHAPE condition REDUCE_EXTENT_PADDED", macro=macro)

    def test_a_macro_that_names_only_row_conditions_is_not_expanded_and_not_an_error(self):
        repo, _cpp = self._build()                    # the default macro names REDUCE_FOLDS (ROW) only
        self.assertEqual(len(cs.read_shape_gates(repo)["gates"]), 2)

    def test_a_condition_the_enum_does_not_declare_is_a_locator_error(self):
        whens = self.REDUCE_WHENS + ("{{C::NOT_A_CONDITION}, {T::PAD}, {}, {}}",)
        self._locator_error(r"names NOT_A_CONDITION, which ProgramCondition does not declare",
                            blocks=self._block("REDUCE", "W", whens))

    def test_an_element_that_is_neither_a_block_nor_a_macro_is_a_locator_error(self):
        for element in ("{K::REDUCE, W, true}", "{K::REDUCE, X, true, \"\", {}, {}, {}, false, {}, \"s\"}",
                        "{REDUCE, W, true, \"\", {}, {}, {}, false, {}, \"s\"}", "kRow"):
            with self.subTest(element=element):
                self._locator_error(r"a table element is neither a \{K::kind, W\|P, \.\.\.\} block", blocks="      %s,\n" % element)

    def test_a_when_list_that_is_not_a_brace_group_is_a_locator_error(self):
        block = ("      {K::REDUCE, W, true, \"\", {}, {}, {}, false, kWhens, \"s\"},\n")
        self._locator_error(r"the `when` list of block REDUCE is not a brace group", blocks=block)

    def test_a_when_entry_that_is_not_conditions_and_tokens_is_a_locator_error(self):
        self._locator_error(r"a `when` entry of block REDUCE is not", blocks=self._block("REDUCE", "W", ("{{C::REDUCE_FOLDS}}",)))
        self._locator_error(r"a `when` entry of block REDUCE is not", blocks=self._block("REDUCE", "W", ("kEntry",)))

    def test_a_table_with_no_block_is_a_locator_error(self):
        self._locator_error(r"holds no \(kind, presentation\) block", blocks="      PP_POSITION_KIND(K::EYE),\n")

    def test_an_initializer_that_is_not_table_equals_a_brace_group_is_a_locator_error(self):
        head = self.TABLE_HEAD.replace("table = {", "table(")
        self.assertNotEqual(head, self.TABLE_HEAD)
        self._locator_error(r"no longer initialises `table = \{\.\.\.\}`", table_head=head, table_tail="  );\n  return table;\n}\n")

    def test_a_moved_table_function_is_a_locator_error(self):
        head = self.TABLE_HEAD.replace("buildProgramPrimitiveTable", "buildTable")
        self.assertNotEqual(head, self.TABLE_HEAD)
        self._locator_error(r"function matching .* not found", table_head=head)

    def test_a_missing_condition_enum_is_a_locator_error(self):
        self._locator_error(r"no 'enum class ProgramCondition' found", header="namespace sd {\nenum class ProgramConditionSource {};\n}\n")

    def test_a_missing_source_function_is_a_locator_error(self):
        source = self.SOURCE_FUNCTION.replace("programConditionSource(", "sourceOf(")
        self.assertNotEqual(source, self.SOURCE_FUNCTION)
        self._locator_error(r"function programConditionSource not found", source_function=source)

    def test_a_condition_the_source_function_does_not_cover_is_a_locator_error(self):
        source = self.SOURCE_FUNCTION.replace("  return ProgramConditionSource::LANE;\n", "").replace(
            "    case ProgramCondition::BELOW_EXPANDED: return ProgramConditionSource::LANE;\n", "")
        self.assertNotEqual(source, self.SOURCE_FUNCTION)
        self._locator_error(r"does not cover", source_function=source)

    def test_an_answer_that_is_not_a_condition_source_is_a_locator_error(self):
        source = self.SOURCE_FUNCTION.replace("REDUCE_INDEX_MONOID: return ProgramConditionSource::ROW;",
                                              "REDUCE_INDEX_MONOID: return ProgramConditionSource::OTHER;")
        self.assertNotEqual(source, self.SOURCE_FUNCTION)
        self._locator_error(r"programConditionSource\(REDUCE_FOLDS\) answers OTHER, which is not a ProgramConditionSource",
                            source_function=source)


class ShapeGateRealTreeTest(unittest.TestCase):
    """T8 over the real tree: the gates read from kernelspec/impl/ProgramPrimitives.cpp sit at the line of their entry, name the
    conditions and tokens that line spells, and include the extent gates the audit found missing from the facts file (a whole-space
    lane that expands REDUCE and rejects PAD)."""

    CPP = "libnd4j/include/graph/kernelspec/impl/ProgramPrimitives.cpp"

    @classmethod
    def setUpClass(cls):
        cls.out = cs.read_shape_gates(REPO)
        src = cs.SourceFile.load(REPO, cls.CPP)
        cls.text = src.raw
        cls.code = src.code                      # the comment-free text, same offsets
        cls.rows = cls.code.splitlines(True)

    def _entry(self, line):
        """The text of the `when` entry whose first line is `line` (1-based): its opening brace to the matching one (an entry may
        spell its tokens on a later line than its conditions)."""
        start = sum(len(row) for row in self.rows[:line - 1]) + self.rows[line - 1].index("{")
        return self.code[start:cs.skip_balanced(self.code, start)]

    def _gate(self, kind, presentation, shape):
        found = [g for g in self.out["gates"] if (g["kind"], g["presentation"], g["shape"]) == (kind, presentation, [shape])]
        self.assertEqual(len(found), 1, "%s %s %s: %d gates" % (kind, presentation, shape, len(found)))
        return found[0]

    def test_the_shape_conditions_are_the_ones_programconditionsource_answers_shape_for(self):
        fn = re.search(r"ProgramConditionSource\s+programConditionSource\s*\(\s*ProgramCondition\s+\w+\s*\)\s*\{(.*?)\n\}\n", self.text, re.S)
        self.assertIsNotNone(fn)
        answered = []
        for labels, source in re.findall(r"((?:case\s+ProgramCondition::\w+\s*:\s*)+)return\s+ProgramConditionSource::(\w+)\s*;", fn.group(1)):
            if source == "SHAPE":
                answered.extend(re.findall(r"ProgramCondition::(\w+)", labels))
        self.assertEqual(self.out["shape"], answered)
        for name in ("REDUCE_EXTENT_PADDED", "REDUCE_EXTENT_NOT_POWER_OF_TWO", "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO"):
            self.assertIn(name, self.out["shape"])

    def test_every_gate_sits_at_the_line_that_spells_its_conditions_and_tokens(self):
        self.assertGreater(len(self.out["gates"]), 0)
        for g in self.out["gates"]:
            with self.subTest(gate="%s %s %s" % (g["kind"], g["presentation"], g["shape"])):
                rel, _, line = g["where"].rpartition(":")
                self.assertEqual(rel, self.CPP)
                entry = self._entry(int(line))
                conditions, _, tokens = entry.partition("},")            # {{allOf}, {tokens}, {}, {}}: the first group is allOf
                self.assertEqual(sorted(re.findall(r"\bC::(\w+)", conditions)), sorted(g["shape"] + g["row"] + g["lane"]))
                self.assertEqual(re.findall(r"\bT::(\w+)", tokens.split("}")[0]), g["tokens"])
                self.assertTrue(g["shape"] and g["tokens"])

    def test_the_whole_space_extent_gates_of_the_audit_are_read(self):
        """PAD needs a lane that expands REDUCE exactly when the extent is not a power of two; the padded extent asks SELECT and
        BELOW.  Each of these was only visible to a canonical dispatch whose extent held the SHAPE condition."""
        for kind in ("REDUCE", "NORM", "LOSS_REDUCTION", "MATMUL", "ATTENTION"):
            with self.subTest(kind=kind):
                g = self._gate(kind, "WHOLE", "REDUCE_EXTENT_NOT_POWER_OF_TWO")
                self.assertEqual((g["lane"], g["tokens"]), (["REDUCE_EXPANDED"], ["PAD"]))
        for kind in ("MAP", "NORM"):
            with self.subTest(kind=kind):
                g = self._gate(kind, "WHOLE", "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO")
                self.assertEqual((g["lane"], g["tokens"]), (["REDUCE_EXPANDED"], ["PAD"]))
        for kind in ("REDUCE", "NORM", "LOSS_REDUCTION"):
            with self.subTest(kind=kind):
                g = self._gate(kind, "WHOLE", "REDUCE_EXTENT_PADDED")
                self.assertEqual((g["lane"], g["tokens"]), ([], ["SELECT", "BELOW"]))
        self.assertEqual(self._gate("LOSS_REDUCTION", "WHOLE", "REDUCE_EXTENT_PADDED")["row"], ["LOSS_PASSES"])
        self.assertEqual(self._gate("MATMUL", "WHOLE", "REDUCE_EXTENT_NOT_POWER_OF_TWO")["row"], ["MATMUL_PASSES"])

    def test_the_position_blocks_of_those_kinds_hold_no_extent_gate(self):
        """admitStreamedReduce and its kin run no admitGeometry (no PAD, no padded-extent rule): a POSITION lane is unaffected."""
        extent = {"REDUCE_EXTENT_PADDED", "REDUCE_EXTENT_NOT_POWER_OF_TWO", "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO"}
        for g in self.out["gates"]:
            if g["kind"] in ("REDUCE", "NORM", "LOSS_REDUCTION", "MATMUL", "ATTENTION", "MAP"):
                self.assertFalse(g["presentation"] == "POSITION" and extent & set(g["shape"]), "%s %s" % (g["kind"], g["shape"]))

    def test_the_companions_of_a_reduce_gate_are_the_entries_that_fold(self):
        folding = [["REDUCE_FOLDS"], ["REDUCE_INDEX_MONOID"], ["REDUCE_POSITION_CARRIER"]]
        self.assertEqual(self._gate("REDUCE", "WHOLE", "REDUCE_EXTENT_PADDED")["companions"], folding)
        self.assertEqual(self._gate("REDUCE", "WHOLE", "REDUCE_EXTENT_NOT_POWER_OF_TWO")["companions"], folding)
        self.assertEqual(self._gate("MAP", "WHOLE", "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO")["companions"], [["MAP_FOLDS_OUTPUT"]])
        # a NORM or ATTENTION block holds no ROW condition on its main entry: it applies to every dispatch of the kind
        self.assertEqual(self._gate("NORM", "WHOLE", "REDUCE_EXTENT_NOT_POWER_OF_TWO")["companions"], [[]])

    def test_no_companion_list_repeats_a_set(self):
        for g in self.out["gates"]:
            self.assertEqual(len(g["companions"]), len(set(tuple(c) for c in g["companions"])), g["where"])


class CoverageDtypeReaderTest(unittest.TestCase):
    """BOOL / FP8 keys: read_coverage_dtypes reads the dtype codes the census can print and the DataType of each from the census itself
    (KernelLaneCoverage.cpp kernelDTypeBitNames + kernelDTypeBitToDataType + nativeCoverageDtypes) and the DataType ordinals from
    array/DataType.h, here over a mini tree of the same shape.  A census whose dtype export is not these functions any more is a
    LocatorError, never a reduced vocabulary."""

    KLC_REL = "libnd4j/include/graph/dispatch/impl/KernelLaneCoverage.cpp"
    KDB_REL = "libnd4j/include/graph/kernelspec/impl/KernelDTypeBits.cpp"
    DT_REL = "libnd4j/include/array/DataType.h"
    DATATYPE = ("namespace sd {\nenum DataType {\n  INHERIT = 0,\n  BOOL = 1,\n  FLOAT8 = 2,        // E4M3FN: 1-4-3\n  FLOAT32 = 5,\n"
                "  INT8 = 7,\n  UTF8 = 50,\n  UNKNOWN = 255\n};\n}\n")
    BIT_NAMES = ("const std::vector<std::pair<uint32_t, std::string>>& kernelDTypeBitNames() {\n"
                 "  static const std::vector<std::pair<uint32_t, std::string>> table = {\n"
                 "      {static_cast<uint32_t>(KDT_F32), \"F32\"},\n"
                 "      {static_cast<uint32_t>(KDT_BOOL), \"BOOL\"},\n"
                 "      {static_cast<uint32_t>(KDT_I8), \"I8\"},\n"
                 "  };\n"
                 "  static const std::vector<std::pair<uint32_t, std::string>> allBits = [&]() {\n"
                 "    auto bits = table;\n"
                 "    for (unsigned int shift = 0; shift < 32; ++shift) {\n"
                 "      bits.emplace_back(uint32_t{1} << shift, \"BIT_\" + std::to_string(shift));\n"
                 "    }\n"
                 "    return bits;\n"
                 "  }();\n"
                 "  return allBits;\n"
                 "}\n")
    BIT_TO_TYPE = ("DataType kernelDTypeBitToDataType(uint32_t bit) {\n"
                   "  switch (static_cast<KernelDTypeMask>(bit)) {\n"
                   "    case KDT_F32:\n      return DataType::FLOAT32;\n"
                   "    case KDT_BOOL:\n      return DataType::BOOL;\n"
                   "    default:\n      return DataType::UNKNOWN;\n"
                   "  }\n}\n")
    NATIVE = ("const std::vector<std::pair<DataType, std::string>>& nativeCoverageDtypes() {\n"
              "  static const std::vector<std::pair<DataType, std::string>> cached = [] {\n"
              "    std::vector<std::pair<DataType, std::string>> types;\n"
              "    for (const auto& bit : kernelDTypeBitNames()) {\n"
              "      const DataType type = kernelDTypeBitToDataType(bit.first);\n"
              "      if (type != DataType::UNKNOWN) types.emplace_back(type, bit.second);\n"
              "    }\n"
              "    types.emplace_back(DataType::FLOAT8, \"F8\");\n"
              "    types.emplace_back(DataType::UTF8, \"UTF8\");\n"
              "    return types;\n"
              "  }();\n"
              "  return cached;\n"
              "}\n")

    def _build(self, datatype=None, bit_names=None, bit_to_type=None, native=None):
        bits = "namespace sd {\nnamespace kernelspec {\n%s%s}\n}\n" % (
            self.BIT_NAMES if bit_names is None else bit_names, self.BIT_TO_TYPE if bit_to_type is None else bit_to_type)
        cpp = "namespace sd {\nnamespace kernelspec {\n%s}\n}\n" % (self.NATIVE if native is None else native)
        repo = _repo_tree(self, {self.KDB_REL: bits, self.KLC_REL: cpp,
                                 self.DT_REL: self.DATATYPE if datatype is None else datatype})
        key = os.path.abspath(repo)
        self.addCleanup(cs._DTYPE_VOCABULARY_CACHE.pop, key, None)
        self.addCleanup(cs._CACHES.pop, key, None)
        return repo

    def _locator_error(self, pattern, **parts):
        repo = self._build(**parts)
        with self.assertRaisesRegex(cs.LocatorError, pattern):
            cs.read_coverage_dtypes(repo)

    @staticmethod
    def _swap(text, old, new):
        assert old in text, old
        return text.replace(old, new)

    # ---- what is read ----
    def test_the_labels_are_the_bound_mask_bits_then_the_native_only_storage_types(self):
        out = cs.read_coverage_dtypes(self._build())
        self.assertEqual((out["file"], out["bitsFile"]), (self.KLC_REL, self.KDB_REL))
        self.assertEqual(list(out["labels"].items()), [("F32", "FLOAT32"), ("BOOL", "BOOL"), ("F8", "FLOAT8"), ("UTF8", "UTF8")])
        self.assertEqual(out["maskBits"], [("KDT_F32", "F32", "FLOAT32"), ("KDT_BOOL", "BOOL", "BOOL"), ("KDT_I8", "I8", None)])
        self.assertEqual((out["nativeOnly"], out["unboundBits"]), (["F8", "UTF8"], ["I8"]))     # I8 is named but binds no DataType
        self.assertEqual(out["ordinals"], {0: "INHERIT", 1: "BOOL", 2: "FLOAT8", 5: "FLOAT32", 7: "INT8", 50: "UTF8", 255: "UNKNOWN"})

    def test_a_mask_bit_that_binds_no_datatype_is_not_a_label(self):
        out = cs.read_coverage_dtypes(self._build())
        self.assertNotIn("I8", out["labels"])

    def test_an_enumerator_without_a_value_takes_the_next_ordinal(self):
        out = cs.read_coverage_dtypes(self._build(datatype="namespace sd {\nenum DataType { INHERIT, BOOL, FLOAT8 = 5, FLOAT32, INT8 = 7,"
                                                           " UTF8 = 50, UNKNOWN = 255 };\n}\n"))
        self.assertEqual(out["ordinals"], {0: "INHERIT", 1: "BOOL", 5: "FLOAT8", 6: "FLOAT32", 7: "INT8", 50: "UTF8", 255: "UNKNOWN"})

    def test_the_result_is_read_once_per_repository(self):
        repo = self._build()
        self.assertIs(cs.read_coverage_dtypes(repo), cs.read_coverage_dtypes(repo))

    # ---- a census the reader cannot walk is a LocatorError ----
    def test_a_missing_or_unreadable_datatype_enum_is_a_locator_error(self):
        self._locator_error(r"no `enum DataType \{` found", datatype="namespace sd {\nenum class Other { A };\n}\n")
        self._locator_error(r"DataType enumerator `FLOAT8 = 1 << 1` is not NAME or NAME = <integer>",
                            datatype=self._swap(self.DATATYPE, "FLOAT8 = 2,", "FLOAT8 = 1 << 1,"))
        self._locator_error(r"DataType enumerator \w+ repeats a name or the ordinal 1",
                            datatype=self._swap(self.DATATYPE, "FLOAT8 = 2,", "FLOAT8 = 1,"))

    def test_a_moved_function_is_a_locator_error(self):
        self._locator_error(r"function matching .*kernelDTypeBitNames.* not found",
                            bit_names=self._swap(self.BIT_NAMES, "kernelDTypeBitNames()", "bitNames()"))
        self._locator_error(r"function matching .*kernelDTypeBitToDataType.* not found",
                            bit_to_type=self._swap(self.BIT_TO_TYPE, "kernelDTypeBitToDataType", "bitToType"))
        self._locator_error(r"function matching .*nativeCoverageDtypes.* not found",
                            native=self._swap(self.NATIVE, "nativeCoverageDtypes()", "nativeDtypes()"))

    def test_a_bit_table_that_is_not_pairs_of_a_mask_bit_and_a_code_is_a_locator_error(self):
        self._locator_error(r"no longer initialises `table = \{\.\.\.\}`",
                            bit_names=self._swap(self.BIT_NAMES, "table = {", "table(").replace("  };\n  static const", "  );\n  static const", 1))
        self._locator_error(r"table is no longer \{static_cast<uint32_t>\(KDT_X\), \"CODE\"\} elements \(3 elements, 2 read\)",
                            bit_names=self._swap(self.BIT_NAMES, "{static_cast<uint32_t>(KDT_I8), \"I8\"},", "{KDT_I8, \"I8\"},"))
        self._locator_error(r"repeats a mask bit or a code",
                            bit_names=self._swap(self.BIT_NAMES, "{static_cast<uint32_t>(KDT_I8), \"I8\"}", "{static_cast<uint32_t>(KDT_I8), \"F32\"}"))

    def test_a_census_that_no_longer_names_the_unnamed_mask_bits_is_a_locator_error(self):
        self._locator_error(r"no longer names the unnamed mask bits BIT_<n>", bit_names=self._swap(self.BIT_NAMES, "\"BIT_\"", "\"B_\""))

    def test_a_bit_binding_without_the_unknown_default_or_for_a_bit_the_names_lack_is_a_locator_error(self):
        self._locator_error(r"no longer answers UNKNOWN for a bit it does not bind",
                            bit_to_type=self._swap(self.BIT_TO_TYPE, "    default:\n      return DataType::UNKNOWN;\n", ""))
        self._locator_error(r"binds KDT_U8, which kernelDTypeBitNames does not name",
                            bit_to_type=self._swap(self.BIT_TO_TYPE, "    default:", "    case KDT_U8:\n      return DataType::INT8;\n    default:"))

    def test_a_native_list_not_built_from_the_bound_mask_bits_is_a_locator_error(self):
        self._locator_error(r"nativeCoverageDtypes no longer builds its list from the bound bits",
                            native=self._swap(self.NATIVE, "kernelDTypeBitNames()", "someBits()"))
        self._locator_error(r"nativeCoverageDtypes no longer builds its list from the bound bits",
                            native=self._swap(self.NATIVE, "if (type != DataType::UNKNOWN) types.emplace_back(type, bit.second);",
                                              "types.emplace_back(type, bit.second);"))

    def test_a_native_list_whose_emplace_names_another_variable_or_comes_first_is_a_locator_error(self):
        self._locator_error(r"nativeCoverageDtypes no longer builds its list from the bound bits",
                            native=self._swap(self.NATIVE, "types.emplace_back(type, bit.second);", "types.emplace_back(type, other.second);"))
        loop = ("    for (const auto& bit : kernelDTypeBitNames()) {\n      const DataType type = kernelDTypeBitToDataType(bit.first);\n"
                "      if (type != DataType::UNKNOWN) types.emplace_back(type, bit.second);\n    }\n")
        self._locator_error(r"nativeCoverageDtypes no longer builds its list from the bound bits",
                            native=self._swap(self.NATIVE, loop, "      if (type != DataType::UNKNOWN) types.emplace_back(type, bit.second);\n"
                                                                 "    for (const auto& bit : kernelDTypeBitNames()) {\n    }\n"))

    def test_a_native_only_type_stated_before_the_mask_bits_is_a_locator_error(self):
        native = self._swap(self.NATIVE, "    types.emplace_back(DataType::FLOAT8, \"F8\");\n", "")
        native = self._swap(native, "    for (const auto& bit", "    types.emplace_back(DataType::FLOAT8, \"F8\");\n    for (const auto& bit")
        self._locator_error(r"states a native-only storage type before its mask bits", native=native)

    def test_a_code_or_datatype_named_twice_is_a_locator_error(self):
        self._locator_error(r"names F8 / BOOL twice", native=self._swap(self.NATIVE, "    return types;", "    types.emplace_back(DataType::BOOL, \"F8\");\n    return types;"))
        self._locator_error(r"names BOOL2 / BOOL twice",
                            native=self._swap(self.NATIVE, "    return types;", "    types.emplace_back(DataType::BOOL, \"BOOL2\");\n    return types;"))

    def test_a_datatype_the_header_does_not_declare_is_a_locator_error(self):
        self._locator_error(r"names DataType enumerators FLOAT16 that libnd4j/include/array/DataType\.h does not declare",
                            native=self._swap(self.NATIVE, "    return types;", "    types.emplace_back(DataType::FLOAT16, \"F16X\");\n    return types;"))


class CoverageDtypeRealTreeTest(unittest.TestCase):
    """BOOL / FP8 keys over the real tree: the codes read from KernelLaneCoverage.cpp are the mask bits KernelSpec.h declares (BOOL among
    them) and the native-only storage types (FP8 E4M3 / E5M2 among them), each bound to a DataType array/DataType.h declares."""

    @classmethod
    def setUpClass(cls):
        cls.vocab = cs.read_coverage_dtypes(REPO)
        with open(os.path.join(REPO, "libnd4j/include/graph/kernelspec/KernelSpec.h"), encoding="utf-8", errors="replace") as f:
            cls.spec = cs.strip_comments(f.read())
        with open(os.path.join(REPO, cs.DATATYPE_REPO_REL), encoding="utf-8", errors="replace") as f:
            cls.data_type = cs.strip_comments(f.read())

    def test_the_mask_bits_are_the_single_bit_kdt_members_of_kernelspec_h(self):
        declared = re.findall(r"\b(KDT_[A-Z0-9]+)\s*=\s*1u\s*<<\s*\d+", self.spec)
        self.assertGreaterEqual(len(declared), 13)
        self.assertEqual([k for k, _c, _t in self.vocab["maskBits"]], declared)

    def test_bool_and_both_fp8_formats_are_codes_of_their_own_datatype(self):
        labels = self.vocab["labels"]
        self.assertEqual((labels["BOOL"], labels["F8"], labels["F8_E5M2"]), ("BOOL", "FLOAT8", "FLOAT8_E5M2"))
        self.assertIn("BOOL", [c for _k, c, _t in self.vocab["maskBits"]])
        self.assertTrue({"F8", "F8_E5M2"} <= set(self.vocab["nativeOnly"]))

    def test_the_native_only_types_are_the_ones_with_no_mask_bit_and_come_after_the_bits(self):
        bound = set(t for _k, _c, t in self.vocab["maskBits"] if t)
        for code in self.vocab["nativeOnly"]:
            self.assertNotIn(self.vocab["labels"][code], bound, code)
        order = list(self.vocab["labels"])
        self.assertEqual(order[-len(self.vocab["nativeOnly"]):], self.vocab["nativeOnly"])

    def test_every_datatype_the_census_names_is_declared_with_its_ordinal_in_datatype_h(self):
        ordinal_of = dict((n, int(v)) for n, v in re.findall(r"\b([A-Z][A-Z0-9_]*)\s*=\s*(\d+)\b", self.data_type))
        by_name = dict((n, o) for o, n in self.vocab["ordinals"].items())
        for dtype in self.vocab["labels"].values():
            self.assertEqual(by_name[dtype], ordinal_of[dtype], dtype)
        self.assertEqual((by_name["FLOAT8"], by_name["FLOAT8_E5M2"]), (ordinal_of["FLOAT8"], ordinal_of["FLOAT8_E5M2"]))

    def test_the_result_cache_key_covers_datatype_h(self):
        self.assertIn(cs.DATATYPE_REPO_REL, [rel for rel, _path in cs.reader_input_files(REPO)])


if __name__ == "__main__":
    unittest.main(verbosity=2)

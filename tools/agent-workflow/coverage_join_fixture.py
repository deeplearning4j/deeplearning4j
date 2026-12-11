#!/usr/bin/env python3
"""Synthetic row facts, lane facts, delegation, census and source inputs for coverage_join.py, and the cases that
check them.  `coverage_join.py selftest` runs run_selftest(); it returns 1 when any case mismatches.

The lane dicts have the shape coverage_source.read_lane returns (tensor / expr cells with verdict, verb, branches;
monoids with verdicts, reduce worlds, atoms).  The cases read the repository only in case_inputs; the source
readers run on synthetic source trees built in temporary directories."""
import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import io
import itertools
import json
import os
import tempfile

import coverage_join as cj

MLX_DEVICE_ATOM = "mx::default_device().type == mx::Device::cpu"


# ---------------------------------------------------------------------------
# lane facts
# ---------------------------------------------------------------------------
def cell(verdict, verb=None, branches=None):
    c = {"verdict": verdict, "via": "fixture", "statement": None, "admission": None, "line": "fixture.cpp:1",
         "conditional": branches is not None, "libm": False, "requires": [], "alternatives": [], "notes": []}
    if verb:
        c["verb"] = verb
    if branches is not None:
        c["branches"] = [{"when": w, "verdict": v, "via": "fixture", "line": "fixture.cpp:2"} for w, v in branches]
        c["main_verdict"] = verdict
        c["condition"] = branches[0][0]
        c["verdict"] = "CONDITIONAL"
    return c


def lane(reduce_mode, contract_verb, monoids=None, halves="COMPOSED", select="SUPPLIED", status="READ",
         read="TRANSLATED", expr_extra=None, below="TRANSLATED"):
    contract_verdict = {"emit": "TRANSLATED", "expand": "COMPOSED", "reject": "REJECTED", "supply": "SUPPLIED"}[
        contract_verb]
    tensor = {
        "READ": cell(read, "emit" if read == "TRANSLATED" else "expand"), "WRITE": cell("TRANSLATED", "emit"),
        "REDUCE": cell("TRANSLATED" if reduce_mode == "emit" else "COMPOSED", reduce_mode),
        "CONTRACT": cell(contract_verdict, contract_verb),
        "HALVES": cell(halves, "expand" if halves == "COMPOSED" else "supply"),
        "SELECT": cell(select, "supply"), "BELOW": cell(below, "emit" if below == "TRANSLATED" else "expand"),
        "PAD": cell("REJECTED", "reject"),
    }
    expr = {
        "ADD": cell("TRANSLATED", "map"), "EXP": cell("SUPPLIED", "supply"),
        "SIN": cell("TRANSLATED", "map", [(MLX_DEVICE_ATOM, "TRANSLATED"), ("!(%s)" % MLX_DEVICE_ATOM, "SUPPLIED")]),
        "COMP": cell("DERIVED_BY_SEAL"),
    }
    expr["SIN"]["verdict"] = "CONDITIONAL"
    expr.update(expr_extra or {})
    mon = monoids if monoids is not None else {
        "SUM": {"F32": {"verdict": "TRANSLATED"}, "UNKNOWN": {"verdict": "DECLINED:UNBOUND_ACCUMULATOR"}},
        "MAX": {"F32": {"verdict": "CONDITIONAL:foldsThrough(FLOAT32)"}},
        "PROD": {"F32": {"verdict": "SUPPLIED:MONOID"}},
    }
    return {"engine": "fixture", "kind": "LOWERING", "status": status, "tensor": tensor, "expr": expr,
            "monoids": {"verdicts": mon, "reduce": [{"when": "always", "mode": reduce_mode, "where": "fixture.cpp:3"}],
                        "atoms": []}, "notes": []}


IDIOM_ENUMERATORS = ["MAX", "MIN", "MAX_SWAPPED"]


def caps_raw(bridge=True, input_write=True, output_read=True, tensorized=False, native_scan=False, chunked=True,
             fold="HOST_CHUNKS", flush="ABSENT", idioms=None):
    """A read_lane_capabilities result with the given values (None: undecided).  flush: the verdict of the
    DEVICE_COMPARISONS_FLUSH fact (HOLDS, ABSENT, PER_DEVICE, UNDECIDABLE); idioms: {X: True | None} of the
    .mapIdiom registrations (True: unconditional, None: behind a run-time probe; absent: not registered)."""
    values = {cj.LANE_INDEX_BRIDGE: bridge, cj.LANE_INPUT_WRITE: input_write, cj.LANE_OUTPUT_READ: output_read,
              cj.LANE_TENSORIZED_CARRIED_REGION: tensorized, cj.LANE_NATIVE_SCAN_REGION: native_scan,
              cj.LANE_CHUNKED_FOLD: chunked}
    caps = dict((c, cj._decided(v, ["fixture.cpp:5"], "fixture") if v is not None else cj._undecided("fixture"))
                for c, v in values.items())
    caps["foldOrder"] = cj._decided(fold, ["fixture.cpp:6"]) if fold is not None else cj._undecided("fixture")
    found = dict((x, {"value": v, "where": ["fixture.cpp:7"], "reason": "fixture .mapIdiom" if v else
                      "probe fixtureProbe() (fixture.cpp:8)"}) for x, v in (idioms or {}).items())
    return {"laneType": "FixtureLane", "capabilities": caps,
            "idioms": {"enumerators": IDIOM_ENUMERATORS, "found": found, "laneFiles": 1},
            "deviceFlush": {"verdict": flush, "detail": "fixture profile", "where": ["fixture.cpp:10"]}}


def model(name, reduce_mode, contract_verb, whole=False, chip="cpu", caps=None, **kw):
    return cj.build_lane_model(name, lane(reduce_mode, contract_verb, **kw), whole, ["fixture.cpp:9"] if whole else [],
                               caps if caps is not None else caps_raw(), chip)


def models():
    """Lanes: A streamed (POSITION) EMIT; B whole-space (WHOLE) EXPAND; C streamed REDUCE-expanding with no
    HALVES and a rejected CONTRACT; D streamed with a supplied CONTRACT; E streamed with an expanded READ."""
    return {
        "laneA": model("laneA", "emit", "emit"),
        "laneB": model("laneB", "expand", "expand", whole=True),
        "laneC": model("laneC", "expand", "reject", halves="SUPPLIED"),
        "laneD": model("laneD", "emit", "supply"),
        "laneE": model("laneE", "emit", "emit", read="COMPOSED", below="COMPOSED"),
    }


# ---------------------------------------------------------------------------
# row facts
# ---------------------------------------------------------------------------
VOCAB = cj.EXPERIMENT_LANE_VOCABULARY
PLAIN_VOCAB = tuple(v for v in VOCAB if ":" not in v[0])   # the conditions (the family line `MAPPED_CALL:*` is not)


def vocab_lines(vocab=None):
    return ["ROWFACTS_LANE %s %s %s" % v for v in (vocab or VOCAB)]


def header(chip="cpu", vocab=None):
    return ["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT %s" % chip] + vocab_lines(vocab)


def header_text(chip="cpu", vocab=None):
    return "\n".join(header(chip, vocab)) + "\n"


def tokens(row, dtypes, answers_by_set, presentations=("POSITION", "WHOLE")):
    out = []
    for p in presentations:
        for lane_set, answer in answers_by_set:
            out.append("ROWTOKENS %s %s %s %s %s" % (row, dtypes, p, lane_set, answer))
    return out


def monoid_lines(row, dtypes, answer, lane_sets=("-",), presentations=("POSITION", "WHOLE")):
    return ["ROWMONOID %s %s %s %s %s" % (row, dtypes, p, ls, answer) for p in presentations for ls in lane_sets]


def cols(row, dtypes, expr="-", monoid="-", template="-"):
    """The ROWEXPR, ROWMONOID and ROWEXPR_TEMPLATE lines of one all-declared group."""
    return (["ROWEXPR %s %s %s" % (row, dtypes, expr)] + monoid_lines(row, dtypes, monoid) +
            ["ROWEXPR_TEMPLATE %s %s %s - %s" % (row, dtypes, p, template) for p in ("POSITION", "WHOLE")])


def facts_blocks(with_regions=True):
    blocks = {}

    def row(name, dtypes, kind, conds, answers, region="NONE:fixture", expr="-", monoid="-", extra=(),
            template="-"):
        L = blocks.setdefault(name, [])
        L.append("ROWFACT %s %s %s %s" % (name, dtypes, kind, conds))
        if with_regions:
            L.append("ROWREGION %s %s %s" % (name, dtypes, region))
        L.extend(extra)
        L.extend(tokens(name, dtypes, answers))
        if expr is not None:
            L.append("ROWEXPR %s %s %s" % (name, dtypes, expr))
        if template is not None:
            for p in ("POSITION", "WHOLE"):
                L.append("ROWEXPR_TEMPLATE %s %s %s - %s" % (name, dtypes, p, template))
        if monoid is not None:
            L.extend(monoid_lines(name, dtypes, monoid))

    row("r_contract", "F32", "MATMUL", "-",
        [("-", "CONTRACT"), ("CONTRACT_EXPANDED_FOR_CALL", "SELECT"), ("REDUCE_EXPANDED", "CONTRACT"),
         ("REDUCE_EXPANDED&CONTRACT_EXPANDED_FOR_CALL", "SELECT")], region="gemm",
        extra=["ROWTYPES r_contract F32 F32 F32"])
    row("r_cond_expr", "F32", "MAP", "-", [("-", "READ")], expr="SIN")
    row("r_declined", "F32,F16", "NORM", "-", [("-", "DECLINED:DISPATCH")], region="norm",
        extra=["ROWTYPES r_declined F32 F32 F32", "ROWTYPES r_declined F32 F16 F16"])
    row("r_empty", "F32", "MAP", "-", [("-", "-")])
    row("r_impl", "F16,F32", "MAP", "-", [("-", "READ,WRITE")], expr="ADD")
    row("r_kind", "F32", "SCAN", "-", [("-", "UNDECLARED:KIND")], expr="ADD")
    row("r_laneset", "F32", "REDUCE", "-", [("-", "READ,REDUCE"), ("REDUCE_EXPANDED", "READ,HALVES")])
    row("r_monoid_fold", "F32", "REDUCE", "-", [("-", "READ")], monoid="MAX@F32")
    row("r_monoid_sum", "F32", "REDUCE", "-", [("-", "READ")], monoid="SUM@F32")
    row("r_monoid_supplied", "F32", "REDUCE", "-", [("-", "READ")], monoid="PROD@F32")
    row("r_monoid_unknown_acc", "F32", "REDUCE", "-", [("-", "READ")], monoid="SUM@FLOAT32")
    row("r_monoid_two", "F32", "REDUCE", "-", [("-", "READ")], monoid="SUM@F32,PROD@F32")
    row("r_monoid_undeclared", "F32", "REDUCE", "-", [("-", "READ")], monoid="UNDECLARED")
    row("r_monoid_declined", "F32", "REDUCE", "-", [("-", "READ")], monoid="DECLINED:DISPATCH")
    row("r_named_over", "F32", "MAP", "-", [("-", "READ")], expr="ADD")
    row("r_noexpr", "F32", "MAP", "-", [("-", "READ")], expr=None, monoid=None, template=None)
    row("r_nomonoid", "F32", "MAP", "-", [("-", "READ")], expr="ADD", monoid=None)
    row("r_notemplate", "F32", "MAP", "-", [("-", "READ")], expr="ADD", template=None)
    row("r_template_ok", "F32", "MAP", "-", [("-", "READ")], expr="ADD", template="ADD")
    row("r_template_supplied", "F32", "MAP", "-", [("-", "READ")], expr="ADD", template="EXP")
    row("r_template_undeclared", "F32", "MAP", "-", [("-", "READ")], expr="ADD", template="UNDECLARED")
    row("r_noexpr_native", "F32", "MAP", "-", [("-", "READ,SELECT")], expr=None, monoid=None, template=None)
    row("r_declined_over_monoid", "F32", "REDUCE", "-", [("-", "DECLINED:PRESENTATION")], monoid="UNDECLARED")
    row("r_kind_over_monoid", "F32", "SCAN", "-", [("-", "UNDECLARED:KIND")], monoid="DECLINED:DISPATCH")
    row("r_window_gemm", "F32", "WINDOW", "-", [("-", "READ")], region="gemm", expr="ADD",
        extra=["ROWTYPES r_window_gemm F32 F32 F32"])
    row("r_attn_staged", "F32", "ATTENTION", "-", [("-", "READ")], region="NONE:staged", expr="ADD",
        extra=["ROWREGION_PART r_attn_staged F32 0 gemm", "ROWREGION_PART r_attn_staged F32 1 gemm",
               "ROWTYPES_PART r_attn_staged 0 F32 F32 F32", "ROWTYPES_PART r_attn_staged 1 F32 F32 F32"])
    row("r_prereq", "F32", "MAP", "-", [("-", "DECLINED:LANE_PREREQUISITE"), ("LANE_INDEX_BRIDGE", "READ")])
    row("r_seal", "F32", "MAP", "-", [("-", "READ")], expr="COMP")
    row("r_span", "F32", "MAP", "-", [("-", "READ,BELOW")])
    row("r_staged", "F32", "SCAN", "-", [("-", "UNDECLARED:STAGED_PART")])
    row("r_supply", "F32", "MAP", "-", [("-", "READ,SELECT")])
    row("r_typecond", "F32", "NORM", "-", [("-", "DECLINED:PRESENTATION")], region="norm",
        extra=["ROWTYPES r_typecond F32 F32 F32"])
    row("r_window", "F32", "WINDOW", "-", [("-", "READ")], expr="ADD")
    row("r_attn", "F32", "ATTENTION", "-", [("-", "READ")], expr="ADD")
    row("r_attn_proj", "F32", "ATTENTION", "-", [("-", "READ")], region="attention", expr="ADD")
    # delegation rows
    row("d_gemm", "F16,F32", "MATMUL", "-", [("-", "READ")], region="gemm",
        extra=["ROWTYPES d_gemm F32 F32 F32", "ROWTYPES d_gemm F16 F16 F16"])
    row("d_reduce", "F16", "REDUCE", "-", [("-", "READ")], region="reduce", extra=["ROWTYPES d_reduce F32 F16 F16"])
    row("d_reduce_nocompute", "F16", "REDUCE", "-", [("-", "READ")], region="reduce")
    row("d_isa", "F32", "MAP", "-", [("-", "READ")], region="hisa")
    row("d_none", "F32", "MAP", "-", [("-", "READ")], region="NONE:no_projection")
    row("d_staged_ok", "F32", "MAP", "-", [("-", "READ")], region="NONE:staged",
        extra=["ROWREGION_PART d_staged_ok F32 0 gemm", "ROWREGION_PART d_staged_ok F32 1 gemm",
               "ROWTYPES_PART d_staged_ok 0 F32 F32 F32", "ROWTYPES_PART d_staged_ok 1 F32 F32 F32"])
    row("d_staged_bad", "F32", "MAP", "-", [("-", "READ")], region="NONE:staged",
        extra=["ROWREGION_PART d_staged_bad F32 0 gemm", "ROWREGION_PART d_staged_bad F32 1 NONE:no_part_region",
               "ROWTYPES_PART d_staged_bad 0 F32 F32 F32", "ROWTYPES_PART d_staged_bad 1 F32 F32 F32"])
    # r_split: two dtype groups whose lane-condition universes differ
    S = blocks.setdefault("r_split", [])
    S.append("ROWFACT r_split F32 MAP -")
    S.append("ROWFACT r_split F16 MAP SHAPE_SMALL")
    if with_regions:
        S.append("ROWREGION r_split F32 NONE:fixture")
        S.append("ROWREGION r_split F16 NONE:fixture")
    for p in ("POSITION", "WHOLE"):
        S.append("ROWTOKENS r_split F32 %s - READ" % p)
        S.append("ROWTOKENS r_split F32 %s REDUCE_EXPANDED READ,HALVES" % p)
        S.append("ROWTOKENS r_split F16 %s - SELECT" % p)
    S.append("ROWEXPR r_split F16,F32 -")
    S.extend(monoid_lines("r_split", "F16,F32", "-"))
    for p in ("POSITION", "WHOLE"):
        S.append("ROWEXPR_TEMPLATE r_split F16,F32 %s - -" % p)
    # r_fold: the FOLD_ORDER group: every subset of its two members has a ROWTOKENS line
    F = blocks.setdefault("r_fold", [])
    F.append("ROWFACT r_fold F32 REDUCE -")
    if with_regions:
        F.append("ROWREGION r_fold F32 NONE:fixture")
    for p in ("POSITION", "WHOLE"):
        F.append("ROWTOKENS r_fold F32 %s - READ" % p)
        F.append("ROWTOKENS r_fold F32 %s LANE_FOLD_ORDER_HOST_CHUNKS READ,WRITE" % p)
        F.append("ROWTOKENS r_fold F32 %s LANE_FOLD_ORDER_DEVICE_BLOCK READ,SELECT" % p)
        F.append("ROWTOKENS r_fold F32 %s LANE_FOLD_ORDER_HOST_CHUNKS&LANE_FOLD_ORDER_DEVICE_BLOCK READ,PAD" % p)
    F.append("ROWEXPR r_fold F32 -")
    F.extend(monoid_lines("r_fold", "F32", "-"))
    for p in ("POSITION", "WHOLE"):
        F.append("ROWEXPR_TEMPLATE r_fold F32 %s - -" % p)
    # r_cut: the ROWMONOID partition cuts across the two ROWFACT groups and has its own lane-set universe
    K = blocks.setdefault("r_cut", [])
    K.append("ROWFACT r_cut F32 REDUCE -")
    K.append("ROWFACT r_cut F16 REDUCE SHAPE_SMALL")
    if with_regions:
        K.append("ROWREGION r_cut F32 NONE:fixture")
        K.append("ROWREGION r_cut F16 NONE:fixture")
    for p in ("POSITION", "WHOLE"):
        K.append("ROWTOKENS r_cut F32 %s - READ" % p)
        K.append("ROWTOKENS r_cut F16 %s - SELECT" % p)
    K.append("ROWEXPR r_cut F16,F32 -")
    for p in ("POSITION", "WHOLE"):
        K.append("ROWMONOID r_cut F16,F32 %s - SUM@F32" % p)
        K.append("ROWMONOID r_cut F16,F32 %s LANE_CHUNKED_FOLD -" % p)
        K.append("ROWEXPR_TEMPLATE r_cut F16,F32 %s - -" % p)
    return blocks


def facts_text(chip="cpu", with_regions=True, artifact=True):
    blocks = facts_blocks(with_regions)
    lines = header(chip) if artifact else header(chip)[:1] + vocab_lines()
    for name in sorted(blocks):
        lines.extend(blocks[name])
    return "\n".join(lines) + "\n"


def parse_ok(with_regions=True):
    return cj.parse_row_facts(facts_text(with_regions=with_regions))


def delegation():
    base = {"route": "DELEGATE", "api": "api", "entry": "e", "typeConditions": [], "source": "fixture.h:1"}
    return {
        "format": "coverage-delegation/1",
        "backends": {
            "vendorA": {"family": "eager", "engine": None, "sdkGuard": None, "mappings": [
                dict(base, semantic="gemm", computeTypes=["FLOAT32"], storageTypes=["FLOAT32", "HALF"]),
                dict(base, semantic="norm", computeTypes=None, storageTypes=None, typeConditions=["WIDE_ACC"]),
                dict(base, semantic="reduce", computeTypes=["FLOAT32"], storageTypes=["HALF"]),
                dict(base, semantic="hisa", computeTypes=None, storageTypes=None,
                     typeConditions=["HOST_ISA:>=avx512"])]},
            "graphB": {"family": "graph", "engine": "laneA", "sdkGuard": None, "mappings": [
                dict(base, semantic="gemm", computeTypes=None, storageTypes=["DOUBLE"])]},
            "vendorC": {"family": "eager", "engine": None, "sdkGuard": "defined(HAVE_C)", "mappings": [
                dict(base, semantic="gemm", computeTypes=["FLOAT32"], storageTypes=["FLOAT32"])]},
        },
        "unresolved": [],
    }


def rows_of(rf=None, delegated=False, **kw):
    return cj.join_rows(rf or parse_ok(), models(), delegation() if delegated else None, **kw)


def verdicts(rows, lane_name):
    return dict((r, e["lanes"][lane_name]["verdict"]) for r, e in rows.items())


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------
class Cases(object):
    def __init__(self, quiet=False):
        self.failures = []
        self.passed = 0
        self.quiet = quiet

    def check(self, name, got, want):
        if got == want:
            self.passed += 1
            if not self.quiet:
                print("PASS %s" % name)
        else:
            self.failures.append(name)
            print("FAIL %s\n  got:  %r\n  want: %r" % (name, got, want))


def raises(fn, exc):
    try:
        fn()
    except exc as e:
        return e
    return None


def case_parse(c):
    rf = parse_ok()
    c.check("parse: chip comes from the ROWFACTS_ARTIFACT line", (rf.chip, rf.artifact_declared), ("cpu", True))
    c.check("parse: no violations on the well-formed fixture", rf.violations, [])
    rec = rf.rows["r_split"]
    c.check("parse: two ROWFACT groups", [f["dtypes"] for f in rec.facts], [["F32"], ["F16"]])
    c.check("parse: ROWFACT conditions", rec.facts[1]["conditions"], ["SHAPE_SMALL"])
    c.check("parse: laneSet", rf.rows["r_contract"].tokens[3]["laneSet"],
            frozenset(["CONTRACT_EXPANDED_FOR_CALL", "REDUCE_EXPANDED"]))
    c.check("parse: answer states", [rf.rows[r].tokens[0]["answer"]["state"] for r in
                                     ("r_impl", "r_empty", "r_kind", "r_declined")],
            ["TOKENS", "TOKENS", "UNDECLARED", "DECLINED"])
    c.check("parse: DECLINED:LANE_PREREQUISITE is a declined answer",
            (rf.rows["r_prereq"].tokens[0]["answer"]["state"], rf.rows["r_prereq"].tokens[0]["answer"]["text"]),
            ("DECLINED", "DECLINED:LANE_PREREQUISITE"))
    c.check("parse: NONE region", (rf.rows["d_none"].regions[0]["semantic"], rf.rows["d_none"].regions[0]["reason"]),
            (None, "no_projection"))
    c.check("parse: has_regions", (rf.has_regions, parse_ok(False).has_regions), (True, False))
    st = rf.rows["d_staged_bad"]
    c.check("parse: ROWREGION_PART", [(p["part"], p["semantic"], p["reason"]) for p in st.parts_of("F32")],
            [(0, "gemm", None), (1, None, "no_part_region")])
    c.check("parse: ROWTYPES and ROWTYPES_PART",
            (rf.rows["r_declined"].type_of("F16"), rf.rows["d_staged_ok"].part_type_of("F32", 1),
             rf.rows["r_impl"].type_of("F32")), (("F32", "F16"), ("F32", "F32"), None))
    c.check("parse: the lane universe is per dtype group (F32 names REDUCE_EXPANDED, F16 none)",
            (rf.rows["r_split"].group_universe("F32", "POSITION"), rf.rows["r_split"].group_universe("F16", "POSITION")),
            (frozenset(["REDUCE_EXPANDED"]), frozenset()))
    c.check("parse: ROWEXPR column", rf.rows["r_impl"].column_of(rf.rows["r_impl"].exprs, "F32"), ["ADD"])
    sample = "\n".join(["ROWFACTS_FORMAT 1"] + vocab_lines() + ["ROWFACT x F32 MAP -", "ROWTOKENS x F32 POSITION - READ",
                                                                  "ROWTOKENS x F32 WHOLE - READ"]) + "\n"
    c.check("parse: a file without an artifact line needs an explicit chip",
            raises(lambda: cj.parse_row_facts(sample), cj.RowFactsError) is not None, True)
    c.check("parse: the sample form is accepted with :CHIP", cj.parse_row_facts(sample, "cpu").chip, "cpu")
    c.check("parse: an artifact line that disagrees with :CHIP is an error",
            raises(lambda: cj.parse_row_facts(facts_text("cuda"), "cpu"), cj.RowFactsError).errors,
            ["line 2: ROWFACTS_ARTIFACT cuda disagrees with the requested chip cpu"])
    c.check("parse: an artifact line that agrees with :CHIP is accepted", cj.parse_row_facts(
        facts_text("cuda"), "cuda").chip, "cuda")
    c.check("parse: a discovered file must carry its artifact line",
            raises(lambda: cj.parse_row_facts(sample, "cpu", require_artifact=True), cj.RowFactsError) is not None,
            True)
    c.check("parse: an unknown chip", "not one of" in raises(
        lambda: cj.parse_row_facts(sample, "gpu"), cj.RowFactsError).errors[0], True)
    c.check("parse: the closed lane vocabulary is the file's ROWFACTS_LANE lines, in file order",
            (rf.vocab.names, rf.vocab.mode["CONTRACT_EXPANDED_FOR_CALL"], rf.vocab.group["LANE_FOLD_ORDER_HOST_CHUNKS"],
             rf.vocab.groups()),
            ([v[0] for v in PLAIN_VOCAB], "PER_CALL", "FOLD_ORDER",
             {"FOLD_ORDER": ["LANE_FOLD_ORDER_HOST_CHUNKS", "LANE_FOLD_ORDER_DEVICE_BLOCK"]}))
    c.check("parse: a family line (`MAPPED_CALL:*`) is no condition: it is in vocab.families, not in vocab.names",
            (sorted(rf.vocab.families), rf.vocab.families["MAPPED_CALL"]["mode"], "MAPPED_CALL:*" in rf.vocab.names),
            (["MAPPED_CALL"], "TYPE", False))
    all_names = "&".join(rf.vocab.names)
    ok = cj.parse_row_facts(sample + "ROWTOKENS x F32 POSITION %s READ\n" % all_names, "cpu")
    c.check("parse: every vocabulary name is accepted in a laneSet", len(ok.rows["x"].tokens[-1]["laneSet"]),
            len(PLAIN_VOCAB))
    c.check("parse: ROWMONOID final shape", [(m["dtypes"], m["presentation"], sorted(m["laneSet"]), m["answer"])
                                              for m in rf.rows["r_cut"].monoids][:2],
            [(["F16", "F32"], "POSITION", [], {"state": "PAIRS", "pairs": [("SUM", "F32")], "text": "SUM@F32"}),
             (["F16", "F32"], "POSITION", ["LANE_CHUNKED_FOLD"], {"state": "NONE", "pairs": [], "text": "-"})])
    c.check("parse: ROWMONOID answers", [rf.rows[r].monoids[0]["answer"]["state"] for r in (
        "r_monoid_sum", "r_monoid_undeclared", "r_monoid_declined", "r_impl")], ["PAIRS", "UNDECLARED", "DECLINED",
                                                                                 "NONE"])
    c.check("parse: ROWMONOID universe is its own per (dtype, presentation)",
            (rf.rows["r_cut"].monoid_universe("F32", "POSITION"), rf.rows["r_cut"].group_universe("F32", "POSITION")),
            (frozenset(["LANE_CHUNKED_FOLD"]), frozenset()))
    c.check("parse: ROWEXPR_TEMPLATE", [(t["presentation"], t["answer"]) for t in
                                        rf.rows["r_template_ok"].templates][:1],
            [("POSITION", {"state": "LIST", "items": ["ADD"], "text": "ADD"})])
    c.check("parse: ROWEXPR_TEMPLATE UNDECLARED", rf.rows["r_template_undeclared"].templates[0]["answer"]["state"],
            "UNDECLARED")


def malformed(text, chip="cpu"):
    try:
        cj.parse_row_facts(text, chip)
    except cj.RowFactsError as exc:
        return exc.errors
    return []


def case_malformed(c):
    base = header_text()
    n = len(header()) + 1   # the first line after the header
    c.check("malformed: header (a format version this reader does not know fails closed)",
            malformed("ROWFACTS_FORMAT 3\nROWFACTS_ARTIFACT cpu\n" + "\n".join(vocab_lines()) + "\n"),
            ["line 1: expected 'ROWFACTS_FORMAT 1' or 'ROWFACTS_FORMAT 2', got 'ROWFACTS_FORMAT 3'"])
    c.check("malformed: unknown record", malformed(base + "ROWSTUFF a F32 x\n"),
            ["line %d: unknown record 'ROWSTUFF'" % n])
    c.check("malformed: ROWFACT field count", malformed(base + "ROWFACT a F32 MAP\n"),
            ["line %d: ROWFACT has 4 fields, expected 5" % n])
    c.check("malformed: bad presentation", malformed(base + "ROWTOKENS a F32 BOTH - READ\n"),
            ["line %d: presentation must be WHOLE or POSITION, got 'BOTH'" % n])
    c.check("malformed: unknown answer", malformed(base + "ROWTOKENS a F32 WHOLE - DECLINED:NOPE\n"),
            ["line %d: unknown answer 'DECLINED:NOPE'" % n])
    c.check("malformed: duplicate dtype in a group", malformed(base + "ROWFACT a F32,F32 MAP -\n"),
            ["line %d: duplicate dtype label in 'F32,F32'" % n])
    c.check("malformed: lower-case dtype", malformed(base + "ROWFACT a f32 MAP -\n"),
            ["line %d: malformed dtype label 'f32'" % n])
    c.check("malformed: a lane condition outside the file's vocabulary",
            "is not a LANE condition" in malformed(base + "ROWTOKENS a F32 WHOLE FOO READ\n")[0], True)
    c.check("malformed: a ROWMONOID laneSet name needs a ROWFACTS_LANE line too",
            "is not a LANE condition" in malformed(base + "ROWMONOID a F32 WHOLE FOO -\n")[0], True)
    c.check("malformed: empty field", malformed(base + "ROWFACT a F32  -\n"),
            ["line %d: empty field in ROWFACT" % n])
    c.check("malformed: the group-level ROWMONOID line is gone",
            malformed(base + "ROWMONOID a F32 SUM\n"), ["line %d: ROWMONOID has 4 fields, expected 6" % n])
    c.check("malformed: ROWMONOID answer", malformed(base + "ROWMONOID a F32 WHOLE - SUM\n"),
            ["line %d: ROWMONOID answer 'SUM' is not MONOID@ACCUMULATOR, -, UNDECLARED or DECLINED:DISPATCH" % n])
    c.check("malformed: ROWMONOID takes no other DECLINED answer",
            malformed(base + "ROWMONOID a F32 WHOLE - DECLINED:PRESENTATION\n"),
            ["line %d: ROWMONOID answer 'DECLINED:PRESENTATION' is not MONOID@ACCUMULATOR, -, UNDECLARED or "
             "DECLINED:DISPATCH" % n])
    c.check("malformed: ROWEXPR_TEMPLATE field count", malformed(base + "ROWEXPR_TEMPLATE a F32 POSITION ADD\n"),
            ["line %d: ROWEXPR_TEMPLATE has 5 fields, expected 6" % n])
    c.check("malformed: ROWEXPR_TEMPLATE op name", malformed(base + "ROWEXPR_TEMPLATE a F32 POSITION - a-b\n"),
            ["line %d: malformed ExprOp name 'a-b'" % n])
    c.check("malformed: no ROWFACTS_LANE lines", malformed("ROWFACTS_FORMAT 1\nROWFACTS_ARTIFACT cpu\nROWFACT a F32 MAP -\n"),
            ["line 3: expected `ROWFACTS_LANE <NAME> <TYPE|PER_CALL> <group|->` lines (the closed LANE vocabulary) "
             "after the header"])
    c.check("malformed: ROWFACTS_LANE field count", malformed("ROWFACTS_FORMAT 1\nROWFACTS_ARTIFACT cpu\n"
                                                              "ROWFACTS_LANE A TYPE\n"),
            ["line 3: ROWFACTS_LANE has 3 fields, expected 4 (NAME TYPE|PER_CALL|DEVICE group|-)"])
    c.check("malformed: ROWFACTS_LANE type", malformed("ROWFACTS_FORMAT 1\nROWFACTS_ARTIFACT cpu\n"
                                                       "ROWFACTS_LANE A MAYBE -\n"),
            ["line 3: ROWFACTS_LANE A type must be TYPE, PER_CALL or DEVICE, got 'MAYBE'"])
    c.check("malformed: ROWFACTS_LANE repeats", malformed("ROWFACTS_FORMAT 1\nROWFACTS_ARTIFACT cpu\n"
                                                          "ROWFACTS_LANE A TYPE -\nROWFACTS_LANE A TYPE -\n"),
            ["line 4: ROWFACTS_LANE A repeats line 3"])
    c.check("malformed: ROWFACTS_LANE after the block is an unknown record",
            malformed(base + "ROWFACT a F32 MAP -\nROWFACTS_LANE B TYPE -\n"),
            ["line %d: unknown record 'ROWFACTS_LANE'" % (n + 1)])
    c.check("malformed: ROWREGION NONE without a reason", malformed(base + "ROWREGION a F32 NONE:\n"),
            ["line %d: ROWREGION NONE needs a reason without spaces" % n])
    c.check("malformed: ROWREGION_PART index", malformed(base + "ROWREGION_PART a F32 x gemm\n"),
            ["line %d: ROWREGION_PART part index 'x' is not a number" % n])
    c.check("malformed: ROWTYPES labels", malformed(base + "ROWTYPES a f32 F32 F32\n"),
            ["line %d: malformed compute dtype label 'f32'" % n])
    c.check("malformed: ROWTYPES_PART index", malformed(base + "ROWTYPES_PART a x F32 F32 F32\n"),
            ["line %d: ROWTYPES_PART part index 'x' is not a number" % n])
    c.check("malformed: several errors keep their own line numbers",
            [e.split(":")[0] for e in malformed(base + "ROWFACT a f32 MAP -\nROWTOKENS a F32 BOTH - READ\n")],
            ["line %d" % n, "line %d" % (n + 1)])


def violation_messages(text):
    return [v["message"] for v in cj.parse_row_facts(text).violations]


def case_violations(c):
    base = header_text()
    n = len(header()) + 1
    both = lambda d, a, ls="-": "ROWTOKENS %s %s POSITION %s %s\nROWTOKENS %s %s WHOLE %s %s\n" % (
        "x", d, ls, a, "x", d, ls, a)
    c.check("violation: dtype in two ROWFACT groups",
            any("is in two ROWFACT groups" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F32,F16 MAP -\n" + both("F32", "READ"))), True)
    c.check("violation: groups with identical facts",
            any("share identical facts" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP -\n" + both("F32", "READ") + both("F16", "READ"))), True)
    c.check("violation: groups with identical kind but different regions are different groups",
            [m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWREGION x F32 gemm\nROWFACT x F16 MAP -\nROWREGION x F16 norm\n" +
                both("F32", "READ") + both("F16", "READ"))], [])
    c.check("violation: ROWTOKENS repeats",
            any("repeats line" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\n" + both("F32", "READ") + both("F32", "READ"))), True)
    c.check("violation: dtype without ROWTOKENS",
            any("has no ROWTOKENS line" in m for m in violation_messages(base + "ROWFACT x F32 MAP -\n")), True)
    c.check("violation: a laneSet lookup of one group is incomplete",
            any("has no ROWTOKENS line for laneSet REDUCE_EXPANDED" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWTOKENS x F32 POSITION - READ\nROWTOKENS x F32 POSITION "
                "REDUCE_EXPANDED&CONTRACT_EXPANDED_FOR_CALL READ\nROWTOKENS x F32 WHOLE - READ\n")), True)
    c.check("violation: the lane universe is per presentation (WHOLE names no lane condition here)",
            [m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWTOKENS x F32 POSITION - READ\nROWTOKENS x F32 POSITION "
                "REDUCE_EXPANDED READ\nROWTOKENS x F32 WHOLE - READ\n") if "has no ROWTOKENS line for" in m], [])
    c.check("violation: another group of the row does not need that laneSet",
            violation_messages(facts_text()), [])
    c.check("violation: a laneSet out of canonical order",
            [m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWTOKENS x F32 POSITION - READ\nROWTOKENS x F32 POSITION "
                "CONTRACT_EXPANDED_FOR_CALL&REDUCE_EXPANDED READ\nROWTOKENS x F32 POSITION REDUCE_EXPANDED READ\n"
                "ROWTOKENS x F32 POSITION CONTRACT_EXPANDED_FOR_CALL READ\nROWTOKENS x F32 WHOLE - READ\n")
             if "not canonical" in m],
            ["ROWTOKENS laneSet CONTRACT_EXPANDED_FOR_CALL&REDUCE_EXPANDED is not canonical (expected "
             "REDUCE_EXPANDED&CONTRACT_EXPANDED_FOR_CALL)"])
    mono = lambda lines: [m for m in violation_messages(
        base + "ROWFACT x F32 MAP -\n" + both("F32", "READ") + lines) if "ROWMONOID" in m]
    c.check("violation: a complete ROWMONOID lookup of its own universe is clean",
            mono("ROWMONOID x F32 POSITION - -\nROWMONOID x F32 POSITION LANE_CHUNKED_FOLD -\n"
                 "ROWMONOID x F32 WHOLE - -\n") == [], True)
    c.check("violation: ROWMONOID universe names LANE_CHUNKED_FOLD but one subset has no line",
            mono("ROWMONOID x F32 POSITION LANE_CHUNKED_FOLD -\nROWMONOID x F32 WHOLE - -\n"),
            ["dtype F32 presentation POSITION has no ROWMONOID line for laneSet -"])
    c.check("violation: ROWMONOID repeats",
            [m.split(" laneSet ")[0] for m in mono("ROWMONOID x F32 POSITION - -\nROWMONOID x F32 POSITION - -\n"
                                                   "ROWMONOID x F32 WHOLE - -\n")],
            ["ROWMONOID dtype F32 presentation POSITION"])
    c.check("violation: ROWMONOID laneSet out of canonical order",
            [m for m in mono("ROWMONOID x F32 POSITION LANE_CHUNKED_FOLD&REDUCE_EXPANDED -\n")
             if "not canonical" in m],
            ["ROWMONOID laneSet LANE_CHUNKED_FOLD&REDUCE_EXPANDED is not canonical (expected "
             "REDUCE_EXPANDED&LANE_CHUNKED_FOLD)"])
    c.check("violation: ROWMONOID leaves a dtype out",
            any("dtype F16 has no ROWMONOID line" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP SHAPE_SMALL\n" + both("F32", "READ") +
                both("F16", "READ") + "ROWMONOID x F32 POSITION - -\nROWMONOID x F32 WHOLE - -\n")), True)
    c.check("violation: ROWMONOID class may cut across ROWFACT groups",
            [m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP SHAPE_SMALL\n" + both("F32", "READ") +
                both("F16", "SELECT") + "ROWMONOID x F16,F32 POSITION - -\nROWMONOID x F16,F32 WHOLE - -\n")
             if "ROWMONOID" in m], [])
    c.check("violation: ROWEXPR_TEMPLATE leaves a dtype out",
            any("dtype F16 has no ROWEXPR_TEMPLATE line" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP SHAPE_SMALL\n" + both("F32", "READ") +
                both("F16", "SELECT") + "ROWEXPR_TEMPLATE x F32 POSITION - -\n")), True)
    c.check("violation: ROWEXPR leaves a dtype out",
            any("has no ROWEXPR line" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP SHAPE_SMALL\n" + both("F32", "READ") +
                both("F16", "READ") + "ROWEXPR x F32 -\n")), True)
    c.check("violation: ROWREGION leaves a dtype out",
            any("has no ROWREGION line" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWFACT x F16 MAP SHAPE_SMALL\nROWREGION x F32 gemm\n" +
                both("F32", "READ") + both("F16", "READ"))), True)
    c.check("violation: ROWREGION_PART indexes must be 0..n-1",
            any("ROWREGION_PART indexes" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWREGION x F32 NONE:a\nROWREGION_PART x F32 1 gemm\n" +
                both("F32", "READ"))), True)
    c.check("violation: ROWTYPES must partition the row's dtypes",
            sorted(m for m in violation_messages(
                base + "ROWFACT x F32,F16 MAP -\nROWTYPES x F32 F32 F32\nROWTYPES x F32 F32 F32,F16\n" +
                both("F32,F16", "READ")) if "ROWTYPES" in m),
            ["ROWTYPES dtype F32 is in two lines (first at line %d)" % (n + 1)])
    c.check("violation: a ROWTYPES line that leaves a dtype out",
            any("dtype F16 has no ROWTYPES line" in m for m in violation_messages(
                base + "ROWFACT x F32,F16 MAP -\nROWTYPES x F32 F32 F32\n" + both("F32,F16", "READ"))), True)
    c.check("violation: ROWTYPES_PART partitions per part index",
            any("ROWTYPES_PART 1" in m for m in violation_messages(
                base + "ROWFACT x F32 MAP -\nROWTYPES_PART x 0 F32 F32 F32\nROWTYPES_PART x 1 F32 F32 F32\n"
                "ROWTYPES_PART x 1 F32 F32 F32\n" + both("F32", "READ"))), True)
    # a row whose groups stage different numbers of parts: F32 stages part 0, I32 stages parts 0 and 1
    mixed = (base + "ROWFACT x F32 MAP -\nROWREGION x F32 gemm\nROWREGION_PART x F32 0 gemm\n"
             "ROWFACT x I32 MAP SHAPE_SMALL\nROWREGION x I32 gemm\nROWREGION_PART x I32 0 gemm\n"
             "ROWREGION_PART x I32 1 gemm\n" + both("F32", "READ") + both("I32", "READ"))
    parts_of = lambda lines: sorted(m for m in violation_messages(mixed + lines) if "ROWTYPES_PART" in m)
    stated = "ROWTYPES_PART x 0 F32 F32 F32,I32\nROWTYPES_PART x 1 F32 F32 I32\n"
    c.check("violation: ROWTYPES_PART partitions the dtypes of the groups that stage the part",
            parts_of(stated), [])
    c.check("violation: ROWTYPES_PART dtype whose group stages no such part",
            parts_of("ROWTYPES_PART x 0 F32 F32 F32,I32\nROWTYPES_PART x 1 F32 F32 F32,I32\n"),
            ["ROWTYPES_PART 1 dtype F32 has no ROWREGION_PART 1 line"])
    c.check("violation: a ROWTYPES_PART index that leaves a staging dtype out",
            parts_of("ROWTYPES_PART x 0 F32 F32 F32,I32\nROWTYPES_PART x 1 F32 F32 F32\n"),
            ["ROWTYPES_PART 1 dtype F32 has no ROWREGION_PART 1 line", "dtype I32 has no ROWTYPES_PART 1 line"])
    c.check("violation: ROWTYPES_PART per group (the dtype-wide reading asks F32 for part 1)",
            v15_with("TYPES_PART_PER_GROUP", False, lambda: parts_of(stated)),
            ["dtype F32 has no ROWTYPES_PART 1 line"])
    c.check("violation: unknown dtype label",
            any("unknown dtype label ZZ" in m for m in violation_messages(
                base + "ROWFACT x ZZ MAP -\n" + both("ZZ", "READ"))), True)
    c.check("violation: unsorted rows",
            any("sorts before" in m for m in violation_messages(
                base + "ROWFACT b F32 MAP -\nROWTOKENS b F32 POSITION - READ\nROWTOKENS b F32 WHOLE - READ\n"
                "ROWFACT a F32 MAP -\nROWTOKENS a F32 POSITION - READ\nROWTOKENS a F32 WHOLE - READ\n")), True)
    c.check("violation: a row with only a ROWEXPR record",
            any("no ROWFACT line" in m for m in violation_messages(base + "ROWEXPR x F32 -\n")), True)
    rf = parse_ok()
    cj.validate_against_expected(rf, {"r_impl": ["F32", "F16", "I32"], "r_kind": ["F32", "F64"]})
    c.check("violation: a descriptor dtype with no ROWFACT group (I32, F64) is not a violation",
            [v["message"] for v in rf.violations if v["row"] in ("r_impl", "r_kind")], [])
    rf2 = parse_ok()
    cj.validate_against_expected(rf2, {"r_impl": ["F32", "I32"]})
    c.check("violation: ROWFACT dtype missing from the descriptor",
            [v["message"] for v in rf2.violations if v["row"] == "r_impl"],
            ["ROWFACT dtype F16 is not a descriptor dtype of the row"])
    c.check("violation: a facts row the census does not list",
            any(v["row"] == "r_contract" and "no COVERAGE_EXPECTED" in v["message"] for v in rf2.violations), True)


def case_join(c):
    rows = rows_of()
    a = verdicts(rows, "laneA")
    c.check("join laneA: IMPLEMENTED rows", sorted(r for r, v in a.items() if v == cj.IMPLEMENTED),
            ["d_gemm", "d_isa", "d_none", "d_reduce", "d_reduce_nocompute", "d_staged_bad", "d_staged_ok", "r_attn",
             "r_attn_proj", "r_attn_staged", "r_cut", "r_empty", "r_fold", "r_impl", "r_laneset", "r_monoid_sum",
             "r_named_over",
             "r_prereq", "r_span", "r_split", "r_template_ok", "r_window", "r_window_gemm"])
    c.check("join laneA: r_impl, r_empty, r_laneset, r_prereq, r_span, r_split are IMPLEMENTED",
            [a[r] for r in ("r_impl", "r_empty", "r_laneset", "r_prereq", "r_span", "r_split")],
            [cj.IMPLEMENTED] * 6)
    c.check("join laneA: NATIVE rows (supplied primitive, declined answer, seal, rejected token path)",
            [a[r] for r in ("r_supply", "r_declined", "r_seal", "r_typecond", "r_monoid_supplied", "r_noexpr_native")],
            [cj.NATIVE] * 6)
    c.check("join laneA: KIND_NOT_DECLARED rows (UNDECLARED:KIND and UNDECLARED:STAGED_PART)",
            [a["r_kind"], a["r_staged"]], [cj.KIND_NOT_DECLARED] * 2)
    c.check("join laneA: CONDITIONAL rows", sorted(r for r, v in a.items() if v == cj.CONDITIONAL),
            ["r_cond_expr", "r_contract", "r_monoid_fold"])
    c.check("join laneA: r_contract, r_cond_expr, r_monoid_fold are conditional on named conditions",
            [(rows[r]["lanes"]["laneA"]["verdict"], rows[r]["lanes"]["laneA"]["conditions"]) for r in
             ("r_contract", "r_cond_expr", "r_monoid_fold")],
            [(cj.CONDITIONAL, ["CONTRACT_EXPANDED_FOR_CALL"]), (cj.CONDITIONAL, ["DEVICE_PROFILE"]),
             (cj.CONDITIONAL, ["FOLD_ELEMENT_COUNT"])])
    c.check("join laneB (WHOLE, REDUCE expanded, HALVES composed): the REDUCE_EXPANDED answer READ,HALVES fits",
            (verdicts(rows, "laneB")["r_laneset"], verdicts(rows, "laneB")["r_impl"]),
            (cj.IMPLEMENTED, cj.IMPLEMENTED))
    c.check("join laneC (REDUCE expanded, HALVES supplied): the same row is NATIVE",
            verdicts(rows, "laneC")["r_laneset"], cj.NATIVE)
    c.check("join: a monoid is implemented through one accumulator", (
        a["r_monoid_sum"], a["r_monoid_supplied"]), (cj.IMPLEMENTED, cj.NATIVE))
    split = rows["r_split"]["lanes"]["laneC"]
    c.check("join: per-group lane sets (r_split F32 uses the REDUCE_EXPANDED line on an expanding lane, F16 has "
            "only the '-' line)", (split["dtypeVerdicts"]["F32"], split["dtypeVerdicts"]["F16"]),
            (cj.NATIVE, cj.NATIVE))
    c.check("join: r_split on the expanding lane: F32 reads HALVES (supplied), F16 reads SELECT (supplied)",
            sorted(set(b["primitive"] for b in split["blockedBy"])), ["TENSOR:HALVES", "TENSOR:SELECT"])
    json.dumps(rows)
    c.check("join: the JSON has no tuple keys", True, True)


def case_columns(c):
    rows = rows_of()
    a = rows["r_noexpr"]["lanes"]["laneA"]
    c.check("columns: a group with no ROWEXPR / ROWMONOID line is COLUMNS_UNDECLARED, never IMPLEMENTED",
            (a["verdict"], "qualifiers" in a), (cj.COLUMNS_UNDECLARED, False))
    c.check("columns: a ROWEXPR line with no ROWMONOID line is still COLUMNS_UNDECLARED",
            rows["r_nomonoid"]["lanes"]["laneA"]["verdict"], cj.COLUMNS_UNDECLARED)
    c.check("columns: tokens that do not fit are NATIVE even when the columns are undeclared",
            rows["r_noexpr_native"]["lanes"]["laneA"]["verdict"], cj.NATIVE)
    c.check("columns: IMPLEMENTED needs both lines", rows["r_impl"]["lanes"]["laneA"]["verdict"], cj.IMPLEMENTED)
    c.check("columns: KIND_NOT_DECLARED is only an UNDECLARED answer",
            sorted(r for r, e in rows.items() if e["lanes"]["laneA"]["verdict"] == cj.KIND_NOT_DECLARED),
            ["r_kind", "r_kind_over_monoid", "r_staged"])
    c.check("columns: the summary counts U separately", cj.summarize(rows, {"laneA": models()["laneA"]}, None)[
        "lanes"]["laneA"][cj.COLUMNS_UNDECLARED], 5)
    undeclared = ("r_noexpr", "r_nomonoid", "r_notemplate", "r_monoid_undeclared", "r_template_undeclared")
    c.check("columns: every U cell names which columns are missing (exprTemplate / monoid / expr)",
            [(rows[r]["lanes"]["laneA"]["verdict"], rows[r]["lanes"]["laneA"]["missingColumns"]) for r in undeclared],
            [(cj.COLUMNS_UNDECLARED, ["expr", "exprTemplate", "monoid"]), (cj.COLUMNS_UNDECLARED, ["monoid"]),
             (cj.COLUMNS_UNDECLARED, ["exprTemplate"]), (cj.COLUMNS_UNDECLARED, ["monoid"]),
             (cj.COLUMNS_UNDECLARED, ["exprTemplate"])])
    c.check("columns: ROWEXPR and ROWMONOID fitting is not enough without ROWEXPR_TEMPLATE",
            (rows["r_notemplate"]["lanes"]["laneA"]["verdict"], rows["r_notemplate"]["lanes"]["laneA"]["groups"][0][
                "answers"]), (cj.COLUMNS_UNDECLARED, ["READ"]))
    c.check("columns: an implemented row misses nothing", rows["r_impl"]["lanes"]["laneA"]["missingColumns"], [])
    c.check("columns: the group record carries the missing columns", rows["r_nomonoid"]["lanes"]["laneA"]["groups"][0][
        "missingColumns"], ["monoid"])
    c.check("columns: a ROWEXPR_TEMPLATE op the lane only supplies blocks the cell (EXP)",
            (rows["r_template_supplied"]["lanes"]["laneA"]["verdict"],
             [b["primitive"] for b in rows["r_template_supplied"]["lanes"]["laneA"]["blockedBy"]]),
            (cj.NATIVE, ["EXPR:EXP"]))
    c.check("columns: a ROWEXPR_TEMPLATE op the lane translates fits", rows["r_template_ok"]["lanes"]["laneA"][
        "verdict"], cj.IMPLEMENTED)
    c.check("columns: the backend verdict carries the missing columns of its lane",
            cj.combine_backend({"verdict": cj.COLUMNS_UNDECLARED, "conditions": [], "missingColumns": ["monoid"]},
                               {"verdict": cj.NATIVE, "conditions": []})["missingColumns"], ["monoid"])
    laneA = {"laneA": models()["laneA"]}
    text = cj.render_matrix({"cpu": cj.run_join(parse_ok(), laneA, {})})
    c.check("columns: the matrix says why a cell is U",
            "- lane `laneA`: missing exprTemplate: 2 rows (r_notemplate, r_template_undeclared)" in text and
            "- lane `laneA`: missing monoid: 2 rows (r_monoid_undeclared, r_nomonoid)" in text, True)
    c.check("columns: the matrix legend names the three columns",
            all(w in text for w in ("`exprTemplate`", "`monoid`", "`expr`")), True)


def case_monoid(c):
    rows = rows_of()
    a = lambda r: rows[r]["lanes"]["laneA"]
    c.check("monoid: SUM@F32 TRANSLATED implements", (a("r_monoid_sum")["verdict"], a("r_monoid_sum")["missingColumns"]),
            (cj.IMPLEMENTED, []))
    c.check("monoid: PROD@F32 is SUPPLIED, which does not count",
            (a("r_monoid_supplied")["verdict"], [(b["primitive"], b["cause"]) for b in a("r_monoid_supplied")[
                "blockedBy"]]), (cj.NATIVE, [("MONOID:PROD@F32", "SUPPLIED:MONOID")]))
    c.check("monoid: every pair of the answer is matched (SUM fits, PROD does not)",
            [b["primitive"] for b in a("r_monoid_two")["blockedBy"]], ["MONOID:PROD@F32"])
    c.check("monoid: the accumulator is the DataType exactly; a pair the lane has no verdict for is blocked",
            [(b["primitive"], b["cause"]) for b in a("r_monoid_unknown_acc")["blockedBy"]],
            [("MONOID:SUM@FLOAT32", "ACCUMULATOR_NOT_IN_UNIVERSE")])
    c.check("monoid: a CONDITIONAL pair is a named condition", (a("r_monoid_fold")["verdict"], a("r_monoid_fold")[
        "conditions"]), (cj.CONDITIONAL, ["FOLD_ELEMENT_COUNT"]))
    c.check("monoid: UNDECLARED is the missing monoid column", (a("r_monoid_undeclared")["verdict"],
                                                                a("r_monoid_undeclared")["missingColumns"]),
            (cj.COLUMNS_UNDECLARED, ["monoid"]))
    c.check("monoid: DECLINED:DISPATCH is NATIVE", (a("r_monoid_declined")["verdict"], [
        b["cause"] for b in a("r_monoid_declined")["blockedBy"]]), (cj.NATIVE, ["DECLINED:DISPATCH"]))
    c.check("monoid: a declined ROWTOKENS answer wins over ROWMONOID",
            (a("r_declined_over_monoid")["verdict"], [b["cause"] for b in a("r_declined_over_monoid")["blockedBy"]]),
            (cj.NATIVE, ["DECLINED:PRESENTATION"]))
    c.check("monoid: an undeclared ROWTOKENS answer wins over ROWMONOID", a("r_kind_over_monoid")["verdict"],
            cj.KIND_NOT_DECLARED)
    c.check("monoid: no ROWMONOID line for the row is the missing monoid column",
            a("r_nomonoid")["missingColumns"], ["monoid"])
    c.check("monoid: a label accumulator reads as its DataType", (
        cj.monoid_pair_prim({"verdicts": {"SUM": {"FLOAT32": {"verdict": "TRANSLATED"}}}}, "SUM", "F32").fn({})[0],
        cj.monoid_pair_prim({"verdicts": {"SUM": {"FLOAT32": {"verdict": "COMPOSED"}}}}, "SUM", "FLOAT32").fn({})[0],
        cj.monoid_pair_prim({"verdicts": {"SUM": {"FLOAT32": {"verdict": "SUPPLIED:MONOID"}}}}, "SUM", "F32").fn({})[
            0], cj.monoid_pair_prim({"verdicts": {}}, "SUM", "F32").fn({})[1]),
            (cj.IMPL, cj.IMPL, cj.NOT, "MONOID_NOT_DECLARED"))
    # the class of r_cut cuts across its two ROWFACT groups and has its own universe (LANE_CHUNKED_FOLD)
    supplied_sum = {"SUM": {"F32": {"verdict": "SUPPLIED:MONOID"}}}
    got = []
    for chunked in (True, False, None):
        m = cj.build_lane_model("L", lane("emit", "emit", monoids=supplied_sum), False, None,
                                caps_raw(chunked=chunked), "cpu")
        rec = cj.join_rows(parse_ok(), {"L": m})["r_cut"]["lanes"]["L"]
        got.append((rec["dtypeVerdicts"]["F32"], rec["conditions"]))
    c.check("monoid: the lane set of ROWMONOID is looked up in ROWMONOID's own universe (chunked fold: no monoid "
            "asked; not chunked: SUM@F32 asked and supplied; undecided: a named condition)", got,
            [(cj.IMPLEMENTED, []), (cj.NATIVE, []), (cj.CONDITIONAL, ["LANE_CAPABILITY:LANE_CHUNKED_FOLD"])])
    prec = [cj.IMPLEMENTED, cj.DELEGATED, cj.CONDITIONAL, cj.COLUMNS_UNDECLARED, cj.KIND_NOT_DECLARED,
            cj.FACTS_MISSING, cj.NATIVE]
    c.check("columns: the verdict precedence", sorted(prec, key=lambda v: -cj.VERDICT_RANK[v]), prec)
    got = []
    for lv, dv in ((cj.COLUMNS_UNDECLARED, cj.DELEGATED), (cj.CONDITIONAL, cj.NATIVE), (cj.COLUMNS_UNDECLARED,
                                                                                       cj.CONDITIONAL),
                   (cj.KIND_NOT_DECLARED, cj.NATIVE), (cj.FACTS_MISSING, cj.NATIVE), (cj.IMPLEMENTED, cj.DELEGATED),
                   (cj.NATIVE, cj.NATIVE), (cj.KIND_NOT_DECLARED, cj.COLUMNS_UNDECLARED)):
        got.append(cj.combine_backend({"verdict": lv, "conditions": []}, {"verdict": dv, "conditions": []})["verdict"])
    c.check("columns: combine_backend follows the precedence", got, [
        cj.DELEGATED, cj.CONDITIONAL, cj.CONDITIONAL, cj.KIND_NOT_DECLARED, cj.FACTS_MISSING, cj.IMPLEMENTED,
        cj.NATIVE, cj.COLUMNS_UNDECLARED])
    c.check("columns: the matrix letter", cj.VERDICT_LETTER[cj.COLUMNS_UNDECLARED], "U")


def case_contract(c):
    rows = rows_of()
    laneA = rows["r_contract"]["lanes"]["laneA"]
    c.check("contract EMIT lane: the per-call condition is named with both answers",
            (laneA["verdict"], laneA["conditions"], sorted(x["verdict"] for x in laneA["groups"][0]["cases"])),
            (cj.CONDITIONAL, ["CONTRACT_EXPANDED_FOR_CALL"], [cj.IMPLEMENTED, cj.NATIVE]))
    c.check("contract PER_CALL on an EXPAND lane is evaluated both ways like any PER_CALL condition",
            (rows["r_contract"]["lanes"]["laneB"]["verdict"], rows["r_contract"]["lanes"]["laneB"]["conditions"]),
            (cj.CONDITIONAL, ["CONTRACT_EXPANDED_FOR_CALL"]))
    c.check("contract REJECT lane: every case is blocked by the rejected CONTRACT token",
            sorted(set(b["cause"] for b in rows["r_contract"]["lanes"]["laneC"]["blockedBy"])),
            ["REJECTED", "SUPPLIED"])
    c.check("contract SUPPLY lane", rows["r_contract"]["lanes"]["laneD"]["verdict"], cj.NATIVE)
    c.check("a PER_CALL condition is the named condition PER_CALL:<NAME>; CONTRACT_EXPANDED_FOR_CALL keeps its own "
            "name in the closed list", (cj.named_condition("PER_CALL:CONTRACT_EXPANDED_FOR_CALL"),
                                         cj.named_condition("PER_CALL:LANE_WHOLE_SPACE_COORDINATES_FOR_CALL"),
                                         cj.condition_text("PER_CALL:LANE_WHOLE_SPACE_COORDINATES_FOR_CALL"),
                                         cj.condition_text("PER_CALL:CONTRACT_EXPANDED_FOR_CALL")),
            ("CONTRACT_EXPANDED_FOR_CALL", "PER_CALL", "PER_CALL:LANE_WHOLE_SPACE_COORDINATES_FOR_CALL",
             "CONTRACT_EXPANDED_FOR_CALL"))


def case_capabilities(c):
    base = lane("emit", "emit")
    on = cj.build_lane_model("L", base, False, None, caps_raw(bridge=True), "cpu")
    off = cj.build_lane_model("L", base, False, None, caps_raw(bridge=False), "cpu")
    und = cj.build_lane_model("L", base, False, None, caps_raw(bridge=None), "cpu")
    text = "\n".join(header() + ["ROWFACT r F32 MAP -", "ROWREGION r F32 NONE:x", "ROWTOKENS r F32 POSITION - "
                                 "DECLINED:LANE_PREREQUISITE", "ROWTOKENS r F32 POSITION LANE_INDEX_BRIDGE READ",
                                 "ROWTOKENS r F32 WHOLE - DECLINED:LANE_PREREQUISITE",
                                 "ROWTOKENS r F32 WHOLE LANE_INDEX_BRIDGE READ"] + cols("r", "F32")) + "\n"
    rf = cj.parse_row_facts(text)
    got = []
    for m in (on, off, und):
        rec = cj.join_rows(rf, {"L": m})["r"]["lanes"]["L"]
        got.append((rec["verdict"], rec["conditions"]))
    c.check("capability: a decided lane condition picks the lane set; an undecided one is a named condition with "
            "both answers", got, [(cj.IMPLEMENTED, []), (cj.NATIVE, []),
                                  (cj.CONDITIONAL, ["LANE_CAPABILITY:LANE_INDEX_BRIDGE"])])
    c.check("capability: a decline caused by a missing lane condition is the answer of that lane set",
            cj.join_rows(rf, {"L": off})["r"]["lanes"]["L"]["blockedBy"][0]["cause"], "DECLINED:LANE_PREREQUISITE")
    frf = parse_ok()
    for fold, want in (("HOST_CHUNKS", ["LANE_FOLD_ORDER_HOST_CHUNKS"]), ("DEVICE_BLOCK", ["LANE_FOLD_ORDER_DEVICE_BLOCK"]),
                       (None, ["LANE_FOLD_ORDER_DEVICE_BLOCK", "LANE_FOLD_ORDER_HOST_CHUNKS"])):
        fm = cj.build_lane_model("L", base, False, None, caps_raw(fold=fold), "cpu")
        outs = cj.eval_dtype(fm, frf.rows["r_fold"], "F32").outcomes.values()
        c.check("group: FOLD_ORDER with fold order %s: exactly one member holds in every case, never both and never "
                "neither" % fold, sorted(set(o["laneSet"] for o in outs)), want)
    und_fold = cj.build_lane_model("L", base, False, None, caps_raw(fold=None), "cpu")
    rec = cj.join_rows(frf, {"L": und_fold})["r_fold"]["lanes"]["L"]
    c.check("group: the undecided members share one named condition", (rec["verdict"], rec["conditions"]),
            (cj.CONDITIONAL, ["LANE_CAPABILITY:LANE_FOLD_ORDER_HOST_CHUNKS"]))
    # h-join-tooling T2: the artifact's own order is what nativeArtifactFoldOrder() takes in each chip's native artifact
    # (coverage_source.read_artifact_fold), carried in the capability record; this check once pinned the guess
    # `cuda:DEVICE_BLOCK other:HOST_CHUNKS` for a record that carried no read at all
    art_caps = caps_raw(fold="ARTIFACT")
    art_caps["capabilities"]["foldOrder"]["artifact"] = {
        "guard": "defined(SD_CUDA)", "ifValue": "DEVICE_BLOCK", "elseValue": "HOST_CHUNKS",
        "where": "fixture.cpp:12, fixture.cpp:14", "chips": {"cpu": "HOST_CHUNKS", "cuda": "DEVICE_BLOCK"}, "undecided": {}}
    c.check("group: the artifact fold order follows the chip",
            [sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                "L", base, False, None, art_caps, chip), frf.rows["r_fold"], "F32").outcomes.values()))
             for chip in ("cpu", "cuda")], [["LANE_FOLD_ORDER_HOST_CHUNKS"], ["LANE_FOLD_ORDER_DEVICE_BLOCK"]])
    c.check("group: an artifact fold order the reader has no read of is UNDECIDABLE on every chip, never the old cuda-or-other guess",
            [sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                "L", base, False, None, caps_raw(fold="ARTIFACT"), chip), frf.rows["r_fold"], "F32").outcomes.values()))
             for chip in ("cpu", "cuda")],
            [["LANE_FOLD_ORDER_DEVICE_BLOCK", "LANE_FOLD_ORDER_HOST_CHUNKS"]] * 2)
    one = cj.parse_row_facts("\n".join(header() + ["ROWFACT r_one F32 MAP -"] + tokens("r_one", "F32", [
        ("-", "READ"), ("LANE_FOLD_ORDER_HOST_CHUNKS", "READ,WRITE")]) + cols("r_one", "F32")) + "\n")
    c.check("group: a universe that names one member still decides the exactly-one (the other member holding is "
            "the '-' line)", [sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                "L", base, False, None, caps_raw(fold=fold), "cpu"), one.rows["r_one"], "F32").outcomes.values()))
                              for fold in ("DEVICE_BLOCK", "HOST_CHUNKS", None)],
            [["-"], ["LANE_FOLD_ORDER_HOST_CHUNKS"], ["-", "LANE_FOLD_ORDER_HOST_CHUNKS"]])
    c.check("capability: an undecided capability is UNDECIDABLE, never ABSENT",
            cj.own_capability_fact(caps_raw(output_read=None), cj.LANE_OUTPUT_READ)["verdict"], "UNDECIDABLE")
    c.check("capability: the fallback readers know the names they read and no others",
            (cj.own_capability_fact(caps_raw(), cj.LANE_INDEX_BRIDGE)["verdict"],
             cj.own_capability_fact(caps_raw(), "LANE_FICTIONAL_FACT")), ("HOLDS", None))
    fct = on.facts(parse_ok().vocab)["conditions"]
    c.check("capability: the lane facts of the JSON carry verdict, file:line and who answered",
            (fct[cj.LANE_INDEX_BRIDGE]["verdict"], fct[cj.LANE_INDEX_BRIDGE]["where"],
             fct[cj.LANE_INDEX_BRIDGE]["answeredBy"], fct[cj.LANE_INDEX_BRIDGE]["resolved"]),
            ("HOLDS", ["fixture.cpp:5"], "coverage_join", "HOLDS"))
    c.check("capability: an undecided fact reports UNDECIDABLE and resolves to a named condition",
            (und.facts(parse_ok().vocab)["conditions"][cj.LANE_INDEX_BRIDGE]["verdict"],
             und.facts(parse_ok().vocab)["conditions"][cj.LANE_INDEX_BRIDGE]["resolved"]), ("UNDECIDABLE", "NAMED"))
    c.check("capability: a PER_CALL vocabulary entry is never read from a fact",
            fct["CONTRACT_EXPANDED_FOR_CALL"]["verdict"], "PER_CALL")


def src_facts(presentation="POSITION", facts=None, admission="FixtureMetadataLane", emitting="FixtureLane"):
    """A coverage_source.read_lane_admission record of one engine (the shape c658a921's worker adds)."""
    return {"engine": "L", "admission_type": admission, "emitting_type": emitting, "presentation": presentation,
            "facts": facts or {}}


def sfact(verdict, detail="", source="fixture.cpp:7", emitting=None):
    out = {"verdict": verdict, "detail": detail, "source": source}
    if emitting is not None:
        out["emitting_verdict"] = emitting
    return out


def case_lane_facts(c):
    base = lane("emit", "emit")
    vocab = parse_ok().vocab
    rf = parse_ok()
    own = caps_raw(bridge=True, fold="HOST_CHUNKS")
    # coverage_source wins; the fallback readers answer only what it leaves silent
    s = cj.build_lane_model("L", base, False, None, own, "cpu", src_facts(facts={
        cj.LANE_INDEX_BRIDGE: sfact("ABSENT", "no bridge", emitting="HOLDS")}))
    f = s.facts(vocab)["conditions"]
    c.check("lane facts: the source's fact wins over the reader's", (f[cj.LANE_INDEX_BRIDGE]["verdict"],
                                                                     f[cj.LANE_INDEX_BRIDGE]["answeredBy"]),
            ("ABSENT", "coverage_source"))
    c.check("lane facts: the emitting verdict is shown when present", f[cj.LANE_INDEX_BRIDGE]["emittingVerdict"], "HOLDS")
    c.check("lane facts: a fact the source is silent on is answered by the reader and says so",
            (f[cj.LANE_INPUT_WRITE]["verdict"], f[cj.LANE_INPUT_WRITE]["answeredBy"]), ("HOLDS", "coverage_join"))
    c.check("lane facts: a name no source and no reader knows is UNDECIDABLE (a named condition)",
            (s.fact("LANE_FICTIONAL_FACT")["verdict"], s.fact("LANE_FICTIONAL_FACT")["answeredBy"]),
            ("UNDECIDABLE", "coverage_join"))
    c.check("lane facts: the join uses the source's value", cj.join_rows(parse_ok(), {"L": s})["r_prereq"]["lanes"][
        "L"]["verdict"], cj.NATIVE)
    c.check("lane facts: admission and emitting types come from the source", (s.admission_type(), s.emitting_type()),
            ("FixtureMetadataLane", "FixtureLane"))
    c.check("lane facts: without a source record the reader's type is the admission type",
            (cj.build_lane_model("L", base, False, None, own, "cpu").admission_type(),
             cj.build_lane_model("L", base, False, None, own, "cpu").facts(vocab)["laneFactsSource"]),
            ("FixtureLane", "coverage_join"))
    c.check("lane facts: the source's presentation wins", (cj.build_lane_model("L", base, False, None, own, "cpu",
                                                                              src_facts("WHOLE")).presentation,
                                                          cj.build_lane_model("L", base, True, None, own, "cpu",
                                                                              src_facts("POSITION")).presentation,
                                                          cj.build_lane_model("L", base, True, None, own, "cpu",
                                                                              src_facts("POSITION")).facts(vocab)[
                                                              "presentationSource"]),
            ("WHOLE", "POSITION", "coverage_source"))
    c.check("lane facts: an unknown presentation is an error", raises(lambda: cj.build_lane_model(
        "L", base, False, None, own, "cpu", src_facts("BOTH")), cj.JoinError) is not None, True)
    c.check("lane facts: an unknown verdict is an error", raises(lambda: cj.build_lane_model(
        "L", base, False, None, own, "cpu", src_facts(facts={cj.LANE_INDEX_BRIDGE: sfact("MAYBE")})).fact(
        cj.LANE_INDEX_BRIDGE), cj.JoinError) is not None, True)
    cond = cj.build_lane_model("L", base, False, None, own, "cpu", src_facts(facts={
        cj.LANE_INDEX_BRIDGE: sfact(cj.cs.CONDITIONAL, "mapped only when guard()")})).fact(cj.LANE_INDEX_BRIDGE)
    c.check("lane facts: the source's CONDITIONAL (a guard it evaluates both ways) is a named UNDECIDABLE fact, detail kept",
            (cond["verdict"], cond["answeredBy"], cond["detail"]),
            ("UNDECIDABLE", "coverage_source", "mapped only when guard()"))
    named = []
    for v in ("PER_CALL", "UNDECIDABLE"):
        m = cj.build_lane_model("L", base, False, None, own, "cpu", src_facts(facts={
            cj.LANE_INDEX_BRIDGE: sfact(v)}))
        rec = cj.join_rows(parse_ok(), {"L": m})["r_prereq"]["lanes"]["L"]
        named.append((rec["verdict"], rec["conditions"]))
    c.check("lane facts: a TYPE fact that is PER_CALL or UNDECIDABLE is a named condition evaluated both ways", named,
            [(cj.CONDITIONAL, ["LANE_CAPABILITY:LANE_INDEX_BRIDGE"])] * 2)
    pa = {cj.LANE_FOLD_ORDER_HOST_CHUNKS: sfact("PER_ARTIFACT", "cuda:DEVICE_BLOCK other:HOST_CHUNKS"),
          cj.LANE_FOLD_ORDER_DEVICE_BLOCK: sfact("PER_ARTIFACT", "cuda:DEVICE_BLOCK other:HOST_CHUNKS")}
    c.check("lane facts: PER_ARTIFACT is resolved by the facts file's chip",
            [sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                "L", base, False, None, own, chip, src_facts(facts=pa)), rf.rows["r_fold"], "F32").outcomes.values()))
             for chip in ("cpu", "cuda", "vulkan")],
            [["LANE_FOLD_ORDER_HOST_CHUNKS"], ["LANE_FOLD_ORDER_DEVICE_BLOCK"], ["LANE_FOLD_ORDER_HOST_CHUNKS"]])
    half = {cj.LANE_FOLD_ORDER_HOST_CHUNKS: sfact("ABSENT"), cj.LANE_FOLD_ORDER_DEVICE_BLOCK: sfact("UNDECIDABLE")}
    c.check("lane facts: a group member's ABSENT decides the exactly-one for the other",
            sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                "L", base, False, None, caps_raw(fold=None), "cpu", src_facts(facts=half)), rf.rows["r_fold"],
                "F32").outcomes.values())), ["LANE_FOLD_ORDER_DEVICE_BLOCK"])
    both_und = {cj.LANE_FOLD_ORDER_HOST_CHUNKS: sfact("UNDECIDABLE"), cj.LANE_FOLD_ORDER_DEVICE_BLOCK: sfact("PER_CALL")}
    outs = cj.eval_dtype(cj.build_lane_model("L", base, False, None, own, "cpu", src_facts(facts=both_und)),
                         rf.rows["r_fold"], "F32")
    c.check("lane facts: undecided group members give two cases, one member each",
            (len(outs.outcomes), sorted(set(o["laneSet"] for o in outs.outcomes.values()))),
            (2, ["LANE_FOLD_ORDER_DEVICE_BLOCK", "LANE_FOLD_ORDER_HOST_CHUNKS"]))
    got = {}
    saved = getattr(cj.cs, "read_all_lane_admission", None)
    try:
        cj.cs.read_all_lane_admission = lambda repo: {"L": src_facts()}
        got["live"] = cj.source_lane_facts("/nonexistent")
        cj.cs.read_all_lane_admission = lambda repo: (_ for _ in ()).throw(cj.cs.LocatorError("fixture failure"))
        got["error"] = cj.source_lane_facts("/nonexistent")
        del cj.cs.read_all_lane_admission
        got["absent"] = cj.source_lane_facts("/nonexistent")
    finally:
        if saved is not None:
            cj.cs.read_all_lane_admission = saved
    got["payload"] = cj.source_lane_facts("/nonexistent", {"laneFacts": {"L": src_facts()}})
    c.check("lane facts: coverage_source.read_all_lane_admission is consumed when exposed",
            (sorted(got["live"][0]), got["live"][1]), (["L"], "coverage_source"))
    c.check("lane facts: a failing source falls back to the readers and says why", (got["error"][0], got["error"][1]),
            ({}, "error: fixture failure"))
    c.check("lane facts: coverage_source without the function is reported", (got["absent"][0], got["absent"][1][:7]),
            ({}, "absent:"))
    c.check("lane facts: a payload carries the lane facts too", (sorted(got["payload"][0]), got["payload"][1]),
            (["L"], "payload"))
    c.check("lane facts: the facts of the JSON list the vocabulary with its types and groups",
            [(v["name"], v["type"], v["group"]) for v in cj.run_join(rf, {"L": s}, {})["laneVocabulary"]][:2],
            [("REDUCE_EXPANDED", "TYPE", None), ("CONTRACT_EXPANDED_FOR_CALL", "PER_CALL", None)])


ALT_VOCAB = (("LANE_DATA_DEPENDENT_EXTENTS", "TYPE", "-"), ("LANE_WHOLE_SPACE_COORDINATES_FOR_CALL", "PER_CALL", "-"),
             ("COMPACTION_SELECT_BY_OPERANDS_FOR_CALL", "PER_CALL", "COMPACTION_SELECT"),
             ("COMPACTION_SELECT_BY_POSITION_FOR_CALL", "PER_CALL", "COMPACTION_SELECT"))


def case_alt_vocab(c):
    """A vocabulary that names none of the v2 conditions: nothing in the join is keyed on a hardcoded name."""
    import itertools
    names = [v[0] for v in ALT_VOCAB]
    lines = header(vocab=ALT_VOCAB) + ["ROWFACT r_cmp F32 MAP -"]
    expected = set()
    for dde, wsc, cmp_member in itertools.product((None, names[0]), (None, names[1]), names[2:]):
        members = [m for m in (dde, wsc, cmp_member) if m]
        lane_set = "&".join(sorted(members, key=names.index)) or "-"
        expected.add(lane_set)
        lines += tokens("r_cmp", "F32", [(lane_set, "READ,SELECT" if cmp_member == names[3] else "READ")],
                        presentations=("POSITION", "WHOLE"))
    lines += cols("r_cmp", "F32")
    rf = cj.parse_row_facts("\n".join(lines) + "\n")
    c.check("alt vocabulary: the parsed vocabulary is the file's own",
            ([(n, rf.vocab.mode[n], rf.vocab.group[n]) for n in rf.vocab.names]), [
                (v[0], v[1], None if v[2] == "-" else v[2]) for v in ALT_VOCAB])
    mdl = cj.build_lane_model("L", lane("emit", "emit"), False, None, caps_raw(), "cpu")
    out = cj.eval_dtype(mdl, rf.rows["r_cmp"], "F32")
    sets = set(o["laneSet"] for o in out.outcomes.values())
    c.check("alt vocabulary: every case holds exactly one COMPACTION_SELECT member, the others vary freely",
            (sets == expected, all(sum(m in s for m in names[2:]) == 1 for s in sets)), (True, True))
    j = cj.join_rows(rf, {"L": mdl})["r_cmp"]["lanes"]["L"]
    c.check("alt vocabulary: the by-position member selects, so the row is conditional on the per-call choice",
            (j["verdict"], j["conditions"]), (cj.CONDITIONAL, ["PER_CALL:COMPACTION_SELECT_BY_OPERANDS_FOR_CALL"]))
    c.check("alt vocabulary: no case fails for a missing ROWTOKENS line (neither/both are never evaluated)",
            [b for g in j["groups"] for case in g["cases"] for b in case.get("blockedBy", [])
             if "no ROWTOKENS line" in b.get("cause", "")], [])


def case_span_and_platform(c):
    rows = rows_of(delegated=True)
    e = rows["r_span"]["lanes"]["laneE"]
    c.check("span: an expanded BELOW needs the span check, a per-call condition", (e["verdict"], e["conditions"]),
            (cj.CONDITIONAL, [cj.SPAN_ATOM]))
    c.check("span: an emitted BELOW does not", rows["r_span"]["lanes"]["laneA"]["verdict"], cj.IMPLEMENTED)
    failing = [x["blockedBy"] for x in e["groups"][0]["cases"] if x["verdict"] != cj.IMPLEMENTED]
    c.check("span: the failing case names the token", [b[0]["cause"] for b in failing], [cj.SPAN_ATOM])
    c.check("span: only the expanded BELOW is blocked; the expanded READ beside it builds no position (no IOTA) and has "
            "no span rule", sorted(b["primitive"] for bs in failing for b in bs), ["TENSOR:BELOW"])

    # The lane's declared integer index region decides the span: INT64 holds every span a dispatch can state.
    def span_lane(region_int64):
        facts = {} if region_int64 is None else {cj.INDEX_REGION_INT64: sfact(region_int64, "fixture traits")}
        return cj.build_lane_model("laneE", lane("emit", "emit", read="COMPOSED", below="COMPOSED"), False, [],
                                   caps_raw(), "cpu", src_facts(facts=facts))

    def span_cell(region_int64):
        joined = cj.join_rows(parse_ok(), dict(models(), laneE=span_lane(region_int64)), delegation())
        cell = joined["r_span"]["lanes"]["laneE"]
        return cell["verdict"], cell["conditions"]

    c.check("span: a lane that binds the INT64 index region decides the span (no per-call condition)",
            span_cell("HOLDS"), (cj.IMPLEMENTED, []))
    c.check("span: a lane whose INT64 index region is ABSENT keeps the per-call span condition",
            span_cell("ABSENT"), (cj.CONDITIONAL, [cj.SPAN_ATOM]))
    c.check("span: an undecided INT64 index region keeps the per-call span condition (never an overclaim)",
            span_cell("UNDECIDABLE"), (cj.CONDITIONAL, [cj.SPAN_ATOM]))
    c.check("span: a lane that declares no index region keeps the per-call span condition",
            span_cell(None), (cj.CONDITIONAL, [cj.SPAN_ATOM]))
    w = rows["r_window_gemm"]["lanes"]["laneA"]
    c.check("platform helper: a WINDOW row whose region an eager backend maps is conditional on its helper; the "
            "guarded backend adds its BUILD condition",
            (w["verdict"], w["conditions"]),
            (cj.CONDITIONAL, ["BUILD:defined(HAVE_C)", "PLATFORM_HELPER:vendorA,vendorC"]))
    c.check("platform helper: the per-dtype record says which backends", rows["r_window_gemm"]["platformHelper"],
            {"F32": ["vendorA", "vendorC"]})
    c.check("platform helper: a WINDOW row with no region no backend maps has no helper",
            (rows["r_window"]["lanes"]["laneA"]["verdict"], rows["r_window"]["platformHelper"]),
            (cj.IMPLEMENTED, {}))
    c.check("platform helper: a non-projected ATTENTION row whose parts an eager backend maps has one",
            (rows["r_attn_staged"]["lanes"]["laneA"]["verdict"], rows["r_attn_staged"]["lanes"]["laneA"]["conditions"]),
            (cj.CONDITIONAL, ["BUILD:defined(HAVE_C)", "PLATFORM_HELPER:vendorA,vendorC"]))
    c.check("platform helper: a non-projected ATTENTION row with no part mapped has none",
            (rows["r_attn"]["lanes"]["laneA"]["verdict"], rows["r_attn"]["platformHelper"]), (cj.IMPLEMENTED, {}))
    c.check("platform helper: a projected ATTENTION row never reaches the decline",
            (rows["r_attn_proj"]["lanes"]["laneA"]["verdict"], rows["r_attn_proj"]["platformHelper"]),
            (cj.IMPLEMENTED, {}))
    c.check("platform helper: other kinds are untouched even when an eager backend maps them",
            (rows["d_gemm"]["lanes"]["laneA"]["verdict"], rows["d_gemm"]["platformHelper"]), (cj.IMPLEMENTED, {}))
    no_helper = rows_of()["r_window_gemm"]
    c.check("platform helper: without a delegation input no row has a helper",
            (no_helper["lanes"]["laneA"]["verdict"], no_helper["platformHelper"]), (cj.IMPLEMENTED, {}))
    only_graph = dict(delegation())
    only_graph["backends"] = dict((k, v) for k, v in delegation()["backends"].items() if v["family"] != "eager")
    c.check("platform helper: graph-family backends are not platform helpers",
            cj.join_rows(parse_ok(), models(), only_graph)["r_window_gemm"]["platformHelper"], {})
    c.check("platform helper: the eager backends", cj.eager_backends(delegation()), ["vendorA", "vendorC"])
    summary = cj.platform_summary(rows, parse_ok(), cj.eager_backends(delegation()))
    c.check("platform helper: the summary counts rows per eager backend and lists the rows with none",
            (summary["rowsWithHelperPerBackend"], summary["rowsWithHelper"], summary["rowsReachingWithoutHelper"]),
            ({"vendorA": 2, "vendorC": 2}, 2, ["r_attn", "r_window"]))
    c.check("platform helper: no PLATFORM_IMPL scan remains", (hasattr(cj, "read_platform"), hasattr(cj, "platform_files"),
                                                              hasattr(cj, "platform_engines")), (False, False, False))
    with tempfile.TemporaryDirectory() as repo:
        os.makedirs(os.path.join(repo, "libnd4j", "include", "execution"))
        os.makedirs(os.path.join(repo, cj.DELEGATION_REGISTRATION_DIR, "x"))
        with open(os.path.join(repo, cj.ENGINE_ENUM_FILE), "w") as f:
            f.write("enum Engine {\n  ENGINE_CPU = 0,\n  ENGINE_CUDA = 1,\n  ENGINE_ONEDNN = 12, // oneDNN\n"
                    "  ENGINE_ARM = 13,\n  ENGINE_MLIR = 14,\n  ENGINE_ANY = 99\n};\n")
        with open(os.path.join(repo, cj.DELEGATION_REGISTRATION_DIR, "x", "ops.cpp"), "w") as f:
            f.write("// registerDelegationBackendProvider(\"Commented\", samediff::Engine::ENGINE_CPU, &a, &b);\n"
                    "const bool r1 = kernelspec::registerDelegationBackendProvider(\"oneDNN\", "
                    "samediff::Engine::ENGINE_ONEDNN, &d, &o);\n"
                    "const bool r2 = kernelspec::registerDelegationBackendProvider(\"cuDNN\", "
                    "samediff::Engine::ENGINE_CUDA, &d, &o);\n"
                    "const bool r3 = kernelspec::registerDelegationBackendProvider(\"cuSOLVER\", "
                    "samediff::Engine::ENGINE_CUDA, &d, &o);\n"
                    "void f() { registerDelegationBackend(ENGINE_ARM, dev, ops); }\n")
        with open(os.path.join(repo, cj.DELEGATION_REGISTRATION_DIR, "x", "other.cpp"), "w") as f:
            f.write("int unrelated;\n")
        emap = cj.read_engine_map(repo)
        c.check("engine map: the enum and the registration calls, comments ignored",
                (emap["enum"]["ENGINE_ONEDNN"], sorted(((r["backend"] or ""), r["engine"])
                                                       for r in emap["registrations"]), emap["files"]),
                (12, [("", "ENGINE_ARM"), ("cuDNN", "ENGINE_CUDA"), ("cuSOLVER", "ENGINE_CUDA"),
                      ("oneDNN", "ENGINE_ONEDNN")],
                 [cj.ENGINE_ENUM_FILE, cj.DELEGATION_REGISTRATION_DIR + "/x/ops.cpp"]))
        c.check("engine map: a census `engine N` names its enumerator and delegation backends",
                (cj.engine_backends(emap, 12), cj.engine_backends(emap, 1), cj.engine_backends(emap, 14),
                 cj.engine_backends(emap, 77)),
                (("ENGINE_ONEDNN", ["onednn"]), ("ENGINE_CUDA", ["cudnn", "cusolver"]), ("ENGINE_MLIR", []),
                 (None, [])))


def case_no_program(c):
    rows = rows_of(expected={"r_impl": ["F16", "F32", "I32"], "r_kind": ["F32"]})
    e = rows["r_impl"]
    c.check("no program: a descriptor dtype with no ROWFACT is NATIVE on every lane",
            (e["noProgramDtypes"], e["lanes"]["laneA"]["dtypeVerdicts"]["I32"], e["lanes"]["laneB"]["dtypeVerdicts"][
                "I32"], e["lanes"]["laneA"]["verdict"]), (["I32"], cj.NATIVE, cj.NATIVE, cj.IMPLEMENTED))
    c.check("no program: and on every backend",
            rows_of(delegated=True, expected={"d_gemm": ["F32", "I32"]})["d_gemm"]["backends"]["vendorA"][
                "delegationRecord"]["dtypeVerdicts"]["I32"], cj.NATIVE)
    c.check("no program: the causes name it (F16 has a program with no fitting mapping)",
            rows_of(delegated=True, expected={"d_gemm": ["F32", "I32"]})["d_gemm"][
                "backends"]["vendorA"]["delegationRecord"]["causes"], ["NO_MAPPING", "NO_PROGRAM"])
    c.check("no program: no violation for the descriptor dtype", [v for v in parse_ok().violations
                                                                   if "I32" in v["message"]], [])


def case_delegation(c):
    rows = rows_of(delegated=True)

    def rec(row, backend):
        return rows[row]["backends"][backend]["delegationRecord"]

    c.check("delegation: compute AND storage must fit (d_gemm F32 fits, F16 fails computeTypes=[FLOAT32])",
            (rec("d_gemm", "vendorA")["dtypeVerdicts"], rec("d_gemm", "vendorA")["verdict"]),
            ({"F16": cj.NATIVE, "F32": cj.DELEGATED}, cj.DELEGATED))
    c.check("delegation: storage fits and compute does not", cj.mapping_fit(
        {"computeTypes": ["FLOAT32"], "storageTypes": ["HALF"]}, "HALF", "HALF"), ("NO", []))
    c.check("delegation: compute fits and storage does not", cj.mapping_fit(
        {"computeTypes": ["FLOAT32"], "storageTypes": ["HALF"]}, "FLOAT32", "FLOAT32"), ("NO", []))
    c.check("delegation: an empty or missing list is unrestricted", (
        cj.mapping_fit({"computeTypes": [], "storageTypes": None}, "DOUBLE", "INT8"),
        cj.mapping_fit({}, None, None)), (("FIT", []), ("FIT", [])))
    c.check("delegation: a REDUCE mapping takes the accumulator as compute and the storage as storage",
            rec("d_reduce", "vendorA")["verdict"], cj.DELEGATED)
    c.check("delegation: without ROWTYPES a non-empty computeTypes is the named condition COMPUTE_TYPE",
            (rec("d_reduce_nocompute", "vendorA")["verdict"], rec("d_reduce_nocompute", "vendorA")["conditions"]),
            (cj.CONDITIONAL, ["COMPUTE_TYPE"]))
    c.check("delegation: typeConditions make a resolved list conditional (TYPE_CONDITION:<name>)",
            (rec("r_declined", "vendorA")["verdict"], rec("r_declined", "vendorA")["conditions"]),
            (cj.CONDITIONAL, ["TYPE_CONDITION:WIDE_ACC"]))
    c.check("delegation: HOST_ISA conditions keep their prefix", (rec("d_isa", "vendorA")["verdict"],
                                                                   rec("d_isa", "vendorA")["conditions"]),
            (cj.CONDITIONAL, ["HOST_ISA:>=avx512"]))
    c.check("delegation: the backend's sdkGuard is BUILD:<flag>", (rec("d_gemm", "vendorC")["verdict"],
                                                                  rec("d_gemm", "vendorC")["conditions"]),
            (cj.CONDITIONAL, ["BUILD:defined(HAVE_C)"]))
    c.check("delegation: a group whose region is NONE:<reason> is NATIVE with regionColumn NONE",
            (rec("d_none", "vendorA")["verdict"], rec("d_none", "vendorA")["causes"],
             cj.eval_delegation_dtype(delegation()["backends"]["vendorA"], parse_ok().rows["d_none"], True, "F32")[
                 "regionColumn"]), (cj.NATIVE, ["NONE:no_projection"], "NONE"))
    c.check("delegation: a staged row is DELEGATED only when every part maps",
            (rec("d_staged_ok", "vendorA")["verdict"], rec("d_staged_bad", "vendorA")["verdict"],
             rec("d_staged_bad", "vendorA")["causes"]), (cj.DELEGATED, cj.NATIVE, ["NONE:no_part_region"]))
    nr = cj.join_rows(parse_ok(False), models(), delegation())
    c.check("delegation: REGION_UNKNOWN only for a facts file with no ROWREGION line",
            (nr["d_gemm"]["backends"]["vendorA"]["delegationRecord"]["causes"],
             rec("d_none", "vendorA")["causes"]), (["REGION_UNKNOWN"], ["NONE:no_projection"]))
    c.check("delegation: the lane verdict and the delegation verdict meet in the backend",
            (rows["r_contract"]["backends"]["graphB"]["verdict"], rows["d_gemm"]["backends"]["vendorA"]["verdict"],
             rows["r_impl"]["backends"]["graphB"]["verdict"]), (cj.CONDITIONAL, cj.DELEGATED, cj.IMPLEMENTED))
    c.check("delegation: a backend with an unmatched semantic stays native", rows["r_impl"]["backends"]["vendorA"][
        "verdict"], cj.NATIVE)
    c.check("delegation: format check", raises(lambda: cj.check_delegation({"format": "x"}), cj.JoinError) is not None,
            True)


def census_text():
    L = ["COVERAGE_LANES laneA,laneB"]
    for row, dtypes in (("r_impl", "F32,F16"), ("r_kind", "F32"), ("r_seal", "F32"), ("r_supply", "F32"),
                        ("r_noexpr", "F32"), ("r_named_over", "F32"), ("r_cond_expr", "F32"), ("r_empty", "F32")):
        for d in dtypes.split(","):
            L.append("COVERAGE_EXPECTED %s %s" % (row, d))

    def rowline(engine, row, state, compiled, dtypes):
        L.append("COVERAGE_ROW %s %s %s compiled=%d nativeRegion=0 dtypes=%d" % (engine, row, state, compiled, dtypes))

    ok = "CENTRAL_TYPED_ADMISSION"
    for row, d in (("r_impl", ("F32", "F16")), ("r_kind", ("F32",))):
        for x in d:
            L.append("COVERAGE laneA %s %s %s" % (row, x, ok))
        rowline("laneA", row, "IMPLEMENTED", len(d), len(d))
    L.append("COVERAGE laneB r_impl F32 %s" % ok)
    L.append("COVERAGE laneB r_impl F16 DECLINE TOKEN_DTYPE:ADD dtype not taken")
    L.append("COVERAGE laneB r_kind F32 SUPPLY NATIVE_SLOT:SCAN native region")
    L.append("COVERAGE_CHECKABLE_LANE laneC DELEGATION profiles=1")
    L.append("COVERAGE_PROFILE laneA cpu:x r_supply F32 DECLINE TEMPLATE:X native execution runs its registered "
             "engine 1 platform helper whenever the helper accepts the call")
    L.append("COVERAGE_CALL_FORM laneA r_impl F32 default 1=2")
    return "\n".join(L) + "\n"


def case_census(c):
    census = cj.parse_census(census_text().split("\n"))
    c.check("census: COVERAGE_ROW states", census.row_state["laneA"]["r_impl"]["state"], "IMPLEMENTED")
    c.check("census: a cell keeps verdict, cause and detail", census.cells["laneB"]["r_impl"]["F16"],
            ("DECLINE", "TOKEN_DTYPE:ADD", "dtype not taken"))
    c.check("census: states are derived from cells when COVERAGE_ROW lines are absent",
            (census.row_state["laneB"]["r_impl"]["state"], census.row_state["laneB"]["r_kind"]["state"],
             census.derived_states), ("IMPLEMENTED", "NATIVE_REGION", ["laneB"]))
    c.check("census: COVERAGE_EXPECTED and the lane lists", (census.expected["r_impl"], census.lanes, census.checkable),
            (["F32", "F16"], ["laneA", "laneB"], ["laneC"]))
    c.check("census: COVERAGE_PROFILE evidence", census.profile_evidence["laneA"]["r_supply"],
            {"named": {"PLATFORM_HELPER"}, "probe": False})
    c.check("census: no chip without an artifact line", census.chip, None)
    c.check("census: the chip comes from the report's ROWFACTS_ARTIFACT line",
            cj.parse_census(["ROWFACTS_ARTIFACT cuda"]).chip, "cuda")
    with tempfile.TemporaryDirectory() as d:
        plain = os.path.join(d, "plain.txt")
        tagged = os.path.join(d, "tagged.txt")
        with open(plain, "w") as f:
            f.write("COVERAGE_LANES laneA\n")
        with open(tagged, "w") as f:
            f.write("ROWFACTS_ARTIFACT cuda\nCOVERAGE_LANES laneA\n")
        c.check("census: :CHIP names the chip of a report without a line", cj.load_census(plain, "cpu").chip, "cpu")
        c.check("census: a report without a line and without :CHIP is an error",
                raises(lambda: cj.load_census(plain), cj.JoinError) is not None, True)
        c.check("census: the artifact line and :CHIP may agree", cj.load_census(tagged, "cuda").chip, "cuda")
        c.check("census: the artifact line and :CHIP that disagree are an error",
                "disagrees" in str(raises(lambda: cj.load_census(tagged, "cpu"), cj.JoinError)), True)
        facts = {"cpu": (parse_ok(), "f.txt")}
        c.check("census: a census whose chip has no facts file is refused",
                "no row-facts file for that chip" in str(raises(lambda: cj.facts_for_census(
                    cj.load_census(tagged), facts, tagged), cj.JoinError)), True)
        c.check("census: its chip's facts are returned", cj.facts_for_census(cj.load_census(plain, "cpu"), facts,
                                                                              plain)[1], "f.txt")
    decl = cj.parse_declaration(["PRIMITIVE_DECL laneA EXPR add TRANSLATED", "PRIMITIVE_DECL laneA TENSOR READ SUPPLIED",
                                 "PRIMITIVE_CLOSURE ROW r EXPR input,add TENSOR READ,WRITE ROWS -",
                                 "PRIMITIVE_CLOSURE ROW q EXPR - TENSOR - ROWS -"], {"add": "ADD"})
    c.check("census: PRIMITIVE_DECL and PRIMITIVE_CLOSURE ROW lines",
            (decl["prims"]["laneA"], decl["closure"]["r"], decl["closure"]["q"]),
            ({("EXPR", "ADD"): "TRANSLATED", ("TENSOR", "READ"): "SUPPLIED"},
             {"exprs": ["INPUT", "ADD"], "tensors": ["READ", "WRITE"], "underived": None, "exprUnderived": None},
             {"exprs": [], "tensors": [], "underived": None, "exprUnderived": None}))


XC_ROWS = (
    # name, dtypes, kind, tokens, expr
    ("x_agree", "F32", "MAP", "READ", "ADD"), ("x_cond", "F32", "MAP", "READ", "SIN"),
    ("x_cols", "F32", "MAP", "READ", None), ("x_cols2", "F32", "MAP", "READ", None),
    ("x_kind", "F32", "SCAN", "UNDECLARED:KIND", "-"), ("x_named", "F32", "MAP", "READ", "-"),
    ("x_probe", "F32", "MAP", "READ", "-"), ("x_seal", "F32", "MAP", "READ", "COMP"),
    ("x_drift", "F32", "MAP", "READ,SELECT", "-"), ("x_drift2", "F32", "MAP", "READ", "ADD"),
    ("x_defect_over", "F32", "MAP", "READ", "-"), ("x_defect_under", "F32", "MAP", "READ,PAD", "-"),
    ("x_nat", "F32", "MAP", "READ,SELECT", "-"),
)


def xc_facts(chip="cpu"):
    lines = header(chip)
    for name, dtypes, kind, toks, expr in XC_ROWS:
        lines.append("ROWFACT %s %s %s -" % (name, dtypes, kind))
        lines.append("ROWREGION %s %s NONE:fixture" % (name, dtypes))
        lines.extend(tokens(name, dtypes, [("-", toks)]))
        if expr is not None:
            lines.extend(cols(name, dtypes, expr))
    return "\n".join(lines) + "\n"


def xc_census():
    L = ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA"]
    for name, dtypes, _k, _t, _e in XC_ROWS:
        L.append("COVERAGE_EXPECTED %s %s" % (name, dtypes))
    L.append("COVERAGE_EXPECTED x_agree I32")
    L.append("COVERAGE_EXPECTED x_named I32")
    L.append("COVERAGE_EXPECTED x_noprog F32")
    L.append("COVERAGE_EXPECTED x_noprog_admit F32")
    ok = "CENTRAL_TYPED_ADMISSION"

    def row(name, state, cells):
        for dtype, verdict, cause, detail in cells:
            L.append(("COVERAGE laneA %s %s %s %s %s" % (name, dtype, verdict, cause, detail)).rstrip())
        compiled = sum(1 for x in cells if x[1] == ok)
        L.append("COVERAGE_ROW laneA %s %s compiled=%d nativeRegion=0 dtypes=%d" % (name, state, compiled, len(cells)))

    for name in ("x_cond", "x_cols", "x_kind", "x_seal", "x_drift", "x_defect_under", "x_noprog_admit"):
        row(name, "IMPLEMENTED", [("F32", ok, "", "")])
    row("x_agree", "IMPLEMENTED", [("F32", ok, "", ""), ("I32", ok, "", "")])
    row("x_cols2", "NATIVE", [("F32", "DECLINE", "TOKEN_MISSING:X", "no")])
    row("x_named", "NATIVE", [("F32", "DECLINE", "TEMPLATE:MAP:UNSPECIFIED",
                             "needs the approximate-transcendental permission (Environment)"),
                            ("I32", "DECLINE", "CENTRAL_NO_PROGRAM", "")])
    row("x_probe", "NATIVE", [("F32", "DECLINE", "EMISSION_DEFECT", "ADR-0141 probe: the lane refused the program")])
    row("x_drift2", "NATIVE", [("F32", "DECLINE", "TOKEN_MISSING:ADD", "lane does not emit it")])
    row("x_defect_over", "NATIVE", [("F32", "DECLINE", "TOKEN_MISSING:Z", "no")])
    row("x_nat", "NATIVE", [("F32", "DECLINE", "TOKEN_MISSING:SELECT", "no")])
    row("x_noprog", "NATIVE", [("F32", "DECLINE", "CENTRAL_NO_PROGRAM", "")])
    return "\n".join(L) + "\n"


def xc_decl():
    return cj.parse_declaration(["PRIMITIVE_DECL laneA TENSOR SELECT TRANSLATED", "PRIMITIVE_DECL laneA EXPR ADD SUPPLIED",
                                 "PRIMITIVE_DECL laneA TENSOR READ TRANSLATED"])


def xc_report(rf=None, delegated=None):
    rf = rf or cj.parse_row_facts(xc_facts())
    census = cj.parse_census(xc_census().split("\n"))
    ms = {"laneA": models()["laneA"]}
    rows = cj.join_rows(rf, ms, delegated, census.expected)
    return cj.crosscheck(rows, ms, census, rf, xc_decl(), delegated), rows, census


def case_crosscheck(c):
    report, rows, census = xc_report()
    a = report["lanes"]["laneA"]
    c.check("crosscheck: the join verdicts of the scenario", dict((r, e["lanes"]["laneA"]["verdict"]) for r, e in
                                                                  rows.items()),
            {"x_agree": cj.IMPLEMENTED, "x_cond": cj.CONDITIONAL, "x_cols": cj.COLUMNS_UNDECLARED,
             "x_cols2": cj.COLUMNS_UNDECLARED, "x_kind": cj.KIND_NOT_DECLARED, "x_named": cj.IMPLEMENTED,
             "x_probe": cj.IMPLEMENTED, "x_seal": cj.NATIVE, "x_drift": cj.NATIVE, "x_drift2": cj.IMPLEMENTED,
             "x_defect_over": cj.IMPLEMENTED, "x_defect_under": cj.NATIVE, "x_nat": cj.NATIVE})
    c.check("crosscheck: classes", a["classes"], {
        "AGREE": 2, "AGREE_UNDER_CONDITION": 1, "COLUMNS_UNDECLARED": 2, "KIND_NOT_DECLARED": 1,
        "NAMED_CONDITION": 1, "PROBE_EMISSION": 1, "SEAL_COMPOSITE": 1, "LANE_SOURCE_DRIFT": 2, "DEFECT": 4,
        "NO_PROGRAM": 1})
    c.check("crosscheck: COLUMNS_UNDECLARED is counted separately against IMPLEMENTED and against declines",
            (a["columnsUndeclaredVsCensusImplemented"], a["columnsUndeclaredVsCensusDeclines"]), (1, 1))
    c.check("crosscheck: over-claims by class", a["overClaimsByClass"], {
        "NAMED_CONDITION:APPROX_TRANSCENDENTAL": 1, "PROBE_EMISSION": 1, "LANE_SOURCE_DRIFT": 1, "DEFECT": 1})
    c.check("crosscheck: under-claims by class", a["underClaimsByClass"], {
        "KIND_NOT_DECLARED": 1, "SEAL_COMPOSITE": 1, "LANE_SOURCE_DRIFT": 1, "DEFECT": 1})
    c.check("crosscheck: PROBE_EMISSION is listed per lane and row", a["probeEmission"],
            [{"row": "x_probe", "dtypes": ["F32"], "causes": ["EMISSION_DEFECT"]}])
    c.check("crosscheck: per-lane drift counts", (a["laneSourceDrift"]["primitives"], a["laneSourceDrift"]["list"]), (
        2, ["EXPR:ADD census SUPPLIED source IMPL", "TENSOR:SELECT census TRANSLATED source NOT"]))
    defects = sorted((d["row"], d["direction"]) for d in report["defects"])
    c.check("crosscheck: DEFECT entries (the census admits a dtype with no program, a census-only row with a "
            "program-less IMPLEMENTED state, an unexplained over-claim and an unexplained under-claim)", defects,
            [("x_agree", "noProgram"), ("x_defect_over", "overClaims"), ("x_defect_under", "underClaims"),
             ("x_noprog_admit", "noProgram")])
    c.check("crosscheck: a DEFECT carries a stated reading", [d["reading"][:12] for d in report["defects"]
                                                              if d["row"] == "x_defect_over"],
            ["UNCLASSIFIED"])
    c.check("crosscheck: a DEFECT whose census row lists no cause cell says so",
            cj.defect_reading("overClaims", {}, [])[:16], "NO_CENSUS_CAUSE:")
    c.check("crosscheck: the under-claim DEFECT reading names the blocker", [d["reading"][:17] for d in
                                                                         report["defects"] if d["row"] ==
                                                                         "x_defect_under"], ["PRIMITIVE_BLOCKED"])
    c.check("crosscheck: a census declining a dtype with no program agrees (NO_PROGRAM)",
            a["dtypeNoProgramDeclined"], 1)
    c.check("crosscheck: census rows without facts", report["rowsWithoutFacts"]["laneA"], ["x_noprog",
                                                                                         "x_noprog_admit"])
    c.check("crosscheck: every class is closed", all(
        cj.check_class(k) == k for k in a["classes"]), True)
    c.check("crosscheck: an unknown class is an error", raises(lambda: cj.check_class("MAYBE"), cj.JoinError) is not None,
            True)
    c.check("crosscheck: NAMED_CONDITION:<names> is a class", cj.check_class("NAMED_CONDITION:HOST_ISA"),
            "NAMED_CONDITION:HOST_ISA")
    text = cj.render_crosscheck(report)
    c.check("crosscheck: the report names the totals and the readings",
            ("DEFECT total: 4" in text, "reading: " in text, "LANE_SOURCE_DRIFT: 2 primitives" in text,
             "PROBE_EMISSION rows (1): x_probe[F32]" in text), (True, True, True, True))
    c.check("crosscheck: platform-helper evidence from COVERAGE_PROFILE lines is a named condition",
            cj.classify("laneA", "x", {"verdict": cj.IMPLEMENTED, "blockedBy": []}, {"state": "NATIVE"},
                        {"F32": ("DECLINE", "TEMPLATE:X", "")}, profile={"named": {"PLATFORM_HELPER"}, "probe": False})[0],
            "NAMED_CONDITION:PLATFORM_HELPER")
    c.check("crosscheck: no census row of the chip is silently compared against another chip's facts",
            report["chip"], "cpu")


# v15 (F8): the delegation half of the crosscheck compares the join with the census's per-cell ROUTE (cells.json), never with the
# SUPPLY verdict (the NATIVE_SUPPLY route).  One backend (vendorD, engine laneA) with a mapping that resolves (gemm, F32), one that
# resolves on the storage type alone (other), one that resolves under a named condition (cond) and rows whose region has no mapping.
F8_ROWS = (("d_ok", (("F32", "gemm"),)), ("d_bad", (("F32", "other"),)), ("d_native", (("F32", "none_sem"),)),
           ("d_unsup", (("F32", "none_sem"),)), ("d_cond", (("F32", "cond"),)))
F8_VERDICTS = (("d_ok", "SUPPLY"), ("d_bad", "DECLINE"), ("d_native", "SUPPLY"), ("d_unsup", "DECLINE"),
               ("d_cond", "SUPPLY"))


def f8_delegation():
    return {"format": "coverage-delegation/1", "backends": {"vendorD": {"family": "graph", "engine": "laneA",
            "sdkGuard": None, "mappings": [
                {"semantic": "gemm", "route": "DELEGATE", "api": "a", "entry": "e", "computeTypes": ["FLOAT32"],
                 "storageTypes": ["FLOAT32"], "typeConditions": [], "source": "f:1"},
                {"semantic": "other", "route": "DELEGATE", "api": "a", "entry": "e", "computeTypes": None,
                 "storageTypes": ["FLOAT32"], "typeConditions": [], "source": "f:2"},
                {"semantic": "cond", "route": "DELEGATE", "api": "a", "entry": "e", "computeTypes": None,
                 "storageTypes": None, "typeConditions": ["BUILD:defined(X)"], "source": "f:3"}]}},
            "unresolved": []}


def f8_facts(rows=F8_ROWS, with_regions=True):
    lines = header()
    for name, groups in rows:
        for dtype, region in groups:
            lines += ["ROWFACT %s %s MAP -" % (name, dtype)] + (
                ["ROWREGION %s %s %s" % (name, dtype, region)] if with_regions else []) + [
                "ROWTYPES %s %s %s %s" % (name, dtype, dtype, dtype)] + tokens(name, dtype, [("-", "READ")]) + cols(name, dtype)
    return cj.parse_row_facts("\n".join(lines) + "\n")


def f8_census_lines(lane_routes=None, verdicts=F8_VERDICTS):
    lines = ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA"]
    if lane_routes is not None:
        lines.append("COVERAGE_LANE_ROUTES laneA DELEGATION %s" % lane_routes)
    for name, verdict in verdicts:
        dtype = "F32"
        if isinstance(verdict, tuple):
            dtype, verdict = verdict
        lines.append("COVERAGE laneA %s %s %s X:y detail" % (name, dtype, verdict))
    return lines


def f8_cells_json(identities, cells, schema=1, row_cells=None):
    """A cells.json (KernelLaneCoverage.cpp:2954): identities [(identity, row)], cells [(lane, identity, dtype, route, cause)] and,
    when `row_cells` is given, the rowCells array (one object per COVERAGE line: row_cell)."""
    doc = {
        "schemaVersion": schema, "primaryCount": len(identities), "legacyCount": 0, "denominator": len(identities),
        "identities": [{"identity": i, "kind": "LEGACY" if i.startswith("legacy/") else "DECLARABLE", "primary": i,
                        "nativeCpu": "REGISTERED",
                        "nativeCuda": "UNASSESSED", "nativeDtypeMask": "F32", "nativeDtypeAuthority":
                        "NATIVE_INPUT0_DESCRIPTOR", "category": "FIXTURE", "row": row} for i, row in identities],
        "cells": [{"lane": lane, "identity": i, "dtype": d, "declared": True, "verdict": "SUPPLY", "route": route,
                   "routePolicy": "DEFAULT", "cause": cause, "reason": "", "probed": False}
                  for lane, i, d, route, cause in cells],
        "summaries": [], "observations": []}
    if row_cells is not None:
        doc["rowCells"] = row_cells
    return json.dumps(doc)


def row_cell(lane, row, dtype, route, verdict="SUPPLY", cause="X:y", **over):
    """One rowCells object (the keys of coverage_join.ROW_CELL_KEYS): the cell of one COVERAGE line."""
    cell = {"lane": lane, "row": row, "dtype": dtype, "verdict": verdict, "route": route, "cause": cause, "reason": "",
            "productionAdmitted": False, "callForm": "", "callFormIArgs": "", "probed": False, "probeInputTypes": "",
            "probeOutputTypes": ""}
    cell.update(over)
    return cell


def f8_load(lines, cells_text=None):
    """load_census of a report written beside its cells.json (the census writes `<report>.cells.json`)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "report.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        if cells_text is not None:
            with open(path + ".cells.json", "w") as f:
                f.write(cells_text)
        return cj.load_census(path)


def f8_cross(census, rf=None):
    rf = rf or f8_facts()
    ms = {"laneA": models()["laneA"]}
    deleg = f8_delegation()
    return cj.crosscheck(cj.join_rows(rf, ms, deleg), ms, census, rf, None, deleg)


def f8_v14_evidence(census, engine, row, dtype):
    """The evidence a census that read a SUPPLY cell as DELEGATED would state (the fix switched off)."""
    cell = census.cells.get(engine, {}).get(row, {}).get(dtype)
    return ("ROUTE", ("DELEGATED" if cell is not None and cell[0] == "SUPPLY" else "NONE",),
            {"source": "ROW_CELLS", "identities": {}, "legacy": {}, "legacyDiffers": {}})


def f8_with_evidence(stub, fn):
    real = cj.census_cell_route
    cj.census_cell_route = stub
    try:
        return fn()
    finally:
        cj.census_cell_route = real


def f8_vendor_defects(report):
    return sorted((d["row"], d["direction"]) for d in report["defects"] if d["lane"] == "vendorD(delegation)")


def f8_defect(report, row):
    """The delegation-half DEFECT of `row` (the lane half reports the same row under the lane's own name)."""
    return next(d for d in report["defects"] if d["row"] == row and d["lane"] == "vendorD(delegation)")


def case_delegation_crosscheck(c):
    census = cj.parse_census(f8_census_lines("translated=0 mapped_translate=0 delegated=0 native=2 declined=3"))
    report = f8_cross(census)
    s = report["delegation"]["vendorD"]
    c.check("delegation crosscheck: with delegated=0 and no cells.json no cell is DELEGATED, so a SUPPLY cell is the "
            "NATIVE_SUPPLY route and agrees with a NATIVE verdict; every unconditional claim of a DELEGATE mapping is an over-claim "
            "and the claim that waits on a build atom (nothing decides it) is CONDITION_UNDECIDABLE_FOR_SAMPLE", s["classes"],
            {"AGREE": 2, "DEFECT": 2, "CONDITION_UNDECIDABLE_FOR_SAMPLE": 1})
    c.check("delegation crosscheck: the DEFECT rows are the join's unconditional DELEGATED claims", f8_vendor_defects(report),
            [("d_bad", "overClaims"), ("d_ok", "overClaims")])
    c.check("delegation crosscheck: the readings are MAPPING_RESOLVES_CENSUS_DOES_NOT",
            sorted(d["reading"].split(":")[0] for d in report["defects"] if d["lane"] == "vendorD(delegation)"),
            ["MAPPING_RESOLVES_CENSUS_DOES_NOT"] * 2)
    c.check("delegation crosscheck: dtype-level counts (delegated/delegated, delegated/not, conditional/delegated, "
            "conditional/not, census delegated/join not, native/not delegated)",
            (s["dtypeJoinDelegatedCensusDelegated"], s["dtypeJoinDelegatedCensusNot"], s["dtypeJoinConditionalCensusDelegated"],
             s["dtypeJoinConditionalCensusNot"], s["dtypeCensusDelegatedJoinNot"], s["dtypeJoinNativeCensusNot"]),
            (0, 2, 0, 0, 0, 2))
    c.check("delegation crosscheck: the undecidable cell is counted per backend and lists the atom nothing states",
            (s["dtypeConditionUndecidable"], s["conditionUndecidableAtoms"], s["conditionUndecidable"]),
            (1, {"BUILD:defined(X)": 1}, [{"row": "d_cond", "dtype": "F32", "atoms": ["BUILD:defined(X)"]}]))
    c.check("delegation crosscheck (F8): the per-route histogram says what the aggregate proves, no more",
            (s["routes"], s["evidence"]), ({"NOT_DELEGATED": 5}, "COVERAGE_LANE_ROUTES delegated=0"))
    ok = f8_defect(report, "d_ok")
    c.check("delegation crosscheck (F8): the reading names the join's mapping and the census's verdict and cause",
            ("via a [f:1]" in ok["reading"], "not DELEGATED" in ok["reading"], "verdict SUPPLY cause X:y" in ok["reading"]),
            (True, True, True))
    fixed = f8_with_evidence(f8_v14_evidence, lambda: f8_cross(census))
    c.check("delegation crosscheck fix off: with a SUPPLY cell read as DELEGATED the NATIVE_SUPPLY row d_native is a "
            "false underClaims DEFECT and the answer differs",
            (("d_native", "underClaims") in f8_vendor_defects(fixed), fixed["delegation"]["vendorD"]["classes"] != s["classes"]),
            (True, True))
    nr = f8_facts(rows=(("d_ok", (("F32", "gemm"),)),), with_regions=False)
    report2 = f8_cross(census, nr)
    c.check("delegation crosscheck: REGION_UNKNOWN only for a facts file with no ROWREGION lines",
            report2["delegation"]["vendorD"]["classes"], {"REGION_UNKNOWN": 1})
    text = cj.render_crosscheck(report)
    c.check("delegation crosscheck: the report states the evidence, the per-route histogram, the dtype-level counts and the "
            "undecidable cell with its atoms",
            ("census route evidence: COVERAGE_LANE_ROUTES delegated=0" in text,
             "census routes (cells of the joined rows): {\"NOT_DELEGATED\": 5}" in text,
             "join DELEGATED census mapped 0, join DELEGATED census unmapped 2" in text,
             "reading: MAPPING_RESOLVES_CENSUS_DOES_NOT" in text,
             "CONDITION_UNDECIDABLE_FOR_SAMPLE d_cond F32: BUILD:defined(X)" in text), (True, True, True, True, True))


def case_f8_delegation_routes(c):
    # -- no cells.json, delegated > 0 (or no COVERAGE_LANE_ROUTES line, or a count the line does not state): never guessed
    absent = f8_cross(cj.parse_census(f8_census_lines("translated=1 mapped_translate=0 delegated=2 native=1 declined=1")))
    s = absent["delegation"]["vendorD"]
    c.check("F8 absent evidence, delegated>0: every row is ROUTE_EVIDENCE_ABSENT, no DEFECT is invented",
            (s["classes"], f8_vendor_defects(absent), s["evidence"]), ({"ROUTE_EVIDENCE_ABSENT": 5}, [], "absent"))
    c.check("F8 absent evidence names why", s["routeEvidenceAbsent"],
            {"no cells.json and COVERAGE_LANE_ROUTES laneA delegated=2": 5})
    c.check("F8 absent evidence counts the cells, not the routes", (s["dtypeRouteEvidenceAbsent"], s["routes"]),
            (5, {"ABSENT": 5}))
    nolane = f8_cross(cj.parse_census(f8_census_lines(None)))["delegation"]["vendorD"]
    c.check("F8 absent evidence: no COVERAGE_LANE_ROUTES line at all", (nolane["classes"], nolane["routeEvidenceAbsent"]),
            ({"ROUTE_EVIDENCE_ABSENT": 5}, {"no cells.json and no COVERAGE_LANE_ROUTES line for laneA": 5}))
    garbled = f8_cross(cj.parse_census(f8_census_lines("translated=1 mapped_translate=0 delegated=x native=1 declined=1")))
    c.check("F8 absent evidence: a `delegated` count the line does not state as an integer is not zero",
            garbled["delegation"]["vendorD"]["classes"], {"ROUTE_EVIDENCE_ABSENT": 5})
    c.check("F8 the aggregate is parsed per lane", cj.parse_census(f8_census_lines(
        "translated=1 mapped_translate=2 delegated=3 native=4 declined=5")).lane_routes["laneA"],
            {"kind": "DELEGATION", "translated": 1, "mappedTranslate": 2, "delegated": 3, "native": 4, "declined": 5})

    # -- cells.json: the route of every identity that names the row; DELEGATED agrees, a supplied row is not DELEGATED
    ids = [("declarable/d_ok", "d_ok"), ("legacy/PAIR/1", "d_ok"), ("declarable/d_bad", "d_bad"),
           ("declarable/d_native", "d_native"), ("declarable/d_unsup", "d_unsup"), ("declarable/d_cond", "d_cond"),
           ("legacy/NOROW/9", "-")]
    agree_cells = [("laneA", "declarable/d_ok", "F32", "DELEGATED", ""), ("laneA", "legacy/PAIR/1", "F32", "DELEGATED", ""),
                   ("laneA", "declarable/d_bad", "F32", "NATIVE_SUPPLY", "NATIVE_SLOT:d_bad"),
                   ("laneA", "declarable/d_native", "F32", "NATIVE_SUPPLY", "NATIVE_SLOT:d_native"),
                   ("laneA", "declarable/d_unsup", "F32", "NONE", "DECLINE:x"), ("laneA", "declarable/d_cond", "F32", "DELEGATED", ""),
                   ("laneA", "legacy/NOROW/9", "F32", "DELEGATED", "")]
    routes = "translated=0 mapped_translate=0 delegated=2 native=2 declined=1"
    census = f8_load(f8_census_lines(routes), f8_cells_json(ids, agree_cells))
    report = f8_cross(census)
    s = report["delegation"]["vendorD"]
    c.check("F8 cells.json: DELEGATED agrees with DELEGATED (also through two identities of one row), a CONDITIONAL verdict "
            "keeps AGREE_UNDER_CONDITION where the census route is DELEGATED, the supplied d_bad is the one DEFECT",
            (s["classes"], f8_vendor_defects(report)), ({"AGREE": 3, "AGREE_UNDER_CONDITION": 1, "DEFECT": 1},
                                                          [("d_bad", "overClaims")]))
    c.check("F8 cells.json: the per-route histogram (an identity with no row is not a row cell)",
            (s["routes"], s["evidence"]), ({"DELEGATED": 2, "NATIVE_SUPPLY": 2, "NONE": 1}, "cells.json"))
    c.check("F8 cells.json: dtype-level counts",
            (s["dtypeJoinDelegatedCensusDelegated"], s["dtypeJoinDelegatedCensusNot"], s["dtypeJoinConditionalCensusDelegated"],
             s["dtypeJoinConditionalCensusNot"], s["dtypeCensusDelegatedJoinNot"], s["dtypeJoinNativeCensusNot"]),
            (1, 1, 1, 0, 0, 2))
    bad = f8_defect(report, "d_bad")
    c.check("F8 cells.json: the reading names the census identity, route and cause",
            ("route NATIVE_SUPPLY [declarable/d_bad:NATIVE_SUPPLY (cause NATIVE_SLOT:d_bad); DECLARABLE_IDENTITY]" in bad["reading"],
             bad["census"]), (True, "NATIVE_SUPPLY"))

    # -- both disagreement directions, a route split, and a row that is over on one dtype and under on another
    rows = F8_ROWS + (("d_two", (("F32", "gemm"), ("F16", "none_sem"))),)
    ids2 = ids[:6] + [("legacy/ALIAS/3", "d_unsup"), ("declarable/d_unsup2", "d_unsup"), ("declarable/d_two", "d_two")]
    cells2 = [("laneA", "declarable/d_ok", "F32", "NATIVE_SUPPLY", "NATIVE_SLOT:d_ok"),
              ("laneA", "declarable/d_bad", "F32", "DELEGATED", ""),
              ("laneA", "declarable/d_native", "F32", "DELEGATED", ""),
              ("laneA", "declarable/d_unsup", "F32", "TRANSLATED", ""),
              ("laneA", "declarable/d_unsup2", "F32", "DELEGATED", ""),
              ("laneA", "legacy/ALIAS/3", "F32", "NONE", "DECLINE:y"),
              ("laneA", "declarable/d_cond", "F32", "NONE", "DECLINE:z"),
              ("laneA", "declarable/d_two", "F32", "NATIVE_SUPPLY", "NATIVE_SLOT:d_two"),
              ("laneA", "declarable/d_two", "F16", "DELEGATED", "")]
    verdicts2 = F8_VERDICTS + (("d_two", "SUPPLY"), ("d_two", ("F16", "CENTRAL_TYPED_ADMISSION")))
    census2 = f8_load(f8_census_lines(routes, verdicts2), f8_cells_json(ids2, cells2))
    report2 = f8_cross(census2, f8_facts(rows))
    s2 = report2["delegation"]["vendorD"]
    c.check("F8 both directions: over-claim, under-claim, split, undecidable and mixed rows get one class each",
            s2["classes"], {"AGREE": 1, "CONDITION_UNDECIDABLE_FOR_SAMPLE": 1, "DEFECT": 3, "ROUTE_SPLIT": 1})
    c.check("F8 both directions: the DEFECT rows and their directions", f8_vendor_defects(report2),
            [("d_native", "underClaims"), ("d_ok", "overClaims"), ("d_two", "overAndUnderClaims")])
    native = f8_defect(report2, "d_native")
    c.check("F8 under-claim: CENSUS_DELEGATES_JOIN_DOES_NOT names the census identity and the join's causes",
            (native["reading"].startswith("CENSUS_DELEGATES_JOIN_DOES_NOT"),
             "declarable/d_native:DELEGATED" in native["reading"], "join causes NO_MAPPING" in native["reading"]),
            (True, True, True))
    c.check("F8 a CONDITIONAL join verdict whose atom nothing decides, against a census route that is not mapped, is the closed class "
            "CONDITION_UNDECIDABLE_FOR_SAMPLE: counted, with the atom, and no DEFECT",
            (s2["dtypeConditionUndecidable"], s2["conditionUndecidable"],
             [d["row"] for d in report2["defects"] if d["lane"] == "vendorD(delegation)" and d["row"] == "d_cond"]),
            (1, [{"row": "d_cond", "dtype": "F32", "atoms": ["BUILD:defined(X)"]}], []))
    two = f8_defect(report2, "d_two")
    c.check("F8 a row over on one dtype and under on another carries both readings",
            (two["reading"].startswith("MAPPING_RESOLVES_CENSUS_DOES_NOT"), " || CENSUS_DELEGATES_JOIN_DOES_NOT" in two["reading"]),
            (True, True))
    c.check("F8 route split: the cell is the closed class ROUTE_SPLIT (a mapped route and an unmapped one among the declarable "
            "identities of the row; the legacy identity does not decide), its detail lists identity:route pairs",
            s2["routeSplits"], [{"row": "d_unsup", "dtype": "F32",
                                 "routes": ["declarable/d_unsup:TRANSLATED", "declarable/d_unsup2:DELEGATED"]}])
    c.check("F8 both directions: dtype-level counts (delegated/delegated, delegated/not, conditional/delegated, conditional/not, "
            "census delegated/join not, split)",
            (s2["dtypeJoinDelegatedCensusDelegated"], s2["dtypeJoinDelegatedCensusNot"], s2["dtypeJoinConditionalCensusDelegated"],
             s2["dtypeJoinConditionalCensusNot"], s2["dtypeCensusDelegatedJoinNot"], s2["dtypeRouteSplit"]), (1, 2, 0, 0, 2, 1))
    c.check("F8 both directions: the per-route histogram", s2["routes"],
            {"NATIVE_SUPPLY": 2, "DELEGATED": 3, "SPLIT": 1, "NONE": 1})
    text = cj.render_crosscheck(report2)
    c.check("F8 the report lists the split and both readings",
            ("ROUTE_SPLIT d_unsup F32: declarable/d_unsup:TRANSLATED, declarable/d_unsup2:DELEGATED" in text,
             "[underClaims]" in text, "[overAndUnderClaims]" in text), (True, True, True))
    fixed = f8_with_evidence(f8_v14_evidence, lambda: f8_cross(census2, f8_facts(rows)))
    c.check("F8 fix off (SUPPLY read as DELEGATED): the answers differ and no route split is ever seen",
            (fixed["delegation"]["vendorD"]["classes"] != s2["classes"], fixed["delegation"]["vendorD"]["routeSplits"]),
            (True, []))

    # -- cells.json that does not name the row: the aggregate decides only where it proves `delegated=0`
    sparse = f8_load(f8_census_lines("translated=0 mapped_translate=0 delegated=0 native=2 declined=3"),
                     f8_cells_json([("declarable/other", "other_row")], [("laneA", "declarable/other", "F32", "TRANSLATED", "")]))
    s3 = f8_cross(sparse)["delegation"]["vendorD"]
    c.check("F8 cells.json without an identity for the row falls back to the aggregate's delegated=0 (not DELEGATED)",
            (s3["classes"], s3["routes"]),
            ({"AGREE": 2, "DEFECT": 2, "CONDITION_UNDECIDABLE_FOR_SAMPLE": 1}, {"NOT_DELEGATED": 5}))
    sparse2 = f8_load(f8_census_lines(routes), f8_cells_json([("declarable/other", "other_row")],
                                                             [("laneA", "declarable/other", "F32", "TRANSLATED", "")]))
    s4 = f8_cross(sparse2)["delegation"]["vendorD"]
    c.check("F8 cells.json without an identity for the row and delegated>0: ROUTE_EVIDENCE_ABSENT",
            (s4["classes"], s4["routeEvidenceAbsent"]),
            ({"ROUTE_EVIDENCE_ABSENT": 5}, {"cells.json names no identity of the row for the dtype and COVERAGE_LANE_ROUTES laneA "
                                            "delegated=2": 5}))

    # -- the outcome table: every (join verdict, census evidence) pair
    table = {}
    for jv in (cj.DELEGATED, cj.CONDITIONAL, cj.NATIVE):
        for kind, route in (("ROUTE", "DELEGATED"), ("ROUTE", "TRANSLATED"), ("ROUTE", "MAPPED_TRANSLATE"),
                            ("ROUTE", "NATIVE_SUPPLY"), ("ROUTE", "NONE"), ("NOT_DELEGATED", None), ("SPLIT", None),
                            ("ABSENT", None)):
            table[(jv, route or kind)] = cj._delegation_dtype_outcome(jv, True, kind, route)
    c.check("F8 outcome table: a verdict that states only that a DELEGATE mapping resolves agrees with a census DELEGATED; the "
            "unmapped routes and another mapped one (MAPPED_TRANSLATE) are over-claims",
            [table[(cj.DELEGATED, r)] for r in ("DELEGATED", "TRANSLATED", "MAPPED_TRANSLATE", "NATIVE_SUPPLY", "NONE",
                                                "NOT_DELEGATED", "SPLIT", "ABSENT")],
            ["agree", "over", "over", "over", "over", "over", "split", "absent"])
    c.check("F8 outcome table: a CONDITIONAL verdict under an atom nothing decides is borne out by a census route DELEGATED and "
            "otherwise undecidable, never an over-claim",
            [table[(cj.CONDITIONAL, r)] for r in ("DELEGATED", "TRANSLATED", "NONE", "NOT_DELEGATED", "SPLIT", "ABSENT")],
            ["agreeCond", "undecidable", "undecidable", "undecidable", "split", "absent"])
    c.check("F8 outcome table: NATIVE agrees with TRANSLATED, NATIVE_SUPPLY, NONE; a census DELEGATED or MAPPED_TRANSLATE is an "
            "under-claim, or NO_PROGRAM where the dtype has no central program",
            ([table[(cj.NATIVE, r)] for r in ("DELEGATED", "TRANSLATED", "MAPPED_TRANSLATE", "NATIVE_SUPPLY", "NONE",
                                              "NOT_DELEGATED")], cj._delegation_dtype_outcome(cj.NATIVE, False, "ROUTE", "DELEGATED")),
            (["under", "agree", "under", "agree", "agree", "agree"], "noProgram"))

    # -- cells.json is a schema, not a hint: anything else is an error
    def bad_cells(text):
        return raises(lambda: f8_load(f8_census_lines(routes), text), cj.JoinError)
    good = json.loads(f8_cells_json(ids, agree_cells))
    dup = dict(good, cells=good["cells"] + [good["cells"][0]])
    unknown = dict(good, cells=good["cells"] + [dict(good["cells"][0], identity="declarable/ghost")])
    odd_route = dict(good, cells=[dict(good["cells"][0], route="MAYBE")] + good["cells"][1:])
    twice = dict(good, identities=good["identities"] + [good["identities"][0]])
    c.check("F8 cells.json fails closed: an unknown schemaVersion",
            "schemaVersion 2 is not 1" in str(bad_cells(f8_cells_json(ids, agree_cells, schema=2))), True)
    c.check("F8 cells.json fails closed: not JSON, a cell repeated, an identity that identities[] does not list, a route that is "
            "not one of the five, an identity listed twice",
            [bad_cells("not json") is not None, "repeats the cell" in str(bad_cells(json.dumps(dup))),
             "does not list" in str(bad_cells(json.dumps(unknown))), "MAYBE" in str(bad_cells(json.dumps(odd_route))),
             "listed twice" in str(bad_cells(json.dumps(twice)))], [True] * 5)


def case_render(c):
    rf = parse_ok()
    results = {"cpu": cj.run_join(rf, models(), {}, delegation(), None, None, "libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt"),
               "cuda": cj.run_join(cj.parse_row_facts(facts_text("cuda")), {"laneA": models()["laneA"]}, {},
                                   delegation(), None, None, "libnd4j/KERNELSPEC_ROW_FACTS.cuda.txt")}
    text = cj.render_matrix(results)
    c.check("render: one section per chip", (text.count("## Chip `"), "## Chip `cpu`" in text, "## Chip `cuda`" in text),
            (2, True, True))
    c.check("render: legend with the U letter and the named conditions",
            ("U COLUMNS_UNDECLARED" in text, "PLATFORM_HELPER" in text, "LANE_CAPABILITY" in text), (True, True, True))
    c.check("render: columns", ("1. lane `laneA`" in text, "6. backend `graphB`" in text, "7. backend `vendorA`" in text),
            (True, True, True))
    section = text.split("## Chip `cpu`")[1].split("## Chip `cuda`")[0]
    line = [x for x in section.split("\n") if x.startswith("r_noexpr ")][0].split()
    c.check("render: U marks a COLUMNS_UNDECLARED row", line[1][0], "U")
    line = [x for x in section.split("\n") if x.startswith("r_contract")][0].split()
    c.check("render: r_contract letters (A cond, B/C/D/E native, graphB cond, vendorA delegated, vendorC cond)",
            line[1], "CCNNCCDC")
    c.check("render: conditional cells list their names",
            "- lane `laneA`: CONTRACT_EXPANDED_FOR_CALL: 1 rows (r_contract)" in section, True)
    c.check("render: the totals table has the U column and a row per column",
            ("| column | I | D | C | U | K | ? | N | empty closure |" in section,
             section.count("| lane `") + section.count("| backend `")), (True, 8))
    c.check("render: a single run_join result is accepted", "## Chip `cpu`" in cj.render_matrix(results["cpu"]), True)
    json.dumps(results)
    c.check("render: the JSON of a chip names its facts file and artifact line",
            (results["cpu"]["factsFile"], results["cpu"]["artifactDeclared"]),
            ("libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt", True))


LANE_SOURCE = (
    "struct TLane : Base {\n"
    "  using Value = int;\n  using Index = int;\n"
    "  static constexpr bool kFoldsChunksInProgram = true;\n"
    "  struct TensorizedCarriedRegionProvider {};\n"
    "  int loadOutputTensor(int output) { return 0; }\n"
    "  static constexpr bool mutableTensorArguments = true;\n"
    "  std::string admitNativeScan(int a) const;\n  Value emitNativeScan(const Value& x) const;\n"
    "};\n"
    "static const kernelspec::KernelLane<TLane> lane{a, b, kernelspec::LaneTableTraits{/*wholeSpace=*/false, "
    "kernelspec::LaneFoldOrder::HOST_CHUNKS}.declared(X)};\n"
    "kernelspec::KernelLane<TLane>& tritonTable() { return lane; }\n"
    "void init() { kernelspec::registerLaneTables(kernelspec::kEngineTriton, &tritonTable); }\n")


def reg(type_name, fn="lane"):
    return "void init() { registerLaneTables<%s>(kEngineTriton, &%s); }\n" % (type_name, fn)


def v12_registered_lane(type_name, traits_expr, accessor="tritonKernelLane", var="lane"):
    """A lane whose registration chain is the real one (v12 D4): registerLaneTables<T>(kEngineTriton, &accessor), the accessor
    returning the static KernelLane whose third initializer is `traits_expr`."""
    return ("const kernelspec::KernelLane<%s>& %s() {\n  static const kernelspec::KernelLane<%s> %s{a, b, %s};\n"
            "  return %s;\n}\n" % (type_name, accessor, type_name, var, traits_expr, var)) + reg(type_name, accessor)


def case_whole_space(c):
    """read_whole_space on a synthetic source tree built with the real coverage_source locators."""
    with tempfile.TemporaryDirectory() as repo:
        def put(rel, text):
            path = os.path.join(repo, "libnd4j", "include", "graph", rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)

        put("cpu/MlxKernelExprLane.cpp",
            "struct L {\n  static constexpr bool wholeSpace = true;\n};\n"
            "// LaneTableTraits{/*wholeSpace=*/false, x}\n"
            "auto t = kernelspec::LaneTableTraits{/*wholeSpace=*/true, kernelspec::LaneFoldOrder::HOST_CHUNKS};\n")
        put("gpu/TritonKernelExprLane.cpp", "struct T { using Index = int; };\n")
        put("cpu/CpuKernelExprLane.cpp", "struct C {};\n")
        put("cpu/CpuKernelExprMetadata.h", "struct M {\n  static constexpr bool wholeSpace = false;\n};\n")
        put("hexagon/HexagonLaneTables.cpp", "struct H {};\n")
        put("cpu/OpenVinoKernelExprLane.cpp",
            "struct O { static constexpr bool wholeSpace = true; };\n"
            "auto t = kernelspec::LaneTableTraits{/*wholeSpace=*/false};\n")
        value, where = cj.read_whole_space(repo, "mlx")
        c.check("whole space: member and registration agree; a commented registration is ignored",
                (value, where), (True, ["libnd4j/include/graph/cpu/MlxKernelExprLane.cpp:2",
                                        "libnd4j/include/graph/cpu/MlxKernelExprLane.cpp:5"]))
        c.check("whole space: no declaration keeps the streamed default", cj.read_whole_space(repo, "triton"),
                (False, []))
        c.check("whole space: hexagon reads the cpu_mlir files", cj.read_whole_space(repo, "hexagon"),
                (False, ["libnd4j/include/graph/cpu/CpuKernelExprMetadata.h:2"]))
        c.check("whole space: disagreeing declarations are an error",
                raises(lambda: cj.read_whole_space(repo, "openvino"), cj.JoinError) is not None, True)
        c.check("lane files: hexagon names its registration file and the cpu_mlir files",
                cj.lane_files("hexagon")[:2], ["libnd4j/include/graph/hexagon/HexagonLaneTables.cpp",
                                              "libnd4j/include/graph/cpu/CpuKernelExprLane.cpp"])
        # lane capability readers
        put("gpu/TritonKernelExprLane.cpp", LANE_SOURCE)
        got = cj.read_lane_capabilities(repo, "triton")
        caps = got["capabilities"]
        c.check("capability reader: a lane type with a base class and every form present",
                (got["laneType"], dict((k, v["value"]) for k, v in caps.items())),
                ("TLane", {"LANE_INDEX_BRIDGE": True, "LANE_INPUT_WRITE": True, "LANE_OUTPUT_READ": True,
                           "LANE_TENSORIZED_CARRIED_REGION": True, "LANE_NATIVE_SCAN_REGION": True,
                           "LANE_CHUNKED_FOLD": True, "foldOrder": "HOST_CHUNKS"}))
        c.check("capability reader: file:line", (caps["LANE_OUTPUT_READ"]["where"], caps["foldOrder"]["where"],
                                                 caps["LANE_CHUNKED_FOLD"]["where"]),
                (["libnd4j/include/graph/gpu/TritonKernelExprLane.cpp:6"],
                 ["libnd4j/include/graph/gpu/TritonKernelExprLane.cpp:11"],
                 ["libnd4j/include/graph/gpu/TritonKernelExprLane.cpp:4"]))
        put("gpu/TritonKernelExprLane.cpp",
            "struct TLane : Base {\n  using Value = int;\n  using Index = long;\n};\n"
            "static const kernelspec::KernelLane<TLane> lane{a, b, kernelspec::LaneTableTraits{}"
            ".withFoldOrder(kernelspec::nativeArtifactFoldOrder())};\n" + reg("TLane"))
        caps = cj.read_lane_capabilities(repo, "triton")["capabilities"]
        c.check("capability reader: a form absent from a lane type with a base class is UNDECIDED, never False",
                [caps[k]["value"] for k in ("LANE_INDEX_BRIDGE", "LANE_INPUT_WRITE", "LANE_OUTPUT_READ",
                                           "LANE_TENSORIZED_CARRIED_REGION", "LANE_NATIVE_SCAN_REGION",
                                           "LANE_CHUNKED_FOLD")], [None] * 6)
        c.check("capability reader: .withFoldOrder(nativeArtifactFoldOrder()) follows the artifact",
                caps["foldOrder"]["value"], "ARTIFACT")
        put("gpu/TritonKernelExprLane.cpp",
            "struct TLane {\n  using Value = int;\n  using Index = long;\n  Value valueFromIndex(const Index& i);\n"
            "  Index indexFromValue(const Value& v);\n};\n"
            "static const kernelspec::KernelLane<TLane> lane{a, b, kernelspec::LaneTableTraits{true}};\n" + reg("TLane"))
        caps = cj.read_lane_capabilities(repo, "triton")["capabilities"]
        c.check("capability reader: a split index bridge; a lane type with no base class declares its absences",
                [caps[k]["value"] for k in ("LANE_INDEX_BRIDGE", "LANE_INPUT_WRITE", "LANE_OUTPUT_READ",
                                           "LANE_TENSORIZED_CARRIED_REGION", "LANE_NATIVE_SCAN_REGION",
                                           "LANE_CHUNKED_FOLD", "foldOrder")],
                [True, False, False, False, False, False, "DEVICE_BLOCK"])
        put("gpu/TritonKernelExprLane.cpp",
            "struct TLane {\n  using Value = int;\n  using Index = long;\n};\n")
        caps = cj.read_lane_capabilities(repo, "triton")["capabilities"]
        c.check("capability reader: no registerLaneTables call is UNDECIDED with its reason",
                (caps["LANE_OUTPUT_READ"]["value"], "registerLaneTables(kEngine<triton>" in caps["LANE_OUTPUT_READ"][
                    "reason"], caps["foldOrder"]["value"]), (None, True, None))
        # the REGISTERED type decides admission: an emitting lane with more forms does not leak into it
        put("gpu/TritonKernelExprLane.cpp",
            "struct A { using Value = int; using Index = int; };\nstruct B { using Value = int; using Index = int;"
            " int loadOutputTensor(int o); };\n"
            "static const kernelspec::KernelLane<A> a{x};\nstatic const kernelspec::KernelLane<B> b{x};\n" +
            reg("A", "a"))
        got = cj.read_lane_capabilities(repo, "triton")
        caps = got["capabilities"]
        c.check("capability reader: the registered type, not the emitting type, answers admission",
                (got["laneType"], got["emittingType"], caps["LANE_OUTPUT_READ"]["value"],
                 caps["LANE_INDEX_BRIDGE"]["value"], got["registeredAt"].endswith("TritonKernelExprLane.cpp:5")),
                ("A", "B", False, True, True))
        put("gpu/TritonKernelExprLane.cpp",
            "struct A { using Value = int; using Index = int; };\n"
            "static const kernelspec::KernelLane<A> a{x};\n" + reg("Missing", "b"))
        caps = cj.read_lane_capabilities(repo, "triton")["capabilities"]
        c.check("capability reader: a registered lane type with no body in the lane files is UNDECIDED",
                "has 0 class bodies" in caps["LANE_INDEX_BRIDGE"]["reason"], True)
        put("gpu/TritonKernelExprLane.cpp",
            "struct A { using Value = int; using Index = int; int loadOutputTensor(int o); };\n"
            "using Alias = A;\n" + reg("Alias", "a"))
        got = cj.read_lane_capabilities(repo, "triton")
        c.check("capability reader: a using alias is followed to the class",
                (got["laneType"], got["capabilities"]["LANE_OUTPUT_READ"]["value"]), ("A", True))
        put("gpu/TritonKernelExprLane.cpp",
            "struct A { using Value = int; using Index = int; };\n"
            "static const kernelspec::KernelLane<A>& tbl();\n"
            "void init() { registerLaneTables(kEngineTriton, &nowhere); }\n")
        caps = cj.read_lane_capabilities(repo, "triton")["capabilities"]
        c.check("capability reader: a registered table function with no KernelLane<Type>& definition is UNDECIDED",
                (caps["LANE_INDEX_BRIDGE"]["value"], "nowhere" in caps["LANE_INDEX_BRIDGE"]["reason"]), (None, True))
        # the registration sits in a sibling translation unit of the lane files
        put("gpu/TritonKernelExprLane.cpp", "struct A { using Value = int; using Index = int; };\n")
        put("gpu/TritonBackend.cpp",
            "static const kernelspec::KernelLane<A>& tbl() { static kernelspec::KernelLane<A> t{x}; return t; }\n"
            "void init() { registerLaneTables(kEngineTriton, &tbl); }\n")
        got = cj.read_lane_capabilities(repo, "triton")
        c.check("capability reader: a sibling file registration is found and listed",
                (got["capabilities"]["LANE_INDEX_BRIDGE"]["value"], got["files"]),
                (True, ["libnd4j/include/graph/gpu/TritonBackend.cpp"]))
        os.remove(os.path.join(repo, "libnd4j", "include", "graph", "gpu", "TritonBackend.cpp"))
        # hexagon follows the cpu_mlir registration through reRegisterLaneTablesAs
        put("cpu/CpuKernelExprLane.cpp",
            "struct CpuMeta { using Value = int; using Index = int; int loadOutputTensor(int o); };\n"
            "kernelspec::KernelLane<CpuMeta>& cpuTable() { static kernelspec::KernelLane<CpuMeta> t{x}; return t; }\n"
            "void init() { registerLaneTables(kEngineCpuMlir, &cpuTable); }\n")
        put("hexagon/HexagonLaneTables.cpp",
            "void init() { reRegisterLaneTablesAs(kEngineCpuMlir, kEngineHexagon, 1); }\n")
        got = cj.read_lane_capabilities(repo, "hexagon")
        c.check("capability reader: reRegisterLaneTablesAs makes hexagon follow the cpu_mlir registered type",
                (got["laneType"], got["capabilities"]["LANE_OUTPUT_READ"]["value"]), ("CpuMeta", True))
        put("levelzero/LevelZeroOpLowerings.cpp",
            "static const kernelspec::KernelLane<Z> t{x, y, levelZeroLaneTableTraits()};\n"
            "inline kernelspec::LaneTableTraits levelZeroLaneTableTraits() {\n"
            "  return kernelspec::spirvLaneTableTraits(kernelspec::SpirvFlavor::KERNEL, 4, true);\n}\n")
        put("vulkan/VulkanLaneMetadata.h", "struct V {};\n")
        put("kernelspec/impl/SpirvFlavor.cpp",
            "LaneTableTraits spirvLaneTableTraits(SpirvFlavor f, int w, bool d) {\n"
            "  LaneTableTraits traits{/*wholeSpace=*/false, LaneFoldOrder::DEVICE_BLOCK};\n  return traits;\n}\n")
        fold = cj._read_fold_order(repo, cj._read_lane_text(repo, "levelzero"))
        c.check("capability reader: the shared SPIR-V traits function decides the fold order of its callers",
                (fold["value"], fold["where"]), ("DEVICE_BLOCK", [cj.SPIRV_TRAITS_FILE + ":2"]))
        put("kernelspec/impl/SpirvFlavor.cpp",
            "LaneTableTraits spirvLaneTableTraits(SpirvFlavor f, int w, bool d) {\n"
            "  LaneTableTraits traits{/*wholeSpace=*/false, LaneFoldOrder::DEVICE_BLOCK};\n"
            "  traits.foldOrder = LaneFoldOrder::HOST_CHUNKS;\n  return traits;\n}\n")
        c.check("capability reader: a later assignment to foldOrder is ambiguous",
                cj._read_fold_order(repo, cj._read_lane_text(repo, "levelzero"))["value"], None)
        c.check("platform files: the PLATFORM_IMPL scan is gone",
                [hasattr(cj, n) for n in ("platform_files", "read_platform", "platform_engines")], [False] * 3)


def case_atoms(c):
    c.check("named conditions: device atom of the MLX table", cj.named_condition(MLX_DEVICE_ATOM), "DEVICE_PROFILE")
    c.check("named conditions: synthetic monoid atoms",
            [cj.named_condition(a) for a in ("DEVICE_CAPABILITY_PRESENT", "FOLD_EXACT_FOR_ELEMENT_COUNT(FLOAT32)",
                                             "TYPE_CONDITION:X", "approximateTranscendentalsPermitted()",
                                             "RoutingPolicy::hasRules()", "cpuHasAvx512()", "fmaContractionAllowed")],
            ["DEVICE_PROFILE", "FOLD_ELEMENT_COUNT", "TYPE_CONDITION", "APPROX_TRANSCENDENTAL", "ROUTING_POLICY",
             "HOST_ISA", "FMA_CONTRACTION"])
    c.check("named conditions: the structured conditions",
            [cj.named_condition(a) for a in ("PLATFORM_HELPER:onednn", "LANE_CAPABILITY:LANE_OUTPUT_READ",
                                             "EXPANDED_POSITION_SPAN", "HOST_ISA:>=avx512", "BUILD:defined(X)",
                                             "DEVICE_CAPABILITY:int64", "NOT:BUILD:defined(X)", "COMPUTE_TYPE")],
            ["PLATFORM_HELPER", "LANE_CAPABILITY", "EXPANDED_POSITION_SPAN", "HOST_ISA", "BUILD", "DEVICE_PROFILE",
             "BUILD", "COMPUTE_TYPE"])
    c.check("named conditions: every named class is in the closed list",
            all(cj.named_condition(a) in cj.NAMED_CONDITIONS for a in (
                "PLATFORM_HELPER:x", "LANE_CAPABILITY:y", "EXPANDED_POSITION_SPAN", "BUILD:z", "COMPUTE_TYPE")), True)
    c.check("named conditions: an atom outside the closed list is marked", cj.named_condition("someFlag"),
            "UNNAMED:someFlag")
    c.check("named conditions: reported text", [cj.condition_text(a) for a in ("PLATFORM_HELPER:a,b", MLX_DEVICE_ATOM)],
            ["PLATFORM_HELPER:a,b", "DEVICE_PROFILE"])
    c.check("when text round trip", (cj.parse_when("a && !(b)"), cj.parse_when("always"), cj.parse_when(None)),
            ([("a", True), ("b", False)], [], []))
    c.check("world text matches coverage_source's construction",
            cj.world_text(["a", "b"], {"a": True, "b": False}), "a && !(b)")
    mon = {"atoms": ["flag"], "verdicts": {"M": {"F32": {"verdict": "CONDITIONAL:flag", "branches": [
        {"when": "flag", "verdict": "TRANSLATED"}, {"when": "!(flag)", "verdict": "SUPPLIED:MONOID"}]}}}}
    p = cj.monoid_pair_prim(mon, "M", "F32")
    c.check("monoid: combined worlds follow their branch table",
            (sorted(p.atoms), p.fn({"flag": True})[0], p.fn({"flag": False})[0]), (["flag"], cj.IMPL, cj.NOT))
    reduce_lane = lane("emit", "emit")
    reduce_lane["monoids"]["atoms"] = ["flag"]
    reduce_lane["monoids"]["reduce"] = [{"when": "flag", "mode": "emit", "where": "x:1"},
                                        {"when": "!(flag)", "mode": "expand", "where": "x:2"}]
    m = cj.build_lane_model("laneR", reduce_lane, False)
    c.check("reduce mode: conditional worlds become a fact over the lane's atoms",
            (m.reduce_mode_text, m.reduce_fn({"flag": True}), m.reduce_fn({"flag": False})),
            ("CONDITIONAL", "emit", "expand"))
    c.check("lane not read gives no model", cj.build_lane_model("x", {"status": "NOT_READ"}, False), None)


def case_experiment(c):
    decl = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW r_impl EXPR add TENSOR READ ROWS -",
                                 "PRIMITIVE_CLOSURE ROW r_empty EXPR - TENSOR - ROWS -",
                                 "PRIMITIVE_CLOSURE ROW r_one EXPR add TENSOR READ ROWS -"], {"add": "ADD"})
    plain = "\n".join(header() + ["ROWFACT r_empty F32 MAP -"] + tokens("r_empty", "F32", [("-", "-")]) +
                      ["ROWFACT r_impl F16 MAP -", "ROWFACT r_impl F32 MAP X"] + tokens("r_impl", "F16", [("-", "READ")]) +
                      tokens("r_impl", "F32", [("-", "READ")]) + ["ROWFACT r_one F32 MAP -"] +
                      tokens("r_one", "F32", [("-", "READ")]) + ["ROWFACT r_zzz F32 MAP -"] +
                      tokens("r_zzz", "F32", [("-", "READ")])) + "\n"
    text, counts = cj.experiment_columns(plain, decl)
    rf = cj.parse_row_facts(text)
    c.check("experiment: a row of ONE group gets a ROWEXPR line with the row's closure EXPR list; v15 (F3): a row of several "
            "groups gets none (the closure list is the row-level union, not a group's own list)",
            ([r["items"] for r in rf.rows["r_one"].exprs], [r["dtypes"] for r in rf.rows["r_one"].exprs],
             [r["items"] for r in rf.rows["r_empty"].exprs], rf.rows["r_impl"].exprs),
            ([["ADD"]], [["F32"]], [[]], []))
    c.check("experiment: a row with no closure line gets none; counts", (rf.rows["r_zzz"].exprs, counts),
            ([], {"groups": 2, "rowsWithoutClosure": 1, "lines": 2, "laneLines": 0, "rowStatic": 0,
                  "rowStaticNotDerived": 4, "memberLines": 0, "mappedRows": 0, "memberTwins": 0, "regionLines": 0,
                  "mappedGroups": 0, "rowExprMultiGroup": 1, "rowExprCarried": 0, "monoidNotSynthesized": 0,
                  "templateNotSynthesized": 0, "columnsCarried": 0, "monoidNotSynthesizedRows": 0,
                  "templateNotSynthesizedRows": 0, "columnsNotSynthesizedRows": 0, "rowExprMultiGroupRows": ["r_impl"]}))
    c.check("experiment: the copy keeps the monoid column undeclared", rf.rows["r_impl"].monoids, [])
    text2, counts2 = cj.experiment_columns(plain, decl, monoid_empty=True)
    rf2 = cj.parse_row_facts(text2)
    c.check("experiment: --monoid-empty adds a final-shape ROWMONOID `- -` line per group and presentation",
            ([(r["answer"]["state"], r["laneSetToken"], r["presentation"]) for r in rf2.rows["r_impl"].monoids],
             counts2["lines"]), ([("NONE", "-", "POSITION"), ("NONE", "-", "WHOLE")] * 2, 2 + 10))
    j = cj.join_rows(rf2, {"laneA": models()["laneA"]})
    c.check("experiment: monoid column alone leaves the template column missing",
            (j["r_one"]["lanes"]["laneA"]["verdict"], j["r_one"]["lanes"]["laneA"]["missingColumns"]),
            (cj.COLUMNS_UNDECLARED, ["exprTemplate"]))
    c.check("experiment (F3): the multi-group row's EXPR column stays undeclared",
            (j["r_impl"]["lanes"]["laneA"]["verdict"], j["r_impl"]["lanes"]["laneA"]["missingColumns"]),
            (cj.COLUMNS_UNDECLARED, ["expr", "exprTemplate"]))
    text2, counts2 = cj.experiment_columns(plain, decl, monoid_empty=True, template_empty=True)
    rf2 = cj.parse_row_facts(text2)
    bare = "\n".join(l for l in plain.split("\n") if not l.startswith("ROWFACTS_LANE "))
    text3, counts3 = cj.experiment_columns(bare, decl)
    rf3 = cj.parse_row_facts(text3)
    c.check("experiment: a file without a vocabulary gets the synthesized 16-line ROWFACTS_LANE header (the ten "
            "v3 names, IDIOM_MAX, IDIOM_MIN, IDIOM_MAX_SWAPPED, DEVICE_COMPARISONS_FLUSH, OFFSET_EXPANDED and the "
            "`MAPPED_CALL:*` family line)",
            (counts3["laneLines"], len(rf3.vocab.names), sorted(rf3.vocab.families),
             rf3.vocab.mode["CONTRACT_EXPANDED_FOR_CALL"], rf3.vocab.group["LANE_FOLD_ORDER_HOST_CHUNKS"],
             rf3.vocab.names[0]),
            (16, 15, ["MAPPED_CALL"], "PER_CALL", "FOLD_ORDER", "REDUCE_EXPANDED"))
    c.check("experiment: the four v4 names carry the scope column TYPE, TYPE, TYPE, DEVICE; OFFSET_EXPANDED is TYPE",
            [(n, rf3.vocab.mode[n]) for n in rf3.vocab.names[10:]],
            [("IDIOM_MAX", "TYPE"), ("IDIOM_MIN", "TYPE"), ("IDIOM_MAX_SWAPPED", "TYPE"),
             ("DEVICE_COMPARISONS_FLUSH", "DEVICE"), ("OFFSET_EXPANDED", "TYPE")])
    j = cj.join_rows(rf2, {"laneA": models()["laneA"]})
    c.check("experiment: the copy joins (a row of one group; the multi-group row's EXPR column is undeclared)",
            (j["r_one"]["lanes"]["laneA"]["verdict"], j["r_impl"]["lanes"]["laneA"]["verdict"],
             j["r_impl"]["lanes"]["laneA"]["missingColumns"]), (cj.IMPLEMENTED, cj.COLUMNS_UNDECLARED, ["expr"]))


def case_cli(c):
    c.check("cli: PATH[:CHIP]", [cj.split_spec(s) for s in ("a/b.txt:cuda", "a/b.txt", "/x:y/z.txt")],
            [("a/b.txt", "cuda"), ("a/b.txt", None), ("/x:y/z.txt", None)])
    c.check("cli: an unknown chip suffix is an error", raises(lambda: cj.split_spec("a.txt:gpu"), cj.JoinError)
            is not None, True)
    with tempfile.TemporaryDirectory() as repo:
        d = os.path.join(repo, "libnd4j")
        os.makedirs(d)
        for chip in ("cuda", "cpu"):
            with open(os.path.join(d, "KERNELSPEC_ROW_FACTS.%s.txt" % chip), "w") as f:
                f.write(facts_text(chip))
        args = argparse.Namespace(row_facts=None)
        specs = cj.facts_specs(args, repo)
        c.check("cli: default discovery globs libnd4j/KERNELSPEC_ROW_FACTS.*.txt", [(os.path.basename(p), ch, dis)
                                                                                   for p, ch, dis in specs],
                [("KERNELSPEC_ROW_FACTS.cpu.txt", "cpu", True), ("KERNELSPEC_ROW_FACTS.cuda.txt", "cuda", True)])
        facts = cj.load_facts(specs)
        c.check("cli: facts are keyed by chip", sorted(facts), ["cpu", "cuda"])
        with open(os.path.join(d, "KERNELSPEC_ROW_FACTS.cpu.txt"), "w") as f:
            f.write(facts_text("cuda"))
        try:
            cj.load_facts(cj.facts_specs(args, repo))
            stopped = None
        except cj.RowFactsFileError as exc:
            stopped = exc
        c.check("cli: a facts file whose artifact line disagrees with its name raises RowFactsFileError (no SystemExit)",
                stopped is not None, True)
        c.check("cli: the raise carries the file and the malformed lines", (
            os.path.basename(stopped.path), bool(stopped.errors) and all(e.startswith("line ") for e in stopped.errors),
            isinstance(stopped, cj.RowFactsError)), ("KERNELSPEC_ROW_FACTS.cpu.txt", True, True))
        err_buf = io.StringIO()
        saved_err = sys.stderr
        sys.stderr = err_buf
        try:
            code = cj.main(["--repo", repo, "lane-facts"])
        finally:
            sys.stderr = saved_err
        c.check("cli: main prints the malformed lines and returns 2", (code, "malformed line(s)" in err_buf.getvalue(),
                                                                         "  line " in err_buf.getvalue()), (2, True, True))
        explicit = cj.facts_specs(argparse.Namespace(row_facts=[os.path.join(d, "KERNELSPEC_ROW_FACTS.cuda.txt:cuda"),
                                                                 os.path.join(d, "KERNELSPEC_ROW_FACTS.cpu.txt:cuda")]),
                                  repo)
        c.check("cli: --row-facts is repeatable", [(os.path.basename(p), ch, dis) for p, ch, dis in explicit],
                [("KERNELSPEC_ROW_FACTS.cuda.txt", "cuda", False), ("KERNELSPEC_ROW_FACTS.cpu.txt", "cuda", False)])
        c.check("cli: two files of one chip are an error", raises(lambda: cj.load_facts(explicit), cj.JoinError)
                is not None, True)
        os.remove(os.path.join(d, "KERNELSPEC_ROW_FACTS.cpu.txt"))
        os.remove(os.path.join(d, "KERNELSPEC_ROW_FACTS.cuda.txt"))
        c.check("cli: no facts at all is an error", raises(lambda: cj.facts_specs(args, repo), cj.JoinError)
                is not None, True)


def case_inputs(c):
    repo = os.path.abspath(cj.cs.default_repo())
    files = cj.input_files(repo, [os.path.join(repo, "libnd4j", "KERNELSPEC_ROW_FACTS.cpu.txt")])
    c.check("inputs: the three tools, the SPIR-V traits file and the facts file are listed",
            all(f in files for f in (list(cj.TOOL_FILES) + [cj.SPIRV_TRAITS_FILE,
                                                             "libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt"])), True)
    c.check("inputs: every lane file coverage_source.LOCATORS names is listed",
            all(f in files for e in cj.cs.LOCATORS for f in cj.lane_files(e)), True)
    c.check("inputs: coverage_delegation's own scan files are listed",
            all(f in files for f in ("libnd4j/include/array/DataType.h", "libnd4j/include/array/DataTypeUtils.h")), True)
    c.check("inputs: coverage_source's own reads are listed", "libnd4j/include/graph/kernelspec/KernelExpr.h" in files,
            True)
    c.check("inputs: repo-relative, sorted, unique", (files == sorted(set(files)),
                                                     all(not os.path.isabs(f) for f in files)), (True, True))
    c.check("inputs: every listed file except the not-yet-rendered facts file exists",
            [f for f in files if not os.path.exists(os.path.join(repo, f))
             and f != "libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt"], [])


# ---------------------------------------------------------------------------
# v4: the 6-field ROWEXPR, the DEVICE scope, the idiom and flush facts, the FLUSH rules, the helper providers
# ---------------------------------------------------------------------------
def cells_for(**verdicts):
    """{op: cell} of expression ops: a verdict string, or (verdict, verb)."""
    return dict((op, cell(v if isinstance(v, str) else v[0], "map" if isinstance(v, str) else v[1]))
                for op, v in verdicts.items())


def row6(name, dtypes, kind, token_sets, expr_sets, monoid_sets=None, region="NONE:fixture", extra=(), template="-"):
    """One row block with the 6-field ROWEXPR.  expr_sets: [(laneSet, ops)] for both presentations, or
    {presentation: [(laneSet, ops)]}; monoid_sets: [(laneSet, answer)] for both presentations (default `-` / `-`)."""
    lines = ["ROWFACT %s %s %s -" % (name, dtypes, kind), "ROWREGION %s %s %s" % (name, dtypes, region)]
    lines.extend(extra)
    lines.extend(tokens(name, dtypes, token_sets))
    per = expr_sets if isinstance(expr_sets, dict) else dict((p, expr_sets) for p in ("POSITION", "WHOLE"))
    for p in ("POSITION", "WHOLE"):
        for ls, ops in per.get(p, ()):
            lines.append("ROWEXPR %s %s %s %s %s" % (name, dtypes, p, ls, ops))
        for ls, ans in (monoid_sets or [("-", "-")]):
            lines.append("ROWMONOID %s %s %s %s %s" % (name, dtypes, p, ls, ans))
        lines.append("ROWEXPR_TEMPLATE %s %s %s - %s" % (name, dtypes, p, template))
    return lines


def text_of(blocks, vocab=None, chip="cpu"):
    lines = header(chip, vocab)
    for name in sorted(blocks):
        lines.extend(blocks[name])
    return "\n".join(lines) + "\n"


def one_row(model_, rows_text, row, engine="L"):
    rf = cj.parse_row_facts(rows_text)
    return cj.join_rows(rf, {engine: model_})[row]["lanes"][engine]


def case_rowexpr6(c):
    """Item 1: the 6-field ROWEXPR is its own dtype partition with its own lane-set universe per (row, dtype class,
    presentation); the lookup is like ROWTOKENS / ROWMONOID; a file with neither form lacks the expr column."""
    blocks = {
        "r_idiom": row6("r_idiom", "F32", "MAP", [("-", "READ")], [("-", "ADD,CMP_GT"), ("IDIOM_MAX", "ADD")]),
        "r_pres": row6("r_pres", "F32", "MAP", [("-", "READ")],
                       {"POSITION": [("-", "ADD,CMP_GT"), ("IDIOM_MAX", "ADD")], "WHOLE": [("-", "ADD,CMP_GT")]}),
        "r_none": row6("r_none", "F32", "MAP", [("-", "READ")], []),
    }
    text = text_of(blocks)
    rf = cj.parse_row_facts(text)
    rec = rf.rows["r_idiom"]
    c.check("rowexpr6: the file is in the 6-field form and parses without violations",
            (rf.expr_form, rf.violations, rec.expr_six), ("ROWEXPR6", [], True))
    c.check("rowexpr6: the lookup holds one line per lane set of the (dtype, presentation) universe",
            (sorted(sorted(k) for k in rec.expr_map("F32", "POSITION")), sorted(rec.expr_universe("F32", "WHOLE"))),
            ([[], ["IDIOM_MAX"]], ["IDIOM_MAX"]))
    c.check("rowexpr6: the universe is per presentation (r_pres WHOLE names no condition)",
            (sorted(rf.rows["r_pres"].expr_universe("F32", "POSITION")), sorted(rf.rows["r_pres"].expr_universe(
                "F32", "WHOLE"))), (["IDIOM_MAX"], []))
    c.check("rowexpr6: the line fields are presentation, laneSet and the ops (`-` is no op)",
            [(r["presentation"], r["laneSetToken"], r["items"]) for r in rec.expr_sets[:2]],
            [("POSITION", "-", ["ADD", "CMP_GT"]), ("POSITION", "IDIOM_MAX", ["ADD"])])
    idiom_true = model("idT", "emit", "emit", caps=caps_raw(idioms={"MAX": True}), expr_extra=cells_for(
        CMP_GT="SUPPLIED", SELECT="TRANSLATED"))
    idiom_none = model("idN", "emit", "emit", caps=caps_raw(), expr_extra=cells_for(CMP_GT="SUPPLIED"))
    idiom_probe = model("idP", "emit", "emit", caps=caps_raw(idioms={"MAX": None}),
                        expr_extra=cells_for(CMP_GT="SUPPLIED"))
    r_true = one_row(idiom_true, text, "r_idiom", "idT")
    c.check("rowexpr6: IDIOM_MAX holds, so its subset (which drops CMP_GT) is the looked-up line: IMPLEMENTED",
            (r_true["verdict"], r_true["blockedBy"]), (cj.IMPLEMENTED, []))
    r_none = one_row(idiom_none, text, "r_idiom", "idN")
    c.check("rowexpr6: IDIOM_MAX absent selects the `-` line, whose CMP_GT the lane supplies: NATIVE",
            (r_none["verdict"], [b["primitive"] for b in r_none["blockedBy"]]), (cj.NATIVE, ["EXPR:CMP_GT"]))
    r_probe = one_row(idiom_probe, text, "r_idiom", "idP")
    c.check("rowexpr6: an IDIOM_MAX behind a run-time probe is a named condition evaluated both ways",
            (r_probe["verdict"], r_probe["conditions"]), (cj.CONDITIONAL, ["LANE_CAPABILITY:IDIOM_MAX"]))
    rows_pos = cj.join_rows(rf, {"idT": idiom_true, "idN": idiom_none})
    whole_true = model("wT", "emit", "emit", whole=True, caps=caps_raw(idioms={"MAX": True}),
                       expr_extra=cells_for(CMP_GT="SUPPLIED"))
    c.check("rowexpr6: a WHOLE lane reads the WHOLE universe (r_pres WHOLE has only the `-` line: CMP_GT blocks)",
            (rows_pos["r_pres"]["lanes"]["idT"]["verdict"],
             cj.join_rows(rf, {"wT": whole_true})["r_pres"]["lanes"]["wT"]["verdict"]),
            (cj.IMPLEMENTED, cj.NATIVE))
    c.check("rowexpr6: a row with no ROWEXPR line in a 6-field file is the missing expr column",
            (rows_pos["r_none"]["lanes"]["idT"]["verdict"], rows_pos["r_none"]["lanes"]["idT"]["missingColumns"]),
            (cj.COLUMNS_UNDECLARED, ["expr"]))
    legacy = text_of({"r_old": ["ROWFACT r_old F32 MAP -", "ROWREGION r_old F32 NONE:fixture"] + tokens(
        "r_old", "F32", [("-", "READ")]) + cols("r_old", "F32", expr="ADD")})
    rf4 = cj.parse_row_facts(legacy)
    c.check("rowexpr6: the 4-field per-group form is still accepted and joins as before",
            (rf4.expr_form, rf4.violations, one_row(idiom_true, legacy, "r_old", "idT")["verdict"]),
            ("ROWEXPR4", [], cj.IMPLEMENTED))
    neither = text_of({"r_x": ["ROWFACT r_x F32 MAP -", "ROWREGION r_x F32 NONE:fixture"] + tokens(
        "r_x", "F32", [("-", "READ")]) + monoid_lines("r_x", "F32", "-") + [
        "ROWEXPR_TEMPLATE r_x F32 %s - -" % p for p in ("POSITION", "WHOLE")]})
    rfn = cj.parse_row_facts(neither)
    c.check("rowexpr6: a file with neither form lacks the expr column (COLUMNS_UNDECLARED, never IMPLEMENTED)",
            (rfn.expr_form, one_row(idiom_true, neither, "r_x", "idT")["verdict"],
             one_row(idiom_true, neither, "r_x", "idT")["missingColumns"]),
            (None, cj.COLUMNS_UNDECLARED, ["expr"]))
    mixed_text = text.replace("ROWFACT r_idiom F32 MAP -", "ROWFACT r_idiom F32 MAP -\nROWEXPR r_idiom F32 ADD", 1)
    c.check("rowexpr6: a 4-field line in a 6-field file is a violation (the 6-field form replaces it)",
            [v["message"] for v in cj.parse_row_facts(mixed_text).violations],
            ["4-field ROWEXPR line in a file with the 6-field form (the 6-field form replaces the per-group "
             "4-field form)"])
    bad = text_of({"r_gap": row6("r_gap", "F32", "MAP", [("-", "READ")], [
        ("-", "ADD"), ("IDIOM_MAX", "ADD"), ("IDIOM_MIN", "ADD")])})
    c.check("rowexpr6: a missing line for a lane set of the universe is a violation",
            [v["message"] for v in cj.parse_row_facts(bad).violations],
            ["dtype F32 presentation POSITION has no ROWEXPR line for laneSet IDIOM_MAX&IDIOM_MIN",
             "dtype F32 presentation WHOLE has no ROWEXPR line for laneSet IDIOM_MAX&IDIOM_MIN"])
    two = text.replace("ROWFACT r_idiom F32 MAP -", "ROWFACT r_idiom F32 MAP -\nROWFACT r_idiom F16 MAP SHAPE_SMALL", 1)
    c.check("rowexpr6: a dtype of the row with no ROWEXPR line is a violation",
            [v["message"] for v in cj.parse_row_facts(two).violations if v["message"].endswith("has no ROWEXPR line")],
            ["dtype F16 has no ROWEXPR line"])
    five = text.replace("ROWEXPR r_idiom F32 POSITION - ADD,CMP_GT", "ROWEXPR r_idiom F32 POSITION ADD,CMP_GT", 1)
    c.check("rowexpr6: a 5-field ROWEXPR is malformed",
            [e for e in raises(lambda: cj.parse_row_facts(five), cj.RowFactsError).errors],
            ["line %d: ROWEXPR has 5 fields, expected 6 (row dtypes WHOLE|POSITION laneSet|- exprOps|-) or the "
             "4-field per-group form (row dtypes exprOps)" % (five.split("\n").index(
                 "ROWEXPR r_idiom F32 POSITION ADD,CMP_GT") + 1)])
    unk = text.replace("ROWEXPR r_idiom F32 POSITION IDIOM_MAX ADD", "ROWEXPR r_idiom F32 POSITION IDIOM_MIN2 ADD", 1)
    c.check("rowexpr6: a lane set name outside the vocabulary is malformed",
            [e.split(" (")[0] for e in raises(lambda: cj.parse_row_facts(unk), cj.RowFactsError).errors],
            ["line %d: 'IDIOM_MIN2' is not a LANE condition" % (unk.split("\n").index(
                "ROWEXPR r_idiom F32 POSITION IDIOM_MIN2 ADD") + 1)])
    c.check("rowexpr6: ROWEXPR_TEMPLATE and ROWEXPR parse alike but stay separate columns",
            (len(rec.templates), len(rec.expr_sets)), (2, 4))


def case_flush(c):
    """Items 2 and 3: the DEVICE scope, PER_DEVICE as a named condition, the FLUSH rules (a) and (b), (c)'s label."""
    mm = cells_for(MIN="TRANSLATED", CMP_LT=("SUPPLIED", "supply"), SELECT="TRANSLATED")
    blocks = {
        "r_fm": row6("r_fm", "F32", "MAP", [("-", "READ")], [("-", "MIN"), (cj.FLUSH, "MIN")]),
        "r_fmon": row6("r_fmon", "F32", "REDUCE", [("-", "READ"), ("REDUCE_EXPANDED", "READ")], [("-", "-")],
                       [(ls, "MAX@F32") for ls in ("-", cj.FLUSH, "REDUCE_EXPANDED", "REDUCE_EXPANDED&" + cj.FLUSH)]),
        "r_fmon_arg": row6("r_fmon_arg", "BF16", "REDUCE", [("-", "READ"), ("REDUCE_EXPANDED", "READ")], [("-", "-")],
                           [(ls, "ARGMAX@BFLOAT16") for ls in ("-", cj.FLUSH, "REDUCE_EXPANDED",
                                                              "REDUCE_EXPANDED&" + cj.FLUSH)]),
        "r_fmon_i": row6("r_fmon_i", "I32", "REDUCE", [("-", "READ"), ("REDUCE_EXPANDED", "READ")], [("-", "-")],
                         [(ls, "MAX@I32") for ls in ("-", cj.FLUSH, "REDUCE_EXPANDED", "REDUCE_EXPANDED&" + cj.FLUSH)]),
        "r_fmon_u": row6("r_fmon_u", "F32", "REDUCE", [("-", "READ"), ("REDUCE_EXPANDED", "READ")], [("-", "-")],
                         [(ls, "MAX@UNKNOWN") for ls in ("-", cj.FLUSH, "REDUCE_EXPANDED",
                                                         "REDUCE_EXPANDED&" + cj.FLUSH)]),
    }
    text = text_of(blocks)
    monoids = {"MAX": {"F32": {"verdict": "TRANSLATED"}, "I32": {"verdict": "TRANSLATED"},
                       "UNKNOWN": {"verdict": "TRANSLATED"}},
               "ARGMAX": {"BFLOAT16": {"verdict": "TRANSLATED"}}}

    def lane_(flush, reduce_mode="emit", expr=None):
        return model("L", reduce_mode, "emit", caps=caps_raw(flush=flush), monoids=monoids,
                     expr_extra=expr if expr is not None else mm)

    def rows_for(m):
        rf = cj.parse_row_facts(text)
        return cj.join_rows(rf, {"L": m})

    absent = rows_for(lane_("ABSENT"))
    holds = rows_for(lane_("HOLDS"))
    per = rows_for(lane_("PER_DEVICE"))
    c.check("flush (a): DEVICE_COMPARISONS_FLUSH absent leaves MIN alone",
            (absent["r_fm"]["lanes"]["L"]["verdict"], absent["r_fm"]["lanes"]["L"]["blockedBy"]), (cj.IMPLEMENTED, []))
    c.check("flush (a): when it holds, the MIN composition's CMP_LT is asked of the lane (supplied: NATIVE)",
            (holds["r_fm"]["lanes"]["L"]["verdict"], [b["primitive"] for b in holds["r_fm"]["lanes"]["L"]["blockedBy"]]),
            (cj.NATIVE, ["EXPR:CMP_LT"]))
    c.check("flush (a): PER_DEVICE is the named condition DEVICE_COMPARISONS_FLUSH evaluated both ways",
            (per["r_fm"]["lanes"]["L"]["verdict"], per["r_fm"]["lanes"]["L"]["conditions"]),
            (cj.CONDITIONAL, [cj.FLUSH]))
    ok = rows_for(lane_("HOLDS", expr=cells_for(MIN="TRANSLATED", CMP_LT="TRANSLATED", SELECT="TRANSLATED")))
    comp = rows_for(lane_("HOLDS", expr=cells_for(MIN="COMPOSED", CMP_LT="TRANSLATED", SELECT="TRANSLATED")))
    sup = rows_for(lane_("HOLDS", expr=cells_for(MIN="SUPPLIED", CMP_LT="TRANSLATED", SELECT="TRANSLATED")))
    c.check("flush (a): MIN translated or composed plus the composition's ops is IMPLEMENTED; MIN supplied is not",
            (ok["r_fm"]["lanes"]["L"]["verdict"], comp["r_fm"]["lanes"]["L"]["verdict"],
             sup["r_fm"]["lanes"]["L"]["verdict"]), (cj.IMPLEMENTED, cj.IMPLEMENTED, cj.NATIVE))
    undec = rows_for(lane_("UNDECIDABLE"))
    c.check("flush (a): an undecidable fact is the named condition LANE_CAPABILITY:DEVICE_COMPARISONS_FLUSH",
            (undec["r_fm"]["lanes"]["L"]["verdict"], undec["r_fm"]["lanes"]["L"]["conditions"]),
            (cj.CONDITIONAL, ["LANE_CAPABILITY:" + cj.FLUSH]))
    c.check("flush (b): a float MAX pair on an emitting REDUCE is declined (NATIVE) when the flush holds",
            (holds["r_fmon"]["lanes"]["L"]["verdict"], [(b["primitive"], b["cause"]) for b in
                                                           holds["r_fmon"]["lanes"]["L"]["blockedBy"]]),
            (cj.NATIVE, [("MONOID:MAX@F32", cj.FLUSH)]))
    c.check("flush (b): ... unaffected when the flush is ABSENT", [absent[r]["lanes"]["L"]["verdict"] for r in
                                                                   ("r_fmon", "r_fmon_arg", "r_fmon_i", "r_fmon_u")],
            [cj.IMPLEMENTED] * 4)
    c.check("flush (b): ... CONDITIONAL:DEVICE_COMPARISONS_FLUSH when PER_DEVICE",
            (per["r_fmon"]["lanes"]["L"]["verdict"], per["r_fmon"]["lanes"]["L"]["conditions"]),
            (cj.CONDITIONAL, [cj.FLUSH]))
    c.check("flush (b): ARGMAX over BFLOAT16 and MAX over an UNKNOWN accumulator are float; an I32 accumulator is not",
            [holds[r]["lanes"]["L"]["verdict"] for r in ("r_fmon_arg", "r_fmon_u", "r_fmon_i")],
            [cj.NATIVE, cj.NATIVE, cj.IMPLEMENTED])
    expanded = rows_for(lane_("HOLDS", reduce_mode="expand"))
    ex = expanded["r_fmon"]["lanes"]["L"]
    c.check("flush (b): a held set with REDUCE_EXPANDED is unaffected, and the pair is recorded for (c)",
            (ex["verdict"], ex["expandedFlushPairs"]), (cj.IMPLEMENTED, ["MAX@F32"]))
    c.check("flush (c): an over-claim whose row holds an expanded float pair reads EXPANDED_REDUCE_FLUSH_LEGALITY",
            cj.defect_reading("overClaims", ex, ["TEMPLATE:x"]).split(":")[0], "EXPANDED_REDUCE_FLUSH_LEGALITY")
    c.check("flush (c): an over-claim without such a pair keeps its own reading",
            cj.defect_reading("overClaims", {"expandedFlushPairs": []}, []).split(":")[0], "NO_CENSUS_CAUSE")
    novocab = tuple(v for v in VOCAB if v[0] != cj.FLUSH)
    blocks2 = {"r_nov": row6("r_nov", "F32", "REDUCE", [("-", "READ"), ("REDUCE_EXPANDED", "READ")], [("-", "-")],
                             [(ls, "MAX@F32") for ls in ("-", "REDUCE_EXPANDED")])}
    rf2 = cj.parse_row_facts(text_of(blocks2, vocab=novocab))
    c.check("flush: a vocabulary that does not declare DEVICE_COMPARISONS_FLUSH leaves the monoid alone (rule off)",
            cj.join_rows(rf2, {"L": lane_("HOLDS")})["r_nov"]["lanes"]["L"]["verdict"], cj.IMPLEMENTED)
    # the DEVICE scope and PER_DEVICE as a fact verdict
    vocab = cj.parse_row_facts(text).vocab
    f = lane_("PER_DEVICE").facts(vocab)["conditions"][cj.FLUSH]
    c.check("device scope: the vocabulary entry is DEVICE and the fact PER_DEVICE (unresolved, named)",
            (vocab.mode[cj.FLUSH], f["type"], f["verdict"], f["resolved"]), ("DEVICE", "DEVICE", "PER_DEVICE", "NAMED"))
    c.check("device scope: the other new names are TYPE", [vocab.mode[n] for n in
                                                              ("IDIOM_MAX", "IDIOM_MIN", "IDIOM_MAX_SWAPPED")],
            ["TYPE"] * 3)
    c.check("device scope: PER_DEVICE:<NAME> is the named condition NAME when NAME is in the closed list",
            (cj.named_condition("PER_DEVICE:" + cj.FLUSH), cj.condition_text("PER_DEVICE:" + cj.FLUSH),
             cj.named_condition("PER_DEVICE:SOMETHING"), cj.condition_text("PER_DEVICE:SOMETHING")),
            (cj.FLUSH, cj.FLUSH, "PER_DEVICE", "PER_DEVICE:SOMETHING"))
    src = cj.build_lane_model("L", lane("emit", "emit"), False, None, caps_raw(), "cpu", src_facts(facts={
        cj.LANE_INDEX_BRIDGE: sfact("PER_DEVICE", "set per device")}))
    rec = cj.join_rows(parse_ok(), {"L": src})["r_prereq"]["lanes"]["L"]
    c.check("device scope: coverage_source's PER_DEVICE verdict is accepted and evaluated both ways",
            (src.fact(cj.LANE_INDEX_BRIDGE)["verdict"], rec["verdict"], rec["conditions"]),
            ("PER_DEVICE", cj.CONDITIONAL, ["PER_DEVICE:" + cj.LANE_INDEX_BRIDGE]))
    c.check("device scope: ROWFACTS_LANE accepts DEVICE",
            cj.parse_row_facts(header_text(vocab=(("A", "DEVICE", "-"),)) + "").vocab.mode, {"A": "DEVICE"})


def tree(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def case_source_readers(c):
    """Item 2's own readers on synthetic trees: the idiom registrations, the device profiles and the flush
    composition."""
    lane_src = ("// .mapIdiom(kernelspec::SelectCompareIdiom::MIN_COMMENTED, x)\n"
                "bool probeIsExact() { return true; }\n"
                "void build() {\n"
                "  ExprLaneTable lane = base()\n"
                "      .mapIdiom(kernelspec::SelectCompareIdiom::MAX, kmax)\n"
                "      .mapIdiom(kernelspec::SelectCompareIdiom::MIN, kmin);\n"
                "  if (probeIsExact()) {\n"
                "    lane.mapIdiom(kernelspec::SelectCompareIdiom::MAX_SWAPPED, krelu);\n"
                "  }\n"
                "}\n")
    flush_files = {
        "libnd4j/include/graph/kernelspec/DeviceProfile.h":
            "struct FloatEnvironment {\n  bool arithmeticPreservesSubnormals = true;\n"
            "  bool comparisonsPreserveSubnormals = true;\n  bool preservesInfNan = true;\n};\n",
        "libnd4j/include/graph/cpu/MlxLike.cpp":
            "DeviceProfile build() {\n  DeviceProfile profile;\n  profile.engine = kernelspec::kEngineMlx;\n"
            "  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n  return profile;\n}\n",
        "libnd4j/include/graph/vulkan/VkLike.cpp":
            "DeviceProfile build() {\n  profile.engine = kernelspec::kEngineVulkan;\n"
            "  profile.floatEnvironment.comparisonsPreserveSubnormals = denorms && infnan;\n"
            "  profile.floatEnvironment.preservesInfNan = infnan;\n}\n",
        "libnd4j/include/graph/cpu/ExactLike.cpp":
            "DeviceProfile build() {\n  profile.engine = kernelspec::kEngineExact;\n"
            "  profile.floatEnvironment.comparisonsPreserveSubnormals = true;\n}\n",
        "libnd4j/include/graph/kernelspec/KernelExpr.h":
            "enum class SelectCompareIdiom { NONE, MAX, MIN, MAX_SWAPPED };\n",
        "libnd4j/include/graph/kernelspec/impl/KernelExprMath.cpp":
            "Expr composeMinTernary(ExprGraph&, Expr a, Expr b, int) { return select(a < b, a, b); }\n"
            "Expr composeMaxTernary(ExprGraph&, Expr a, Expr b, int) { return select(a > b, a, b); }\n",
    }
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, flush_files)
        texts = [("lane.cpp", lane_src, cj.cs.strip_comments(lane_src))]
        got = cj.read_idioms(repo, texts)
        f = got["found"]
        c.check("idioms: the enumerators come from KernelExpr.h (NONE excluded)", got["enumerators"],
                ["MAX", "MIN", "MAX_SWAPPED"])
        c.check("idioms: an unconditional .mapIdiom call is True at its file:line (a commented call is ignored)",
                [(x, f[x]["value"], f[x]["where"]) for x in ("MAX", "MIN")],
                [("MAX", True, ["lane.cpp:5"]), ("MIN", True, ["lane.cpp:6"])])
        c.check("idioms: a call inside `if (probe())` is a run-time probe: value None, the probe and its file:line named",
                (f["MAX_SWAPPED"]["value"], f["MAX_SWAPPED"]["where"], "probeIsExact()" in f["MAX_SWAPPED"]["reason"],
                 "(lane.cpp:2)" in f["MAX_SWAPPED"]["reason"], "lane.cpp:8" in f["MAX_SWAPPED"]["reason"]),
                (None, ["lane.cpp:8"], True, True, True))
        raw = {"capabilities": caps_raw()["capabilities"], "idioms": dict(got, laneFiles=1)}
        facts = [cj.own_capability_fact(raw, "IDIOM_" + x) for x in ("MAX", "MIN", "MAX_SWAPPED")]
        c.check("idioms: the facts are HOLDS, HOLDS and UNDECIDABLE (the probe is the detail)",
                [x["verdict"] for x in facts], ["HOLDS", "HOLDS", "UNDECIDABLE"])
        c.check("idioms: an enumerator no call names is ABSENT; a name that is no enumerator is UNDECIDABLE",
                (cj.own_capability_fact(dict(raw, idioms=dict(got, found={}, laneFiles=1)), "IDIOM_MAX")["verdict"],
                 cj.own_capability_fact(raw, "IDIOM_BOGUS")["verdict"],
                 cj.own_capability_fact(dict(raw, idioms=dict(got, laneFiles=0)), "IDIOM_MAX")["verdict"]),
                ("ABSENT", "UNDECIDABLE", "UNDECIDABLE"))
        c.check("idioms: a result without the idiom read answers nothing (None)",
                cj.own_capability_fact(dict(raw, idioms=None), "IDIOM_MAX"), None)
        flush = cj.read_device_flush(repo)
        by = flush["engines"]
        c.check("flush profile: a literal false (mlx) HOLDS, run-time expressions (vulkan) are PER_DEVICE, literal true "
                "is ABSENT", dict((k, by[k]["verdict"]) for k in sorted(by)),
                {"exact": "ABSENT", "mlx": "HOLDS", "vulkan": "PER_DEVICE"})
        c.check("flush profile: the sites are file:line", (by["mlx"]["where"], sorted(by["vulkan"]["where"])),
                (["libnd4j/include/graph/cpu/MlxLike.cpp:4"],
                 ["libnd4j/include/graph/vulkan/VkLike.cpp:3", "libnd4j/include/graph/vulkan/VkLike.cpp:4"]))
        c.check("flush profile: an engine no profile sets keeps the defaults (true: ABSENT), cited",
                (cj.device_flush_fact(flush, "onednn_graph")["verdict"], cj.device_flush_fact(flush, "mlx")["verdict"],
                 cj.device_flush_fact(flush, "onednn_graph")["where"]),
                ("ABSENT", "HOLDS", ["libnd4j/include/graph/kernelspec/DeviceProfile.h:3",
                                     "libnd4j/include/graph/kernelspec/DeviceProfile.h:4"]))
        c.check("flush composition: MIN is select(a < b, a, b), MAX select(a > b, a, b)",
                cj.read_flush_composition(repo), {"MIN": ("CMP_LT", "SELECT"), "MAX": ("CMP_GT", "SELECT")})
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict(flush_files, **{"libnd4j/include/graph/cpu/Bad.cpp":
                                         "void f() { profile.floatEnvironment.preservesInfNan = false; }\n"}))
        c.check("flush profile: an assignment before any `.engine = kEngine<X>` is an error",
                raises(lambda: cj.read_device_flush(repo), cj.JoinError) is not None, True)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict(flush_files, **{"libnd4j/include/graph/kernelspec/DeviceProfile.h":
                                         "struct FloatEnvironment {\n  bool comparisonsPreserveSubnormals = true;\n"
                                         "  bool preservesInfNan = false;\n};\n"}))
        c.check("flush profile: a default of false makes an unset engine HOLD",
                cj.device_flush_fact(cj.read_device_flush(repo), "plain")["verdict"], "HOLDS")
    with tempfile.TemporaryDirectory() as repo:
        # v9 F1: the defaults are read from `struct FloatEnvironment`, not from the first same-named bool of the header
        tree(repo, dict(flush_files, **{"libnd4j/include/graph/kernelspec/DeviceProfile.h":
                                         "struct Earlier {\n  bool comparisonsPreserveSubnormals = false;\n"
                                         "  bool preservesInfNan = false;\n};\n"
                                         "struct FloatEnvironment {\n  bool comparisonsPreserveSubnormals = true;\n"
                                         "  bool preservesInfNan = true;\n};\n"}))
        flush = cj.read_device_flush(repo)
        c.check("v9 F1: read_device_flush takes the FloatEnvironment defaults from that struct, not from an earlier "
                "struct's same-named bool with the opposite default",
                (flush["defaults"], cj.device_flush_fact(flush, "plain")["verdict"],
                 flush["defaultsWhere"]["preservesInfNan"]),
                ({"comparisonsPreserveSubnormals": True, "preservesInfNan": True}, "ABSENT",
                 "libnd4j/include/graph/kernelspec/DeviceProfile.h:7"))
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict(flush_files, **{"libnd4j/include/graph/kernelspec/DeviceProfile.h":
                                         "bool comparisonsPreserveSubnormals = true;\nbool preservesInfNan = true;\n"}))
        c.check("v9 F1: a header with no `struct FloatEnvironment` is refused, never read from a loose bool",
                "struct FloatEnvironment" in str(raises(lambda: cj.read_device_flush(repo), cj.JoinError)), True)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {"libnd4j/include/graph/kernelspec/impl/KernelExprMath.cpp":
                    "Expr composeMinTernary(ExprGraph&, Expr a, Expr b, int) { return a; }\n"})
        c.check("flush composition: a source form the reader does not recognise is an error",
                raises(lambda: cj.read_flush_composition(repo), cj.JoinError) is not None, True)


def case_offset_expanded(c):
    """Item 2 (v5): OFFSET_EXPANDED, the lane's tensor-table mode of OFFSET is expand; the fill-in reader of the same
    shape as REDUCE_EXPANDED, from the lane's tensor cells."""
    def offset_model(offset_cell):
        l = lane("emit", "emit")
        if offset_cell is not None:
            l["tensor"]["OFFSET"] = offset_cell
        return cj.build_lane_model("L", l, False, None, caps_raw(), "cpu")

    got = {}
    for key, oc in (("expand", cell("COMPOSED", "expand")), ("emit", cell("TRANSLATED", "emit")),
                    ("supply", cell("SUPPLIED", "supply")), ("reject", cell("REJECTED", "reject")),
                    ("verdict-only", {"verdict": "COMPOSED", "line": "x.cpp:9"}), ("missing", None)):
        got[key] = offset_model(oc).fact(cj.OFFSET_EXPANDED)
    c.check("offset: an expand cell HOLDS, emit / supply / reject are ABSENT",
            [got[k]["verdict"] for k in ("expand", "emit", "supply", "reject")], ["HOLDS", "ABSENT", "ABSENT", "ABSENT"])
    c.check("offset: a cell stating only a COMPOSED verdict is expand too", got["verdict-only"]["verdict"], "HOLDS")
    c.check("offset: a lane whose table has no OFFSET cell is UNDECIDABLE (not read)", got["missing"]["verdict"],
            "UNDECIDABLE")
    c.check("offset: the fact cites the cell's file:line and says how the table states it",
            (got["expand"]["where"], got["expand"]["detail"], got["expand"]["answeredBy"]),
            (["fixture.cpp:1"], "OFFSET token mode expand (fixture)", "coverage_join"))
    m = offset_model(cell("COMPOSED", "expand"))
    c.check("offset: the lane's facts show offsetMode", m.facts()["offsetMode"], "EXPAND")
    cond = offset_model(cell("COMPOSED", "expand", [(MLX_DEVICE_ATOM, "COMPOSED"), ("!(%s)" % MLX_DEVICE_ATOM, "TRANSLATED")]))
    f = cond.fact(cj.OFFSET_EXPANDED)
    atom = f["atoms"][0] if f["atoms"] else None
    c.check("offset: a CONDITIONAL cell is a CONDITIONAL fact over the named atoms; expand in the matching world only",
            (f["verdict"], atom is not None and bool(f["fn"]({atom: True})), atom is not None and bool(f["fn"]({atom: False}))),
            ("CONDITIONAL", True, False))
    reduce_f = offset_model(cell("COMPOSED", "expand")).fact(cj.REDUCE_EXPANDED)
    c.check("offset: REDUCE_EXPANDED keeps its own reading (the REDUCE mode, no cell citation)",
            (reduce_f["verdict"], reduce_f["detail"], reduce_f["where"]), ("ABSENT", "REDUCE token mode emit", []))
    c.check("offset: the experiment vocabulary declares OFFSET_EXPANDED as a TYPE condition",
            ("OFFSET_EXPANDED", "TYPE", "-") in cj.EXPERIMENT_LANE_VOCABULARY, True)


FLUSH_HEADER = ("struct FloatEnvironment {\n  bool arithmeticPreservesSubnormals = true;\n"
                "  bool comparisonsPreserveSubnormals = true;\n  bool preservesInfNan = true;\n};\n")
FLUSH_REL = "libnd4j/include/graph/cpu/G.cpp"
FLUSH_ASSIGN = "  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n"


def flush_entry(body):
    """The read_device_flush entry of a synthetic `mlx` profile file whose text is `body` (header + engine line
    are not added: the body names its own `.engine =`)."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {"libnd4j/include/graph/kernelspec/DeviceProfile.h": FLUSH_HEADER, FLUSH_REL: body})
        return cj.read_device_flush(repo)["engines"]["mlx"]


def case_flush_guards(c):
    """Item 1 (v5): read_device_flush gives HOLDS only for a provably unconditional top-level assignment of the
    profile function; an assignment behind a preprocessor region, an if / else / switch / loop block or an earlier
    conditional return is PER_DEVICE with the guard named; control_context's own results."""
    head = "DeviceProfile build(Device& device) {\n  DeviceProfile profile;\n  profile.engine = kernelspec::kEngineMlx;\n"
    early = flush_entry(head + "  if (device.type == cpu) {\n    profile.name = \"cpu\";\n    return profile;\n  }\n" +
                        FLUSH_ASSIGN + "  return profile;\n}\n")
    c.check("flush guard: an early return in an if block, then the assignment, is PER_DEVICE naming the guard and lines",
            (early["verdict"], "early return in `if (device.type == cpu)` (%s:4-7)" % FLUSH_REL in early["detail"],
             "conditional, not provably unconditional" in early["detail"], early["where"]),
            ("PER_DEVICE", True, True, [FLUSH_REL + ":8"]))
    pp = flush_entry(head + "#if defined(__APPLE__)\n" + FLUSH_ASSIGN + "#endif\n  return profile;\n}\n")
    c.check("flush guard: an assignment inside #if defined(...) is PER_DEVICE with the #if and its line in the detail",
            (pp["verdict"], "`#if defined(__APPLE__)` (%s:4)" % FLUSH_REL in pp["detail"]), ("PER_DEVICE", True))
    nested = flush_entry(head + "  if (a) {\n    if (b) {\n  " + FLUSH_ASSIGN.lstrip() + "    }\n  }\n  return profile;\n}\n")
    c.check("flush guard: an assignment in nested ifs is PER_DEVICE naming the innermost if",
            (nested["verdict"], "inside `if (b)` (%s:5)" % FLUSH_REL in nested["detail"],
             "inside `if (a)` (%s:4)" % FLUSH_REL in nested["detail"]), ("PER_DEVICE", True, True))
    plain = flush_entry(head + FLUSH_ASSIGN + "  return profile;\n}\n")
    c.check("flush guard: an unconditional top-level assignment HOLDS (no guard in the detail)",
            (plain["verdict"], "conditional" in plain["detail"]), ("HOLDS", False))
    c.check("flush guard: the HOLDS detail still names the property and its file:line",
            plain["detail"], "comparisonsPreserveSubnormals = false (%s:4)" % FLUSH_REL)
    braceless = flush_entry(head + "  if (device.type == cpu) return profile;\n" + FLUSH_ASSIGN + "  return profile;\n}\n")
    c.check("flush guard: a braceless `if (...) return` before the assignment is an early return too",
            (braceless["verdict"], "early return in `if (device.type == cpu)` (%s:4)" % FLUSH_REL in braceless["detail"]),
            ("PER_DEVICE", True))
    pp_return = flush_entry(head + "#if defined(X)\n  return profile;\n#endif\n" + FLUSH_ASSIGN + "}\n")
    c.check("flush guard: a return inside a closed #if region before the assignment is an early return",
            (pp_return["verdict"], "early return in `#if defined(X)` (%s:4)" % FLUSH_REL in pp_return["detail"]),
            ("PER_DEVICE", True))
    pp_else = flush_entry(head + "#ifdef A\n  profile.x = 1;\n#else\n" + FLUSH_ASSIGN + "#endif\n}\n")
    c.check("flush guard: the #else branch of a region is a guard, naming the #if it belongs to",
            (pp_else["verdict"], "`#else (branch of #ifdef A)` (%s:4)" % FLUSH_REL in pp_else["detail"]),
            ("PER_DEVICE", True))
    loop = flush_entry(head + "  for (int i = 0; i < n; ++i) {\n  " + FLUSH_ASSIGN.lstrip() + "  }\n}\n")
    sw = flush_entry(head + "  switch (k) {\n    case 1: {\n  " + FLUSH_ASSIGN.lstrip() + "    }\n  }\n}\n")
    els = flush_entry(head + "  if (a) {\n    x();\n  } else {\n  " + FLUSH_ASSIGN.lstrip() + "  }\n}\n")
    c.check("flush guard: a for loop, a switch and an else block each make the assignment PER_DEVICE",
            [x["verdict"] for x in (loop, sw, els)], ["PER_DEVICE"] * 3)
    c.check("flush guard: the guard text names the loop / switch / else head",
            ("inside `for (int i = 0; i < n; ++i)`" in loop["detail"], "inside `switch (k)`" in sw["detail"],
             "inside `else`" in els["detail"]), (True, True, True))
    other = flush_entry("int other(int x) {\n  if (x) {\n    return 1;\n  }\n  return 2;\n}\n" + head +
                        "  auto f = [&]() {\n    if (z) { return 1; }\n    return 2;\n  };\n" + FLUSH_ASSIGN +
                        "  return profile;\n}\n")
    c.check("flush guard: returns of another function, and of a lambda inside the function, are not early returns",
            (other["verdict"], "conditional" in other["detail"]), ("HOLDS", False))
    literal = flush_entry(head + "  profile.name = \"{ if (x) {\";\n  char c = '{';\n" + FLUSH_ASSIGN + "}\n")
    c.check("flush guard: braces inside string and character literals do not open blocks",
            literal["verdict"], "HOLDS")
    comment = flush_entry(head + "  // if (x) {\n  /* #if Y */\n" + FLUSH_ASSIGN + "}\n")
    c.check("flush guard: a commented-out `if {` or `#if` is not a guard", comment["verdict"], "HOLDS")
    outside = flush_entry("DeviceProfile profile;\nprofile.engine = kernelspec::kEngineMlx;\n" + FLUSH_ASSIGN)
    c.check("flush guard: an assignment outside any function body is not provably unconditional",
            (outside["verdict"], "not inside a function body" in outside["detail"]), ("PER_DEVICE", True))
    ctor = flush_entry("Profile::Profile(int a) : base(a), other(2) const {\n  profile.engine = kernelspec::kEngineMlx;\n" +
                       FLUSH_ASSIGN + "}\n")
    c.check("flush guard: a function head with an initializer list and a qualifier still ends at its brace",
            ctor["verdict"], "HOLDS")
    code = cj.cs.strip_comments(head + "  if (device.type == cpu) {\n    return profile;\n  }\n" + FLUSH_ASSIGN + "}\n")
    got = cj.control_context(code, code, code.index("profile.floatEnvironment"))
    c.check("control_context: (kind, head, first line, last line) of an early return", got,
            [("early-return", "if (device.type == cpu)", 4, 6)])
    c.check("control_context: a statement at the top level of its function has no guard",
            cj.control_context(code, code, code.index("profile.engine")), [])
    c.check("control_context: guard_text writes the early return with its file:line range",
            cj.guard_text("a.cpp", got), "early return in `if (device.type == cpu)` (a.cpp:4-6)")
    build = flush_entry("#if HAVE_X\n" + head + FLUSH_ASSIGN + "}\n#endif\n")
    c.check("flush guard: a region opened before the function brace is a build guard, not a condition: HOLDS, the guard "
            "is reported next to the verdict", (build["verdict"], build["buildGuards"], "conditional" in build["detail"]),
            ("HOLDS", ["build guard `#if HAVE_X` encloses the whole function (%s:1)" % FLUSH_REL], False))
    mlx_shape = flush_entry("#if HAVE_MLX\nDeviceProfile build(Device& device) {\n  DeviceProfile profile;\n"
                            "  profile.engine = kernelspec::kEngineMlx;\n  if (device.type == mx::Device::cpu) {\n"
                            "    profile.hostMemory = true;\n    return profile;\n  }\n#if defined(__APPLE__)\n" +
                            FLUSH_ASSIGN + "#endif\n  return profile;\n}\n#endif\n")
    c.check("flush guard: the MLX shape (build guard, CPU early return, #if __APPLE__) is PER_DEVICE naming all three",
            (mlx_shape["verdict"], "early return in `if (device.type == mx::Device::cpu)` (%s:5-8)" % FLUSH_REL in
             mlx_shape["detail"], "`#if defined(__APPLE__)` (%s:9)" % FLUSH_REL in mlx_shape["detail"],
             "build guard `#if HAVE_MLX` encloses the whole function (%s:1)" % FLUSH_REL in mlx_shape["detail"]),
            ("PER_DEVICE", True, True, True))
    c.check("flush guard: the expanded-reduce over-claim reading speaks of the worlds where the device flushes, "
            "including the flushing branch of a PER_DEVICE lane (not only a HOLDS lane)",
            (lambda r: ("PER_DEVICE lane" in r, "on a flushing device" in r))(
                cj.defect_reading("overClaims", {"expandedFlushPairs": ["MAX@F32"]}, ["TEMPLATE:x"])), (True, False))
    c.check("flush guard: an engine whose only assignment is guarded is not HOLDS in device_flush_fact either",
            cj.device_flush_fact({"engines": {"mlx": early}, "defaults": {}, "defaultsWhere": {}}, "mlx")["verdict"],
            "PER_DEVICE")


ENGINE_H = ("enum Engine {\n  ENGINE_CPU = 0,\n  ENGINE_ONEDNN = 12,\n  ENGINE_ARM = 13,\n  ENGINE_MLIR = 14,\n"
            "  ENGINE_ANY = 99\n};\ninline const char* getEngineName(Engine e) {\n  switch (e) {\n"
            "    case ENGINE_CPU: return \"CPU\";\n    case ENGINE_ONEDNN: return \"oneDNN\";\n"
            "    case ENGINE_ARM: return \"ARM\";\n    case ENGINE_MLIR: return \"MLIR\";\n"
            "    case ENGINE_ANY: return \"ANY\";\n    default: return \"UNKNOWN\";\n  }\n}\n")
ACL_DERIVED_SRC = (
    "// comment: if (row.row == nullptr) return false; if (!row.row->hasBody) { return true; }  is not code\n"
    "bool rowExcludedFromAclDerivedEager(const EagerLaneRow& row, const RegisteredLaneTables& lane) {\n"
    "  if (row.row == nullptr) return false; if (!row.row->hasBody) { /* ADR-0184 */ return row.row->category == "
    "kernelspec::KernelCategory::NORMALIZATION; }\n"
    "  int32_t tensorInput = -1;\n  bool singleTensor = true;\n"
    "  for (const auto& node : row.row->body.nodes()) {\n"
    "    const kernelspec::PrimitiveTranslation translation = lane.exprPrimitive(lane.accessor, node.op);\n"
    "    if (translation == kernelspec::PrimitiveTranslation::NOT_TRANSLATED ||\n"
    "        translation == kernelspec::PrimitiveTranslation::SUPPLIED)\n      return true;\n"
    "    if (node.op != kernelspec::ExprOp::INPUT) continue;\n"
    "    if (tensorInput >= 0 && node.index != tensorInput) singleTensor = false;\n"
    "    tensorInput = node.index;\n  }\n  return singleTensor && tensorInput >= 0;\n}\n"
    "class AclEagerHelper {\n  bool isUsable(Context& block) {\n    NDArray* output = getZ(block, 0);\n"
    "    return armKernelExprUsable(block, _hash, output);\n  }\n};\n"
    "void registerDerivedAclHelpers() { eagerRowsAdmittedOnLane(kernelspec::kEngineAcl, d, f);\n"
    "  for (const auto& row : rows) {\n"
    "    if (op == nullptr || op->getOpDescriptor() == nullptr || op->getOpDescriptor()->getNumberOfOutputs() != 1) {\n"
    "      excluded.push_back(row);\n      continue;\n    }\n"
    "    if (registrator.hasHelper(row.opHash, samediff::ENGINE_ARM)) { skipped.push_back(row); continue; }\n  }\n}\n"
    "const bool p = registerDeferredHelperProvider(\"ACL eager helpers (derived)\", &registerDerivedAclHelpers,\n"
    "                                              DeferredHelperPhase::LANE_COVERAGE);\n")
PROVIDER_FILES = {
    "libnd4j/include/execution/Engine.h": ENGINE_H,
    "libnd4j/include/ops/declarable/platform/mlir/mlirUtils.cpp":
        "#if defined(HAVE_MLIR) && HAVE_MLIR\nstruct H { H() : PlatformHelper(\"x\", samediff::ENGINE_MLIR) {} };\n"
        "void registerDerivedMlirHelpers() { eagerRowsAdmittedOnLane(kernelspec::kEngineCpuMlir, d, f); }\n"
        "const bool p = registerDeferredHelperProvider(\"CPU-MLIR eager helpers\", &registerDerivedMlirHelpers,\n"
        "                                              DeferredHelperPhase::LANE_COVERAGE);\n#endif\n",
    "libnd4j/include/ops/declarable/platform/armcompute/armDerivedEagerHelpers.cpp": ACL_DERIVED_SRC,
    "libnd4j/include/ops/declarable/platform/mkldnn/onednnBackend.cpp":
        "static const bool b = registerDelegationBackendProvider(\"onednn\", samediff::Engine::ENGINE_ONEDNN, &dev,\n"
        "                                                       &ops);\n",
    "libnd4j/include/graph/kernelspec/impl/DelegationBackend.cpp":
        "bool registerDelegationBackendProvider(const char* name) {\n"
        "  return ops::registerDeferredHelperProvider(name, &registerPendingDelegationBackends);\n}\n",
    "libnd4j/include/ops/declarable/platform/generic/add.cpp": "PLATFORM_IMPL(add, ENGINE_CPU) { return 0; }\n",
    "libnd4j/cmake/HelperConfiguration.cmake":
        "    if(HAVE_ARMCOMPUTE)\n        file(GLOB_RECURSE ARMCOMPUTE_SOURCES\n"
        "            ${CMAKE_CURRENT_SOURCE_DIR}/include/ops/declarable/platform/armcompute/*.cpp\n        )\n"
        "    endif()\n",
}


def window_rows():
    """WINDOW rows (they reach the platform-helper decline): every column declared except w_und's ROWEXPR."""
    def win(name, expr, region="NONE:fixture", extra=()):
        lines = ["ROWFACT %s F32 WINDOW -" % name, "ROWREGION %s F32 %s" % (name, region)] + list(extra)
        lines += tokens(name, "F32", [("-", "READ")])
        lines += (["ROWEXPR %s F32 %s" % (name, expr)] if expr else []) + monoid_lines(name, "F32", "-")
        lines += ["ROWEXPR_TEMPLATE %s F32 %s - -" % (name, p) for p in ("POSITION", "WHOLE")]
        return lines

    return {"w_claim": win("w_claim", "ADD", "gemm", ["ROWTYPES w_claim F32 F32 F32"]), "w_cond": win("w_cond", "SIN"),
            "w_impl": win("w_impl", "ADD"), "w_native": win("w_native", "EXP"), "w_und": win("w_und", None)}


def case_helper_providers(c):
    """Item 4: the three deferred providers, and the complete Engine -> name -> provider map."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, PROVIDER_FILES)
        em = cj.read_engine_map(repo)
        by = dict((e["engine"], e) for e in em["engines"])
        c.check("engine map: every samediff::Engine enumerator with its number and getEngineName label",
                [(e["engine"], e["number"], e["label"]) for e in em["engines"]],
                [("ENGINE_CPU", 0, "CPU"), ("ENGINE_ONEDNN", 12, "oneDNN"), ("ENGINE_ARM", 13, "ARM"),
                 ("ENGINE_MLIR", 14, "MLIR"), ("ENGINE_ANY", 99, "ANY")])
        c.check("engine map: provider (i), a delegation backend, serves ENGINE_ONEDNN",
                [(p["kind"], p["provider"], p["phase"]) for p in by["ENGINE_ONEDNN"]["providers"]],
                [("delegation", "onednn", "MAPPED_DELEGATION")])
        c.check("engine map: provider (ii), the CPU-MLIR eager helpers, serves ENGINE_MLIR from lane CpuMlir under "
                "HAVE_MLIR", [(p["kind"], p["provider"], p["phase"], p["laneEngines"], p["guard"]["macro"])
                              for p in by["ENGINE_MLIR"]["providers"]],
                [("lane-coverage", "CPU-MLIR eager helpers", "LANE_COVERAGE", ["CpuMlir"], "HAVE_MLIR")])
        c.check("engine map: provider (iii), the ACL derived eager helpers, serves ENGINE_ARM under the CMake "
                "HAVE_ARMCOMPUTE block", [(p["provider"], p["laneEngines"], p["guard"]["macro"], p["guard"]["where"])
                                          for p in by["ENGINE_ARM"]["providers"]],
                [("ACL eager helpers (derived)", ["Acl"], "HAVE_ARMCOMPUTE", "libnd4j/cmake/HelperConfiguration.cmake:1")])
        c.check("engine map: an engine with no deferred provider lists none; hand-written PLATFORM_IMPL helpers are "
                "counted per engine", [(by["ENGINE_CPU"]["providers"], by["ENGINE_CPU"]["handWrittenPlatformImpl"],
                                        by["ENGINE_ANY"]["handWrittenPlatformImpl"])], [([], 1, 0)])
        c.check("engine map: the generic delegation drain is its own record, not an engine's provider",
                [(p["provider"], p["kind"]) for p in cj._read_deferred_providers(repo, em["enum"])[0]
                 if p["kind"] == "delegation-drain"], [("registerDelegationBackendProvider drain", "delegation-drain")])
        c.check("engine map: the lane-coverage providers are the two LANE_COVERAGE records",
                [p["provider"] for p in em["lanePhaseProviders"]],
                ["ACL eager helpers (derived)", "CPU-MLIR eager helpers"])
        c.check("engine map: a census `engine N` resolves to its enumerator", cj.engine_backends(em, 12),
                ("ENGINE_ONEDNN", ["onednn"]))
    blocks = window_rows()
    rf = cj.parse_row_facts(text_of(blocks))
    ms = {"cpu_mlir": model("cpu_mlir", "emit", "emit"), "acl": model("acl", "emit", "emit"),
          "other": model("other", "emit", "emit", expr_extra=cells_for(EXP=("SUPPLIED", "supply")))}
    ms["cpu_mlir"].flush_composition = ms["acl"].flush_composition
    em = {"registrations": [{"backend": "aclB", "engine": "ENGINE_ARM", "number": 13, "where": "x.cpp:1"}],
          "lanePhaseProviders": [
        {"provider": "CPU-MLIR eager helpers", "phase": "LANE_COVERAGE", "where": "m.cpp:1", "engines": ["ENGINE_MLIR"],
         "laneEngines": ["CpuMlir"], "guard": {"macro": "HAVE_MLIR", "where": "m.cpp:1"}},
        {"provider": "ACL eager helpers (derived)", "phase": "LANE_COVERAGE", "where": "a.cpp:1",
         "engines": ["ENGINE_ARM"], "laneEngines": ["Acl"], "guard": {"macro": "HAVE_ARMCOMPUTE", "where": "c.cmake:1"}}]}
    deleg = {"format": "coverage-delegation/1", "unresolved": [], "backends": {
        "aclB": {"family": "eager", "engine": "acl", "sdkGuard": None, "mappings": [
            {"route": "DELEGATE", "api": "api", "entry": "e", "typeConditions": [], "source": "x.h:1", "semantic": "gemm",
             "computeTypes": ["FLOAT32"], "storageTypes": ["FLOAT32"]}]}}}
    rows = cj.join_rows(rf, ms, deleg, None, em)
    src = lambda r: [(s["label"], s["state"]) for s in rows[r]["platformHelperSources"].get("F32", [])]
    c.check("helpers: a row the provider's lane IMPLEMENTS has a helper that holds, on both derived providers",
            src("w_impl"), [("ENGINE_MLIR", "HOLDS"), ("ENGINE_ARM", "HOLDS")])
    c.check("helpers: a CONDITIONAL lane verdict is a conditional helper", src("w_cond"),
            [("ENGINE_MLIR", "CONDITIONAL"), ("ENGINE_ARM", "CONDITIONAL")])
    c.check("helpers: a COLUMNS_UNDECLARED lane verdict is an undeclared helper", src("w_und"),
            [("ENGINE_MLIR", "UNDECLARED"), ("ENGINE_ARM", "UNDECLARED")])
    c.check("helpers: a row the lane declines (NATIVE) registers no helper", (src("w_native"),
                                                                              rows["w_native"]["platformHelper"]),
            ([], {}))
    c.check("helpers: the ACL derived provider skips a row an ACL delegation backend already claims",
            src("w_claim"), [("aclB", "HOLDS"), ("ENGINE_MLIR", "CONDITIONAL")])
    other = rows["w_impl"]["lanes"]["other"]
    c.check("helpers: the PLATFORM_HELPER condition lists every helper source, with the build guards",
            (other["verdict"], other["conditions"]),
            (cj.CONDITIONAL, ["BUILD:HAVE_ARMCOMPUTE", "BUILD:HAVE_MLIR", "PLATFORM_HELPER:ENGINE_MLIR,ENGINE_ARM"]))
    c.check("helpers: a provider's own lane is not made conditional on its own helper",
            (rows["w_impl"]["lanes"]["cpu_mlir"]["conditions"], rows["w_impl"]["lanes"]["acl"]["conditions"]),
            (["BUILD:HAVE_ARMCOMPUTE", "PLATFORM_HELPER:ENGINE_ARM"], ["BUILD:HAVE_MLIR", "PLATFORM_HELPER:ENGINE_MLIR"]))
    s = cj.run_join(rf, ms, {}, deleg, None, em)["platformHelper"]
    c.check("helpers: the summary counts rows per helper source, derived providers included",
            s["rowsWithHelperPerBackend"], {"aclB": 1, "ENGINE_MLIR": 4, "ENGINE_ARM": 3})
    c.check("helpers: the derived providers are listed with their lane engine and guard",
            [(d["label"], d["laneEngine"], d["guard"]) for d in s["derivedProviders"]],
            [("ENGINE_MLIR", "cpu_mlir", "HAVE_MLIR"), ("ENGINE_ARM", "acl", "HAVE_ARMCOMPUTE")])
    none = cj.join_rows(rf, ms, deleg, None, None)
    c.check("helpers: without an engine map only the delegation providers apply", none["w_impl"]["platformHelper"],
            {})


def case_acl_filters(c):
    """Item 4 (v5): the ACL derived provider's exclusions (armDerivedEagerHelpers.cpp), one case per filter."""
    rel = "libnd4j/include/ops/declarable/platform/armcompute/armDerivedEagerHelpers.cpp"
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, PROVIDER_FILES)
        providers = cj._read_deferred_providers(repo, cj.read_engine_map(repo)["enum"])[0]
        acl = [p for p in providers if p["function"] == "registerDerivedAclHelpers"][0]
        mlir = [p for p in providers if p["function"] == "registerDerivedMlirHelpers"][0]
        filters = acl["filters"]
        c.check("acl filters: each filter is located by its source form, file:line",
                dict((k, v["where"]) for k, v in filters.items()),
                dict((k, "%s:%d" % (rel, n)) for k, n in (("BODYLESS", 3), ("UNTRANSLATED_OR_SUPPLIED", 8),
                                                            ("SINGLE_TENSOR", 12), ("MULTI_OUTPUT", 25),
                                                            ("ALREADY_CLAIMED", 29), ("RUNTIME_USABLE", 20))))
        c.check("acl filters: only the ACL provider carries filters (the CPU-MLIR provider has none)",
                (mlir["filters"], derived_filters_of(acl)), (None, True))
        path = os.path.join(repo, rel)
        with open(path, "r") as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("singleTensor = false", "singleTensor = true"))
        err = raises(lambda: cj._read_deferred_providers(repo, cj.read_engine_map(repo)["enum"]), cj.JoinError)
        c.check("acl filters: a filter whose source form changed is an error naming the filter",
                err is not None and "SINGLE_TENSOR" in str(err), True)
        with open(path, "w") as f:
            f.write(text.replace(
                "if (row.row == nullptr) return false; if (!row.row->hasBody) { /* ADR-0184 */ return row.row->category"
                " == kernelspec::KernelCategory::NORMALIZATION; }",
                "if (row.row == nullptr || !row.row->hasBody) return false;"))
        err = raises(lambda: cj._read_deferred_providers(repo, cj.read_engine_map(repo)["enum"]), cj.JoinError)
        c.check("acl filters: the body-less form before the NORMALIZATION exclusion (a286704f58) is an error naming "
                "BODYLESS, never a stale model", err is not None and "BODYLESS" in str(err), True)
    ms = {"acl": model("acl", "emit", "emit", expr_extra=dict(cells_for(SUB="DERIVED_BY_SEAL"),
                                                              CMP_GT=cell("REJECTED", "reject")))}
    blocks = {
        "m_add": row6("m_add", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "m_exp": row6("m_exp", "F32", "MAP", [("-", "READ")], [("-", "ADD,EXP")]),
        "m_rej": row6("m_rej", "F32", "MAP", [("-", "READ")], [("-", "CMP_GT")]),
        "m_gap": row6("m_gap", "F32", "MAP", [("-", "READ")], [("-", "MUL")]),
        "m_sin": row6("m_sin", "F32", "MAP", [("-", "READ")], [("-", "SIN")]),
        "m_seal": row6("m_seal", "F32", "MAP", [("-", "READ")], [("-", "SUB")]),
        "c_add": row6("c_add", "F32", "CAST", [("-", "READ")], [("-", "EXP")]),
        "w_exp": row6("w_exp", "F32", "WINDOW", [("-", "READ")], [("-", "EXP")]),
        "w_add": row6("w_add", "F32", "WINDOW", [("-", "READ")], [("-", "ADD")]),
    }
    rf = cj.parse_row_facts(text_of(blocks))
    res = dict((n, cj.acl_derived_filter(rf.rows[n], ms["acl"], filters)) for n in blocks)
    ex = dict((n, r["excluded"]) for n, r in res.items())
    cond = dict((n, r["conditions"]) for n, r in res.items())
    both = [cj.ACL_BODY_SINGLE_TENSOR, cj.ACL_ROW_MULTI_OUTPUT]
    c.check("acl filter BODYLESS: a CAST row is body-less, so the two body filters are not asked (an untranslated "
            "SUPPLIED EXP does not exclude it), and never NORMALIZATION; only the output-count condition remains",
            (ex["c_add"], cond["c_add"], res["c_add"]["decidedBy"]["BODYLESS_CATEGORY"]),
            (None, [cj.ACL_ROW_MULTI_OUTPUT], "row kind CAST"))
    c.check("acl filter BODYLESS: a kind that does not state body presence (WINDOW) is the named condition "
            "ACL_ROW_HAS_BODY, and its category the named condition ACL_BODYLESS_NORMALIZATION",
            (cond["w_add"], res["w_add"]["trace"][0]["filter"],
             "named condition ACL_BODYLESS_NORMALIZATION when the row has no body" in
             res["w_add"]["trace"][0]["outcome"]),
            (sorted([cj.ACL_ROW_HAS_BODY, cj.ACL_BODYLESS_NORMALIZATION] + both), "BODYLESS", True))
    c.check("acl filter BODYLESS: a row with a body is not asked its category",
            (cj.ACL_BODYLESS_NORMALIZATION in cond["m_add"], "BODYLESS_CATEGORY" in res["m_add"]["decidedBy"]),
            (False, False))
    c.check("acl filter BODYLESS: a MAP row has a body (no ACL_ROW_HAS_BODY condition)",
            cj.ACL_ROW_HAS_BODY in cond["m_add"], False)
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: a body op the lane SUPPLIES excludes the row",
            (ex["m_exp"], cond["m_exp"], "EXP (SUPPLIED: SUPPLIED)" in res["m_exp"]["trace"][1]["outcome"]),
            (True, [], True))
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: a REJECTED op is NOT_TRANSLATED and excludes the row",
            (ex["m_rej"], "CMP_GT (NOT_TRANSLATED: REJECTED)" in res["m_rej"]["trace"][1]["outcome"]), (True, True))
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: an op the lane table lacks is NOT_TRANSLATED and excludes the row",
            (ex["m_gap"], "MUL (NOT_TRANSLATED: the lane's expression table has no cell)" in
             res["m_gap"]["trace"][1]["outcome"]), (True, True))
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: a translated op and a seal-derived composite do not exclude",
            (ex["m_add"], ex["m_seal"], cond["m_add"], cond["m_seal"]), (None, None, both, both))
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: an op whose translation depends on named conditions is the "
            "condition ACL_PRIMITIVE_TRANSLATION:<OP>", cond["m_sin"],
            sorted(["ACL_PRIMITIVE_TRANSLATION:SIN"] + both))
    c.check("acl filter UNTRANSLATED_OR_SUPPLIED: an untranslated op of a row whose body presence is a named condition "
            "excludes only when the row has a body", (ex["w_exp"], cj.ACL_ROW_HAS_BODY in cond["w_exp"],
                                                       "when the row has a body" in res["w_exp"]["trace"][1]["outcome"]),
            (None, True, True))
    c.check("acl filter SINGLE_TENSOR: the body's INPUT indices are not in the row facts: a named condition for "
            "every body row not already excluded, none for an excluded or body-less one",
            (cj.ACL_BODY_SINGLE_TENSOR in cond["m_add"], cj.ACL_BODY_SINGLE_TENSOR in cond["m_exp"],
             cj.ACL_BODY_SINGLE_TENSOR in cond["c_add"]), (True, False, False))
    c.check("acl filter MULTI_OUTPUT: the descriptor's output count is a named condition on every row the "
            "provider has not already excluded", (cj.ACL_ROW_MULTI_OUTPUT in cond["m_add"],
                                                 cj.ACL_ROW_MULTI_OUTPUT in cond["c_add"],
                                                 cj.ACL_ROW_MULTI_OUTPUT in cond["m_exp"]), (True, True, False))
    c.check("acl filter ALREADY_CLAIMED / RUNTIME_USABLE: traced with their file:line, no effect on exclusion",
            [(t["filter"], t["where"].rsplit(":", 1)[1]) for t in res["m_add"]["trace"][-2:]],
            [("ALREADY_CLAIMED", "29"), ("RUNTIME_USABLE", "20")])
    em = {"registrations": [], "lanePhaseProviders": [
        {"provider": "ACL eager helpers (derived)", "phase": "LANE_COVERAGE", "where": "a.cpp:1",
         "engines": ["ENGINE_ARM"], "laneEngines": ["Acl"], "guard": None, "filters": filters}]}
    rows = cj.join_rows(rf, {"acl": ms["acl"]}, None, None, em)
    got = rows["w_add"]["platformHelperSources"].get("F32", [])
    c.check("acl filters in the join: an admitted WINDOW row's ACL helper is CONDITIONAL on the exclusion conditions, "
            "never HOLDS", [(s["label"], s["state"], s["exclusionConditions"]) for s in got],
            [("ENGINE_ARM", "CONDITIONAL", sorted([cj.ACL_ROW_HAS_BODY, cj.ACL_BODYLESS_NORMALIZATION] + both))])
    c.check("acl filters in the join: the trace of every filter rides on the source record",
            [t["filter"] for t in got[0]["exclusionTrace"]],
            ["BODYLESS", "UNTRANSLATED_OR_SUPPLIED", "SINGLE_TENSOR", "MULTI_OUTPUT", "ALREADY_CLAIMED",
             "RUNTIME_USABLE"])


def derived_filters_of(provider):
    return sorted(provider["filters"]) == ["ALREADY_CLAIMED", "BODYLESS", "MULTI_OUTPUT", "RUNTIME_USABLE",
                                           "SINGLE_TENSOR", "UNTRANSLATED_OR_SUPPLIED"]


def case_claim_causes(c):
    """Item 5: every over- / under-claim row has one cause and says whether the flush explains it."""
    claims = [
        {"direction": "underClaims", "join": cj.KIND_NOT_DECLARED, "class": "KIND_NOT_DECLARED",
         "blockedBy": ["-(UNDECLARED:KIND)"], "closureExprs": ["CMP_GT", "ADD"], "rowExprs": []},
        {"direction": "underClaims", "join": cj.KIND_NOT_DECLARED, "class": "KIND_NOT_DECLARED",
         "blockedBy": ["-(UNDECLARED:KIND)"], "closureExprs": ["ADD"], "rowExprs": []},
        {"direction": "underClaims", "join": cj.NATIVE, "class": "DEFECT", "blockedBy": ["EXPR:CMP_GT(SUPPLIED)"],
         "closureExprs": [], "rowExprs": []},
        {"direction": "underClaims", "join": cj.NATIVE, "class": "DEFECT",
         "blockedBy": ["MONOID:MAX@F32(DEVICE_COMPARISONS_FLUSH)"], "closureExprs": [], "rowExprs": []},
        {"direction": "underClaims", "join": cj.COLUMNS_UNDECLARED, "class": "COLUMNS_UNDECLARED", "blockedBy": [],
         "missingColumns": ["expr"], "closureExprs": ["MIN"], "rowExprs": []},
        {"direction": "overClaims", "join": cj.IMPLEMENTED, "class": "DEFECT", "blockedBy": [],
         "censusCauses": ["NATIVE_SLOT:x"], "closureExprs": [], "rowExprs": []}]
    got = [cj.claim_cause(x) for x in claims]
    c.check("claims: a kind the facts leave undeclared is not the flush, but its closure may hold a flush op (latent)",
            got[:2], [("KIND_NOT_DECLARED:UNDECLARED:KIND", "FLUSH_LATENT_PREDICATE:CMP_GT"),
                      ("KIND_NOT_DECLARED:UNDECLARED:KIND", "FLUSH_NOT_INVOLVED")])
    c.check("claims: a blocked float predicate or flush-declined monoid pair is explained by the flush",
            [g[1].split(":")[0] for g in got[2:4]], ["FLUSH_EXPLAINS"] * 2)
    c.check("claims: missing columns and an over-claim's census cause",
            [got[4], got[5]], [("COLUMNS_UNDECLARED:expr", "FLUSH_LATENT_MIN_MAX:MIN"),
                               ("census:NATIVE_SLOT", "FLUSH_NOT_INVOLVED")])
    both = {"direction": "underClaims", "join": cj.KIND_NOT_DECLARED, "class": "KIND_NOT_DECLARED",
            "blockedBy": ["-(UNDECLARED:KIND)"], "closureExprs": ["CMP_LT", "MAX"], "kinds": ["SCAN"]}
    c.check("claims: a closure holding both a predicate and a MIN / MAX is its own latent class",
            cj.claim_cause(both)[1], "FLUSH_LATENT_PREDICATE_AND_MIN_MAX:CMP_LT,MAX")
    table = cj.claim_cause_table(claims + [both])
    c.check("claims: the table counts per (cause | flush class) per direction, and under-claims per kind",
            (sum(table["underClaims"].values()), sum(table["overClaims"].values()),
             table["underClaims"]["KIND_NOT_DECLARED:UNDECLARED:KIND | FLUSH_LATENT_PREDICATE"],
             table["underClaimsByKind"]), (6, 1, 1, {"-": 5, "SCAN": 1}))


def static_text(blocks, statics, vocab=None):
    """text_of(blocks) with one ROWSTATIC line (the text after the row name) appended to the block of each row in
    `statics`."""
    return text_of(dict((n, list(b) + (["ROWSTATIC %s %s" % (n, statics[n])] if n in statics else []))
                        for n, b in blocks.items()), vocab)


def violations_of(text):
    """[(row, line, message)] of the structural findings of one facts text."""
    return [(v["row"], v["line"], v["message"]) for v in cj.parse_row_facts(text).violations]


def acl_filters_of_tree():
    """The ACL derived provider's filters read from the synthetic source tree."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, PROVIDER_FILES)
        providers = cj._read_deferred_providers(repo, cj.read_engine_map(repo)["enum"])[0]
        return [p for p in providers if p["function"] == "registerDerivedAclHelpers"][0]["filters"]


ROWSTATIC_FORM = "ROWSTATIC: %d fields, expected 5 (ROWSTATIC row BODY=<yes|no> BODY_INPUTS=<n|-> OUTPUTS=<n>)"


def case_rowstatic_parse(c):
    """v6 item 1: the ROWSTATIC line kind and its validation (every finding is a violation with a line number)."""
    blocks = {"a_map": row6("a_map", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
              "b_cast": row6("b_cast", "F32", "CAST", [("-", "READ")], [("-", "ADD")])}
    good = {"a_map": "BODY=yes BODY_INPUTS=2 OUTPUTS=1", "b_cast": "BODY=no BODY_INPUTS=- OUTPUTS=2"}
    text = static_text(blocks, good)
    lines = text.split("\n")
    ln = lambda s: lines.index(s) + 1
    rf = cj.parse_row_facts(text)
    c.check("rowstatic: a valid file has no violation; one record per row, dtype-independent, with its line",
            (rf.violations, rf.has_rowstatic, rf.rows["a_map"].static, rf.rows["b_cast"].static),
            ([], True, {"body": True, "bodyInputs": 2, "outputs": 1,
                        "line": ln("ROWSTATIC a_map BODY=yes BODY_INPUTS=2 OUTPUTS=1")},
             {"body": False, "bodyInputs": None, "outputs": 2,
              "line": ln("ROWSTATIC b_cast BODY=no BODY_INPUTS=- OUTPUTS=2")}))
    plain = cj.parse_row_facts(text_of(blocks))
    c.check("rowstatic: a file with no ROWSTATIC line keeps today's behavior (no violation, no record)",
            (plain.violations, plain.has_rowstatic, plain.rows["a_map"].static), ([], False, None))
    c.check("rowstatic: the ROWSTATIC lines do not take part in the row ordering (one at the end is fine)",
            cj.parse_row_facts(static_text(blocks, good) + "ROWSTATIC a_map BODY=yes BODY_INPUTS=1 OUTPUTS=1\n"
                               ).violations[0]["message"], "ROWSTATIC: row a_map repeats line %d" % ln(
                "ROWSTATIC a_map BODY=yes BODY_INPUTS=2 OUTPUTS=1"))

    def one(static_a, tail=()):
        t = static_text(blocks, dict(good, a_map=static_a) if static_a is not None else {"b_cast": good["b_cast"]}) + \
            "".join(x + "\n" for x in tail)
        return t.split("\n"), violations_of(t)

    def lineno(ls, s):
        return ls.index(s) + 1

    ls, v = one("BODY=yes OUTPUTS=1")
    c.check("rowstatic: a field count other than 5 is a violation with its line (and no second `no ROWSTATIC` finding)",
            v, [("a_map", lineno(ls, "ROWSTATIC a_map BODY=yes OUTPUTS=1"), ROWSTATIC_FORM % 4)])
    ls, v = one("BODY=maybe BODY_INPUTS=2 OUTPUTS=1")
    c.check("rowstatic: BODY must be yes or no", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=maybe BODY_INPUTS=2 OUTPUTS=1"),
        "ROWSTATIC: BODY must be yes or no, got 'maybe'")])
    ls, v = one("BODY=yes OUTPUTS=1 BODY_INPUTS=2")
    c.check("rowstatic: the fields come in the order BODY, BODY_INPUTS, OUTPUTS", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=yes OUTPUTS=1 BODY_INPUTS=2"),
        "ROWSTATIC: field 'OUTPUTS=1' is not BODY_INPUTS=<value>")])
    ls, v = one("BODY=yes BODY_INPUTS=x OUTPUTS=1")
    c.check("rowstatic: BODY_INPUTS is a count or `-`", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=yes BODY_INPUTS=x OUTPUTS=1"),
        "ROWSTATIC: BODY_INPUTS must be a count or -, got 'x'")])
    ls, v = one("BODY=yes BODY_INPUTS=2 OUTPUTS=-1")
    c.check("rowstatic: OUTPUTS is a count", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=yes BODY_INPUTS=2 OUTPUTS=-1"),
        "ROWSTATIC: OUTPUTS must be a count, got '-1'")])
    ls, v = one("BODY=yes BODY_INPUTS=2 OUTPUTS=")
    c.check("rowstatic: an empty value is malformed", [x[2] for x in v],
            ["ROWSTATIC: field 'OUTPUTS=' is not OUTPUTS=<value>"])
    ls, v = one("BODY=yes BODY_INPUTS=- OUTPUTS=1")
    c.check("rowstatic: BODY_INPUTS `-` with BODY=yes is a violation", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=yes BODY_INPUTS=- OUTPUTS=1"),
        "ROWSTATIC: BODY_INPUTS is - but BODY=yes (the count is `-` exactly when BODY=no)")])
    ls, v = one("BODY=no BODY_INPUTS=2 OUTPUTS=1")
    c.check("rowstatic: a BODY_INPUTS count with BODY=no is a violation", v, [(
        "a_map", lineno(ls, "ROWSTATIC a_map BODY=no BODY_INPUTS=2 OUTPUTS=1"),
        "ROWSTATIC: BODY_INPUTS=2 but BODY=no (the count is `-` exactly when BODY=no)")])
    ls, v = one(good["a_map"], ["ROWSTATIC a_map BODY=yes BODY_INPUTS=1 OUTPUTS=1"])
    c.check("rowstatic: a duplicate row is a violation naming the first line", v, [(
        "a_map", len(ls) - 1, "ROWSTATIC: row a_map repeats line %d" % lineno(
            ls, "ROWSTATIC a_map BODY=yes BODY_INPUTS=2 OUTPUTS=1"))])
    ls, v = one(good["a_map"], ["ROWSTATIC ghost BODY=no BODY_INPUTS=- OUTPUTS=1"])
    c.check("rowstatic: a ROWSTATIC row with no ROWFACT group is a violation", v, [(
        "ghost", len(ls) - 1, "ROWSTATIC: row has no ROWFACT group")])
    ls, v = one(None)
    c.check("rowstatic: a row with ROWFACT groups and no ROWSTATIC, once the file carries any, is a violation", v, [(
        "a_map", lineno(ls, "ROWFACT a_map F32 MAP -"),
        "ROWSTATIC: row has ROWFACT groups but no ROWSTATIC line (the file carries ROWSTATIC lines, so every row "
        "needs one)")])
    ls, v = one(good["a_map"], ["ROWSTATIC $bad BODY=no BODY_INPUTS=- OUTPUTS=1"])
    c.check("rowstatic: a malformed row name is a violation, never a parse error", [x[2] for x in v],
            ["ROWSTATIC: malformed row name '$bad'"])
    c.check("rowstatic: a malformed line decides nothing",
            cj.parse_row_facts(static_text(blocks, dict(good, a_map="BODY=yes BODY_INPUTS=x OUTPUTS=1"))).rows[
                "a_map"].static, None)
    c.check("rowstatic: zero counts are valid (a constant body has no INPUT; a descriptor can declare no output)",
            cj.parse_row_facts(static_text(blocks, dict(good, a_map="BODY=yes BODY_INPUTS=0 OUTPUTS=0"))).rows[
                "a_map"].static["bodyInputs"], 0)


def case_rowstatic_acl(c):
    """v6 item 1: the three ACL derived-helper conditions decided by ROWSTATIC, one case per decision path; named
    conditions when the file has no ROWSTATIC; the exclusionTrace and the deciding field kept."""
    filters = acl_filters_of_tree()
    ms = {"acl": model("acl", "emit", "emit", expr_extra=dict(cells_for(SUB="DERIVED_BY_SEAL"),
                                                              CMP_GT=cell("REJECTED", "reject")))}
    blocks = {
        "s_one": row6("s_one", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "s_two": row6("s_two", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "s_multi": row6("s_multi", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "s_zero": row6("s_zero", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "s_cast": row6("s_cast", "F32", "CAST", [("-", "READ")], [("-", "EXP")]),
        "s_castn": row6("s_castn", "F32", "CAST", [("-", "READ")], [("-", "EXP")]),
        "s_win_body": row6("s_win_body", "F32", "WINDOW", [("-", "READ")], [("-", "EXP")]),
        "s_win_none": row6("s_win_none", "F32", "WINDOW", [("-", "READ")], [("-", "EXP")]),
        "s_map_none": row6("s_map_none", "F32", "MAP", [("-", "READ")], [("-", "ADD")]),
        "s_sin": row6("s_sin", "F32", "MAP", [("-", "READ")], [("-", "SIN")]),
        "s_sin_one": row6("s_sin_one", "F32", "MAP", [("-", "READ")], [("-", "SIN")]),
        "s_exp_one": row6("s_exp_one", "F32", "MAP", [("-", "READ")], [("-", "EXP")]),
    }
    statics = {
        "s_one": "BODY=yes BODY_INPUTS=1 OUTPUTS=1", "s_two": "BODY=yes BODY_INPUTS=2 OUTPUTS=1",
        "s_multi": "BODY=yes BODY_INPUTS=2 OUTPUTS=2", "s_zero": "BODY=yes BODY_INPUTS=2 OUTPUTS=0",
        "s_cast": "BODY=no BODY_INPUTS=- OUTPUTS=1", "s_castn": "BODY=no BODY_INPUTS=- OUTPUTS=3",
        "s_win_body": "BODY=yes BODY_INPUTS=3 OUTPUTS=1", "s_win_none": "BODY=no BODY_INPUTS=- OUTPUTS=1",
        "s_map_none": "BODY=no BODY_INPUTS=- OUTPUTS=1", "s_sin": "BODY=yes BODY_INPUTS=2 OUTPUTS=1",
        "s_sin_one": "BODY=yes BODY_INPUTS=1 OUTPUTS=1", "s_exp_one": "BODY=yes BODY_INPUTS=1 OUTPUTS=1"}
    text = static_text(blocks, statics)
    lines = text.split("\n")
    rf = cj.parse_row_facts(text)
    c.check("rowstatic acl: the fixture file is valid", rf.violations, [])

    def at(row):
        return "(line %d)" % (lines.index("ROWSTATIC %s %s" % (row, statics[row])) + 1)

    res = dict((n, cj.acl_derived_filter(rf.rows[n], ms["acl"], filters)) for n in blocks)
    ex = dict((n, r["excluded"]) for n, r in res.items())
    cond = dict((n, r["conditions"]) for n, r in res.items())
    by = dict((n, r["decidedBy"]) for n, r in res.items())
    c.check("rowstatic acl SINGLE_TENSOR: BODY_INPUTS == 1 excludes the row (decided by the field, no named "
            "condition); BODY_INPUTS == 2 does not",
            (ex["s_one"], cond["s_one"], by["s_one"]["SINGLE_TENSOR"], ex["s_two"], cond["s_two"],
             by["s_two"]["SINGLE_TENSOR"]),
            (True, [], "ROWSTATIC BODY_INPUTS=1 " + at("s_one"), False, [], "ROWSTATIC BODY_INPUTS=2 " + at("s_two")))
    c.check("rowstatic acl MULTI_OUTPUT: OUTPUTS != 1 (2 and 0) excludes the row; OUTPUTS == 1 does not",
            (ex["s_multi"], by["s_multi"]["MULTI_OUTPUT"], ex["s_zero"], by["s_zero"]["MULTI_OUTPUT"],
             by["s_two"]["MULTI_OUTPUT"]),
            (True, "ROWSTATIC OUTPUTS=2 " + at("s_multi"), True, "ROWSTATIC OUTPUTS=0 " + at("s_zero"),
             "ROWSTATIC OUTPUTS=1 " + at("s_two")))
    c.check("rowstatic acl BODYLESS: BODY=no is body-less (the body filters are not asked: an untranslated SUPPLIED "
            "EXP does not exclude), whatever the kind says", (ex["s_cast"], cond["s_cast"],
                                                              by["s_cast"]["UNTRANSLATED_OR_SUPPLIED"],
                                                              by["s_cast"]["SINGLE_TENSOR"]),
            (False, [], "ROWSTATIC BODY=no " + at("s_cast"), "ROWSTATIC BODY=no " + at("s_cast")))
    c.check("rowstatic acl BODYLESS: a MAP row with BODY=no is body-less (ROWSTATIC wins over the kind), and the MAP "
            "kind does not state its category: ACL_BODYLESS_NORMALIZATION; a CAST row with OUTPUTS=3 is still excluded "
            "by MULTI_OUTPUT",
            (ex["s_map_none"], cond["s_map_none"], by["s_map_none"]["BODYLESS"],
             by["s_map_none"]["BODYLESS_CATEGORY"], ex["s_castn"]),
            (None, [cj.ACL_BODYLESS_NORMALIZATION], "ROWSTATIC BODY=no " + at("s_map_none"),
             "named condition ACL_BODYLESS_NORMALIZATION", True))
    c.check("rowstatic acl BODYLESS: a WINDOW row (the kind does not state a body) has the body ROWSTATIC states: "
            "BODY=yes and an untranslated SUPPLIED op excludes it; BODY=no is not asked the body filters, its category "
            "is ACL_BODYLESS_NORMALIZATION; no ACL_ROW_HAS_BODY",
            (ex["s_win_body"], ex["s_win_none"], cond["s_win_none"], cj.ACL_ROW_HAS_BODY in cond["s_win_body"],
             by["s_win_body"]["UNTRANSLATED_OR_SUPPLIED"]),
            (True, None, [cj.ACL_BODYLESS_NORMALIZATION], False,
             "the lane's expression cells against the row's ROWEXPR ops"))
    c.check("rowstatic acl: a translation that depends on named conditions stays the only condition",
            (ex["s_sin"], cond["s_sin"]), (None, ["ACL_PRIMITIVE_TRANSLATION:SIN"]))
    c.check("rowstatic acl: a decided exclusion holds whatever the translation condition says",
            (ex["s_sin_one"], cond["s_sin_one"], ex["s_exp_one"]), (True, [], True))
    c.check("rowstatic acl: the per-filter trace is kept, each entry names what decided it",
            [(t["filter"], t["decidedBy"]) for t in res["s_two"]["trace"]],
            [("BODYLESS", "ROWSTATIC BODY=yes " + at("s_two")),
             ("UNTRANSLATED_OR_SUPPLIED", "the lane's expression cells against the row's ROWEXPR ops"),
             ("SINGLE_TENSOR", "ROWSTATIC BODY_INPUTS=2 " + at("s_two")),
             ("MULTI_OUTPUT", "ROWSTATIC OUTPUTS=1 " + at("s_two")),
             ("ALREADY_CLAIMED", "no effect on exclusion"),
             ("RUNTIME_USABLE", "named condition PLATFORM_HELPER")])
    c.check("rowstatic acl: the trace outcome states the field and the count",
            [t["outcome"] for t in res["s_one"]["trace"] if t["filter"] in ("SINGLE_TENSOR",)],
            ["ROWSTATIC BODY_INPUTS=1 %s: the body has one distinct INPUT index; excluded" % at("s_one")])
    # no ROWSTATIC in the file: the conditions stay the named conditions (never a guess)
    named_rf = cj.parse_row_facts(text_of(dict((n, blocks[n]) for n in ("s_two", "s_cast", "s_win_body"))))
    named = dict((n, cj.acl_derived_filter(named_rf.rows[n], ms["acl"], filters)) for n in named_rf.rows)
    both = [cj.ACL_BODY_SINGLE_TENSOR, cj.ACL_ROW_MULTI_OUTPUT]
    c.check("rowstatic acl: without ROWSTATIC the three conditions stay named (MAP: body from the kind; CAST: no "
            "body; WINDOW: ACL_ROW_HAS_BODY and ACL_BODYLESS_NORMALIZATION)",
            (named["s_two"]["conditions"], named["s_cast"]["conditions"], named["s_win_body"]["conditions"],
             named["s_two"]["decidedBy"]["SINGLE_TENSOR"], named["s_win_body"]["decidedBy"]["BODYLESS"]),
            (both, [cj.ACL_ROW_MULTI_OUTPUT], sorted([cj.ACL_ROW_HAS_BODY, cj.ACL_BODYLESS_NORMALIZATION] + both),
             "named condition ACL_BODY_SINGLE_TENSOR", "named condition ACL_ROW_HAS_BODY"))
    # a file with ROWSTATIC for one row only: the other row has a violation and stays named, never guessed
    part_rf = cj.parse_row_facts(static_text(dict((n, blocks[n]) for n in ("s_two", "s_one")),
                                             {"s_two": statics["s_two"]}))
    c.check("rowstatic acl: a row without its ROWSTATIC line in such a file is a violation and keeps the named "
            "conditions", ([v["row"] for v in part_rf.violations],
                           cj.acl_derived_filter(part_rf.rows["s_one"], ms["acl"], filters)["conditions"]),
            (["s_one"], both))
    # in the join: the source record carries the deciding fields; an excluded row keeps its evidence
    jb = {"w_keep": row6("w_keep", "F32", "WINDOW", [("-", "READ")], [("-", "ADD")]),
          "w_one": row6("w_one", "F32", "WINDOW", [("-", "READ")], [("-", "ADD")]),
          "w_multi": row6("w_multi", "F32", "WINDOW", [("-", "READ")], [("-", "ADD")])}
    jst = {"w_keep": "BODY=yes BODY_INPUTS=2 OUTPUTS=1", "w_one": "BODY=yes BODY_INPUTS=1 OUTPUTS=1",
           "w_multi": "BODY=yes BODY_INPUTS=2 OUTPUTS=2"}
    jrf = cj.parse_row_facts(static_text(jb, jst))
    em = {"registrations": [], "lanePhaseProviders": [
        {"provider": "ACL eager helpers (derived)", "phase": "LANE_COVERAGE", "where": "a.cpp:1",
         "engines": ["ENGINE_ARM"], "laneEngines": ["Acl"], "guard": None, "filters": filters}]}
    rows = cj.join_rows(jrf, {"acl": ms["acl"]}, None, None, em)
    keep = rows["w_keep"]["platformHelperSources"].get("F32", [])
    c.check("rowstatic acl in the join: a WINDOW row ROWSTATIC does not exclude has an ACL helper that HOLDS (no "
            "exclusion condition), with the deciding fields on the source record",
            [(s["label"], s["state"], s["exclusionConditions"], sorted(s["exclusionDecidedBy"]),
              len(s["exclusionTrace"])) for s in keep],
            [("ENGINE_ARM", "HOLDS", [], ["BODYLESS", "MULTI_OUTPUT", "SINGLE_TENSOR", "UNTRANSLATED_OR_SUPPLIED"], 6)])
    c.check("rowstatic acl in the join: BODY_INPUTS == 1 and OUTPUTS != 1 register no helper; the evidence stays in "
            "helperExclusions", (rows["w_one"]["platformHelper"], rows["w_multi"]["platformHelper"],
                                 [("SINGLE_TENSOR", rows["w_one"]["helperExclusions"]["ENGINE_ARM"]["decidedBy"][
                                     "SINGLE_TENSOR"])],
                                 rows["w_multi"]["helperExclusions"]["ENGINE_ARM"]["decidedBy"]["MULTI_OUTPUT"].split(" (")[0],
                                 "helperExclusions" in rows["w_keep"]),
            ({}, {}, [("SINGLE_TENSOR", "ROWSTATIC BODY_INPUTS=1 (line %d)" % (
                static_text(jb, jst).split("\n").index("ROWSTATIC w_one %s" % jst["w_one"]) + 1))],
             "ROWSTATIC OUTPUTS=2", False))


MAPPED_MODEL_ROW = "r_map"


def mapped_model(name, facts, vocab=None):
    """A lane L with the fixture lane's cells (ADD translated, EXP supplied) and the given coverage_source lane
    facts ({name: sfact}); None facts: no source record."""
    return cj.build_lane_model(name, lane("emit", "emit"), False, None, caps_raw(), "cpu",
                               None if facts is None else src_facts(facts=facts))


# v7: a MAPPED_CALL member is a DEVICE predicate with its own vocabulary line.  Two members of the CONTRACT/1 region
# part (api.a@1 needing MATRIX_UNIT, api.b@3 needing MATRIX_UNIT and INT8) and the row r_map that has that part.
MA = "MAPPED_CALL:CONTRACT/1:api.a:ENTRY_A"
MB = "MAPPED_CALL:CONTRACT/1:api.b:ENTRY_B"
MEMBER_LINES = {MA: "ROWFACTS_LANE %s DEVICE api=api.a@1 caps=MATRIX_UNIT numerics=EXACT" % MA,
                MB: "ROWFACTS_LANE %s DEVICE api=api.b@3 caps=MATRIX_UNIT,INT8 numerics=EXACT" % MB}
PART_CONTRACT = ("ROWREGION_PART r_map F32 0 CONTRACT/1",)


def mapped_rows(expr_sets=None, name="r_map", region="CONTRACT/1", part=PART_CONTRACT):
    extra = tuple(p.replace("r_map", name) for p in part)
    return {name: row6(name, "F32", "MAP", [("-", "READ")],
                       expr_sets or [("-", "ADD,EXP"), (MA, "-")], region=region, extra=extra)}


def mapped_text(members=(MA, MB), rows=None, lines=None, family=None):
    """A facts file whose vocabulary is PLAIN_VOCAB, an optional `MAPPED_CALL:*` family line (`family`: its type), the
    given member lines (or the raw `lines`) and the rows."""
    head = ["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu"] + vocab_lines(PLAIN_VOCAB)
    if family:
        head.append("ROWFACTS_LANE MAPPED_CALL:* %s -" % family)
    head.extend(lines if lines is not None else [MEMBER_LINES[m] for m in members])
    out = list(head)
    blocks = rows or mapped_rows()
    for name in sorted(blocks):
        out.extend(blocks[name])
    return "\n".join(out) + "\n"


def member_errors(line):
    return raises(lambda: cj.parse_row_facts(mapped_text(lines=[line])), cj.RowFactsError).errors


def case_mapped_call_vocab(c):
    """v7 items 1 and 2: the member line (DEVICE predicate), its validation, the laneSet / member-line rule and the
    row matching (a member only on a row whose ROWREGION_PART key is its regionKey)."""
    text = mapped_text()
    lines = text.split("\n")
    rf = cj.parse_row_facts(text)
    mem = rf.vocab.members[MA]
    c.check("mapped call: a member line is a DEVICE vocabulary entry with no group; its attributes come from its line",
            (rf.violations, MA in rf.vocab.names, rf.vocab.mode[MA], rf.vocab.group[MA], mem["regionKey"], mem["api"],
             mem["entry"], mem["revision"], mem["caps"], mem["numerics"], mem["line"] == lines.index(MEMBER_LINES[MA]) + 1,
             rf.vocab.members[MB]["caps"]),
            ([], True, "DEVICE", None, "CONTRACT/1", "api.a", "ENTRY_A", 1, ("MATRIX_UNIT",), "EXACT", True,
             ("MATRIX_UNIT", "INT8")))
    c.check("mapped call: the laneSet that names the member is registered and canonical (member order = line order)",
            ([t["laneSetToken"] for t in rf.rows["r_map"].expr_sets],
             cj._lane_set_text(frozenset([MB, MA, cj.OFFSET_EXPANDED]), rf.vocab)),
            (["-", MA, "-", MA], "OFFSET_EXPANDED&%s&%s" % (MA, MB)))
    c.check("mapped call: caps `-` is no capability; the member description carries the attributes",
            (cj.parse_row_facts(mapped_text(lines=[MEMBER_LINES[MA].replace("caps=MATRIX_UNIT", "caps=-")])).vocab.members[
                MA]["caps"], [d["member"]["api"] for d in rf.vocab.describe() if "member" in d]), ((), ["api.a", "api.b"]))
    for kind in ("TYPE", "DEVICE", "PER_CALL"):
        fam = cj.parse_row_facts(mapped_text(members=(), family=kind, rows=mapped_rows([("-", "ADD")], region="NONE:x",
                                                                                         part=())))
        c.check("mapped call: a `MAPPED_CALL:*` family line of kind %s is accepted and declares nothing by itself" % kind,
                (fam.violations, sorted(fam.vocab.families), fam.vocab.members), ([], ["MAPPED_CALL"], {}))
    c.check("mapped call: the member name charset is widened to `/` and `:`; the name is exactly four `:` parts",
            [cj.mapped_member_parts(n) for n in (MA, "MAPPED_CALL:conv", "MAPPED_CALL:a:b", "MAPPED_CALL:a:b:c:d",
                                                  "MAPPED_CALL::api:E", "MAPPED_CALL:K/1:api:", "OTHER:K/1:api:E")],
            [("CONTRACT/1", "api.a", "ENTRY_A"), None, None, None, None, None, None])
    c.check("mapped call: a name with a missing / extra / empty part is a malformed member name",
            [("malformed ROWFACTS_LANE member name" in member_errors(
                "ROWFACTS_LANE %s DEVICE api=api.a@1 caps=- numerics=EXACT" % n)[0]) for n in (
                "MAPPED_CALL:conv", "MAPPED_CALL:K/1:api.a", "MAPPED_CALL:K/1:api.a:E:X", "MAPPED_CALL:K/1::E")],
            [True] * 4)
    cases = (("api in the name differs from api=", "api.a@1", "names api api.a but api= says api.z",
              MEMBER_LINES[MA].replace("api.a@1", "api.z@1")),
             ("revision 0", "", "integer revision > 0", MEMBER_LINES[MA].replace("api.a@1", "api.a@0")),
             ("revision not an integer", "", "integer revision > 0", MEMBER_LINES[MA].replace("api.a@1", "api.a@x")),
             ("no revision", "", "integer revision > 0", MEMBER_LINES[MA].replace("api.a@1", "api.a")),
             ("unknown capability", "", "not distinct DeviceCapability names",
              MEMBER_LINES[MA].replace("MATRIX_UNIT", "MATRIX_UNITS")),
             ("repeated capability", "", "not distinct DeviceCapability names",
              MEMBER_LINES[MA].replace("MATRIX_UNIT", "INT8,INT8")),
             ("type TYPE", "", "type must be DEVICE", MEMBER_LINES[MA].replace(" DEVICE ", " TYPE ")),
             ("numerics", "", "must be numerics=", MEMBER_LINES[MA].replace("EXACT", "SLOPPY")),
             ("field count", "", "has 5 fields, expected 6", MEMBER_LINES[MA].replace(" numerics=EXACT", "")))
    for label, _x, expect, line in cases:
        errs = member_errors(line)
        c.check("mapped call: malformed member line (%s) is a parse error naming it" % label,
                (len(errs), expect in errs[0]), (1, True))
    dup = mapped_text(lines=[MEMBER_LINES[MA], MEMBER_LINES[MA]])
    c.check("mapped call: a repeated member line is a parse error",
            "repeats line" in raises(lambda: cj.parse_row_facts(dup), cj.RowFactsError).errors[0], True)
    undeclared = mapped_text(members=())
    first = next(i for i, l in enumerate(undeclared.split("\n"), 1) if MA in l)
    c.check("mapped call: a laneSet member with no member line is a violation (once, at its first use) and a family "
            "line does not declare it",
            (violations_of(undeclared), [v[2] for v in violations_of(mapped_text(members=(), family="DEVICE"))]),
            ([("-", first, "MAPPED_CALL member %s is used in a laneSet but the file has no `ROWFACTS_LANE %s DEVICE "
                           "api=<api>@<revision> caps=<names|-> numerics=<EXACT|APPROX_TRANSCENDENTAL|FLUSHES_SUBNORMALS>`"
                           " member line" % (MA, MA))],
             ["MAPPED_CALL member %s is used in a laneSet but the file has no `ROWFACTS_LANE %s DEVICE api=<api>@"
              "<revision> caps=<names|-> numerics=<EXACT|APPROX_TRANSCENDENTAL|FLUSHES_SUBNORMALS>` member line" % (MA, MA)]))
    c.check("mapped call: a two-part v6 member `MAPPED_CALL:conv` in a laneSet is not a LANE condition",
            "is not a LANE condition" in raises(lambda: cj.parse_row_facts(mapped_text(rows=mapped_rows(
                [("-", "ADD"), ("MAPPED_CALL:conv", "-")]))), cj.RowFactsError).errors[0], True)
    wrong_key = mapped_text(rows=mapped_rows(region="NONE:x", part=()))
    other_key = mapped_text(rows=mapped_rows(part=("ROWREGION_PART r_map F32 0 CALIBRATED_CONTRACT/1",)))
    for label, t, keys in (("no region part", wrong_key, "none"), ("another region key", other_key, "CALIBRATED_CONTRACT/1")):
        got = [v[2] for v in violations_of(t)]
        c.check("mapped call: a member on a row with %s is a violation (row matching)" % label,
                (len(got), all("has no ROWREGION_PART CONTRACT/1" in g and "the row's parts: %s" % keys in g
                                for g in got)), (2, True))
    c.check("mapped call: a member on a row whose ROWREGION_PART key is its regionKey is no violation",
            violations_of(text), [])
    live = cj.read_device_capabilities(cj.cs.default_repo())
    c.check("mapped call: DEVICE_CAPABILITIES is the DeviceCapability enum of the source", tuple(live), cj.DEVICE_CAPABILITIES)
    out_of_order = mapped_text(rows=mapped_rows([("-", "ADD"), (MA, "ADD"), (MB, "ADD"), (MB + "&" + MA, "-")]))
    c.check("mapped call: a laneSet that is not in canonical order is a violation",
            sorted(set(v[2] for v in violations_of(out_of_order))),
            ["ROWEXPR laneSet %s&%s is not canonical (expected %s&%s)" % (MB, MA, MA, MB)])


CAP_FIELD = {"FP16": ("bool", "fp16"), "BF16": ("bool", "bf16"), "FP8": ("bool", "fp8"), "FP64": ("bool", "fp64"),
             "INT64": ("bool", "int64"), "INT8": ("bool", "int8"), "STORAGE16": ("bool", "storage16"),
             "SUBGROUP": ("bool", "subgroups"), "ATOMICS": ("bool", "atomics"), "MATRIX_UNIT": ("nonempty",
                                                                                              "matrixUnitTypes"),
             "STORAGE8": ("bool", "storage8"), "INT8_DOT": ("bool", "int8Dot")}


def fprofile(pid, apis=(), caps=("MATRIX_UNIT", "INT8"), runtime_caps=None, apis_runtime=None, origin="canonical"):
    """A declared profile (read_declared_profiles' shape): `apis` [(name, revision | None, guard text)], `caps` the
    capabilities that hold, `runtime_caps` {cap: guard text} the guarded / runtime-valued ones (value None)."""
    fields = {}
    for cap, (_k, field) in CAP_FIELD.items():
        guard = (runtime_caps or {}).get(cap)
        fields[field] = {"value": None if guard else cap in caps, "reason": "fixture %s" % cap if not guard else guard,
                         "guards": guard or "", "where": "fx.cpp:9"}
    return {"id": pid, "where": "fx.cpp:1", "origin": origin, "fields": fields, "note": "",
            "apis": [{"api": a, "apiExpr": a, "revision": r, "revisionExpr": str(r), "guards": g, "where": "fx.cpp:%d" % (
                20 + i)} for i, (a, r, g) in enumerate(apis)], "apisRuntime": apis_runtime}


def declared_of(engine, profiles):
    return {"engines": {cj._engine_key(engine): {"canonical": list(profiles), "registered": []}}, "unread": [],
            "capabilities": list(cj.DEVICE_CAPABILITIES), "capabilityFields": dict(CAP_FIELD), "files": []}


def profile_model(name, facts, profiles):
    """A lane `name` whose model carries the given lane facts and the declared `profiles` (None: not read)."""
    m = mapped_model(name, facts)
    m.cap_raw = dict(m.cap_raw, profiles=None if profiles is None else declared_of(name, profiles))
    return m


def case_mapped_call_profiles(c):
    """v7 items 3 and 4: one member evaluated on one declared profile (hasApi(api, revision) && !lacks(caps)), the
    numerics labels, and the aggregation over an engine's profiles (the census's best verdict)."""
    ma = {"api": "api.a", "revision": 1, "caps": ("MATRIX_UNIT",), "numerics": "EXACT"}
    mb = {"api": "api.b", "revision": 3, "caps": ("MATRIX_UNIT", "INT8"), "numerics": "EXACT"}
    decl = declared_of("L", [])
    ev = lambda m, p: cj.evaluate_member(decl, m, p)["verdict"]
    both = fprofile("p_both", [("api.a", 1, ""), ("api.b", 3, "")])
    c.check("profile rule: hasApi and every cap holds -> HOLDS (the profile table: exact name and revision match)",
            (ev(ma, both), ev(mb, both)), ("HOLDS", "HOLDS"))
    c.check("profile rule: a revision other than the member's, or an api the profile does not list -> ABSENT",
            (ev(ma, fprofile("p", [("api.a", 2, "")])), ev(ma, fprofile("p", [("api.b", 1, "")])),
             ev(ma, fprofile("p", []))), (cj.PV_ABSENT,) * 3)
    lacking = cj.evaluate_member(decl, mb, fprofile("p", [("api.b", 3, "")], caps=("MATRIX_UNIT",)))
    c.check("profile rule: a capability the profile lacks (DeviceProfile::lacks) -> ABSENT, naming it",
            (lacking["verdict"], "p lacks INT8" in lacking["detail"]), (cj.PV_ABSENT, True))
    guarded = fprofile("p_g", [("api.a", 1, "inside `if (v == 25)` (fx.cpp:7)")])
    got = cj.evaluate_member(decl, ma, guarded)
    c.check("profile rule: a guarded api entry is CONDITIONAL carrying its guard text, never HOLDS",
            (got["verdict"], "inside `if (v == 25)` (fx.cpp:7)" in got["detail"]), (cj.PV_CONDITIONAL, True))
    got = cj.evaluate_member(decl, ma, fprofile("p_c", [("api.a", 1, "")], runtime_caps={"MATRIX_UNIT": "fp16 = has()"}))
    c.check("profile rule: a runtime-valued capability is CONDITIONAL carrying its expression and guard",
            (got["verdict"], "MATRIX_UNIT" in got["detail"], "fp16 = has()" in got["detail"]), (cj.PV_CONDITIONAL, True, True))
    c.check("profile rule: a lacked capability wins over a runtime-valued one (the member never holds there)",
            ev(mb, fprofile("p", [("api.b", 3, "")], caps=(), runtime_caps={"INT8": "x"})), cj.PV_ABSENT)
    c.check("profile rule: apis assigned from a runtime expression is CONDITIONAL; a revision given by an expression "
            "too",
            (ev(ma, fprofile("p", [], apis_runtime={"expr": "avail()", "where": "fx.cpp:3", "guards": ""})),
             ev(ma, fprofile("p", [("api.a", None, "")]))), (cj.PV_CONDITIONAL, cj.PV_CONDITIONAL))
    for numerics, want in (("EXACT", cj.PV_HOLDS), ("APPROX_TRANSCENDENTAL", cj.PV_NUMERICS),
                           ("FLUSHES_SUBNORMALS", cj.PV_STRUCTURAL)):
        c.check("profile rule: numerics %s is reported, not evaluated: a structurally holding member is %s" % (
            numerics, want), ev(dict(ma, numerics=numerics), both), want)
    c.check("profile rule: a guard (CONDITIONAL) wins over the numerics label",
            ev(dict(ma, numerics="FLUSHES_SUBNORMALS"), guarded), cj.PV_CONDITIONAL)
    agg = lambda *vs: cj.aggregate_profile_verdicts([{"verdict": v} for v in vs])
    c.check("profile rule: the engine cell takes the best verdict over its profiles (HOLDS > CONDITIONAL > "
            "NUMERICS_PERMISSION > STRUCTURAL_ONLY > ABSENT); no profile is ABSENT",
            (agg("ABSENT", "CONDITIONAL", "HOLDS"), agg("ABSENT", "STRUCTURAL_ONLY", "CONDITIONAL"),
             agg("STRUCTURAL_ONLY", "NUMERICS_PERMISSION"), agg("ABSENT", "STRUCTURAL_ONLY"), agg("ABSENT"), agg()),
            ("HOLDS", "CONDITIONAL", "NUMERICS_PERMISSION", "STRUCTURAL_ONLY", "ABSENT", "ABSENT"))
    two = cj.member_profile_verdicts(declared_of("L", [both, fprofile("p_none")]), ma, "L")
    c.check("profile rule: member_profile_verdicts lists one verdict per coverage profile of the engine, in order",
            [(v["profile"], v["verdict"]) for v in two], [("p_both", "HOLDS"), ("p_none", "ABSENT")])
    c.check("profile rule: an engine with no profile source has no verdicts",
            cj.member_profile_verdicts(declared_of("L", []), ma, "other"), [])


def case_mapped_call_lane(c):
    """v7 items 4 and 5: the lane side (the lane model lists the member HOLDS: the lane maps the part) and the device
    side (the member holds on a profile), through LaneModel.fact, the join and the facts rendering."""
    rf = cj.parse_row_facts(mapped_text())
    vocab = rf.vocab
    holds_p = fprofile("p_hold", [("api.a", 1, "")])
    guard_p = fprofile("p_guard", [("api.a", 1, "inside `if (v == 25)` (fx.cpp:7)")])
    none_p = fprofile("p_none")
    listed = {MA: sfact("HOLDS")}
    held = profile_model("held", listed, [none_p, holds_p])
    guarded = profile_model("guarded", listed, [none_p, guard_p])
    nothing = profile_model("nothing", listed, [none_p])
    approx_rf = cj.parse_row_facts(mapped_text(lines=[MEMBER_LINES[MA].replace("EXACT", "APPROX_TRANSCENDENTAL"),
                                                     MEMBER_LINES[MB]]))
    flush_rf = cj.parse_row_facts(mapped_text(lines=[MEMBER_LINES[MA].replace("EXACT", "FLUSHES_SUBNORMALS"),
                                                    MEMBER_LINES[MB]]))
    approx = profile_model("approx", listed, [holds_p])
    flush = profile_model("flush", listed, [holds_p])
    absent = profile_model("absent", {MA: sfact("ABSENT")}, [holds_p])
    unlisted = profile_model("unlisted", {MB: sfact("HOLDS")}, [holds_p])
    undecided = profile_model("undecided", {cj.LANE_INDEX_BRIDGE: sfact("HOLDS")}, [holds_p])
    no_src = profile_model("nosrc", None, [holds_p])
    per_call = profile_model("percall", {MA: sfact("PER_CALL")}, [holds_p])
    per_device = profile_model("perdev", {MA: sfact("PER_DEVICE")}, [holds_p])
    unread = profile_model("unread", listed, None)
    for m in (held, guarded, nothing, absent, unlisted, undecided, no_src, per_call, per_device, unread):
        m.bind_members(vocab)
    approx.bind_members(approx_rf.vocab)
    flush.bind_members(flush_rf.vocab)
    f = lambda m: m.fact(MA)
    c.check("mapped call lane: the lane lists the member and one profile holds -> HOLDS (the lane's answer, per-profile "
            "verdicts attached; the best verdict wins like the census cell)",
            (f(held)["verdict"], f(held)["answeredBy"], cj.fact_value(f(held), MA, "cpu"), f(held)["best"],
             [(v["profile"], v["verdict"]) for v in f(held)["profiles"]]),
            ("HOLDS", "coverage_source", True, "HOLDS", [("p_none", "ABSENT"), ("p_hold", "HOLDS")]))
    c.check("mapped call lane: only a guarded profile -> PER_DEVICE (a named condition carrying the guard), never HOLDS",
            (f(guarded)["verdict"], cj.fact_value(f(guarded), MA, "cpu"), f(guarded)["best"],
             "if (v == 25)" in f(guarded)["detail"] or "if (v == 25)" in f(guarded)["profiles"][1]["detail"]),
            ("PER_DEVICE", None, "CONDITIONAL", True))
    c.check("mapped call lane: no profile holds -> ABSENT", (f(nothing)["verdict"], f(nothing)["best"]), ("ABSENT", "ABSENT"))
    c.check("mapped call lane: numerics APPROX_TRANSCENDENTAL -> the named condition NUMERICS_PERMISSION:"
            "APPROX_TRANSCENDENTAL; FLUSHES_SUBNORMALS -> STRUCTURAL_ONLY (never HOLDS)",
            [(m.fact(MA)["verdict"], m.fact(MA)["best"], m.fact(MA).get("atom"), cj.fact_value(m.fact(MA), MA, "cpu"))
             for m in (approx, flush)],
            [("PER_DEVICE", "NUMERICS_PERMISSION", "NUMERICS_PERMISSION:APPROX_TRANSCENDENTAL", None),
             ("PER_DEVICE", "STRUCTURAL_ONLY", "STRUCTURAL_ONLY:FLUSHES_SUBNORMALS", None)])
    c.check("mapped call lane: the two numerics atoms are the named conditions APPROX_TRANSCENDENTAL and "
            "DEVICE_COMPARISONS_FLUSH and keep their full text",
            [(cj.named_condition(a), cj.condition_text(a)) for a in (cj.NUMERICS_ATOM, cj.STRUCTURAL_ATOM)],
            [("APPROX_TRANSCENDENTAL", cj.NUMERICS_ATOM), (cj.FLUSH, cj.STRUCTURAL_ATOM)])
    c.check("mapped call lane: a listed ABSENT member is ABSENT; a family the model carries and a member it does not "
            "list is ABSENT; PER_CALL / PER_DEVICE members pass through as conditions",
            [(f(absent)["verdict"]), (f(unlisted)["verdict"], unlisted.carries_family("MAPPED_CALL")),
             (f(per_call)["verdict"]), (f(per_device)["verdict"])],
            ["ABSENT", ("ABSENT", True), "PER_CALL", "PER_DEVICE"])
    c.check("mapped call lane: a model that lists no member (today's lane facts, or no source record) is UNDECIDABLE "
            "(the v6 rule stays); so are profiles that were not read",
            [(f(m)["verdict"], cj.fact_value(f(m), MA, "cpu")) for m in (undecided, no_src, unread)],
            [("UNDECIDABLE", None)] * 3)
    c.check("mapped call lane: the lane facts carry the member's attributes and per-profile verdicts",
            (held.facts(vocab)["conditions"][MA]["member"], [(p["profile"], p["verdict"]) for p in held.facts(vocab)[
                "conditions"][MA]["profileVerdicts"]], held.facts(vocab)["conditions"][MA]["best"],
             held.facts(vocab)["conditions"][MA]["resolved"]),
            ({"api": "api.a", "revision": 1, "caps": ["MATRIX_UNIT"], "numerics": "EXACT", "regionKey": "CONTRACT/1",
              "entry": "ENTRY_A"}, [("p_none", "ABSENT"), ("p_hold", "HOLDS")], "HOLDS", "HOLDS"))
    rows = cj.join_rows(rf, {"held": held, "guarded": guarded, "nothing": nothing, "absent": absent,
                             "undecided": undecided, "percall": per_call, "perdev": per_device})["r_map"]["lanes"]
    c.check("mapped call join: the line whose set holds the member has no part sources: when a profile holds it the "
            "part is covered by the lane's API mapping (IMPLEMENTED); with no holding profile the line without it is "
            "walked (EXP is supplied: NATIVE)",
            [(n, rows[n]["verdict"], [b["primitive"] for b in rows[n]["blockedBy"]]) for n in ("held", "nothing", "absent")],
            [("held", cj.IMPLEMENTED, []), ("nothing", cj.NATIVE, ["EXPR:EXP"]), ("absent", cj.NATIVE, ["EXPR:EXP"])])
    c.check("mapped call join: a guarded member is the named condition PER_DEVICE:<member>; an undecided member the "
            "named condition LANE_CAPABILITY:<member>; PER_CALL / PER_DEVICE lane facts are conditions too",
            [(n, rows[n]["verdict"], rows[n]["conditions"]) for n in ("guarded", "undecided", "percall", "perdev")],
            [("guarded", cj.CONDITIONAL, ["PER_DEVICE:" + MA]), ("undecided", cj.CONDITIONAL, ["LANE_CAPABILITY:" + MA]),
             ("percall", cj.CONDITIONAL, ["LANE_CAPABILITY:" + MA]), ("perdev", cj.CONDITIONAL, ["PER_DEVICE:" + MA])])
    ar = cj.join_rows(approx_rf, {"approx": approx})["r_map"]["lanes"]["approx"]
    fr = cj.join_rows(flush_rf, {"flush": flush})["r_map"]["lanes"]["flush"]
    c.check("mapped call join: the numerics conditions decide the row as named conditions",
            [(ar["verdict"], ar["conditions"]), (fr["verdict"], fr["conditions"])],
            [(cj.CONDITIONAL, [cj.NUMERICS_ATOM]), (cj.CONDITIONAL, [cj.STRUCTURAL_ATOM])])
    # one staged part mapped on one lane, walked on another: a row with two parts (a walks EXP, b walks ADD); the
    # line whose set holds a member has that part's sources empty (the other part is still walked)
    two = {"r_two": row6("r_two", "F32", "MAP", [("-", "READ")], [
        ("-", "ADD,EXP"), (MA, "ADD"), (MB, "EXP"), (MA + "&" + MB, "-")], region="CONTRACT/1",
        extra=("ROWREGION_PART r_two F32 0 CONTRACT/1",))}
    two_rf = cj.parse_row_facts(mapped_text(rows=two))
    pa = fprofile("p", [("api.a", 1, ""), ("api.b", 3, "")])
    lanes = {"maps_a": profile_model("maps_a", {MA: sfact("HOLDS")}, [pa]),
             "maps_b": profile_model("maps_b", {MB: sfact("HOLDS")}, [pa]),
             "maps_both": profile_model("maps_both", {MA: sfact("HOLDS"), MB: sfact("HOLDS")}, [pa]),
             "maps_none": profile_model("maps_none", {"MAPPED_CALL:K/1:z:Z": sfact("HOLDS")}, [pa]),
             "no_family": profile_model("no_family", {}, [pa])}
    got = cj.join_rows(two_rf, lanes)["r_two"]["lanes"]
    c.check("mapped call join: part a (EXP, supplied by the lane) mapped on one lane and walked on another: the lane "
            "that maps a walks only part b's ADD (IMPLEMENTED); the lane that maps b and walks a is blocked by EXP; "
            "mapping both walks nothing; mapping neither walks both",
            [(n, got[n]["verdict"], [b["primitive"] for b in got[n]["blockedBy"]]) for n in (
                "maps_a", "maps_b", "maps_both", "maps_none")],
            [("maps_a", cj.IMPLEMENTED, []), ("maps_b", cj.NATIVE, ["EXPR:EXP"]), ("maps_both", cj.IMPLEMENTED, []),
             ("maps_none", cj.NATIVE, ["EXPR:EXP"])])
    c.check("mapped call join: a lane that lists no member has its members as named conditions (the row is "
            "conditional on part a's: only a flips the verdict, since b's line walks the supplied EXP)",
            (got["no_family"]["verdict"], got["no_family"]["conditions"]),
            (cj.CONDITIONAL, ["LANE_CAPABILITY:" + MA]))
    acl_member = "MAPPED_CALL:CONTRACT/1:acl.neon.x:E"
    acl_text = mapped_text(lines=["ROWFACTS_LANE %s DEVICE api=acl.neon.x@5 caps=MATRIX_UNIT numerics=EXACT" % acl_member],
                           rows=mapped_rows([("-", "ADD,EXP"), (acl_member, "-")]))
    acl_rf = cj.parse_row_facts(acl_text)
    ass = profile_model("acl", {}, [fprofile("p_acl", [("acl.neon.x", 5, "")])])
    other = profile_model("other", {}, [fprofile("p_acl", [("acl.neon.x", 5, "")])])
    plain = profile_model("acl", {}, [fprofile("p_acl", [("acl.neon.x", 5, "")])])
    n = cj.assume_lane_maps({"acl": ass, "other": other}, acl_rf)
    ass.bind_members(acl_rf.vocab)
    plain.bind_members(acl_rf.vocab)
    c.check("mapped call lane: --assume-lane-maps takes a member of the lane's api prefix as listed by that lane only "
            "(an experiment: no lane reader lists the members yet); without it the member is UNDECIDABLE",
            (n, sorted(ass.assumed_maps), sorted(other.assumed_maps), ass.fact(acl_member)["verdict"],
             plain.fact(acl_member)["verdict"]), (1, [acl_member], [], "HOLDS", "UNDECIDABLE"))


def mapped_census(lanes):
    """A census whose every lane declines r_map (NATIVE)."""
    return ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES %s" % ",".join(lanes), "COVERAGE_EXPECTED r_map F32"] + [
        "COVERAGE_ROW %s r_map NATIVE compiled=0 nativeRegion=0 dtypes=1" % lane_ for lane_ in lanes] + [
        "COVERAGE %s r_map F32 DECLINE TOKEN_MISSING:X no" % lane_ for lane_ in lanes]


def case_mapped_call_crosscheck(c):
    """v7 item 5: the blanket NAMED_CONDITION:MAPPED_CALL class stays only for a nnapi / acl cell whose member the lane
    model does not list; a member with a profile evaluation is decided (HOLDS: a claim; guarded: the generic
    AGREE_UNDER_CONDITION; no profile holds: walked)."""
    rf = cj.parse_row_facts(mapped_text())
    census = cj.parse_census(mapped_census(("nnapi", "acl", "laneA")))
    named = [("api.a", 1, "inside `if (v)` (fx.cpp:7)")]   # a profile that can hold the member (guarded)
    ms = {"nnapi": profile_model("nnapi", {}, [fprofile("p", named)]),
          "acl": profile_model("acl", {cj.LANE_INDEX_BRIDGE: sfact("HOLDS")}, [fprofile("p", named)]),
          "laneA": profile_model("laneA", {}, [fprofile("p", named)])}
    rows = cj.join_rows(rf, ms, None, census.expected)
    report = cj.crosscheck(rows, ms, census, rf, None, None)
    # the same row on an nnapi lane whose model carries the family (the member is not listed: ABSENT, walked, NATIVE)
    ms2 = {"nnapi": profile_model("nnapi", {MB: sfact("HOLDS")}, [fprofile("p")])}
    census2 = cj.parse_census(mapped_census(("nnapi",)))
    rows2 = cj.join_rows(rf, ms2, None, census2.expected)
    report2 = cj.crosscheck(rows2, ms2, census2, rf, None, None)
    # a lane that lists the member: its profile evaluation decides it (guarded: conditional; no profile holds: walked)
    ms3 = {"nnapi": profile_model("nnapi", {MA: sfact("HOLDS")}, [fprofile("p", [("api.a", 1, "inside `if (v)` (fx.cpp:7)")])]),
           "acl": profile_model("acl", {MA: sfact("HOLDS")}, [fprofile("p")])}
    census3 = cj.parse_census(mapped_census(("nnapi", "acl")))
    rows3 = cj.join_rows(rf, ms3, None, census3.expected)
    report3 = cj.crosscheck(rows3, ms3, census3, rf, None, None)
    # v8: a lane whose engine owns no profile that names the member's api cannot hold the member (lane-maps AND
    # hasApi: false AND unknown is false), so its cell is not conditional on it
    ms4 = {"laneB": profile_model("laneB", {}, [fprofile("p")]), "laneC": profile_model("laneC", {}, [])}
    census4 = cj.parse_census(mapped_census(("laneB", "laneC")))
    rows4 = cj.join_rows(rf, ms4, None, census4.expected)
    report4 = cj.crosscheck(rows4, ms4, census4, rf, None, None)
    c.check("mapped call v8: a member no coverage profile of the lane's engine can hold is ABSENT on that lane (an "
            "engine with no profile too), never UNDECIDABLE: the cell is a plain AGREE, not AGREE_UNDER_CONDITION",
            ([ms4[e].fact(MA)["verdict"] for e in ("laneB", "laneC")],
             [report4["lanes"][e]["classes"] for e in ("laneB", "laneC")],
             [report4["lanes"][e]["agreeUnderCondition"] for e in ("laneB", "laneC")]),
            (["ABSENT", "ABSENT"], [{"AGREE": 1}, {"AGREE": 1}], [0, 0]))
    c.check("mapped call v8: a profile that can hold the member only under a guard leaves the lane UNDECIDABLE; a "
            "lane whose profiles are not read stays UNDECIDABLE too",
            (ms["laneA"].fact(MA)["verdict"], profile_model("laneD", {}, None).fact(MA)["verdict"]),
            ("UNDECIDABLE", "UNDECIDABLE"))
    cls = lambda e: report["lanes"][e]["classes"]
    cell = "NAMED_CONDITION:" + MA
    c.check("mapped call crosscheck: nnapi and acl cells decided by a member the lane model does not list are the "
            "closed class (no AGREE_UNDER_CONDITION, no DEFECT)",
            [(e, cls(e), report["lanes"][e]["namedConditionCells"], len(report["lanes"][e]["mappedCall"]),
              report["lanes"][e]["defects"]) for e in ("nnapi", "acl")],
            [(e, {"NAMED_CONDITION": 1}, {cell: 1}, 1, 0) for e in ("nnapi", "acl")])
    c.check("mapped call crosscheck: the class is a closed class", cj.check_class(cell), cell)
    c.check("mapped call crosscheck: any other lane keeps the generic AGREE_UNDER_CONDITION",
            (cls("laneA"), report["lanes"]["laneA"]["mappedCall"]), ({"AGREE_UNDER_CONDITION": 1}, []))
    c.check("mapped call crosscheck: the record names the row, the join verdict, the census state and the "
            "conditions", report["lanes"]["nnapi"]["mappedCall"],
            [{"row": "r_map", "class": cell, "join": cj.CONDITIONAL, "census": "NATIVE",
              "conditions": ["LANE_CAPABILITY:" + MA]}])
    c.check("mapped call crosscheck: a lane model that carries the family decides its members itself (here walked and "
            "NATIVE, as the census says: AGREE)", (report2["lanes"]["nnapi"]["classes"],
                                                    report2["lanes"]["nnapi"]["namedConditionCells"]), ({"AGREE": 1}, {}))
    c.check("mapped call crosscheck: a listed member is decided by its profile evaluation, not the blanket class: "
            "guarded -> AGREE_UNDER_CONDITION, no holding profile -> walked, AGREE",
            [(e, report3["lanes"][e]["classes"], report3["lanes"][e]["mappedCall"], report3["lanes"][e]["defects"])
             for e in ("nnapi", "acl")],
            [("nnapi", {"AGREE_UNDER_CONDITION": 1}, [], 0), ("acl", {"AGREE": 1}, [], 0)])
    c.check("mapped call crosscheck: the report lines name the cells",
            "nnapi MAPPED_CALL cells (1, the lane model lists no such MAPPED_CALL member: out of the comparison): "
            "{\"%s\": 1}" % cell in cj.render_crosscheck(report), True)
    c.check("mapped call crosscheck: mapped_call_members is empty for a lane that lists / carries the member and for "
            "a lane outside nnapi / acl",
            (cj.mapped_call_members("nnapi", ms2["nnapi"], rows["r_map"]["lanes"]["nnapi"]),
             cj.mapped_call_members("laneA", ms["laneA"], rows["r_map"]["lanes"]["laneA"]),
             cj.mapped_call_members("nnapi", ms3["nnapi"], rows3["r_map"]["lanes"]["nnapi"]),
             cj.mapped_call_members("acl", ms["acl"], rows["r_map"]["lanes"]["acl"])),
            ([], [], [], [MA]))


def case_experiment_v6(c):
    """v6 item 3: experiment writes ROWSTATIC where the row kinds state all three fields, and the family line."""
    decl = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW c_a EXPR add TENSOR READ ROWS -",
                                 "PRIMITIVE_CLOSURE ROW c_b EXPR add TENSOR READ ROWS -"], {"add": "ADD"})
    plain = "\n".join(header() + ["ROWFACT c_a F32 CAST -"] + tokens("c_a", "F32", [("-", "READ")]) +
                      ["ROWFACT c_b F16 CAST -", "ROWFACT c_b F32 CAST X"] + tokens("c_b", "F16", [("-", "READ")]) +
                      tokens("c_b", "F32", [("-", "READ")])) + "\n"
    text, counts = cj.experiment_columns(plain, decl, outputs_of={"c_a": 1, "c_b": 2})
    rf = cj.parse_row_facts(text)
    c.check("experiment v6: a row whose kinds state BODY (CAST: none) and whose output count the caller gives gets "
            "one dtype-independent ROWSTATIC line",
            (rf.violations, rf.rows["c_a"].static["body"], rf.rows["c_a"].static["bodyInputs"],
             rf.rows["c_b"].static["outputs"], counts["rowStatic"], counts["rowStaticNotDerived"], counts["lines"]),
            ([], False, None, 2, 2, 0, 1 + 2))
    text2, counts2 = cj.experiment_columns(plain, decl, outputs_of={"c_a": 1})
    c.check("experiment v6: the synthesis is all-or-none (a file with any ROWSTATIC needs one per row): a row that is "
            "not derivable leaves the file without ROWSTATIC lines",
            (counts2["rowStatic"], counts2["rowStaticNotDerived"], cj.parse_row_facts(text2).has_rowstatic,
             cj.parse_row_facts(text2).violations), (0, 1, False, []))
    mapx = "\n".join(header() + ["ROWFACT m_a F32 MAP -"] + tokens("m_a", "F32", [("-", "READ")])) + "\n"
    c.check("experiment v6: a MAP row has a body whose INPUT count no kind states: not derivable",
            cj.experiment_columns(mapx, decl, outputs_of={"m_a": 1})[1]["rowStatic"], 0)
    c.check("experiment v6: a file that already carries ROWSTATIC lines is left alone",
            cj.experiment_columns(text, decl, outputs_of={"c_a": 1, "c_b": 2})[0].count("ROWSTATIC "), 2)
    c.check("experiment v6: rowstatic_of_kinds states a row only when the kinds and the output count do",
            [cj.rowstatic_of_kinds(k, o) for k, o in ((["CAST"], 1), (["MAP"], 1), (["CAST"], None), (["CAST", "MAP"], 1),
                                                       (["WINDOW"], 1))],
            [(False, None, 1), None, None, None, None])
    bare = "\n".join(l for l in plain.split("\n") if not l.startswith("ROWFACTS_LANE "))
    rf3 = cj.parse_row_facts(cj.experiment_columns(bare, decl)[0])
    c.check("experiment v6: the synthesized header ends with the `MAPPED_CALL:*` family line (TYPE, no group)",
            (sorted(rf3.vocab.families), rf3.vocab.families["MAPPED_CALL"]["mode"],
             rf3.vocab.families["MAPPED_CALL"]["group"]), (["MAPPED_CALL"], "TYPE", None))


def case_experiment_v7(c):
    """v7 item 7: `experiment --mapped-members` writes the four member lines, a ROWREGION line per group (CONTRACT/1 and
    part 0 on a MATMUL row, NONE on every other) and the member twins of the laneSet-`-` lines of the CONTRACT/1 rows."""
    decl = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW mm_a EXPR add TENSOR CONTRACT ROWS -",
                                 "PRIMITIVE_CLOSURE ROW zz_b EXPR add TENSOR READ ROWS -"], {"add": "ADD"})
    plain = "\n".join(["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu", "ROWFACT mm_a F32 MATMUL -"] +
                      tokens("mm_a", "F32", [("-", "UNDECLARED:KIND")]) +
                      ["ROWFACT zz_b F32 MAP -"] + tokens("zz_b", "F32", [("-", "READ")])) + "\n"
    text, counts = cj.experiment_columns(plain, decl, monoid_empty=True, template_empty=True, rowstatic=False,
                                         mapped_members=True)
    rf = cj.parse_row_facts(text)
    mm = rf.rows["mm_a"]
    c.check("experiment v7: the four member lines are vocabulary members (DEVICE) and the file parses without violations",
            (rf.violations, sorted(rf.vocab.members), counts["memberLines"]),
            ([], sorted(l.split(" ")[1] for l in cj.EXPERIMENT_MEMBER_LINES), 4))
    c.check("experiment v7: a MATMUL row gets the CONTRACT/1 region and part 0; every other row NONE",
            ([(r["semantic"], r["part"]) for r in mm.region_parts], [r["semantic"] for r in mm.regions],
             [r["semantic"] for r in rf.rows["zz_b"].regions], [r["reason"] for r in rf.rows["zz_b"].regions],
             counts["mappedRows"], counts["regionLines"]),
            ([("CONTRACT/1", 0)], ["CONTRACT/1"], [None], ["experiment"], 1, 3))
    acl, nnapi = cj.EXPERIMENT_CONTRACT_MEMBERS
    c.check("experiment v7: the laneSet-`-` lines of the CONTRACT/1 row get a twin per non-empty member subset "
            "(canonical order); other rows get none",
            (sorted(set(t["laneSetToken"] for t in mm.tokens)), sorted(set(t["laneSetToken"] for t in mm.monoids)),
             sorted(set(t["laneSetToken"] for t in rf.rows["zz_b"].tokens)), counts["memberTwins"]),
            (sorted(["-", acl, nnapi, acl + "&" + nnapi]), sorted(["-", acl, nnapi, acl + "&" + nnapi]), ["-"],
             3 * (2 + 2 + 2)))
    own = cj.experiment_columns("\n".join(header() + ["ROWFACT mm_a F32 MATMUL -"] + tokens(
        "mm_a", "F32", [("-", "UNDECLARED:KIND")])) + "\n", decl, mapped_members=True)[1]
    c.check("experiment v7: a file that already has a vocabulary header gets no member lines", own["memberLines"], 0)


def v15x(switch, value, fn):
    """Run fn with one experiment fix switched (cj.V15_EXPERIMENT_FIXES): the fix-off proof of a v15 experiment fixture."""
    old = cj.V15_EXPERIMENT_FIXES[switch]
    cj.V15_EXPERIMENT_FIXES[switch] = value
    try:
        return fn()
    finally:
        cj.V15_EXPERIMENT_FIXES[switch] = old


def case_v15_experiment_fixes(c):
    """v15 F4 (the CONTRACT/1 region belongs to the group whose own kind is MATMUL), F3 (no row-union ROWEXPR on a multi-group
    row) and F1(c) (no synthesized `-` monoid / template column for a group that folds or builds template graphs)."""
    decl = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW m_chol EXPR add TENSOR CONTRACT ROWS -",
                                 "PRIMITIVE_CLOSURE ROW a_map EXPR add TENSOR READ ROWS -",
                                 "PRIMITIVE_CLOSURE ROW b_fold EXPR add TENSOR READ ROWS -"], {"add": "ADD"})
    base = "\n".join(
        ["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu", "ROWFACT a_map F32 MAP -"] + tokens("a_map", "F32", [("-", "READ")]) +
        ["ROWFACT b_fold F32 REDUCE -"] + tokens("b_fold", "F32", [("-", "READ")]) +
        ["ROWFACT c_norm F32 NORM -"] + tokens("c_norm", "F32", [("-", "WIDEN,NARROW")]) +
        ["ROWFACT d_ord F32 ORDER -"] + tokens("d_ord", "F32", [("-", "UNDECLARED:KIND")]) +
        ["ROWFACT e_tok F32 MAP -"] + tokens("e_tok", "F32", [("-", "READ,REDUCE")]) +
        ["ROWFACT m_chol F32,F16 LINALG -", "ROWFACT m_chol I32,I64 MATMUL -"] +
        tokens("m_chol", "F32,F16", [("-", "UNDECLARED:KIND")]) + tokens("m_chol", "I32,I64", [("-", "UNDECLARED:KIND")])) + "\n"

    def run(**kw):
        text, counts = cj.experiment_columns(base, decl, rowstatic=False, **kw)
        return text, counts, cj.parse_row_facts(text)

    # -- F4: the CONTRACT/1 region and its twins belong to the integer (MATMUL) group only
    text, counts, rf = run(monoid_empty=True, template_empty=True, mapped_members=True)
    chol = rf.rows["m_chol"]
    c.check("v15 F4: only the group whose own ROWFACT kind is MATMUL gets the CONTRACT/1 region and part 0",
            ([(r["dtypes"], r["semantic"], r["reason"]) for r in chol.regions],
             [(r["dtypes"], r["semantic"]) for r in chol.region_parts]),
            ([(["F32", "F16"], None, "experiment"), (["I32", "I64"], "CONTRACT/1", None)], [(["I32", "I64"], "CONTRACT/1")]))
    acl, nnapi = cj.EXPERIMENT_CONTRACT_MEMBERS
    twin = [t for t in chol.tokens if t["laneSetToken"] != "-"]
    c.check("v15 F4: the member twins of the ROWTOKENS lines are the MATMUL group's alone",
            (sorted(set(tuple(t["dtypes"]) for t in twin)), len(twin)), ([("I32", "I64")], 3 * 2))
    c.check("v15 F4: counts (rows with a CONTRACT/1 group, such groups, ROWREGION lines)",
            (counts["mappedRows"], counts["mappedGroups"], counts["regionLines"]), (1, 1, 5 + 1 + 2))
    off = v15x("F4", False, lambda: run(monoid_empty=True, template_empty=True, mapped_members=True))
    c.check("v15 F4 fix off (the row-level kind test): the LINALG group is given the CONTRACT/1 region too",
            ([(r["dtypes"], r["semantic"]) for r in off[2].rows["m_chol"].regions], off[1]["mappedGroups"]),
            ([(["F32", "F16"], "CONTRACT/1"), (["I32", "I64"], "CONTRACT/1")], 2))

    # -- F3: a row of several groups gets no ROWEXPR line from the row-level union
    two = "\n".join(["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu", "ROWFACT a_map F16 MAP -", "ROWFACT a_map F32 MAP X"] +
                    tokens("a_map", "F16", [("-", "READ")]) + tokens("a_map", "F32", [("-", "READ")])) + "\n"
    t2, c2 = cj.experiment_columns(two, decl, rowstatic=False)
    r2 = cj.parse_row_facts(t2)
    c.check("v15 F3: a two-group row gets no ROWEXPR line and is counted", (r2.rows["a_map"].exprs, c2["rowExprMultiGroup"],
                                                                          c2["groups"]), ([], 1, 0))
    t2, c2 = v15x("F3", False, lambda: cj.experiment_columns(two, decl, rowstatic=False))
    r2 = cj.parse_row_facts(t2)
    c.check("v15 F3 fix off: the closure union is copied onto both groups",
            ([r["items"] for r in r2.rows["a_map"].exprs], c2["groups"]), ([["ADD"], ["ADD"]], 2))
    c.check("v15 F3: a row the file already gives a ROWEXPR column is left alone",
            cj.experiment_columns(two + "ROWEXPR a_map F16 -\n", decl, rowstatic=False)[1]["rowExprCarried"], 1)

    # -- F1(c): no `-` for a group that folds (REDUCE token or fold kind) or whose kind builds template graphs
    text, counts, rf = run(monoid_empty=True, template_empty=True)

    def column(row, name):
        return [(r["presentation"], r["answer"]["state"]) for r in getattr(rf.rows[row], name)]
    shape = [("POSITION", "NONE"), ("WHOLE", "NONE")]
    c.check("v15 F1c: monoid column -- written for MAP, ORDER and the others; none for a REDUCE-token group, a REDUCE kind, a NORM kind",
            [column(r, "monoids") for r in ("a_map", "b_fold", "c_norm", "d_ord", "e_tok")],
            [shape, [], [], shape, []])
    c.check("v15 F1c: template column -- written for MAP only; none for a fold kind, a template kind (NORM, ORDER) or a REDUCE-token group",
            [column(r, "templates") for r in ("a_map", "b_fold", "c_norm", "d_ord", "e_tok")],
            [[("POSITION", "LIST"), ("WHOLE", "LIST")], [], [], [], []])
    c.check("v15 F1c: counts of the groups left COLUMNS_UNDECLARED, and of the distinct rows they belong to (each of these rows "
            "has one group; the union is every row that lacks at least one of the two columns)",
            (counts["monoidNotSynthesized"], counts["templateNotSynthesized"], counts["monoidNotSynthesizedRows"],
             counts["templateNotSynthesizedRows"], counts["columnsNotSynthesizedRows"]), (3 + 0, 4, 3, 4, 4))
    folds2 = "\n".join(["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu", "ROWFACT b_fold F16 REDUCE -", "ROWFACT b_fold F32 REDUCE X"] +
                       tokens("b_fold", "F16", [("-", "READ")]) + tokens("b_fold", "F32", [("-", "READ")])) + "\n"
    n2 = cj.experiment_columns(folds2, decl, monoid_empty=True, template_empty=True, rowstatic=False)[1]
    c.check("v15 F1c: a row of two folding groups is two groups and ONE row (per column and in all)",
            (n2["monoidNotSynthesized"], n2["monoidNotSynthesizedRows"], n2["templateNotSynthesized"],
             n2["templateNotSynthesizedRows"], n2["columnsNotSynthesizedRows"]), (2, 1, 2, 1, 1))
    t_fold = cj.experiment_columns(folds2, decl, monoid_empty=True, template_empty=True, rowstatic=False)[0]
    c.check("v15 F1c: a row in which NO group may say `-` gets no monoid / template line at all (the column is undeclared) "
            "and the file has no violation",
            (cj.parse_row_facts(t_fold).violations, [l for l in t_fold.split("\n") if l.startswith(("ROWMONOID", "ROWEXPR_TEMPLATE"))]),
            ([], []))
    # a row in which one group says `-` and another asks: the file grammar names every dtype of a row once the row has any line of
    # the column, so the asking group states UNDECLARED (a gap is a violation: the experiment's own output must parse)
    mixed = "\n".join(["ROWFACTS_FORMAT 1", "ROWFACTS_ARTIFACT cpu", "ROWFACT m_mix F16 MAP -", "ROWFACT m_mix F32 REDUCE -"] +
                      tokens("m_mix", "F16", [("-", "READ")]) + tokens("m_mix", "F32", [("-", "READ")]) +
                      ["ROWEXPR m_mix F16 -", "ROWEXPR m_mix F32 -"]) + "\n"
    both = dict(monoid_empty=True, template_empty=True, rowstatic=False)
    rm = cj.parse_row_facts(cj.experiment_columns(mixed, decl, **both)[0])

    def answers(rec, name):
        return sorted((tuple(r["dtypes"]), r["presentation"], r["answer"]["state"]) for r in getattr(rec, name))
    c.check("v15 F1c: in a row where one group says `-` and another asks, the asking group states UNDECLARED, the other `-`; "
            "no violation",
            (rm.violations, answers(rm.rows["m_mix"], "monoids"), answers(rm.rows["m_mix"], "templates")),
            ([], [(("F16",), "POSITION", "NONE"), (("F16",), "WHOLE", "NONE"), (("F32",), "POSITION", "UNDECLARED"),
                  (("F32",), "WHOLE", "UNDECLARED")],
             [(("F16",), "POSITION", "LIST"), (("F16",), "WHOLE", "LIST"), (("F32",), "POSITION", "UNDECLARED"),
              (("F32",), "WHOLE", "UNDECLARED")]))
    c.check("v15 F1c: that row joins group by group (the `-` group holds; the asking group is COLUMNS_UNDECLARED)",
            cj.join_rows(rm, {"laneA": models()["laneA"]})["m_mix"]["lanes"]["laneA"]["dtypeVerdicts"],
            {"F16": cj.IMPLEMENTED, "F32": cj.COLUMNS_UNDECLARED})
    gap = v15x("F1C_PARTITION", False, lambda: cj.parse_row_facts(cj.experiment_columns(mixed, decl, **both)[0]))
    c.check("v15 F1c partition fix off: the asking group is left without a line and the file rule rejects the output",
            [v["message"] for v in gap.violations],
            ["dtype F32 has no ROWMONOID line", "dtype F32 has no ROWEXPR_TEMPLATE line"])
    j = cj.join_rows(rf, {"laneA": models()["laneA"]})
    c.check("v15 F1c: a REDUCE-kind group is COLUMNS_UNDECLARED (the monoid and template columns), never `asks no monoid`; "
            "the MAP row's `-` columns hold",
            (j["b_fold"]["lanes"]["laneA"]["verdict"], sorted(j["b_fold"]["lanes"]["laneA"]["missingColumns"]),
             j["a_map"]["lanes"]["laneA"]["verdict"]), (cj.COLUMNS_UNDECLARED, ["exprTemplate", "monoid"], cj.IMPLEMENTED))
    off = v15x("F1C", False, lambda: run(monoid_empty=True, template_empty=True))
    c.check("v15 F1c fix off: every group is told `asks no monoid` and `asks no template graph`",
            (off[1]["monoidNotSynthesized"], off[1]["templateNotSynthesized"],
             [(r["presentation"], r["answer"]["state"]) for r in off[2].rows["b_fold"].monoids]), (0, 0, shape))
    # a column the file already carries for a row (the renderer's own lines) is never doubled
    carried_text = base.replace("ROWTOKENS a_map F32 WHOLE - READ\n", "ROWTOKENS a_map F32 WHOLE - READ\n"
                                "ROWMONOID a_map F32 POSITION - -\nROWMONOID a_map F32 WHOLE - -\n")
    t3, c3 = cj.experiment_columns(carried_text, decl, monoid_empty=True, rowstatic=False)
    r3 = cj.parse_row_facts(t3)
    c.check("v15 F1c: a ROWMONOID column the file already carries is not doubled",
            (c3["columnsCarried"], len(r3.rows["a_map"].monoids), r3.violations), (1, 2, []))


def header2(chip="cpu"):
    return ["ROWFACTS_FORMAT 2"] + header(chip)[1:]


def f2_parse(*rows, **kw):
    return cj.parse_row_facts("\n".join(header2() + list(rows)) + "\n", **kw)


def case_v15_format2_and_underived(c):
    """v15 FMT2 (ROWFACTS_FORMAT 2: the 6-field ROWEXPR with UNDECLARED answers, ROWEXPR_UNDECLARED, ROWUNDERIVED, ROWFACT_ERROR;
    an unknown version fails closed) and F6 (the closure marker UNDERIVED:admission-declined-with-every-token-emitted:*)."""
    ok = ["ROWFACT g_ok F32 MAP -", "ROWTOKENS g_ok F32 POSITION - READ", "ROWTOKENS g_ok F32 WHOLE - READ",
          "ROWEXPR g_ok F32 POSITION - ADD", "ROWEXPR g_ok F32 WHOLE - ADD",
          "ROWMONOID g_ok F32 POSITION - -", "ROWMONOID g_ok F32 WHOLE - -",
          "ROWEXPR_TEMPLATE g_ok F32 POSITION - -", "ROWEXPR_TEMPLATE g_ok F32 WHOLE - -"]
    open_rows = ["ROWFACT g_open F32 MAP -", "ROWFACT g_open F16 MAP X",
                 "ROWTOKENS g_open F32 POSITION - READ", "ROWTOKENS g_open F32 WHOLE - READ",
                 "ROWTOKENS g_open F16 POSITION - READ", "ROWTOKENS g_open F16 WHOLE - READ",
                 "ROWEXPR g_open F32 POSITION - ADD", "ROWEXPR g_open F32 WHOLE - ADD",
                 "ROWEXPR g_open F16 POSITION - UNDECLARED", "ROWEXPR g_open F16 WHOLE - UNDECLARED",
                 "ROWEXPR_UNDECLARED g_open F16 dispatch-declined",
                 "ROWMONOID g_open F32,F16 POSITION - -", "ROWMONOID g_open F32,F16 WHOLE - -",
                 "ROWEXPR_TEMPLATE g_open F32 POSITION - -", "ROWEXPR_TEMPLATE g_open F32 WHOLE - -",
                 "ROWEXPR_TEMPLATE g_open F16 POSITION - UNDECLARED", "ROWEXPR_TEMPLATE g_open F16 WHOLE - UNDECLARED"]
    under = ["ROWUNDERIVED g_under admission-declined-with-every-token-emitted:layout_requires_byte-copy",
             "ROWUNDERIVED g_under2 no-program"]
    rf = f2_parse(*(ok + open_rows + under))
    c.check("FMT2: a FORMAT 2 file parses (6-field ROWEXPR with an UNDECLARED answer, ROWEXPR_UNDECLARED, ROWUNDERIVED)",
            (rf.format, rf.violations, rf.expr_form, sorted(rf.underived), rf.underived["g_under2"]["reason"],
             [(u["dtypes"], u["reason"]) for u in rf.rows["g_open"].expr_undeclared]),
            (2, [], "ROWEXPR6", ["g_under", "g_under2"], "no-program", [(["F16"], "dispatch-declined")]))
    c.check("FMT2: a ROWUNDERIVED row is not a row of the file (a reader must not take it as having a program)",
            sorted(rf.rows), ["g_ok", "g_open"])
    j = cj.join_rows(rf, {"laneA": models()["laneA"]})
    open_rec = j["g_open"]["lanes"]["laneA"]
    c.check("FMT2: an UNDECLARED ROWEXPR answer is unknown facts (COLUMNS_UNDECLARED, expr), never an op named UNDECLARED; the "
            "other group and the plain row hold",
            (open_rec["dtypeVerdicts"], j["g_ok"]["lanes"]["laneA"]["verdict"], rf.rows["g_open"].expr_ops()),
            ({"F32": cj.IMPLEMENTED, "F16": cj.COLUMNS_UNDECLARED}, cj.IMPLEMENTED, {"ADD"}))
    c.check("FMT2: a FORMAT 1 file is still read as FORMAT 1", cj.parse_row_facts(facts_text()).format, 1)
    # -- the grammars differ in exactly these points; anything else is an error
    c.check("FMT2: an unknown version fails closed (3, 0, a bare tag)",
            [malformed("%s\nROWFACTS_ARTIFACT cpu\n%s\n" % (v, "\n".join(vocab_lines())))[0].startswith(
                "line 1: expected 'ROWFACTS_FORMAT 1' or 'ROWFACTS_FORMAT 2', got ") for v in
             ("ROWFACTS_FORMAT 3", "ROWFACTS_FORMAT 0", "ROWFACTS_FORMAT")], [True] * 3)
    c.check("FMT2: a FORMAT 2 record in a FORMAT 1 file is an error",
            [" is a ROWFACTS_FORMAT 2 record and this file is 'ROWFACTS_FORMAT 1'" in malformed(header_text() + x + "\n")[0]
             for x in ("ROWUNDERIVED a no-program", "ROWEXPR_UNDECLARED a F32 dispatch-declined", "ROWFACT_ERROR a F32 boom")],
            [True] * 3)
    four = "\n".join(header2() + ["ROWFACT a F32 MAP -", "ROWTOKENS a F32 POSITION - READ", "ROWTOKENS a F32 WHOLE - READ",
                                   "ROWEXPR a F32 ADD"]) + "\n"
    c.check("FMT2: the 4-field ROWEXPR is the FORMAT 1 form; a FORMAT 2 file states 6 fields",
            "4-field per-group form, which ROWFACTS_FORMAT 2 replaces" in malformed(four)[0], True)
    # -- structure: the reason line and the answer agree; ROWUNDERIVED stands alone; ROWFACT_ERROR is a finding
    lone = f2_parse("ROWFACT h F32 MAP -", "ROWTOKENS h F32 POSITION - READ", "ROWTOKENS h F32 WHOLE - READ",
                    "ROWEXPR h F32 POSITION - ADD", "ROWEXPR h F32 WHOLE - ADD", "ROWEXPR_UNDECLARED h F32 dispatch-declined")
    c.check("FMT2: ROWEXPR_UNDECLARED names a dtype whose ROWEXPR states a list: a violation",
            [v["message"] for v in lone.violations], ["ROWEXPR_UNDECLARED names dtype F32, which has no ROWEXPR UNDECLARED "
                                                      "answer"])
    silent = f2_parse("ROWFACT h F32 MAP -", "ROWTOKENS h F32 POSITION - READ", "ROWTOKENS h F32 WHOLE - READ",
                      "ROWEXPR h F32 POSITION - UNDECLARED", "ROWEXPR h F32 WHOLE - UNDECLARED")
    c.check("FMT2: ROWEXPR UNDECLARED with no ROWEXPR_UNDECLARED line naming the reason: a violation",
            [v["message"] for v in silent.violations], ["dtype F32 has ROWEXPR UNDECLARED answers and no ROWEXPR_UNDECLARED "
                                                        "line naming the reason"])
    mixed = f2_parse("ROWFACT h F32 MAP -", "ROWTOKENS h F32 POSITION - READ", "ROWTOKENS h F32 WHOLE - READ",
                     "ROWUNDERIVED h no-program")
    c.check("FMT2: ROWUNDERIVED replaces every other line of the row: a row with both is a violation",
            [v["message"].startswith("ROWUNDERIVED row also has other records") for v in mixed.violations], [True])
    err = f2_parse("ROWFACT h F32 MAP -", "ROWTOKENS h F32 POSITION - READ", "ROWTOKENS h F32 WHOLE - READ",
                   "ROWFACT_ERROR h F16 expr sources threw")
    c.check("FMT2: ROWFACT_ERROR (a dtype whose facts could not be computed) is a finding with its reason",
            ([e["reason"] for e in err.fact_errors], len(err.violations)), (["expr sources threw"], 1))
    # -- the crosscheck: a ROWUNDERIVED row is NO_PROGRAM with a stated reason; the census implementing it is a DEFECT
    census = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA",
                              "COVERAGE laneA g_ok F32 CENTRAL_TYPED_ADMISSION",
                              "COVERAGE laneA g_under F32 DECLINE TEMPLATE:X:UNSPECIFIED no path",
                              "COVERAGE laneA g_under2 F32 CENTRAL_TYPED_ADMISSION"])
    ms = {"laneA": models()["laneA"]}
    only = f2_parse(*(ok + under))
    report = cj.crosscheck(cj.join_rows(only, ms), ms, census, only, None, None)
    s = report["lanes"]["laneA"]
    c.check("FMT2: ROWUNDERIVED rows are NO_PROGRAM (census declines) / a DEFECT (census implements), with the reason",
            (s["classes"], [(d["row"], d["direction"], d["detail"]) for d in report["defects"]], report["rowsUnderived"]),
            ({"AGREE": 1, "NO_PROGRAM": 1, "DEFECT": 1},
             [("g_under2", "noProgram", "census IMPLEMENTED a row with no central program (ROWUNDERIVED: no-program)")],
             {"laneA": [{"row": "g_under", "reason": "admission-declined-with-every-token-emitted:layout_requires_byte-copy"},
                        {"row": "g_under2", "reason": "no-program"}]}))
    text = cj.render_crosscheck(report)
    c.check("FMT2: the report lists the ROWUNDERIVED rows with their reasons",
            "2 of them are ROWUNDERIVED (NO_PROGRAM with a stated reason): g_under (admission-declined" in text, True)

    # -- F6: a FORMAT 1 file whose closure is UNDERIVED and whose census cells all decline is NO_PROGRAM
    marker = "admission-declined-with-every-token-emitted:layout_requires_byte-copy_or_descriptor-mutation_ownership,_not_logical_TAKE"
    decl = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW r_ud EXPR - TENSOR - ROWS - UNDERIVED:%s" % marker,
                                 "PRIMITIVE_CLOSURE ROW r_ok EXPR add TENSOR READ ROWS - TENSOR_EXPANDED READ "
                                 "EXPR_UNDERIVED:dispatch-declined"], {"add": "ADD"})
    c.check("F6: the closure markers are read (UNDERIVED, EXPR_UNDERIVED)",
            (decl["closure"]["r_ud"]["underived"], decl["closure"]["r_ud"]["exprUnderived"],
             decl["closure"]["r_ok"]["underived"], decl["closure"]["r_ok"]["exprUnderived"]),
            (marker, None, None, "dispatch-declined"))
    facts = cj.parse_row_facts("\n".join(header() + ["ROWFACT r_ud F32 MAP -"] + tokens("r_ud", "F32", [("-", "READ")]) +
                                         cols("r_ud", "F32")) + "\n")
    declined = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA",
                                "COVERAGE laneA r_ud F32 DECLINE TEMPLATE:SHAPE_MANIPULATION:UNSPECIFIED layout requires copy"])
    got = cj.crosscheck(cj.join_rows(facts, ms), ms, declined, facts, decl, None)
    c.check("F6: an UNDERIVED closure (admission-declined-with-every-token-emitted) whose census cells all decline is NO_PROGRAM "
            "(closed), not an over-claim DEFECT",
            (got["lanes"]["laneA"]["classes"], got["defects"]), ({"NO_PROGRAM": 1}, []))
    off = None
    cj.F6_NO_PROGRAM_CLOSURE = False
    try:
        off = cj.crosscheck(cj.join_rows(facts, ms), ms, declined, facts, decl, None)
    finally:
        cj.F6_NO_PROGRAM_CLOSURE = True
    c.check("F6 fix off: the same row is an over-claim DEFECT (the v14 answer)",
            (off["lanes"]["laneA"]["classes"], [d["row"] for d in off["defects"]]), ({"DEFECT": 1}, ["r_ud"]))
    # the three shapes of a census that admits no central program: a decline per dtype (cpu_mlir, hexagon, triton), a decline
    # plus a native supply (openvino lrn: F64 runs the native op as a NATIVE_SLOT, which is no central program) and a checkable
    # lane that states only the row (acl, nnapi: COVERAGE_ROW ... NATIVE compiled=0 and no per-dtype cell)
    supplied = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA",
                                "COVERAGE laneA r_ud F32 DECLINE TEMPLATE:SHAPE_MANIPULATION:UNSPECIFIED layout requires copy",
                                "COVERAGE laneA r_ud F16 SUPPLY NATIVE_SLOT:r_ud"])
    row_only = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA",
                                "COVERAGE_ROW laneA r_ud NATIVE compiled=0 nativeRegion=0 dtypes=13"])
    shapes = {"declined": declined, "supplied": supplied, "row only": row_only}

    def f6_classes(census):
        out = cj.crosscheck(cj.join_rows(facts, ms), ms, census, facts, decl, None)
        return out["lanes"]["laneA"]["classes"], [d["row"] for d in out["defects"]]
    c.check("F6: the census states (decline per dtype / decline + native supply / row line only) are NATIVE, NATIVE_REGION, NATIVE",
            [shapes[k].row_state["laneA"]["r_ud"]["state"] for k in shapes], ["NATIVE", "NATIVE_REGION", "NATIVE"])
    c.check("F6: an UNDERIVED closure is NO_PROGRAM whether the census declines per dtype, supplies the native op for a dtype "
            "(openvino lrn F64) or lists no per-dtype cell (acl, nnapi): the census admits no central program in any of them",
            [f6_classes(shapes[k]) for k in shapes], [({"NO_PROGRAM": 1}, [])] * 3)
    cj.F6_NO_PROGRAM_CLOSURE = False
    try:
        off_shapes = [f6_classes(shapes[k]) for k in shapes]
    finally:
        cj.F6_NO_PROGRAM_CLOSURE = True
    c.check("F6 fix off: each of the three shapes is the over-claim DEFECT again (v14: 15 rows, 6 of them the supply / no-cell shapes)",
            off_shapes, [({"DEFECT": 1}, ["r_ud"])] * 3)
    admitted = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA", "COVERAGE laneA r_ud F32 CENTRAL_TYPED_ADMISSION"])
    c.check("F6: a census that implements the row is outside the rule (the join and the census agree; the marker does not "
            "turn an agreement into NO_PROGRAM)", f6_classes(admitted), ({"AGREE": 1}, []))
    plain = cj.crosscheck(cj.join_rows(facts, ms), ms, declined, facts, None, None)
    c.check("F6: with no declaration the closure marker is not read", plain["lanes"]["laneA"]["classes"], {"DEFECT": 1})
    other = cj.parse_declaration(["PRIMITIVE_CLOSURE ROW r_ud EXPR - TENSOR - ROWS - UNDERIVED:some-other-reason"])
    unrelated = cj.crosscheck(cj.join_rows(facts, ms), ms, declined, facts, other, None)
    c.check("F6: only the admission-declined-with-every-token-emitted family is read; another UNDERIVED reason is not",
            unrelated["lanes"]["laneA"]["classes"], {"DEFECT": 1})


PROFILE_HEADER = (
    "enum class DeviceCapability : uint8_t {\n  FP16 = 0, BF16, FP8, FP64, INT64, INT8, STORAGE16, SUBGROUP, ATOMICS,\n"
    "  MATRIX_UNIT, STORAGE8, INT8_DOT\n};\n"
    "struct FloatEnvironment {\n  bool preservesInfNan = true;\n};\n"
    "struct DeviceProfile {\n  std::string engine;\n  std::string deviceId;\n  int ordinal = -1;\n"
    "  bool fp16 = true;\n  bool bf16 = true;\n  bool fp8 = false;\n  bool fp64 = true;\n"
    "  bool int64 = true;\n  bool int8 = true;\n  bool storage16 = true;\n  bool subgroups = true;\n"
    "  bool atomics = true;\n  bool storage8 = false;\n  bool int8Dot = false;\n"
    "  FloatEnvironment floatEnvironment;\n  int subgroupSize = 0;\n"
    "  std::vector<DataType> matrixUnitTypes;\n  std::vector<DeviceApi> apis;\n};\n"
    "bool registerDeviceProfile(const std::string& engine, const DeviceProfile& profile);\n")
PROFILE_KEY_TEXT = (
    "std::string DeviceProfile::profileKey() const {\n  std::ostringstream key;\n"
    "  key << engine << deviceId << fp16 << bf16 << fp8 << fp64 << int64 << int8 << storage16 << storage8 << int8Dot"
    " << subgroups << atomics << floatEnvironment.preservesInfNan << subgroupSize;\n"
    "  appendTypes(key, \"matrix\", matrixUnitTypes);\n"
    "  for (const auto& api : apis) key << api.name << api.revision;\n  return key.str();\n}\n")
PROFILE_CPP_TEXT = PROFILE_KEY_TEXT + (
    "bool DeviceProfile::has(DeviceCapability capability) const {\n  switch (capability) {\n"
    "    case DeviceCapability::FP16: return fp16;\n    case DeviceCapability::BF16: return bf16;\n"
    "    case DeviceCapability::FP8: return fp8;\n    case DeviceCapability::FP64: return fp64;\n"
    "    case DeviceCapability::INT64: return int64;\n    case DeviceCapability::INT8: return int8;\n"
    "    case DeviceCapability::STORAGE16: return storage16;\n    case DeviceCapability::SUBGROUP: return subgroups;\n"
    "    case DeviceCapability::ATOMICS: return atomics;\n"
    "    case DeviceCapability::MATRIX_UNIT: return unrestricted() || !matrixUnitTypes.empty();\n"
    "    case DeviceCapability::STORAGE8: return unrestricted() || storage8;\n"
    "    case DeviceCapability::INT8_DOT: return unrestricted() || int8Dot;\n  }\n  return false;\n}\n"
    "namespace {\n"
    "DeviceProfile hostSample(const char* id, bool bf16, std::vector<DataType> matrixTypes) {\n"
    "  DeviceProfile p;\n  p.deviceId = id;\n  p.bf16 = bf16;\n  p.storage8 = true;\n"
    "  p.matrixUnitTypes = std::move(matrixTypes);\n  return p;\n}\n"
    "std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {\n"
    "  std::vector<DeviceProfile> profiles;\n"
    "  if (engine == kEngineAcl) {\n"
    "    profiles = {hostSample(\"acl:neon\", false, {DataType::FLOAT32}), hostSample(\"acl:sve\", true, {})};\n"
    "    profiles[1].int8 = false;\n"
    "  } else if (engine == kEngineNnapi || engine == kEngineMlx) {\n"
    "    DeviceProfile edge;\n    edge.deviceId = \"nnapi:edge\";\n    edge.int8 = false;\n"
    "    profiles = {edge};\n  }\n  return profiles;\n}\n}  // namespace\n")
# The ACL builder as AclGraphBackend.cpp has it since the device-fact functions: the capability facts are
# kernelspec::applyAclNeonDeviceFacts(profile, AclNeonIsa{probes}) (the real DeviceClassFacts text, acl_facts_files()), not
# field writes; only the identity, the probed apis and the registration stay in the builder.
PROFILE_ACL = (
    "namespace {\nkernelspec::DeviceProfile buildAclDeviceProfile() {\n  kernelspec::DeviceProfile profile;\n"
    "  profile.engine = kernelspec::kEngineAcl;\n"
    "  profile.deviceId = has(SVE) ? \"acl:neon+sve\" : \"acl:neon\";\n"
    "  kernelspec::applyAclNeonDeviceFacts(\n"
    "      profile, kernelspec::AclNeonIsa{has(HelperCapability::FLOAT16_COMPUTE), has(HelperCapability::BFLOAT16_COMPUTE),\n"
    "                                      has(HelperCapability::INT8_COMPUTE)});\n"
    "  if (info.major == 25 && info.minor == 4)\n    profile.apis.push_back({\"acl.neon.negemm\", 2504});\n"
    "  return profile;\n}\n"
    "const bool kReg = kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, buildAclDeviceProfile());\n}\n")


def acl_facts_files():
    """The device-fact function files PROFILE_ACL calls (the real DeviceClassFacts.h / .cpp text, V13_FACTS_H / V13_FACTS_CPP)."""
    return {"libnd4j/include/graph/kernelspec/DeviceClassFacts.h": V13_FACTS_H,
            "libnd4j/include/graph/kernelspec/impl/DeviceClassFacts.cpp": V13_FACTS_CPP}
PROFILE_NNAPI = (
    "void Backend::populate() {\n  kernelspec::DeviceProfile profile;\n  profile.int8 = false;\n"
    "  profile.storage8 = isEdge;\n  if (level >= 6) {\n    profile.apis.push_back({\"android.nnapi\", 6});\n  }\n"
    "  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);\n}\n")


def case_declared_profiles(c):
    """v7 item 3: the declared-profile reader on a synthetic tree: canonicalProfiles per engine branch (helper calls with
    their arguments bound, per-index assignments), the live registration (a builder call and a local variable) with
    guarded apis and runtime-valued capabilities as named conditions, and the DeviceCapability drift refusal."""
    files = {"libnd4j/include/graph/kernelspec/DeviceProfile.h": PROFILE_HEADER,
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": PROFILE_CPP_TEXT,
             "libnd4j/include/graph/cpu/AclLike.cpp": PROFILE_ACL,
             "libnd4j/include/graph/cpu/NnapiLike.cpp": PROFILE_NNAPI,
             "libnd4j/include/graph/cpu/OddLike.cpp": "void f() {\n  kernelspec::registerDeviceProfile("
                                                      "kernelspec::kEngineMlx, make(a, b));\n}\n"}
    files.update(acl_facts_files())
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        declared = cj.read_declared_profiles(repo)
        acl = declared["engines"]["acl"]
        nnapi = declared["engines"]["nnapi"]
        val = lambda p, f: p["fields"][f]["value"]
        c.check("profile reader: the DeviceCapability enum and the field each capability reads come from the source",
                (declared["capabilities"], declared["capabilityFields"]["MATRIX_UNIT"], declared["capabilityFields"]["INT8_DOT"],
                 declared["capabilityFields"]["FP16"]),
                (list(cj.DEVICE_CAPABILITIES), ("nonempty", "matrixUnitTypes"), ("bool", "int8Dot"), ("bool", "fp16")))
        c.check("profile reader: canonicalProfiles per engine branch (a helper's arguments bound, defaults from the "
                "header, `profiles[i].field =` applied to item i): ids, bf16, a matrix unit, int8",
                [(p["id"], val(p, "bf16"), val(p, "matrixUnitTypes"), val(p, "int8"), val(p, "storage8"), p["apis"])
                 for p in acl["canonical"]],
                [("acl:neon", False, True, True, True, []), ("acl:sve", True, False, False, True, [])])
        c.check("profile reader: one engine branch can name several engines; a default-constructed local with "
                "assignments is one profile",
                [[(p["id"], val(p, "int8"), val(p, "matrixUnitTypes")) for p in declared["engines"][k]["canonical"]]
                 for k in ("nnapi", "mlx")], [[("nnapi:edge", False, False)]] * 2)
        reg = acl["registered"][0]
        api = reg["apis"][0]
        c.check("profile reader: the registered ACL profile: a runtime-selected id, a runtime-valued fp16 (the named "
                "condition with its expression), a literal matrix unit, and the apis entry under the braceless `if`",
                (reg["id"], reg["origin"], reg["fields"]["fp16"]["value"], reg["fields"]["fp16"]["reason"],
                 val(reg, "matrixUnitTypes"), api["api"], api["revision"], "if (info.major == 25 && info.minor == 4)" in
                 api["guards"], api["where"]),
                ("acl:neon+sve | acl:neon", "registered", None, "has(HelperCapability::FLOAT16_COMPUTE)", True,
                 "acl.neon.negemm", 2504, True,
                 "libnd4j/include/graph/cpu/AclLike.cpp:%d" % v9_line(PROFILE_ACL, "profile.apis.push_back")))
        reg2 = nnapi["registered"][0]
        c.check("profile reader: a registered local variable: its own assignments, a runtime-valued storage8, a "
                "guarded apis entry (a braced `if`)",
                (reg2["id"].startswith("profile"), val(reg2, "int8"), val(reg2, "storage8"),
                 reg2["fields"]["storage8"]["reason"], reg2["apis"][0]["api"], "if (level >= 6)" in reg2["apis"][0][
                     "guards"]), (True, False, None, "isEdge", "android.nnapi", True))
        c.check("profile reader: a registration whose expression is neither a builder call nor a local profile is "
                "listed as not read, never guessed", [(w.split(":")[0], "make(a, b)" in why) for w, why in declared[
                    "unread"]], [("libnd4j/include/graph/cpu/OddLike.cpp", True)])
        member = {"api": "acl.neon.negemm", "revision": 2504, "caps": ("MATRIX_UNIT",), "numerics": "EXACT"}
        low = dict(member, api="acl.neon.negemmlowp")
        c.check("profile reader: the member verdicts over coverageDeviceProfiles(acl) = canonical + registered: the "
                "registered profile is CONDITIONAL on the version guard, the canonical samples enumerate no api; a "
                "member no profile enumerates holds nowhere",
                ([(v["profile"][:8], v["verdict"]) for v in cj.member_profile_verdicts(declared, member, "acl")],
                 cj.aggregate_profile_verdicts(cj.member_profile_verdicts(declared, member, "acl")),
                 cj.aggregate_profile_verdicts(cj.member_profile_verdicts(declared, low, "acl"))),
                ([("acl:neon", "ABSENT"), ("acl:sve", "ABSENT"), ("acl:neon", "CONDITIONAL")], "CONDITIONAL", "ABSENT"))
        table = "\n".join(cj.profile_table_lines(declared))
        c.check("profile reader: the profile table names apis with their guards and runtime-valued capabilities",
                ("acl.neon.negemm@2504 IF " in table, "FP16=?(has(HelperCapability::FLOAT16_COMPUTE))" in table,
                 "STORAGE8=?(isEdge)" in table),
                (True, True, True))
        c.check("profile reader: the tree's files are listed for staleness, the device-fact function files the registration "
                "calls among them (a change to what the function fixes changes the profile)",
                sorted(declared["files"]), sorted([
                    "libnd4j/include/graph/kernelspec/DeviceProfile.h",
                    "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp", "libnd4j/include/graph/cpu/AclLike.cpp",
                    "libnd4j/include/graph/cpu/NnapiLike.cpp", "libnd4j/include/graph/cpu/OddLike.cpp",
                    "libnd4j/include/graph/kernelspec/DeviceClassFacts.h",
                    "libnd4j/include/graph/kernelspec/impl/DeviceClassFacts.cpp"]))
    drift = dict(files, **{"libnd4j/include/graph/kernelspec/DeviceProfile.h": PROFILE_HEADER.replace(
        "STORAGE8, INT8_DOT", "STORAGE8")})
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, drift)
        c.check("profile reader: a DeviceCapability enum that differs from DEVICE_CAPABILITIES is refused (the member "
                "line validation and the evaluation would disagree with the source)",
                "DEVICE_CAPABILITIES" in str(raises(lambda: cj.read_declared_profiles(repo), cj.JoinError)), True)


V8_CPP = (
    PROFILE_KEY_TEXT +
    "bool DeviceProfile::has(DeviceCapability capability) const {\n  switch (capability) {\n"
    "    case DeviceCapability::FP16: return fp16;\n    case DeviceCapability::BF16: return bf16;\n"
    "    case DeviceCapability::FP8: return fp8;\n    case DeviceCapability::FP64: return fp64;\n"
    "    case DeviceCapability::INT64: return int64;\n    case DeviceCapability::INT8: return int8;\n"
    "    case DeviceCapability::STORAGE16: return storage16;\n    case DeviceCapability::SUBGROUP: return subgroups;\n"
    "    case DeviceCapability::ATOMICS: return atomics;\n"
    "    case DeviceCapability::MATRIX_UNIT: return unrestricted() || !matrixUnitTypes.empty();\n"
    "    case DeviceCapability::STORAGE8: return unrestricted() || storage8;\n"
    "    case DeviceCapability::INT8_DOT: return unrestricted() || int8Dot;\n  }\n  return false;\n}\n"
    "constexpr int kBarLaneLevel = 7;\n"
    "std::vector<DeviceApi> fooApis() {\n  return {{\"foo.core\", 1}, {\"foo.view\", 2}};\n}\n"
    "std::vector<DeviceApi> barApis(int level) {\n  if (level >= 6) return {{\"bar.api\", 6}};\n  return {};\n}\n"
    "bool fooInt8Dot(int major, int minor) { return major * 10 + minor >= 80; }\n"
    "struct BazVersion {\n  int major;\n  int minor;\n};\n"
    "constexpr BazVersion kBazTarget = {25, 4};\n"
    "constexpr int kBazLatest = 3;\n"
    "inline std::vector<DeviceApi> bazLaneApis() { return {{\"baz.view\", 1}}; }\n"
    "inline std::vector<DeviceApi> bazRuntimeApis(int major, int minor) {\n  std::vector<DeviceApi> apis;\n"
    "  if (major == kBazTarget.major && minor == kBazTarget.minor) apis.push_back({\"baz.rt\", 2504});\n"
    "  return apis;\n}\n"
    "inline std::vector<DeviceApi> bazPinnedApis() {\n  std::vector<DeviceApi> apis = bazLaneApis();\n"
    "  for (int o = 1; o <= kBazLatest; ++o) apis.push_back({\"baz.opset\", o});\n  return apis;\n}\n"
    "std::vector<DeviceApi> bazSdkApis() {\n  std::vector<DeviceApi> apis = bazLaneApis();\n"
    "  for (const auto& entry : sdkOpsets()) {\n    const int revision = std::stoi(entry);\n"
    "    apis.push_back({\"baz.opset\", revision});\n  }\n  return apis;\n}\n"
    "void applyFoo(int major, int minor, DeviceProfile& profile) {\n"
    "  const int v = major * 10 + minor;\n  profile.fp16 = v >= 53;\n  profile.bf16 = v >= 80;\n"
    "  profile.matrixUnitTypes.clear();\n  if (v >= 70) profile.matrixUnitTypes.push_back(DataType::HALF);\n"
    "  profile.apis = fooApis();\n}\n"
    "namespace {\n"
    "DeviceProfile fooSample(const char* id, int v) {\n  DeviceProfile p;\n  applyFoo(v / 10, v % 10, p);\n"
    "  p.deviceId = id;\n  return p;\n}\n"
    "std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {\n"
    "  std::vector<DeviceProfile> profiles;\n"
    "  if (engine == kEngineAcl) {\n"
    "    profiles = {fooSample(\"foo:70\", 70), fooSample(\"foo:86\", 86)};\n"
    "    profiles[1].int8Dot = fooInt8Dot(8, 6);\n"
    "  } else if (engine == kEngineNnapi) {\n"
    "    DeviceProfile s;\n    s.deviceId = \"bar:sample\";\n    s.apis = barApis(kBarLaneLevel);\n    profiles = {s};\n"
    "  } else if (engine == kEngineOpenVino) {\n"
    "    DeviceProfile pinned;\n    pinned.deviceId = \"baz:pinned\";\n    pinned.apis = bazPinnedApis();\n"
    "    DeviceProfile target;\n    target.deviceId = \"baz:target\";\n"
    "    target.apis = bazRuntimeApis(kBazTarget.major, kBazTarget.minor);\n    profiles = {pinned, target};\n  }\n"
    "  return profiles;\n}\n}  // namespace\n")
V8_REGISTERED = {
    "libnd4j/include/graph/cpu/BazBackend.cpp": (
        "kernelspec::DeviceProfile buildBaz() {\n  kernelspec::DeviceProfile profile;\n"
        "  profile.engine = kernelspec::kEngineOpenVino;\n  profile.deviceId = \"baz:cpu\";\n"
        "  profile.apis = kernelspec::bazSdkApis();\n  return profile;\n}\n"
        "kernelspec::DeviceProfile buildBazRuntime(int major, int minor) {\n  kernelspec::DeviceProfile profile;\n"
        "  profile.deviceId = \"baz:rt\";\n  profile.apis = kernelspec::bazRuntimeApis(major, minor);\n  return profile;\n}\n"
        "const bool kBazA = kernelspec::registerDeviceProfile(kernelspec::kEngineOpenVino, buildBaz());\n"
        "const bool kBazB = kernelspec::registerDeviceProfile(kernelspec::kEngineOpenVino, "
        "buildBazRuntime(runtimeMajor(), runtimeMinor()));\n"),
    "libnd4j/include/graph/cpu/BuilderArgs.cpp": (
        "namespace {\nkernelspec::DeviceProfile buildDev(const Dev& device) {\n"
        "  kernelspec::DeviceProfile profile;\n  profile.engine = kernelspec::kEngineMlx;\n"
        "  profile.ordinal = device.index;\n  profile.apis = {{\"mlx.core\", 1}};\n"
        "  if (device.type == 1) {\n    profile.fp64 = false;\n    return profile;\n  }\n  profile.bf16 = false;\n"
        "  return profile;\n}\n"
        "const bool kReg = [] {\n  bool registered = false;\n  for (int i = 0; i < 2; ++i) {\n    const Dev device(i);\n"
        "    registered |= kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, buildDev(device));\n  }\n"
        "  return registered;\n}();\n"
        "void other(const Dev& device) {\n"
        "  if (kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, buildDev(device))) return;\n}\n}\n"),
    "libnd4j/include/graph/gpu/EngineThroughField.cpp": (
        "std::string fillProfile(const char* engine, int deviceId, kernelspec::DeviceProfile& out) {\n"
        "  if (engine == nullptr) return \"none\";\n  kernelspec::DeviceProfile profile;\n  profile.engine = engine;\n"
        "  profile.ordinal = deviceId;\n  kernelspec::applyFoo(props.major, props.minor, profile);\n"
        "  out = profile;\n  return \"\";\n}\n"
        "void registerAll(const char* engine) {\n  for (int device = 0; device < 2; ++device) {\n"
        "    kernelspec::DeviceProfile profile;\n    const std::string reason = fillProfile(engine, device, profile);\n"
        "    if (!reason.empty()) continue;\n    kernelspec::registerDeviceProfile(profile.engine, profile);\n  }\n}\n"
        "void first() { registerAll(kernelspec::kEngineNvrtc); }\n"
        "void second() { registerAll(kernelspec::kEnginePtx); }\n"),
    "libnd4j/include/graph/cpu/StaticBuilder.cpp": (
        "kernelspec::DeviceProfile buildStatic() {\n  kernelspec::DeviceProfile p;\n  p.deviceId = \"foo:70\";\n"
        "  kernelspec::applyFoo(7, 0, p);\n  return p;\n}\n"
        "const bool kS = kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, buildStatic());\n"
        "kernelspec::DeviceProfile buildRuntime(int level) {\n  kernelspec::DeviceProfile p;\n"
        "  p.deviceId = \"bar:rt\";\n  p.apis = barApis(level);\n  return p;\n}\n"
        "const bool kT = kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, buildRuntime(runtimeLevel()));\n"),
}


def case_profile_calls_v8(c):
    """v8 R1-R4: a called function's body is evaluated (arguments bound, unconditional writes are values, a guard over
    bound constants is decided, a guard over a runtime value is a named condition, a function returning a braced
    DeviceApi list is a value); a registration with arguments, in any expression context, and one through
    `profile.engine` is bound; a registered profile whose profileKey is static and equal to a canonical one is deduped,
    one with a runtime-valued key field is kept and says so."""
    files = {"libnd4j/include/graph/kernelspec/DeviceProfile.h": PROFILE_HEADER,
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": V8_CPP}
    files.update(V8_REGISTERED)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        declared = cj.read_declared_profiles(repo)
        engines = declared["engines"]
        val = lambda p, f: p["fields"][f]["value"]
        acl = engines["acl"]
        c.check("v8 R1: a called function's constants are values: fp16 / bf16 / matrix unit decided on the bound sm "
                "(a braceless `if` over a bound constant included), apis from a function returning a braced list",
                [(p["id"], val(p, "fp16"), val(p, "bf16"), val(p, "matrixUnitTypes"), val(p, "int8Dot"),
                  [(a["api"], a["revision"], a["guards"]) for a in p["apis"]]) for p in acl["canonical"]],
                [("foo:70", True, False, True, False, [("foo.core", 1, ""), ("foo.view", 2, "")]),
                 ("foo:86", True, True, True, True, [("foo.core", 1, ""), ("foo.view", 2, "")])])
        c.check("v8 R1: no field of a decided call is the named condition `set by ...`",
                [f["reason"] for p in acl["canonical"] for f in p["fields"].values() if "set by" in f["reason"]], [])
        nn = engines["nnapi"]
        c.check("v8 R1: a lane-runtime constant makes the canonical sample's api a value; a runtime argument makes the "
                "same function's entry a guarded one (the guard text names the condition)",
                ([(a["api"], a["revision"], a["guards"]) for a in nn["canonical"][0]["apis"]],
                 [(a["api"], a["revision"], "if (level >= 6)" in a["guards"]) for r in nn["registered"]
                  for a in r["apis"] if a["api"] == "bar.api"]), ([("bar.api", 6, "")], [("bar.api", 6, True)]))
        mlx = engines["mlx"]
        c.check("v8 R2: a builder with arguments, registered in `x |= ...`: apis are the unconditional write, a write "
                "after an early return is guarded, the runtime-valued ordinal is not a key value",
                (len(mlx["registered"]), [(a["api"], a["guards"]) for a in mlx["registered"][0]["apis"]],
                 val(mlx["registered"][0], "fp64"), mlx["registered"][0]["fields"]["bf16"]["guards"] != ""),
                (1, [("mlx.core", "")], None, True))
        c.check("v8 R2: a registration inside `if (...)` is read too (nnapi: the one in `if`, the static-file one)",
                len(nn["registered"]), 2)
        c.check("v8 R3: a profile registered through `profile.engine` is bound to the engines of the callers of the "
                "function that takes the engine (every caller's kEngine constant), once per engine",
                [(k, len(engines[k]["registered"])) for k in ("nvrtc", "ptx")], [("nvrtc", 1), ("ptx", 1)])
        jit = engines["nvrtc"]["registered"][0]
        c.check("v8 R3: the out-parameter call fills the profile (its body interpreted, a runtime sm = named conditions "
                "under the early-return guard), the engine key is the bound engine",
                (jit["key"]["engine"]["value"], jit["fields"]["fp16"]["value"], "v >= 53" in jit["fields"]["fp16"]["reason"]),
                ("nvrtc", None, True))
        c.check("v8 R3/R2: every registration is bound or listed", declared["unread"], [])
        dedup = acl["deduped"]
        c.check("v8 R4: a registered profile whose profileKey is static and equal to a canonical one is dropped, as "
                "coverageDeviceProfiles does, and the rendering names it",
                ([d["profile"] for d in dedup], [p["id"] for p in acl["registered"]],
                 any("deduped: foo:70" in line for line in cj.profile_table_lines(declared))),
                (["foo:70"], [], True))
        run = nn["registered"][0]
        c.check("v8 R4: a registered profile with a runtime-valued key field is kept distinct and the rendering says so",
                (run["keyRuntime"] != [], "apis" in nn["registered"][1]["keyRuntime"],
                 any("distinct from every other profile" in line for line in cj.profile_table_lines(declared))),
                (True, True, True))
        ov = engines["openvino"]
        c.check("v8 canonapi: a member of a constexpr aggregate folds (kBazTarget.major == 25), a counted loop over a "
                "constant bound is unrolled (opsets 1..3), both canonical samples statically keyed",
                ([(p["id"], [(a["api"], a["revision"], a["guards"]) for a in p["apis"]], p["keyRuntime"])
                  for p in ov["canonical"]]),
                [("baz:pinned", [("baz.view", 1, ""), ("baz.opset", 1, ""), ("baz.opset", 2, ""), ("baz.opset", 3, "")], []),
                 ("baz:target", [("baz.rt", 2504, "")], [])])
        c.check("v8 canonapi: the same function with runtime arguments keeps its condition (the guard names it); a loop "
                "over a runtime sequence keeps the literal api name with a runtime revision",
                ([(p["id"], [(a["api"], a["revision"], "for (" in a["guards"] or "if (major == kBazTarget.major" in a["guards"])
                             for a in p["apis"]], p["apisRuntime"]) for p in ov["registered"]]),
                [("baz:cpu", [("baz.view", 1, False), ("baz.opset", None, True)], None),
                 ("baz:rt", [("baz.rt", 2504, True)], None)])
        member = {"api": "baz.rt", "revision": 2504, "caps": [], "numerics": "EXACT"}
        other = {"api": "other.api", "revision": 1, "caps": [], "numerics": "EXACT"}
        profs = ov["canonical"] + ov["registered"]
        c.check("v8 canonapi: a member is HOLDS on the folded sample, CONDITIONAL on the runtime-argument builder and "
                "ABSENT where the runtime loop can only name another api; an api no profile names is ABSENT everywhere",
                ([cj.evaluate_member(declared, member, p)["verdict"] for p in profs],
                 [cj.evaluate_member(declared, other, p)["verdict"] for p in profs]),
                (["ABSENT", "HOLDS", "ABSENT", "CONDITIONAL"], ["ABSENT"] * 4))
        c.check("v8 canonapi: consecutive revisions render as one range",
                any("baz.opset@1..3" in line for line in cj.profile_table_lines(declared)), True)
        c.check("v8 canonapi: a constexpr aggregate is read as {field: expression}",
                cj._ProfileReader(repo).aggregates().get("kBazTarget"), {"major": "25", "minor": "4"})
        key_a, rt_a = cj.profile_key(acl["canonical"][0])
        key_b, rt_b = cj.profile_key(acl["canonical"][1])
        c.check("v8 R4: profile_key is a tuple of static members (apis as (name, revision)); two canonical profiles "
                "differing in deviceId / bf16 differ", (key_a is not None, key_b is not None, key_a != key_b, rt_a, rt_b),
                (True, True, True, [], []))


# ---------------------------------------------------------------------------
# v9: struct-scoped header defaults (F1), the Triton GPU switch merge (F2), the canonical range-for (F3), the export
# one-of (F4), lvalue registrations (F5), the MLX id (F6), PROFILE_SET_DRIFT (F7) and the chip scope of the
# registrations (F8)
# ---------------------------------------------------------------------------
V9_ARCH_STRUCT = '''struct FooArchCapability {
  int archVersion = 0;
  bool fp16 = false;
  bool bf16 = false;
  bool fp8 = false;
  bool bf16Of(int arch) const { return arch >= 73; }
  bool fp8Of(int arch) const { return arch >= 79; }
};
'''
V9_HEADER = PROFILE_HEADER.replace("struct DeviceProfile {", V9_ARCH_STRUCT + "struct DeviceProfile {")
V9_FLUSH_HEADER = '''struct EarlyEnvironment {
  bool comparisonsPreserveSubnormals = false;
  bool preservesInfNan = false;
};
struct FloatEnvironment {
  bool preservesInfNan = true;
  bool comparisonsPreserveSubnormals = true;
};
'''
V9_CPP = PROFILE_CPP_TEXT.split("namespace {\n", 1)[0] + '''void applyBar(int smMajor, int smMinor, DeviceProfile& profile) {
  const int sm = smMajor * 10 + smMinor;
  profile.deviceId = "bar:sm_" + std::to_string(sm);
  profile.fp16 = sm >= 53;
  profile.bf16 = sm >= 80;
  profile.fp8 = sm >= 89;
  profile.storage8 = true;
  profile.int8Dot = sm >= 61;
  profile.matrixUnitTypes.clear();
  if (sm >= 70) profile.matrixUnitTypes.push_back(DataType::HALF);
}
bool barInt8Dot(int major, int minor) { return major * 10 + minor >= 80; }
namespace {
const FooArchCapability kFooArchCapabilities[] = {{68, true}, {73, true}, {79, false}};
DeviceProfile hostSample(const char* id, bool bf16, std::vector<DataType> matrixTypes) {
  DeviceProfile p;
  p.deviceId = id;
  p.bf16 = bf16;
  p.storage8 = true;
  p.matrixUnitTypes = std::move(matrixTypes);
  return p;
}
std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  if (engine == kEngineAcl) {
    profiles = {hostSample("acl:neon", false, {DataType::FLOAT32}), hostSample("acl:sve", true, {})};
  } else if (engine == kEngineNnapi) {
    DeviceProfile edge;
    edge.deviceId = "nnapi:edge";
    profiles = {edge};
  } else if (engine == kEngineHexagon) {
    for (const FooArchCapability& capability : kFooArchCapabilities) {
      const int arch = capability.archVersion;
      const std::string id = "foo:v" + std::to_string(arch);
      DeviceProfile p = hostSample(id.c_str(), capability.bf16Of(arch), {});
      p.fp16 = capability.fp16;
      p.fp8 = capability.fp8Of(arch);
      profiles.push_back(p);
    }
  } else if (engine == kEngineTpu) {
    for (int gen = 4; gen <= 5; ++gen) {
      DeviceProfile p;
      p.deviceId = "tpu:v" + std::to_string(gen);
      p.bf16 = gen >= 5;
      profiles.push_back(p);
    }
  } else if (engine == kEngineMlx) {
    for (const FooArchCapability& capability : liveCapabilities()) {
      DeviceProfile p = hostSample("mlx:live", capability.bf16Of(capability.archVersion), {});
      profiles.push_back(p);
    }
  }
  return profiles;
}
}  // namespace
'''
V9_EXPORT_FILE = "libnd4j/include/graph/hexagon/FooBackend.cpp"
V9_VULKAN_FILE = "libnd4j/include/graph/vulkan/QuxContext.cpp"
V9_TRITON_FILE = "libnd4j/include/graph/gpu/QuxTriton.cpp"
V9_MLX_FILE = "libnd4j/include/graph/cpu/QuxMlx.cpp"
V9_VULKAN = '''namespace {
kernelspec::DeviceProfile quxDeviceProfile(int deviceId, const Identity& identity, const Caps& caps) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineVulkan;
  profile.ordinal = deviceId;
  profile.deviceId = "qux:" + quxHexWord(identity.vendorID);
  profile.fp16 = caps.fp16;
  profile.bf16 = false;
  profile.apis.push_back({"qux.core", 1});
  return profile;
}
}  // namespace
bool QuxContext::initialize() {
  {
    Identity identity = {};
    quxGetProperties(physicalDevice_, &identity);
    profile_ = quxDeviceProfile(deviceId_, identity, caps_);
    kernelspec::registerDeviceProfile(kernelspec::kEngineVulkan, profile_);
  }
  return true;
}
'''
V9_LVALUE = {
    "libnd4j/include/graph/cpu/QuxWide.cpp": '''namespace {
kernelspec::DeviceProfile quxBase(const Caps& caps) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "qux:base";
  profile.bf16 = false;
  profile.apis.push_back({"qux.core", 1});
  return profile;
}
kernelspec::DeviceProfile quxWide(const Caps& caps) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "qux:wide";
  profile.bf16 = true;
  profile.fp64 = false;
  profile.apis.push_back({"qux.wide", 1});
  return profile;
}
}  // namespace
void QuxWide::initialize(bool wide) {
  profile_ = quxBase(caps_);
  if (wide) {
    profile_ = quxWide(caps_);
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, profile_);
}
''',
    "libnd4j/include/graph/cpu/QuxNever.cpp": '''void QuxNever::initialize() {
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, missing_);
}
''',
    "libnd4j/include/graph/cpu/QuxMaybe.cpp": '''kernelspec::DeviceProfile quxMaybe(const Caps& caps) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "qux:maybe";
  profile.bf16 = false;
  return profile;
}
void QuxMaybe::initialize(bool on) {
  if (on) {
    profile_ = quxMaybe(caps_);
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile_);
}
''',
}
V9_TRITON = '''namespace {
void describeAmd(const std::string& arch, kernelspec::DeviceProfile& profile) {
  const bool cdna = arch.compare(0, 4, "gfx9") == 0;
  profile.subgroupSize = cdna ? 64 : 32;
  profile.bf16 = cdna ? arch >= "gfx90a" : false;
  profile.fp8 = arch.compare(0, 5, "gfx94") == 0;
}
kernelspec::DeviceProfile quxTritonProfile(int ordinal, std::string* reason) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineTriton;
  profile.ordinal = ordinal;
  char name[256] = {0};
  int smMajor = 0;
  int smMinor = 0;
  const int queryStatus = quxQuery(ordinal, name, static_cast<int>(sizeof(name)), &smMajor, &smMinor);
  if (queryStatus != 0) {
    if (reason != nullptr) *reason = "query failed";
    return kernelspec::DeviceProfile{};
  }
  profile.acceleratorName = name;
  switch (QuxTarget::detect()) {
    case QuxTarget::NVIDIA: {
      kernelspec::applyBar(smMajor, smMinor, profile);
      profile.int8Dot = kernelspec::barInt8Dot(smMajor, smMinor);
      break;
    }
    case QuxTarget::AMD: {
      const std::string arch = QuxTarget::arch();
      profile.deviceId = "hip:" + arch;
      describeAmd(arch, profile);
      profile.storage8 = true;
      profile.int8Dot = false;
      break;
    }
    case QuxTarget::INTEL: {
      const std::string arch = QuxTarget::arch();
      profile.deviceId = "xpu:" + arch;
      profile.fp64 = arch == "pvc";
      break;
    }
    default:
      profile.deviceId = "qux:unknown";
      break;
  }
  return profile;
}
void registerQuxDeviceProfiles() {
  const int count = quxCount();
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    std::string reason;
    kernelspec::DeviceProfile profile = quxTritonProfile(ordinal, &reason);
    if (!reason.empty()) {
      continue;
    }
    kernelspec::registerDeviceProfile(kernelspec::kEngineTriton, profile);
  }
}
}  // namespace
'''
V9_MLX = '''static const char* quxBackendLabel() {
  if (mx::default_device().type == mx::Device::cpu) return "CPU";
  return "Metal";
}
namespace {
kernelspec::DeviceProfile buildQuxDeviceProfile(const mx::Device& device) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineMlx;
  profile.ordinal = device.index;
  profile.deviceId = std::string("mlx:") + (device.type == mx::Device::cpu ? "CPU" : quxBackendLabel()) +
                     ":" + std::to_string(device.index);
  profile.storage8 = true;
  return profile;
}
const bool kQuxReg = [] {
  bool registered = false;
  for (int i = 0; i < 2; ++i) {
    const mx::Device device(i);
    registered |= kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, buildQuxDeviceProfile(device));
  }
  return registered;
}();
}  // namespace
'''


def v9_export(engine="kernelspec::kEngineHexagon", pre="", post=""):
    """HexagonGraphBackend's shape: the out-parameter function copies the export profile of the measured device, the
    caller registers the filled profile.  `pre` / `post` are statements before the loop / after the copy."""
    return ('''namespace {
std::string fooDeviceProfile(void* context, kernelspec::DeviceProfile* profile) {
  kernelspec::DeviceProfile measured;
  const std::string unmeasured = measureFooDevice(context, &measured);
  if (!unmeasured.empty()) return unmeasured;
''' + pre + '''  for (const kernelspec::DeviceProfile& exported : kernelspec::artifactExportProfiles(''' + engine + ''')) {
    if (exported.deviceId != measured.deviceId) continue;
    const std::string unmet = unmetClaim(exported, measured);
    if (!unmet.empty()) return measured.deviceId + " does not meet its canonical profile: " + unmet;
    *profile = exported;
''' + post + '''    return "";
  }
  return "no canonical profile is defined for " + measured.deviceId;
}
}  // namespace
bool FooBackend::ensureContext() {
  void* context = nullptr;
  kernelspec::DeviceProfile profile;
  const std::string undescribed = fooDeviceProfile(context, &profile);
  if (!undescribed.empty()) {
    return false;
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineHexagon, profile);
  return true;
}
''')


def v9_files(extra=None, cpp=None):
    files = {"libnd4j/include/graph/kernelspec/DeviceProfile.h": V9_HEADER,
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": cpp or V9_CPP}
    files.update(extra or {})
    return files


def v9_line(text, needle):
    return 1 + [i for i, line in enumerate(text.split("\n")) if needle in line][0]


def v9_val(p, field):
    return p["fields"][field]["value"]


def case_v9_struct_defaults(c):
    """v9 F1: the defaults a profile starts from come from ONE reader of the header that reads the struct it is asked
    for: `struct FooArchCapability` declares `bool fp16 = false;` ahead of `struct DeviceProfile`'s `bool fp16 = true;`
    (HexagonArchCapability does the same in the real header), and `read_device_flush` uses the same reader."""
    lines = V9_HEADER.split("\n")
    fp16_where = "%s:%d" % (cj.DEVICE_PROFILE_HEADER, 1 + lines.index("  bool fp16 = true;"))
    members = cj.read_header_members(V9_HEADER)
    c.check("v9 F1: a member two structs share is read from the struct asked for (DeviceProfile's `fp16 = true`, not the "
            "earlier struct's `fp16 = false`), a FloatEnvironment member keeps its prefix, a struct nobody asked for is "
            "not read", (members["fp16"]["default"], members["fp16"]["explicit"], members["fp16"]["where"],
                         members["floatEnvironment.preservesInfNan"]["default"], "archVersion" in members),
            (True, True, fp16_where, True, False))
    c.check("v9 F1: structs= selects the structs read",
            sorted(cj.read_header_members(V9_HEADER, structs=("FloatEnvironment",))), ["floatEnvironment.preservesInfNan"])
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v9_files())
        declared = cj.read_declared_profiles(repo)
        reader = cj._ProfileReader(repo)
        sve = declared["engines"]["acl"]["canonical"][1]
        c.check("v9 F1: the profile reader's defaults are DeviceProfile's own (fp16 true, fp8 false) with the line of each",
                (reader.defaults["fp16"], reader.defaults["fp8"], reader.default_where["fp16"]), (True, False, fp16_where))
        c.check("v9 F1: a canonical profile that never writes fp16 holds that default (the struct-scoped one)",
                (sve["id"], v9_val(sve, "fp16"), sve["fields"]["fp16"]["reason"].startswith("default (")),
                ("acl:sve", True, True))
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {cj.DEVICE_PROFILE_HEADER: V9_FLUSH_HEADER})
        flush = cj.read_device_flush(repo)
        c.check("v9 F1: read_device_flush reads FloatEnvironment's own defaults (true), not an earlier struct's (false)",
                (flush["defaults"], flush["defaultsWhere"]),
                ({"comparisonsPreserveSubnormals": True, "preservesInfNan": True},
                 {"comparisonsPreserveSubnormals": "%s:7" % cj.DEVICE_PROFILE_HEADER,
                  "preservesInfNan": "%s:6" % cj.DEVICE_PROFILE_HEADER}))


def case_v9_canonical_loop(c):
    """v9 F3: a canonical branch whose profiles a range-for builds (HexagonGraphBackend's table of HVX architectures)
    is one profile per element of the table; a counted loop is one per value; a loop over a runtime sequence stays one."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v9_files())
        declared = cj.read_declared_profiles(repo)
        hx = declared["engines"]["hexagon"]["canonical"]
        c.check("v9 F3: a range-for over a namespace-scope array of aggregates is one canonical profile per element: the "
                "id from the loop's locals, a member read through the element, the element's one-line methods evaluated "
                "on its own members",
                [(p["id"], v9_val(p, "fp16"), v9_val(p, "bf16"), v9_val(p, "fp8"), v9_val(p, "storage8")) for p in hx],
                [("foo:v68", True, False, False, True), ("foo:v73", True, True, False, True),
                 ("foo:v79", False, True, True, True)])
        keys = [cj.profile_key(p) for p in hx]
        c.check("v9 F3: every unrolled profile has a static profileKey, the three differ, the engine is the branch's",
                ([k[0] is not None for k in keys], len(set(k[0] for k in keys)),
                 [p["key"]["engine"]["value"] for p in hx], [p["keyRuntime"] for p in hx]),
                ([True] * 3, 3, ["hexagon"] * 3, [[]] * 3))
        c.check("v9 F3: the unrolled profiles are canonical and come from one declaration site",
                (len(set(p["where"] for p in hx)), [p["origin"] for p in hx]), (1, ["canonical"] * 3))
        tpu = declared["engines"]["tpu"]["canonical"]
        c.check("v9 F3: a counted loop over constants builds one profile per value, the counter folded into id and fact",
                [(p["id"], v9_val(p, "bf16"), cj.profile_key(p)[0] is not None) for p in tpu],
                [("tpu:v4", False, True), ("tpu:v5", True, True)])
        mlx = declared["engines"]["mlx"]["canonical"]
        c.check("v9 F3: a loop over a runtime sequence stays ONE profile; the fact that depends on the element is the "
                "named condition naming it", (len(mlx), mlx[0]["id"], v9_val(mlx[0], "bf16"),
                                               "bf16Of" in mlx[0]["fields"]["bf16"]["reason"]), (1, "mlx:live", None, True))


def case_v9_export_oneof(c):
    """v9 F4: `*profile = exported;` inside `for (... : artifactExportProfiles(<engine>))` registers one of the engine's
    export profiles, which differ from the canonical samples by ordinal and engine only; the registered profile is
    deduped against the samples it is, as coverageDeviceProfiles does."""
    def read(cpp=None, **kw):
        with tempfile.TemporaryDirectory() as repo:
            tree(repo, v9_files({V9_EXPORT_FILE: v9_export(**kw)}, cpp))
            return cj.read_declared_profiles(repo)

    declared = read()
    hx = declared["engines"]["hexagon"]
    ids = "foo:v68 | foo:v73 | foo:v79"
    c.check("v9 F4: the registration is one record deduped against the canonical samples (one-of the three), nothing is "
            "registered on top of them, no registration is left unread",
            ([d["profile"] for d in hx["deduped"]], [bool(d.get("oneOf")) for d in hx["deduped"]],
             len(hx["registered"]), declared["unread"]), ([ids], [True], 0, []))
    lines = cj.profile_table_lines(declared)
    c.check("v9 F4: the rendering counts it as deduped and names the samples it is one of and where it copies them",
            ("engine hexagon: 3 canonical, 0 registered, 1 deduped (profileKey equal to an earlier profile of the set)"
             in lines, any("is one of %s (the export profiles it copies at %s:" % (ids, V9_EXPORT_FILE) in line
                           for line in lines)), (True, True))
    c.check("v9 F4: the engine's profiles (member verdicts) and its declared profile set are the canonical samples",
            ([p["id"] for p in cj.engine_profiles(declared, "hexagon")],
             cj.declared_profile_set(declared, "hexagon", "cpu")["registered"]),
            (["foo:v68", "foo:v73", "foo:v79"], []))
    after = read(post="    profile->fp16 = false;\n")["engines"]["hexagon"]
    reg = after["registered"][0] if after["registered"] else None
    c.check("v9 F4: a write after the binding ends the one-of: an ordinary registered profile; the written fact is "
            "conditional on the loop it is written in (the named condition names that), every other fact the named "
            "condition of the export set",
            (len(after["registered"]), after["deduped"], reg and reg.get("oneOf"), reg and v9_val(reg, "fp16"),
             reg and v9_val(reg, "bf16"),
             reg is not None and "one of the export profiles of hexagon" in reg["fields"]["bf16"]["reason"],
             reg is not None and reg["fields"]["fp16"]["reason"].startswith(
                 "fp16 written inside `for (const kernelspec::DeviceProfile& exported"),
             reg is not None and "inside `for (const kernelspec::DeviceProfile& exported" in reg["fields"]["fp16"]["guards"]),
            (1, [], None, None, None, True, True, True))
    other = read(engine="kernelspec::kEngineMlx")["engines"]["hexagon"]
    reg = other["registered"][0] if other["registered"] else None
    c.check("v9 F4: the export set of another engine is not the registration's engine's samples: not a one-of",
            (len(other["registered"]), other["deduped"], reg and reg.get("oneOf"),
             reg is not None and "one of the export profiles of mlx" in reg["fields"]["bf16"]["reason"]),
            (1, [], None, True))
    prior = read(pre="  *profile = measured;\n")["engines"]["hexagon"]
    c.check("v9 F4: an unread whole-profile write before the binding ends the one-of too",
            (len(prior["registered"]), prior["deduped"], prior["registered"][0].get("oneOf") if prior["registered"]
             else "none"), (1, [], None))
    keyed = read(cpp=V9_CPP.replace("key << engine << deviceId", "key << engine << ordinal << deviceId"))
    keyed = keyed["engines"]["hexagon"]
    c.check("v9 F4: when profileKey serializes `ordinal` (which the export copy sets) the registration is not the "
            "sample it copies", (len(keyed["registered"]), keyed["deduped"],
                                 keyed["registered"][0].get("oneOf") if keyed["registered"] else "none"), (1, [], None))


def case_v9_lvalue_registration(c):
    """v9 F5: `member_ = builder(...)` then `registerDeviceProfile(engine, member_)` (VulkanDeviceContext's shape): the
    member is the lvalue its function assigns; a conditional reassignment merges as a path; a member that is never
    assigned is not read."""
    files = v9_files({V9_VULKAN_FILE: V9_VULKAN})
    files.update(V9_LVALUE)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        declared = cj.read_declared_profiles(repo)
    engines = declared["engines"]
    vk = engines["vulkan"]["registered"]
    c.check("v9 F5: the registered member is the profile its builder returns with the arguments bound: a runtime id part, "
            "a runtime fp16 (the named condition), a literal bf16 and api",
            (len(vk), vk[0]["id"], v9_val(vk[0], "fp16"), vk[0]["fields"]["fp16"]["reason"], v9_val(vk[0], "bf16"),
             [(a["api"], a["revision"], a["guards"]) for a in vk[0]["apis"]], vk[0]["origin"]),
            (1, "qux:<quxHexWord(identity.vendorID)>", None, "caps.fp16", False, [("qux.core", 1, "")], "registered"))
    c.check("v9 F5: every registration is bound or listed (the never-assigned member is the one listed)",
            [(w.split(":")[0], "neither declared nor assigned" in why) for w, why in declared["unread"]],
            [("libnd4j/include/graph/cpu/QuxNever.cpp", True)])
    wide = engines["mlx"]["registered"]
    p = wide[0]
    pat = cj.id_pattern(p["idAlts"])
    c.check("v9 F5: a conditional reassignment is a merged path: the id is either path's; a fact the paths disagree on is "
            "the named condition carrying the guard; a fact they agree on stays a value",
            (len(wide), bool(pat.match("qux:base")), bool(pat.match("qux:wide")), bool(pat.match("qux:other")),
             v9_val(p, "bf16"), "wide" in p["fields"]["bf16"]["reason"], v9_val(p, "fp64"), v9_val(p, "int64"),
             v9_val(p, "fp16")), (1, True, True, False, None, True, None, True, True))
    member = {"api": "qux.wide", "revision": 1, "caps": (), "numerics": "EXACT"}
    c.check("v9 F5: an api only the guarded path lists is CONDITIONAL on the merged profile",
            cj.evaluate_member(declared, member, p)["verdict"], cj.PV_CONDITIONAL)
    nn = engines["nnapi"]["registered"]
    c.check("v9 F5: an assignment that dominates nothing and has no earlier one: the profile it builds where its guard "
            "held, every fact it disagrees with the unassigned path on a named condition naming that",
            (len(nn), nn[0]["id"], v9_val(nn[0], "bf16"), "not assigned on every path" in nn[0]["fields"]["bf16"]["reason"]),
            (1, "qux:maybe", None, True))


def case_v9_triton_and_mlx(c):
    """v9 F2 + F6: a registered profile built by a switch over the target (TritonGraphBackend's tritonDeviceProfile): the
    path-merged id and facts; a builder whose id is a ternary over a runtime device (MlxGraphBackend)."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v9_files({V9_TRITON_FILE: V9_TRITON, V9_MLX_FILE: V9_MLX}))
        declared = cj.read_declared_profiles(repo)
    tri = declared["engines"]["triton"]["registered"]
    p = tri[0]
    why = lambda f: p["fields"][f]["reason"]
    c.check("v9 F2: the device loop's registration is one profile, none unread", (len(tri), declared["unread"]), (1, []))
    c.check("v9 F2: the id is the union of the switch paths' ids in case order (the NVIDIA one from the called function "
            "with the runtime sm named), the default case last", p["id"],
            "bar:sm_<sm> | hip:<arch> | xpu:<arch> | qux:unknown")
    c.check("v9 F2: fp16 is derived from the runtime sm on the NVIDIA path and left at the default elsewhere: the named "
            "condition naming each path", (v9_val(p, "fp16"), why("fp16").startswith(
                "case QuxTarget::NVIDIA: fp16 = sm >= 53 (libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp:"),
                                            why("fp16").endswith("; otherwise: yes (default)")), (None, True, True))
    c.check("v9 F2: fp8 names the NVIDIA derivation, the AMD one (set inside a called function) and the default",
            ("case QuxTarget::NVIDIA: fp8 = sm >= 89" in why("fp8"),
             "case QuxTarget::AMD: fp8 = arch.compare(0, 5, \"gfx94\") == 0" in why("fp8"),
             "otherwise: no (default)" in why("fp8")), (True, True, True))
    c.check("v9 F2: a fact every path writes the same value of stays a value; one a single path writes stays a named "
            "condition (fp64 under INTEL only)", (v9_val(p, "int64"), v9_val(p, "fp64"),
                                                  "case QuxTarget::INTEL: fp64 = arch == \"pvc\"" in why("fp64")),
            (True, None, True))
    c.check("v9 F2: a fact set by a called function on one path and by a literal on another names both; a call that "
            "decides a fact shows its call, the callee's own expression and the line of each",
            (v9_val(p, "storage8"), "case QuxTarget::NVIDIA: storage8 = true" in why("storage8"),
             "case QuxTarget::AMD: storage8 = true" in why("storage8"), v9_val(p, "int8Dot"),
             "case QuxTarget::NVIDIA: int8Dot = kernelspec::barInt8Dot(smMajor, smMinor) = major * 10 + minor >= 80 ("
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp:" in why("int8Dot"),
             "(libnd4j/include/graph/gpu/QuxTriton.cpp:" in why("int8Dot")), (None, True, True, None, True, True))
    c.check("v9 F2: a matrix unit pushed under a runtime guard on one path is a named condition",
            v9_val(p, "matrixUnitTypes"), None)
    c.check("v9 F2: every fact after the early return is under that guard, which the rendering states once",
            ("early return in `if (queryStatus != 0)`" in p["fields"]["fp16"]["guards"],
             "every ? / ?(..) fact above is under: early return in `if (queryStatus != 0)`" in
             "\n".join(cj.profile_table_lines(declared)), "deviceId" in p["keyRuntime"]), (True, True, True))
    mlx = declared["engines"]["mlx"]["registered"]
    c.check("v9 F6: a ternary over a runtime device in the id is two alternatives, the runtime parts named",
            (len(mlx), mlx[0]["id"], len(mlx[0]["idAlts"])),
            (1, "mlx:CPU:<device.index> | mlx:<quxBackendLabel()>:<device.index>", 2))
    pat = cj.id_pattern(mlx[0]["idAlts"])
    c.check("v9 F6: the ids the registry prints for such devices match its pattern, others do not",
            [bool(pat.match(i)) for i in ("mlx:CPU:0", "mlx:Metal:1", "mlx:CUDA:12", "mlx:CPU", "xx:CPU:0")],
            [True, True, True, False, False])


def case_v9_profile_set_drift(c):
    """v9 F7: the profile set the census lists per lane (COVERAGE_LANE_PROFILES / `profiles=<n>`) against the declared one:
    canonical samples plus the registrations the chip compiles; each disagreement is a DEFECT of class
    PROFILE_SET_DRIFT."""
    files = v9_files(dict({"libnd4j/include/graph/cpu/AclLike.cpp": PROFILE_ACL,
                           "libnd4j/include/graph/cpu/NnapiLike.cpp": PROFILE_NNAPI}, **acl_facts_files()))
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        declared = cj.read_declared_profiles(repo)

    def check(lines, chip="cpu"):
        census = cj.parse_census(["ROWFACTS_ARTIFACT " + chip] + lines)
        report = {"defects": []}
        cj._crosscheck_profile_sets(report, census, declared)
        return report

    def problems(lines, chip="cpu"):
        return [(d["lane"], d["detail"]) for d in check(lines, chip)["defects"]]

    census = cj.parse_census(["COVERAGE_LANE_PROFILES acl acl:neon acl:sve", "COVERAGE_LANE_PROFILES hexagon",
                              "COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=2", "COVERAGE_TABLE_LANES acl,nnapi"])
    c.check("v9 F7: the census parses the listed ids (a lane with none lists none) and the `profiles=<n>` of a checkable lane",
            (census.lane_profiles, census.checkable_profiles, census.checkable),
            ({"acl": ["acl:neon", "acl:sve"], "hexagon": []}, {"nnapi": 2}, ["nnapi"]))
    agree = check(["COVERAGE_LANE_PROFILES acl acl:neon acl:sve acl:neon+sve",
                   "COVERAGE_LANE_PROFILES hexagon foo:v68 foo:v73 foo:v79",
                   "COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=2"])
    c.check("v9 F7: canonical samples plus an id a compiled registration prints (its alternatives), and a count that is at "
            "least the canonical count when a registration is compiled, are all AGREE: no defect",
            (dict((lane, s["class"]) for lane, s in sorted(agree["profileSets"].items())), agree["defects"],
             agree["profileSets"]["acl"]["censusCount"], agree["profileSets"]["nnapi"]["census"]),
            ({"acl": "AGREE", "hexagon": "AGREE", "nnapi": "AGREE"}, [], 3, None))
    c.check("v9 F7: a declared canonical sample the census does not list is PROFILE_SET_DRIFT",
            problems(["COVERAGE_LANE_PROFILES acl acl:neon"]),
            [("acl", "declared canonical samples the census does not list: acl:sve")])
    c.check("v9 F7: a lane the census lists with no profile misses every canonical sample",
            problems(["COVERAGE_LANE_PROFILES hexagon"]),
            [("hexagon", "declared canonical samples the census does not list: foo:v68, foo:v73, foo:v79")])
    c.check("v9 F7: a census id no canonical sample or compiled registration produces is PROFILE_SET_DRIFT",
            problems(["COVERAGE_LANE_PROFILES hexagon foo:v68 foo:v73 foo:v79 foo:v81"]),
            [("hexagon", "census profiles that no declared canonical sample or compiled registration produces: foo:v81")])
    c.check("v9 F7: a registration whose id the reader could not read may print any id: an extra id is not drift then",
            problems(["COVERAGE_LANE_PROFILES nnapi nnapi:edge nnapi:whatever"]), [])
    c.check("v9 F7: a count that disagrees with the list, and one above the canonical count where no registration is "
            "compiled, are both reported",
            problems(["COVERAGE_LANE_PROFILES hexagon foo:v68 foo:v73 foo:v79",
                      "COVERAGE_CHECKABLE_LANE hexagon DELEGATION profiles=5"]),
            [("hexagon", "the census counts 5 profiles but lists 3"),
             ("hexagon", "the census counts 5 profiles; the declared set is the 3 canonical samples (no registration is "
                         "compiled on chip cpu: none)")])
    c.check("v9 F7: a count below the canonical count is PROFILE_SET_DRIFT",
            problems(["COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=0"]),
            [("nnapi", "the census counts 0 profiles, fewer than the 1 declared canonical samples")])
    c.check("v9 F7: a lane no declared source names is PROFILE_SET_DRIFT",
            problems(["COVERAGE_LANE_PROFILES zork zork:a"]),
            [("zork", "the census lists profiles for zork but no declared source (canonicalProfiles branch or registration) "
                      "names that engine")])
    c.check("v9 F7: PROFILE_SET_DRIFT is a closed class and each defect carries it",
            (cj.check_class("PROFILE_SET_DRIFT"), "PROFILE_SET_DRIFT" in cj.CROSSCHECK_CLASSES,
             [(d["class"], d["direction"], d["row"]) for d in check(["COVERAGE_LANE_PROFILES acl acl:neon"])["defects"]],
             check(["COVERAGE_LANE_PROFILES acl acl:neon"])["profileSets"]["acl"]["class"]),
            ("PROFILE_SET_DRIFT", True, [("PROFILE_SET_DRIFT", "profileSet", "-")], "PROFILE_SET_DRIFT"))
    rf = cj.parse_row_facts(xc_facts())
    cen = cj.parse_census(xc_census().split("\n") + ["COVERAGE_LANE_PROFILES hexagon foo:v68"])
    ms = {"laneA": models()["laneA"]}
    rows = cj.join_rows(rf, ms, None, cen.expected)
    base = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None)
    full = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None, None, declared, samples=False)   # v10: only the profile sets
    c.check("v9 F7: crosscheck(profiles=...) adds the profile-set defects to the row defects and counts them; without "
            "profiles nothing is checked", (base["profileSets"], full["defectCount"] - base["defectCount"],
                                            full["defects"][-1]["class"], full["defects"][-1]["lane"]),
            ({}, 1, "PROFILE_SET_DRIFT", "hexagon"))
    text = cj.render_crosscheck(full)
    c.check("v9 F7: the rendering has the profile-set line per lane and the defect line, and the report is JSON "
            "(the compiled id patterns are not in it)",
            ("profile set hexagon: census 1 listed | declared 3 canonical + 0 compiled registrations | PROFILE_SET_DRIFT"
             in text, "DEFECT hexagon - [profileSet]: declared canonical samples the census does not list: foo:v73, foo:v79"
             in text, json.loads(json.dumps(full))["profileSets"]["hexagon"]["class"]),
            (True, True, "PROFILE_SET_DRIFT"))
    why = "FileNotFoundError: [Errno 2] No such file or directory: 'DeviceProfile.cpp'"
    c.check("v9 F7: a tree with no profile sources does not skip the check silently: the report says the profile sets are "
            "not checked and why, and a report that checked them says nothing of the kind",
            ("profile sets: not checked (%s)" % why in cj.render_crosscheck(dict(base, profileSetsNotChecked=why)),
             "profile sets: not checked" in cj.render_crosscheck(dict(full, profileSetsNotChecked=None)),
             "profile sets: not checked" in text), (True, False, False))


V9_CONFIG = "#ifndef LIBND4J_CONFIG_H\n#define LIBND4J_CONFIG_H\n#define HAVE_FOO 0\n#define HAVE_ON 1\n#endif\n"
V9_CHIP_DIR = "libnd4j/include/graph/cpu/"


def v9_reg(pid, api=None, engine="kEngineAcl"):
    fn = "register_" + pid.replace(":", "_").replace("-", "_")
    text = "void %s() {\n  kernelspec::DeviceProfile profile;\n  profile.deviceId = \"%s\";\n" % (fn, pid)
    if api is not None:
        text += "  profile.apis.push_back({\"%s\", 1});\n" % api
    return text + "  kernelspec::registerDeviceProfile(kernelspec::%s, profile);\n}\n" % engine


V9_CHIP_SOURCES = {
    "ChipBuilt.cpp": v9_reg("chip:built"),
    "ChipMissing.cpp": v9_reg("chip:missing", "missing.api"),
    "ChipOff.cpp": "#if HAVE_FOO\n" + v9_reg("chip:off", "off.api") + "#endif\n",
    "ChipOn.cpp": "#ifdef HAVE_ON\n" + v9_reg("chip:on") + "#endif\n",
    "ChipChain.cpp": ("#if HAVE_FOO\n" + v9_reg("chip:chain-if") + "#elif HAVE_ON\n" + v9_reg("chip:chain-elif") +
                      "#else\n" + v9_reg("chip:chain-else") + "#endif\n"),
    # v10 V5: a macro of the project's namespace (HAVE_* / SD_*) that nothing defines is undefined; the undecidable guard
    # of this case reads a macro an SDK or the compiler may define (no project prefix)
    "ChipMystery.cpp": "#if SDK_MYSTERY\n" + v9_reg("chip:mystery") + "#endif\n",
    "ChipShort.cpp": "#if HAVE_FOO && HAVE_MYSTERY\n" + v9_reg("chip:short") + "#endif\n",
    "ChipFlag.cpp": "#if HAVE_FLAG\n" + v9_reg("chip:flag") + "#endif\n",
    "ChipNested.cpp": "#ifdef HAVE_ON\n#if HAVE_FOO\n" + v9_reg("chip:nested") + "#endif\n#endif\n",
    "ChipHeader.h": v9_reg("chip:header"),
    "ChipNnapi.cpp": v9_reg("chip:nnapi", "nnapi.api", "kEngineNnapi"),
}


def v9_chip_build(repo, chip, listed=None, flags=None, config=None, sub=None):
    """libnd4j/blasbuild/<chip>[/<sub>]: include/config.h when `config`, and a compile_commands.json naming the sources
    `listed` (each with the extra arguments `flags[rel]`) when `listed` is not None."""
    build = os.path.join(repo, "libnd4j", "blasbuild", chip, *([sub] if sub else []))
    os.makedirs(os.path.join(build, "include"), exist_ok=True)
    if config is not None:
        with open(os.path.join(build, "include", "config.h"), "w") as f:
            f.write(config)
    if listed is not None:
        entries = [{"directory": build, "file": os.path.join(repo, rel),
                    "arguments": ["c++", "-c", os.path.join(repo, rel)] + list((flags or {}).get(rel, []))}
                   for rel in listed]
        with open(os.path.join(build, "compile_commands.json"), "w") as f:
            json.dump(entries, f)


def case_v9_chip_scope(c):
    """v9 F8: which registrations a chip's native artifact compiles, from libnd4j/blasbuild/<chip>: the compile database
    (membership), include/config.h and the file's own -D options (the preprocessor guards around the registration).
    A registration the chip does not compile is not in the chip's profile set; one whose scope cannot be decided stays,
    with the reason; no chip scope is ever guessed."""
    c.check("v9 F8: -D options of one compile command: `-DA=2`, `-D B`, `-DC`, `-DS=str`",
            cj.command_defines(["c++", "-DA=2", "-D", "B", "-DC", "-DS=str", "-c", "x.cpp"]),
            {"A": 2, "B": 1, "C": 1, "S": "str"})
    c.check("v9 F8: a preprocessor condition over the chip's macros is three-valued: `0 && X` is false, `0 || X` is "
            "undecided, `defined(A) || defined(B)` holds when A does, a macro neither defines is undecided, never 0",
            [cj.eval_preprocessor(e, d)[0] for e, d in (
                ("(HAVE_FOO && HAVE_MYSTERY)", {"HAVE_FOO": 0}), ("(HAVE_FOO || HAVE_MYSTERY)", {"HAVE_FOO": 0}),
                ("defined(A) || defined(B)", {"A": 1}), ("(LEVEL >= 3)", {"LEVEL": 4}), ("(LEVEL >= 3)", {}),
                ("(LEVEL >= 3)", {"LEVEL": "x"}))], [False, None, True, True, None, None])
    c.check("v9 F8: the reason names the macro the condition needs and says an undefined one is undefined",
            (cj.eval_preprocessor("(HAVE_FOO && HAVE_MYSTERY)", {"HAVE_FOO": 0})[1],
             cj.eval_preprocessor("(HAVE_MYSTERY)", {})[1]),
            ("condition `(HAVE_FOO && HAVE_MYSTERY)` (HAVE_FOO=0, HAVE_MYSTERY undefined)",
             "condition `(HAVE_MYSTERY)` depends on HAVE_MYSTERY, which neither config.h nor the compile command "
             "defines"))
    files = v9_files(dict((V9_CHIP_DIR + name, text) for name, text in V9_CHIP_SOURCES.items()))
    files[V9_EXPORT_FILE] = v9_export()
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, files)
        listed = [V9_CHIP_DIR + n for n in sorted(V9_CHIP_SOURCES) if n.endswith(".cpp") and n not in (
            "ChipMissing.cpp", "ChipNnapi.cpp")]
        flags = {V9_CHIP_DIR + "ChipFlag.cpp": ["-DHAVE_FLAG=1"]}
        v9_chip_build(repo, "cpu", listed, flags, V9_CONFIG)
        v9_chip_build(repo, "cuda", None, None, V9_CONFIG)
        v9_chip_build(repo, "levelzero", listed, None, None)
        v9_chip_build(repo, "tpu", listed, flags, V9_CONFIG, "linux-x86_64")
        v9_chip_build(repo, "hexagon", [V9_EXPORT_FILE], None, V9_CONFIG)
        declared = cj.read_declared_profiles(repo)
        acl = declared["engines"]["acl"]
        scope = lambda p, chip: cj.registration_scope(declared, p, chip)
        c.check("v9 F8: every registration of the tree is read", (len(acl["registered"]), declared["unread"]), (12, []))
        states = dict((p["id"], scope(p, "cpu")[0]) for p in acl["registered"])
        c.check("v9 F8: the cpu artifact: membership of the compile database, #if / #ifdef / #elif / #else chains, a nested "
                "guard, a short-circuit, a -D option of the file's own command, an undecidable macro, a header", states,
                {"chip:built": "built", "chip:missing": "not-built", "chip:off": "not-built", "chip:on": "built",
                 "chip:chain-if": "not-built", "chip:chain-elif": "built", "chip:chain-else": "not-built",
                 "chip:mystery": "unknown", "chip:short": "not-built", "chip:flag": "built", "chip:nested": "not-built",
                 "chip:header": "unknown"})
        why = dict((p["id"], scope(p, "cpu")[1]) for p in acl["registered"])
        c.check("v9 F8: a file outside the compile database says so and names the database", why["chip:missing"],
                "libnd4j/include/graph/cpu/ChipMissing.cpp is not a translation unit of "
                "libnd4j/blasbuild/cpu/compile_commands.json")
        c.check("v9 F8: a false guard names the directive, its line and the macro values that decided it", why["chip:off"],
                "#if HAVE_FOO at libnd4j/include/graph/cpu/ChipOff.cpp:1 is false, condition `(HAVE_FOO)` (HAVE_FOO=0)")
        c.check("v9 F8: a chain's later branch carries the earlier branches' negation in its reason, and a nested guard "
                "its own line",
                (why["chip:chain-else"].startswith(
                    "#else (after #if HAVE_FOO, #elif HAVE_ON) at libnd4j/include/graph/cpu/ChipChain.cpp:1 is false"),
                 why["chip:nested"].startswith("#if HAVE_FOO at libnd4j/include/graph/cpu/ChipNested.cpp:2 is false"),
                 why["chip:short"].startswith("#if HAVE_FOO && HAVE_MYSTERY at libnd4j/include/graph/cpu/ChipShort.cpp:1 is "
                                              "false")), (True, True, True))
        c.check("v9 F8: an undecidable guard and a header registration stay with their reasons",
                (why["chip:mystery"].startswith(
                    "#if SDK_MYSTERY at libnd4j/include/graph/cpu/ChipMystery.cpp:1: condition `(SDK_MYSTERY)` depends "
                    "on SDK_MYSTERY"), why["chip:header"]),
                (True, "libnd4j/include/graph/cpu/ChipHeader.h is a header: the translation units that include it are "
                       "not traced"))
        in_set = [p["id"] for p in cj.engine_profiles(declared, "acl", "cpu")]
        c.check("v9 F8: the cpu profile set is the canonical samples, then the registrations that are built or undecided "
                "(not the ones the artifact does not compile)",
                (in_set[:2], sorted(in_set[2:])),
                (["acl:neon", "acl:sve"], ["chip:built", "chip:chain-elif", "chip:flag", "chip:header", "chip:mystery",
                                           "chip:on"]))
        c.check("v9 F8: with no chip every registration is in the set",
                len(cj.engine_profiles(declared, "acl")), 2 + 12)
        c.check("v9 F8: a chip with a config.h but no compile database, and one with no build tree: every registration is "
                "undecided and stays, each with its own reason",
                (sorted(set(scope(p, "cuda")[0] for p in acl["registered"])),
                 "has no compile database" in scope(acl["registered"][0], "cuda")[1],
                 sorted(set(scope(p, "vulkan")[0] for p in acl["registered"])),
                 "chip vulkan has no build tree libnd4j/blasbuild/vulkan" in scope(acl["registered"][0], "vulkan")[1],
                 len(cj.engine_profiles(declared, "acl", "vulkan"))), (["unknown"], True, ["unknown"], True, 2 + 12))
        lz = dict((p["id"], scope(p, "levelzero")) for p in acl["registered"])
        c.check("v9 F8: a chip with a compile database and no config.h still decides membership (a file outside the "
                "database is not built, an unguarded file in it is built); every guard is undecided, the reason naming "
                "the missing config.h",
                (lz["chip:missing"][0], lz["chip:built"][0],
                 sorted(set(v[0] for k, v in lz.items() if k not in ("chip:missing", "chip:built"))),
                 "; chip levelzero has no libnd4j/blasbuild/levelzero/include/config.h" in lz["chip:off"][1]),
                ("not-built", "built", ["unknown"], True))
        c.check("v9 F8: a chip built into a platform subdirectory (blasbuild/<chip>/<platform>/ with the database and "
                "include/config.h in it) decides exactly as the same build directly under the chip does",
                dict((p["id"], scope(p, "tpu")[0]) for p in acl["registered"]), states)
        off = {"api": "off.api", "revision": 1, "caps": (), "numerics": "EXACT"}
        verdict = lambda chip: cj.aggregate_profile_verdicts(cj.member_profile_verdicts(declared, off, "acl", chip))
        c.check("v9 F8: a member only an unbuilt registration lists is HOLDS without a chip and on a chip that cannot say, "
                "ABSENT on the chip that does not compile it", [verdict(None), verdict("cpu"), verdict("cuda")],
                ["HOLDS", "ABSENT", "HOLDS"])
        dps = cj.declared_profile_set(declared, "acl", "cpu")
        c.check("v9 F8: the declared profile set names what the chip does not build (with the reason) and each kept "
                "registration's scope",
                (sorted(n["id"] for n in dps["notBuilt"]), sorted((r["id"], r["scope"]) for r in dps["registered"])),
                (["chip:chain-else", "chip:chain-if", "chip:missing", "chip:nested", "chip:off", "chip:short"],
                 [("chip:built", "built"), ("chip:chain-elif", "built"), ("chip:flag", "built"),
                  ("chip:header", "unknown"), ("chip:mystery", "unknown"), ("chip:on", "built")]))
        lines = cj.profile_table_lines(declared, "cpu")
        c.check("v9 F8: the table counts what the chip does not build, names it with its reason, and says why an undecided "
                "registration is kept",
                ("engine acl: 2 canonical, 6 registered, 6 not built for chip cpu" in lines,
                 any(l.startswith("  chip:off [registered, libnd4j/include/graph/cpu/ChipOff.cpp:") and
                     "not built for chip cpu (#if HAVE_FOO at libnd4j/include/graph/cpu/ChipOff.cpp:1 is false" in l
                     for l in lines),
                 any(l.startswith("  chip:mystery [registered, ") and "; kept, chip cpu scope not decided: #if SDK_MYSTERY "
                     "at" in l for l in lines),
                 not any("not built" in l for l in cj.profile_table_lines(declared))), (True, True, True, True))
        out = io.StringIO()
        saved = sys.stdout
        sys.stdout = out
        try:
            code = cj.main(["--repo", repo, "profiles", "--chip", "cpu"])
        finally:
            sys.stdout = saved
        err = io.StringIO()
        saved_err = sys.stderr
        sys.stderr = err
        try:
            bad = cj.main(["--repo", repo, "profiles", "--chip", "gpu"])
        finally:
            sys.stderr = saved_err
        c.check("v9 F8: `profiles --chip <c>` prints the chip's table; a chip that is not one is an error",
                (code, "6 not built for chip cpu" in out.getvalue(), bad, "is not one of" in err.getvalue()),
                (0, True, 2, True))
        hx_dedup = declared["engines"]["hexagon"]["deduped"]
        hx_where = "%s:%d" % (V9_EXPORT_FILE, v9_line(v9_export(), "registerDeviceProfile"))
        c.check("v9 F8: a deduped registration (one of the export profiles) is in no profile set, and the chip compiles it "
                "or not like any other registration: not built on the chip whose database lacks its file, built on the "
                "chip whose database has it, undecided on a chip with no database",
                (len(hx_dedup), hx_dedup[0]["build"]["file"], [scope(hx_dedup[0], chip)[0] for chip in (
                    "cpu", "hexagon", "cuda", "vulkan")], scope(hx_dedup[0], "cpu")[1],
                 [p["id"] for p in cj.engine_profiles(declared, "hexagon", "cpu")]),
                (1, V9_EXPORT_FILE, ["not-built", "built", "unknown", "unknown"],
                 "%s is not a translation unit of libnd4j/blasbuild/cpu/compile_commands.json" % V9_EXPORT_FILE,
                 ["foo:v68", "foo:v73", "foo:v79"]))
        cpu_lines = cj.profile_table_lines(declared, "cpu")
        hx_lines = cj.profile_table_lines(declared, "hexagon")
        cuda_lines = cj.profile_table_lines(declared, "cuda")
        c.check("v9 F8: the table says `not built for chip cpu (<why>)` for a deduped registration the chip does not "
                "compile (counted as not built, no `deduped:` line), `deduped` for one it compiles, and keeps it deduped "
                "with the reason as a note on a chip that cannot say",
                ("engine hexagon: 3 canonical, 0 registered, 1 not built for chip cpu" in cpu_lines,
                 "  the registered profile [registered, %s] not built for chip cpu (%s is not a translation unit of "
                 "libnd4j/blasbuild/cpu/compile_commands.json)" % (hx_where, V9_EXPORT_FILE) in cpu_lines,
                 any(l.startswith("  deduped: the registered profile [registered, %s]" % hx_where) for l in cpu_lines),
                 "engine hexagon: 3 canonical, 0 registered, 1 deduped (profileKey equal to an earlier profile of the set)"
                 in hx_lines,
                 any(l.startswith("  deduped: the registered profile [registered, %s]" % hx_where) and "; kept, chip" not in l
                     for l in hx_lines),
                 any(l.startswith("  deduped: the registered profile [registered, %s]" % hx_where) and
                     "; kept, chip cuda scope not decided: chip cuda has no compile database" in l for l in cuda_lines)),
                (True, True, False, True, True, True))
        census = lambda text, chip: cj.parse_census(["ROWFACTS_ARTIFACT " + chip, text])

        def drift(text, chip):
            report = {"defects": []}
            cj._crosscheck_profile_sets(report, census(text, chip), declared)
            return [d["detail"] for d in report["defects"]]

        nnapi_where = "libnd4j/include/graph/cpu/ChipNnapi.cpp:%d" % v9_line(V9_CHIP_SOURCES["ChipNnapi.cpp"],
                                                                              "registerDeviceProfile")
        c.check("v9 F7 + F8: a lane whose only registration the chip does not compile has exactly its canonical samples "
                "(a larger census count is drift, naming the registration and why it is out); on a chip that cannot say "
                "the registration stays and the larger count is fine",
                (drift("COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=1", "cpu"),
                 drift("COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=2", "cpu"),
                 drift("COVERAGE_CHECKABLE_LANE nnapi DELEGATION profiles=2", "cuda")),
                ([], ["the census counts 2 profiles; the declared set is the 1 canonical samples (no registration is "
                      "compiled on chip cpu: %s libnd4j/include/graph/cpu/ChipNnapi.cpp is not a translation unit of "
                      "libnd4j/blasbuild/cpu/compile_commands.json)" % nnapi_where], []))
        c.check("v9 F7 + F8: an id only a registration the chip does not compile prints is drift on that chip, not on one "
                "that cannot say",
                (drift("COVERAGE_LANE_PROFILES acl acl:neon acl:sve chip:off", "cpu"),
                 drift("COVERAGE_LANE_PROFILES acl acl:neon acl:sve chip:off", "cuda")),
                (["census profiles that no declared canonical sample or compiled registration produces: chip:off"], []))


# ---------------------------------------------------------------------------
# v10: the lane side of a MAPPED_CALL member from coverage_source.read_mapped_calls (V1), the lane-reader cross-check and
# the base-class chain of the fallback reader (V2)
# ---------------------------------------------------------------------------
V10_LABEL = "FixtureMetadataLane"


def mc_mem(name, api, revision, caps=("MATRIX_UNIT",), numerics="EXACT"):
    """One member record of coverage_source.read_mapped_calls."""
    return {"name": name, "api": api, "revision": revision, "caps": list(caps), "numerics": numerics,
            "where": ["fx_lane.cpp:%d" % (10 + revision)],
            "line": "ROWFACTS_LANE %s DEVICE api=%s@%d caps=%s numerics=%s" % (name, api, revision,
                                                                               ",".join(caps) or "-", numerics)}


def mc_unread(reason, n=1, detail="the site runs only under: a loop over a runtime sequence"):
    """An `undecidable` entry of a lane record: sites the reader could not evaluate."""
    return {"name": "UNDECIDABLE:fx_lane.cpp:5:%s" % reason, "file": "fx_lane.cpp", "line": 5, "reason": reason,
            "detail": detail, "n": n}


def mc_rec(engine, label, members=(), undecidable=(), check=True, builder="buildMappings", role="primary", note=""):
    """One lane record of coverage_source.read_mapped_calls (builder `-`: the lane's KernelLane has no mappings argument)."""
    n = len(members) + sum(u["n"] for u in undecidable)
    return {"engine": engine, "lane": label, "lane_type": label, "role": role, "builder": builder,
            "builder_where": "-" if builder == "-" else "fx_lane.cpp:3", "sites": n, "instances": n, "collapsed": 0,
            "members": list(members), "undecidable": list(undecidable), "guards": [], "numerics": {}, "check": check,
            "note": note, "lane_guard": []}


def case_v10_mapped_calls(c):
    """v10 V1: the lane side of a MAPPED_CALL member is read_mapped_calls' answer: the lane maps the part -> HOLDS,
    provably does not -> ABSENT, the reader reports a problem / a conflict / sites it cannot read -> UNDECIDABLE naming it.
    The member holds iff the lane maps the part AND a profile has the api (v9 device side); a coverage_source without the
    function keeps the v9 rule and says so."""
    rf = cj.parse_row_facts(mapped_text())
    vocab = rf.vocab
    holds_p = fprofile("p_hold", [("api.a", 1, "")])
    none_p = fprofile("p_none")
    ma = mc_mem(MA, "api.a", 1)
    mb = mc_mem(MB, "api.b", 3, ("MATRIX_UNIT", "INT8"))

    def model(records, problems=(), conflicts=(), profiles=(holds_p,), facts=None, admission=V10_LABEL, assumed=(),
              engine="L"):
        m = profile_model(engine, {} if facts is None else facts, list(profiles))
        m.src = dict(m.src, admission_type=admission)
        m.mc = None if records is None else {"lanes": list(records), "problems": list(problems),
                                             "conflicts": list(conflicts)}
        m.assumed_maps = set(assumed)
        m.bind_members(vocab)
        return m

    fa = lambda m: m.fact(MA)
    rec = lambda *a, **k: mc_rec("L", V10_LABEL, *a, **k)
    got = fa(model([rec([ma, mb])]))
    c.check("v10 V1: the lane's mapping table lists the member and a profile holds it -> HOLDS, answered by "
            "coverage_source, the member's file:line attached, the per-profile verdicts kept",
            (got["verdict"], got["answeredBy"], cj.fact_value(got, MA, "cpu"), got["best"], got["where"],
             [(v["profile"], v["verdict"]) for v in got["profiles"]]),
            ("HOLDS", "coverage_source", True, "HOLDS", ["fx_lane.cpp:11"], [("p_hold", "HOLDS")]))
    got = fa(model([rec([ma])], profiles=(none_p,)))
    c.check("v10 V1: the lane maps the part but no profile has the api -> ABSENT (the device side of the conjunction)",
            (got["verdict"], got["best"], "p_none: ABSENT" in got["detail"]), ("ABSENT", "ABSENT", True))
    got = fa(model([rec([mb])]))
    c.check("v10 V1: a mapping table that is read in full and lacks the member -> ABSENT, answered by coverage_source "
            "(not a named condition)",
            (got["verdict"], cj.fact_value(got, MA, "cpu"), got["answeredBy"], "is none of them" in got["detail"],
             "maps 1 members through buildMappings (fx_lane.cpp:3)" in got["detail"]),
            ("ABSENT", False, "coverage_source", True, True))
    got = fa(model([rec(builder="-", note="no mappings argument")]))
    c.check("v10 V1: a lane whose KernelLane passes no mappings argument has no mapping table -> every member ABSENT",
            (got["verdict"], "has no mapping table" in got["detail"], "no mappings argument" in got["detail"]),
            ("ABSENT", True, True))
    unread = mc_unread("runtime_loop", 2)
    got = fa(model([rec([mb], [unread])]))
    c.check("v10 V1: sites the reader cannot read leave an unlisted member UNDECIDABLE (the lane may map it), the detail "
            "naming the reason and the count; a listed member is HOLDS whatever else is unread",
            (got["verdict"], cj.fact_value(got, MA, "cpu"), "runtime_loop x2" in got["detail"],
             fa(model([rec([ma], [unread])]))["verdict"]), ("UNDECIDABLE", None, True, "HOLDS"))
    notes = []
    for label, kwargs in (
            ("a problem naming the member (a line the reader cannot parse), the member listed",
             dict(records=[rec([ma])], problems=["L/%s %s: field count" % (V10_LABEL, MA)])),
            ("a problem of the lane (its instance self-check), the member unlisted",
             dict(records=[rec([mb])], problems=["L/%s: instances 3 != members 1 + collapsed 0 + undecidable 1" % V10_LABEL])),
            ("the lane's own check flag false, the member unlisted", dict(records=[rec([mb], check=False)])),
            ("a conflict naming the member (two lanes build it with different attributes)",
             dict(records=[rec([mb])], conflicts=["%s has different attributes on two lanes" % MA])),
            ("a conflicting_attributes entry the reader removed the member for",
             dict(records=[rec([mb], [mc_unread("conflicting_attributes", 2, "%s is built with differing attributes" % MA)])]))):
        fact = fa(model(**kwargs))
        notes.append((label, fact["verdict"], cj.fact_value(fact, MA, "cpu"), "read_mapped_calls reports" in fact["detail"] or
                      "conflicting_attributes" in fact["detail"]))
    c.check("v10 V1: a reader problem or conflict about the lane or the member is UNDECIDABLE, never HOLDS or ABSENT, "
            "and the detail names it", [n[1:] for n in notes], [("UNDECIDABLE", None, True)] * 5)
    c.check("v10 V1: a problem of another lane does not touch this lane's member (ABSENT: the table is read in full)",
            fa(model([rec([mb])], problems=["L/OtherLane: instances 3 != members 1"]))["verdict"], "ABSENT")
    differ = {}
    for label, member in (("revision", mc_mem(MA, "api.a", 2)), ("caps", mc_mem(MA, "api.a", 1, ("INT8",))),
                          ("numerics", mc_mem(MA, "api.a", 1, numerics="APPROX_TRANSCENDENTAL")),
                          ("api", mc_mem(MA, "api.z", 1))):
        fact = fa(model([rec([member])]))
        differ[label] = (fact["verdict"], label in fact["detail"].split("with ")[1].split(" that differ")[0].split(", "))
    c.check("v10 V1: a lane that builds the member's name with attributes other than the facts file's member line is "
            "UNDECIDABLE naming the differing attributes",
            differ, dict((k, ("UNDECIDABLE", True)) for k in ("revision", "caps", "numerics", "api")))
    got = fa(model([rec([mb], [unread])], profiles=(none_p,)))
    c.check("v10 V1: an undecided lane side and a device side no profile can meet is ABSENT (false AND unknown); with a "
            "profile that meets it the member stays UNDECIDABLE, a named condition",
            (got["verdict"], got["best"], fa(model([rec([mb], [unread])]))["verdict"]), ("ABSENT", "ABSENT", "UNDECIDABLE"))
    c.check("v10 V1: no record of the admission lane, a record of another role only, or no admission lane type: "
            "UNDECIDABLE naming which",
            [(fa(model(recs, admission=adm))["verdict"], needle in fa(model(recs, admission=adm))["detail"])
             for recs, adm, needle in (
                 ([mc_rec("L", "OtherLane", [ma])], V10_LABEL, "no record of the admission lane"),
                 ([rec([ma], role="registered-only")], V10_LABEL, "no record of the admission lane"),
                 ([rec([ma])], None, "no admission lane type"))],
            [("UNDECIDABLE", True)] * 3)
    two = [{"lane": "LaneA", "guard": "x", "where": "fx.cpp:1"}, {"lane": "LaneB", "guard": "y", "where": "fx.cpp:2"}]
    both = [mc_rec("L", "LaneA", [ma]), mc_rec("L", "LaneB", [ma])]
    split = [mc_rec("L", "LaneA", [ma]), mc_rec("L", "LaneB", [mb])]
    got_both, got_split = fa(model(both, admission=two)), fa(model(split, admission=two))
    c.check("v10 V1: several PLANNER registrations are decided per lane type: all of them listing the member -> HOLDS; "
            "disagreeing -> UNDECIDABLE",
            (got_both["verdict"], got_split["verdict"], "differ on this member" in got_split["detail"]),
            ("HOLDS", "UNDECIDABLE", True))
    got = fa(model([rec([ma])], facts={MA: sfact("ABSENT", "source says no")}))
    c.check("v10 V1: a lane fact coverage_source lists for the member wins over the mapped-call reader",
            (got["verdict"], got["detail"]), ("ABSENT", "source says no"))
    absent_model = model(None, facts={MB: sfact("HOLDS")})
    plain_model = model(None)
    c.check("v10 V1: a model with no mapped-call records keeps the v9 rule: the family the lane facts carry -> ABSENT, no "
            "family -> UNDECIDABLE",
            (fa(absent_model)["verdict"], fa(plain_model)["verdict"]), ("ABSENT", "UNDECIDABLE"))
    c.check("v10 V1: --assume-lane-maps replaces only an UNDECIDABLE reader answer (the assumption is answered by "
            "coverage_join): unread sites -> HOLDS, a table read in full that lacks the member stays ABSENT, a listed "
            "member is the reader's own HOLDS (answered by coverage_source)",
            [(fa(model(recs, assumed=(MA,)))["verdict"], fa(model(recs, assumed=(MA,)))["answeredBy"])
             for recs in ([rec([mb], [unread])], [rec([mb])], [rec([ma])])],
            [("HOLDS", "coverage_join"), ("ABSENT", "coverage_source"), ("HOLDS", "coverage_source")])
    # one engine name per model: the join caches a lane's evaluation by engine
    held = model([mc_rec("held", V10_LABEL, [ma, mb])], engine="held")
    other = model([mc_rec("other", V10_LABEL, [mb])], engine="other")
    sick = model([mc_rec("sick", V10_LABEL, [mb], [unread])], engine="sick")
    rows = cj.join_rows(rf, {"held": held, "other": other, "sick": sick})["r_map"]["lanes"]
    c.check("v10 V1: through the join: the lane that maps the part is IMPLEMENTED; the lane that provably does not walks "
            "the supplied EXP (NATIVE); the lane the reader cannot decide is conditional on the member",
            [(n, rows[n]["verdict"], [b["primitive"] for b in rows[n]["blockedBy"]], rows[n]["conditions"])
             for n in ("held", "other", "sick")],
            [("held", cj.IMPLEMENTED, [], []), ("other", cj.NATIVE, ["EXPR:EXP"], []),
             ("sick", cj.CONDITIONAL, [], ["LANE_CAPABILITY:" + MA])])
    # the status of the source: payload, absent function, failure, malformed return
    payload = {"mappedCalls": {"lanes": [mc_rec("a", "LA", [ma]), mc_rec("a", "LB"), mc_rec("b", "LC")],
                               "problems": ["a/LA: broken"]}}
    got, status = cj.source_mapped_calls("/nonexistent", payload)
    c.check("v10 V1: a lanes payload's `mappedCalls` is grouped by engine, each engine carrying the reader's problems and "
            "conflicts; the status says `payload`",
            (sorted(got), [r["lane"] for r in got["a"]["lanes"]], got["a"]["problems"], got["b"]["conflicts"], status),
            (["a", "b"], ["LA", "LB"], ["a/LA: broken"], [], "payload"))
    saved = cj.cs.read_mapped_calls
    try:
        delattr(cj.cs, "read_mapped_calls")
        absent = cj.source_mapped_calls("/nonexistent")
        cj.cs.read_mapped_calls = lambda repo: (_ for _ in ()).throw(ValueError("boom"))
        failed = cj.source_mapped_calls("/nonexistent")
        cj.cs.read_mapped_calls = lambda repo: ["not a dict"]
        bad = raises(lambda: cj.source_mapped_calls("/nonexistent"), cj.JoinError)
    finally:
        cj.cs.read_mapped_calls = saved
    c.check("v10 V1: a coverage_source without read_mapped_calls gives no records and a status that says the v9 rule "
            "stays; a failing reader gives its error; a malformed return is a JoinError",
            (absent, failed, "must return" in str(bad)), (({}, cj.MAPPED_CALLS_ABSENT), ({}, "error: boom"), True))
    res = cj.run_join(rf, {"held": held}, {}, None, None, None, "f.txt", "coverage_source", cj.MAPPED_CALLS_ABSENT)
    text = "\n".join(cj.render_chip(res))
    c.check("v10 V1: the join result and the markdown say where the mapped calls came from",
            (res["mappedCallsSource"] == cj.MAPPED_CALLS_ABSENT, "Mapped calls source: %s." % cj.MAPPED_CALLS_ABSENT in text),
            (True, True))


V10_LANE_FILE = "libnd4j/include/graph/gpu/TritonKernelExprLane.cpp"
V10_BASE_FILE = "libnd4j/include/graph/kernelspec/ValueSpace.h"


def v10_lane(head, body="", before=""):
    """A triton lane file: `before`, the lane type `head { body };`, its KernelLane registration."""
    return (before + "%s {\n%s};\n" % (head, body) +
            "static const kernelspec::KernelLane<TLane> lane{a, b, kernelspec::LaneTableTraits{/*wholeSpace=*/false, "
            "kernelspec::LaneFoldOrder::HOST_CHUNKS}};\n" + reg("TLane"))


def v10_caps(repo, lane_text, base=None, extra=None):
    """read_lane_capabilities(triton) on a tree holding the lane file, the base header and extra files."""
    files = {V10_LANE_FILE: lane_text}
    if base is not None:
        files[V10_BASE_FILE] = base
    files.update(extra or {})
    tree(repo, files)
    return cj.read_lane_capabilities(repo, "triton")


V10_VALUE_SPACE = ("template <typename V>\nstruct ValueSpace {\n  using Value = V;\n  using Index = V;\n"
                   "  struct TensorizedCarriedRegionProvider {};\n  static constexpr bool kExpandsOrderedReduce = true;\n};\n")


def case_v10_lane_readers(c):
    """v10 V2: the fallback lane reader follows the registered lane type's base classes through the graph sources (a form
    in a base is the lane's form; a form no read class holds is False only when every base is read), compares Value and
    Index as types (a difference only where the text proves it) and reads kExpandsOrderedReduce; the reader cross-check
    tabulates every (lane, fact) the two readers answer."""
    vals = lambda caps: dict((k, v["value"]) for k, v in caps["capabilities"].items() if k != "foldOrder")
    with tempfile.TemporaryDirectory() as repo:
        got = v10_caps(repo, v10_lane("struct TLane : public ns::ValueSpace<Foo>",
                                      "  static constexpr bool kFoldsChunksInProgram = true;\n"), V10_VALUE_SPACE)
        caps = got["capabilities"]
        c.check("v10 V2: a form a base class declares is the lane type's (Value / Index in a template base, a member type "
                "in it, a chunked fold in the lane's own body); every other form is False because every base is read",
                (vals(got), caps[cj.LANE_INDEX_BRIDGE]["where"], caps[cj.LANE_TENSORIZED_CARRIED_REGION]["where"],
                 caps[cj.LANE_CHUNKED_FOLD]["where"], caps[cj.LANE_INPUT_WRITE]["reason"]),
                ({"LANE_INDEX_BRIDGE": True, "LANE_INPUT_WRITE": False, "LANE_OUTPUT_READ": False,
                  "LANE_TENSORIZED_CARRIED_REGION": True, "LANE_NATIVE_SCAN_REGION": False, "LANE_CHUNKED_FOLD": True},
                 [V10_BASE_FILE + ":4"], [V10_BASE_FILE + ":5"], [V10_LANE_FILE + ":2"],
                 "TLane and its base classes (ValueSpace) declare no mutableTensorArguments or storeInputTensor + "
                 "loadOutputTensor"))
        c.check("v10 V2: the base's file is an input of the join (the files the answers read); the declared "
                "kExpandsOrderedReduce of a base is the lane's",
                (V10_BASE_FILE in got["files"], got["expandsOrderedReduce"]["value"], got["expandsOrderedReduce"]["where"]),
                (True, True, [V10_BASE_FILE + ":6"]))
        got = v10_caps(repo, v10_lane("struct TLane : Missing", "  using Value = int;\n  using Index = int;\n"), V10_VALUE_SPACE)
        caps = got["capabilities"]
        c.check("v10 V2: a base the graph sources do not hold is a problem: the forms the own body lacks are UNDECIDED "
                "(naming the base), a form the own body has is still True, kExpandsOrderedReduce is undecided",
                (caps[cj.LANE_INDEX_BRIDGE]["value"], caps[cj.LANE_OUTPUT_READ]["value"],
                 "base class Missing of TLane has 0 class bodies" in caps[cj.LANE_OUTPUT_READ]["reason"],
                 got["expandsOrderedReduce"]["value"]), (True, None, True, None))
        got = v10_caps(repo, v10_lane("struct TLane : ValueSpace<Foo>"), V10_VALUE_SPACE,
                       {"libnd4j/include/graph/kernelspec/Other.h": "struct ValueSpace { int x; };\n"})
        c.check("v10 V2: a base with two class bodies in the graph sources is undecided, never one of them",
                (got["capabilities"][cj.LANE_OUTPUT_READ]["value"],
                 "base class ValueSpace of TLane has 2 class bodies" in got["capabilities"][cj.LANE_OUTPUT_READ]["reason"]),
                (None, True))
        os.remove(os.path.join(repo, "libnd4j/include/graph/kernelspec/Other.h"))
        got = v10_caps(repo, v10_lane("struct TLane : Bases...", "  using Value = int;\n  using Index = int;\n"))
        c.check("v10 V2: a base clause that is not a list of plain class names is undecided",
                (got["capabilities"][cj.LANE_OUTPUT_READ]["value"],
                 "is not a list of plain class names" in got["capabilities"][cj.LANE_OUTPUT_READ]["reason"]), (None, True))
        two = ("struct A { using Value = int; };\nstruct B { using Value = long; };\n")
        got = v10_caps(repo, v10_lane("struct TLane : A, B", "  using Index = int;\n", two))
        c.check("v10 V2: Value declared by two different bases is ambiguous (undecided); the lane's own declaration "
                "hides its bases' (then the pair is read from the lane)",
                (got["capabilities"][cj.LANE_INDEX_BRIDGE]["value"],
                 "declared by two different base classes" in got["capabilities"][cj.LANE_INDEX_BRIDGE]["reason"],
                 v10_caps(repo, v10_lane("struct TLane : A, B", "  using Value = int;\n  using Index = int;\n", two))[
                     "capabilities"][cj.LANE_INDEX_BRIDGE]["value"]), (None, True, True))
        split = ("struct Bridge {\n  int valueFromIndex(const long& i);\n  long indexFromValue(const int& v);\n};\n")
        got = v10_caps(repo, v10_lane("struct TLane : Bridge", "  using Value = int;\n  using Index = long;\n", split))
        c.check("v10 V2: a split index bridge in a base is the lane's bridge whatever Value and Index are",
                got["capabilities"][cj.LANE_INDEX_BRIDGE]["value"], True)
        cross = ("template <typename T>\nstruct B { using Index = T; };\n")
        got = v10_caps(repo, v10_lane("template <typename T>\nstruct TLane : B<T>", "  using Value = T;\n", cross))
        c.check("v10 V2: Value and Index from different classes that both name a template parameter are not shown to be "
                "one type: undecided",
                (got["capabilities"][cj.LANE_INDEX_BRIDGE]["value"],
                 "different classes and name template parameters" in got["capabilities"][cj.LANE_INDEX_BRIDGE]["reason"]),
                (None, True))
        results = {}
        for label, value, index, before in (
                ("class vs integer", "Val", "LongType", "struct Val {};\n"),
                ("alias chain to a class", "Alias", "LongType", "struct Val {};\nusing Alias = Val;\n"),
                ("alias chain to the same class", "Alias", "Val", "struct Val {};\nusing Alias = Val;\n"),
                ("standard class vs integer", "std::string", "LongType", ""),
                ("third-party class vs integer", "ext::Thing", "LongType", ""),
                ("two arithmetic spellings", "long long", "LongType", ""),
                ("int vs long", "int", "long", "")):
            caps = v10_caps(repo, v10_lane("struct TLane", "  using Value = %s;\n  using Index = %s;\n" % (value, index),
                                           before))["capabilities"][cj.LANE_INDEX_BRIDGE]
            results[label] = caps["value"]
        c.check("v10 V2: Value / Index are compared as types: a class the tree declares differs from an integer (aliases "
                "followed), the same class through an alias is one type, a std class differs from an arithmetic scalar; "
                "spellings the text cannot prove different (a third-party class, two arithmetic names) are undecided, "
                "never False",
                results, {"class vs integer": False, "alias chain to a class": False, "alias chain to the same class": True,
                          "standard class vs integer": False, "third-party class vs integer": None,
                          "two arithmetic spellings": None, "int vs long": None})
        caps = v10_caps(repo, v10_lane("struct TLane", "  using Value = ext::Thing;\n  using Index = LongType;\n"))[
            "capabilities"][cj.LANE_INDEX_BRIDGE]
        c.check("v10 V2: the undecided type comparison says what it could not prove",
                "'ext::Thing' and 'LongType' are different spellings that the text cannot prove to be different types"
                in caps["reason"], True)
        use_file = "libnd4j/include/graph/kernelspec/Use.cpp"
        scoped, scoped_got = {}, {}
        for label, value, text in (
                ("nested-name-specifier use", "ext::Thing", "int f() {\n  return ext::Thing::layout_type::strided;\n}\n"),
                ("only in a comment", "ext::Thing", "// ext::Thing::kind\nint f() { return 0; }\n"),
                ("only in a string literal", "ext::Thing", "const char* s = \"ext::Thing::kind\";\n"),
                ("a longer class name", "ext::Thing", "int f() { return ext::ThingTwo::kind; }\n"),
                ("a longer qualification", "ext::Thing", "int f() { return other::ext::Thing::kind; }\n"),
                ("a template-id has no plain spelling", "ext::Box<Foo>", "int f() { return ext::Box<Foo>::value; }\n")):
            with tempfile.TemporaryDirectory() as scoped_repo:
                got = v10_caps(scoped_repo, v10_lane("struct TLane", "  using Value = %s;\n  using Index = LongType;\n" % value),
                               None, {use_file: text})
                scoped[label] = got["capabilities"][cj.LANE_INDEX_BRIDGE]["value"]
                scoped_got[label] = got
        c.check("v10 V2: a plain spelling the graph sources use as a nested-name-specifier (the shape of "
                "`dg::logical_tensor::layout_type`) is a class or an enumeration, so it differs from an arithmetic scalar "
                "(no bridge: False); the same text in a comment or a string literal, a longer name, a longer qualification "
                "and a template-id are no evidence (undecided)",
                scoped, {"nested-name-specifier use": False, "only in a comment": None, "only in a string literal": None,
                         "a longer class name": None, "a longer qualification": None,
                         "a template-id has no plain spelling": None})
        hit = scoped_got["nested-name-specifier use"]
        c.check("v10 V2: the reason names the place of the use, and the file that holds it is an input of the join",
                ("'ext::Thing' is used as a nested-name-specifier at %s:2, so it is a class or an enumeration, and "
                 "'LongType' an arithmetic scalar" % use_file in hit["capabilities"][cj.LANE_INDEX_BRIDGE]["reason"],
                 use_file in hit["files"], use_file in scoped_got["only in a comment"]["files"]), (True, True, True))
        expects = {}
        for label, member in (("true", "static constexpr bool kExpandsOrderedReduce = true;"),
                              ("false", "static constexpr bool kExpandsOrderedReduce = false;"),
                              ("expression", "static constexpr bool kExpandsOrderedReduce = kFlag && true;"),
                              ("other form", "static constexpr auto kExpandsOrderedReduce = true;"), ("none", "int x;")):
            expects[label] = v10_caps(repo, v10_lane("struct TLane", "  using Value = int;\n  using Index = int;\n  %s\n" %
                                                     member))["expandsOrderedReduce"]["value"]
        c.check("v10 V2: kExpandsOrderedReduce: a true / false literal is read, no member is False, an expression or another "
                "declaration form is undecided",
                expects, {"true": True, "false": False, "expression": None, "other form": None, "none": False})
    # the model: an EMIT REDUCE lane that declares kExpandsOrderedReduce expands per call
    def eor(reduce_mode, value, key=True):
        caps = caps_raw()
        if key:
            caps["expandsOrderedReduce"] = (cj._decided(value, ["fx_lane.cpp:3"], "kExpandsOrderedReduce = %s" % value)
                                            if value is not None else cj._undecided("base class X is not read"))
        return model("L", reduce_mode, "emit", caps=caps).fact(cj.REDUCE_EXPANDED)
    facts = dict(((m, v), eor(m, v)) for m in ("emit", "expand") for v in (True, False, None))
    c.check("v10 V2: REDUCE_EXPANDED of an EMIT lane: kExpandsOrderedReduce true -> PER_CALL (the dispatcher's order decides "
            "per call), false -> ABSENT, undecided -> UNDECIDABLE; an EXPAND lane holds whatever it declares; a model that "
            "did not read the declaration keeps the token-mode answer",
            ([facts[("emit", v)]["verdict"] for v in (True, False, None)],
             [facts[("expand", v)]["verdict"] for v in (True, False, None)], eor("emit", None, key=False)["verdict"],
             facts[("emit", True)]["where"], "reduceExpands() (KernelTemplates.h)" in facts[("emit", True)]["detail"]),
            (["PER_CALL", "ABSENT", "UNDECIDABLE"], ["HOLDS"] * 3, "ABSENT", ["fx_lane.cpp:3"], True))
    # the cross-check table
    src = src_facts(presentation="WHOLE", facts={cj.LANE_INDEX_BRIDGE: sfact("ABSENT", "no bridge"),
                                                 cj.LANE_OUTPUT_READ: sfact("HOLDS", "loadOutputTensor"),
                                                 "LANE_FICTIONAL_FACT": sfact("HOLDS", "extents")})
    data = {"L": {"lane": lane("emit", "emit"), "whole": (False, []), "caps": caps_raw(bridge=True, output_read=True),
                  "src": src, "flushComposition": None}}
    rows = dict((r["fact"], r) for r in cj.compare_lane_readers(data))
    c.check("v10 V2: the cross-check puts every (lane, fact) in one status: agree, disagree (verdicts, details and source "
            "lines of both readers), source-only (no fallback reader knows the fact), own-only (the source is silent)",
            ({f: rows[f]["status"] for f in (cj.LANE_INDEX_BRIDGE, cj.LANE_OUTPUT_READ, "LANE_FICTIONAL_FACT",
                                              cj.REDUCE_EXPANDED, cj.PRESENTATION_FACT)},
             rows[cj.LANE_INDEX_BRIDGE]["source"], rows[cj.LANE_INDEX_BRIDGE]["own"]),
            ({cj.LANE_INDEX_BRIDGE: "disagree", cj.LANE_OUTPUT_READ: "agree", "LANE_FICTIONAL_FACT": "source-only",
              cj.REDUCE_EXPANDED: "own-only", cj.PRESENTATION_FACT: "disagree"},
             {"verdict": "ABSENT", "detail": "no bridge", "where": ["fixture.cpp:7"]},
             {"verdict": "HOLDS", "detail": "fixture", "where": ["fixture.cpp:5"]}))
    lines = cj.lane_reader_lines(data)
    c.check("v10 V2: the table lists each disagreement with both verdicts, details and source lines and names the facts only "
            "one reader answers",
            (lines[0].split(": ", 1)[1].split(" ", 4)[0], any(
                l == "  DISAGREE L LANE_INDEX_BRIDGE: coverage_source ABSENT [no bridge] @ fixture.cpp:7 | fallback HOLDS "
                     "[fixture] @ fixture.cpp:5" for l in lines),
             "  SOURCE-ONLY LANE_FICTIONAL_FACT: L" in lines, len([l for l in lines if "DISAGREE" in l])),
            ("%d" % len(cj.compare_lane_readers(data)), True, True, 2))
    c.check("v10 V2: --all lists the agreeing pairs; --engine / --fact narrow the table",
            ([l.startswith("  agree L LANE_OUTPUT_READ: coverage_source") for l in cj.lane_reader_lines(
                data, show_all=True) if l.startswith("  agree")],
             len(cj.lane_reader_lines(data, engines=["other"])), len(cj.lane_reader_lines(data, facts=[cj.LANE_OUTPUT_READ],
                                                                                     show_all=True))),
            ([True], 1, 2))
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {V10_LANE_FILE: v10_lane("struct TLane", "  using Value = int;\n  using Index = int;\n")})
        payload = os.path.join(repo, "lanes.json")
        with open(payload, "w") as f:
            json.dump({"lanes": {"triton": lane("emit", "emit")},
                       "laneFacts": {"triton": src_facts(facts={cj.LANE_INDEX_BRIDGE: sfact("ABSENT", "no bridge")})},
                       "mappedCalls": {"lanes": []}}, f)
        out, saved = io.StringIO(), sys.stdout
        sys.stdout = out
        try:
            code = cj.main(["--repo", repo, "lane-readers", "--lanes", payload, "--fact", cj.LANE_INDEX_BRIDGE])
        finally:
            sys.stdout = saved
        text = out.getvalue()
        c.check("v10 V2: `lane-readers` re-runs the cross-check on its own (source status, counts, the disagreement)",
                (code, "lane facts source: payload" in text, "1 (lane, fact) pairs: disagree 1" in text,
                 "  DISAGREE triton LANE_INDEX_BRIDGE: coverage_source ABSENT [no bridge]" in text),
                (0, True, True, True))


# ---------------------------------------------------------------------------
# v10: SAMPLE_CONTRADICTS_REGISTERED (V3), MATRIX_UNIT after several conditional push_backs (V4), project macros that no
# source defines (V5)
# ---------------------------------------------------------------------------
V10_SAMPLES = '''namespace {
DeviceProfile hostSample(const char* id, bool bf16, std::vector<DataType> matrixTypes) {
  DeviceProfile p;
  p.deviceId = id;
  p.bf16 = bf16;
  p.storage8 = true;
  p.matrixUnitTypes = std::move(matrixTypes);
  return p;
}
std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  if (engine == kEngineAcl) {
    profiles = {hostSample("acl:neon", false, {DataType::FLOAT32}), hostSample("acl:sve", true, {})};
    profiles[1].int8 = false;
  } else if (engine == kEngineNnapi) {
    DeviceProfile edge;
    edge.deviceId = "nnapi:edge";
    edge.int8 = false;
    profiles = {edge};
  } else if (engine == kEngineVulkan) {
    DeviceProfile gpu;
    gpu.deviceId = "vk:gpu";
    gpu.floatEnvironment.preservesInfNan = false;
    profiles = {gpu};
  } else if (engine == kEngineMlx) {
    DeviceProfile edge;
    edge.deviceId = "mlx:edge";
    edge.int8 = false;
    profiles = {edge};
  } else if (engine == kEngineTpu) {
    DeviceProfile v4;
    v4.deviceId = "tpu:v4";
    v4.fp64 = false;
    profiles = {v4};
  } else if (engine == kEngineHexagon) {
    DeviceProfile v68;
    v68.deviceId = "hexagon:v68";
    v68.fp64 = false;
    profiles = {v68};
  }
  return profiles;
}
}  // namespace
'''
V10_ACL_HOST = '''void registerAclHost() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineAcl;
  profile.deviceId = "acl:host";
  profile.atomics = false;
  profile.bf16 = true;
  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);
}
'''
V10_NNAPI_TWO = '''void registerNnapiA(bool cond) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "nnapi:a";
  profile.int8 = false;
  profile.fp16 = has(FP16);
  if (cond) {
    profile.atomics = true;
  } else {
    profile.atomics = false;
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);
}
void registerNnapiB() {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "nnapi:b";
  profile.int8 = true;
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);
}
'''
V10_VK = '''void registerVk() {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "vk:ctx";
  profile.floatEnvironment.preservesInfNan = true;
  kernelspec::registerDeviceProfile(kernelspec::kEngineVulkan, profile);
}
'''
V10_TPU = '''void registerTpu() {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "tpu:ctx";
  profile.fp64 = true;
  kernelspec::registerDeviceProfile(kernelspec::kEngineTpu, profile);
}
'''
V10_HEXAGON = '''void registerHexagon(int arch) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "hexagon:ctx";
  switch (arch) {
    case 68: {
      profile.fp64 = false;
      break;
    }
    default: {
      profile.fp64 = true;
      break;
    }
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineHexagon, profile);
}
'''
V10_MLX_REG = '''void registerMlx() {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "mlx:ctx";
  profile.int8 = true;
  kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, profile);
}
void registerMlxOdd() {
  kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, make(a, b));
}
'''
V10_ACL_FILE = "libnd4j/include/graph/cpu/AclHost.cpp"
V10_VK_FILE = "libnd4j/include/graph/vulkan/VkCtx.cpp"
V10_TPU_FILE = "libnd4j/include/graph/tpu/TpuCtx.cpp"
V10_SAMPLE_SOURCES = {V10_ACL_FILE: V10_ACL_HOST, "libnd4j/include/graph/cpu/NnapiTwo.cpp": V10_NNAPI_TWO,
                      V10_VK_FILE: V10_VK, V10_TPU_FILE: V10_TPU, "libnd4j/include/graph/cpu/HexagonSwitch.cpp": V10_HEXAGON,
                      "libnd4j/include/graph/cpu/MlxTwo.cpp": V10_MLX_REG}


def v10_sample_files(extra=None):
    files = {"libnd4j/include/graph/kernelspec/DeviceProfile.h": PROFILE_HEADER,
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp":
                 PROFILE_CPP_TEXT.split("namespace {\n", 1)[0] + V10_SAMPLES}
    files.update(V10_SAMPLE_SOURCES)
    files.update(extra or {})
    return files


def case_v10_sample_contradictions(c):
    """v10 V3: a canonical sample that holds a constant no registration of its engine can produce (the union over every
    registration on ANY chip and every path; a runtime-valued path is any value) is SAMPLE_CONTRADICTS_REGISTERED, a
    profile-level DEFECT, rendered under the sample and in the crosscheck."""
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, v10_sample_files())
        declared = cj.read_declared_profiles(repo)
        found = cj.sample_contradictions(declared)
        header = cj.DEVICE_PROFILE_HEADER
        line = lambda text, needle: 1 + [i for i, l in enumerate(text.split("\n")) if needle in l][0]
        header_at = lambda field: "%s:%d" % (header, line(PROFILE_HEADER, "bool %s " % field if field != "matrixUnitTypes"
                                                          else "std::vector<DataType> matrixUnitTypes"))
        acl_at = lambda needle: "%s:%d" % (V10_ACL_FILE, line(V10_ACL_HOST, needle))
        by = lambda engine: [(x["sample"], x["fact"], x["text"]) for x in found if x["engine"] == engine]
        c.check("v12 D2: acl: every registration writes atomics no and bf16 yes and leaves int8 / storage8 / the matrix "
                "unit at the header default; the samples that say otherwise contradict it, ONE finding per sample over "
                "the whole profileKey vector (acl:neon: bf16 no, atomics yes, a matrix unit, storage8 yes; acl:sve: int8 "
                "no, atomics yes, storage8 yes), in sample order",
                [(s, f) for s, f, _t in by("acl")],
                [("acl:neon", "atomics,bf16,matrixUnitTypes,storage8"), ("acl:sve", "atomics,int8,storage8")])
        texts = dict((s, t) for s, _f, t in by("acl"))
        c.check("v12 D2: the text names each differing member with the sample's value and the path's value, and the "
                "registration the path belongs to",
                (all(piece in texts["acl:neon"] for piece in (
                    "atomics (sample true, path false)", "bf16 (sample false, path true)", "storage8 (sample true, path false)",
                    "matrixUnitTypes (sample {", "path {})", "the registration at %s:" % V10_ACL_FILE)),
                 all(piece in texts["acl:sve"] for piece in (
                     "int8 (sample false, path true)", "atomics (sample true, path false)",
                     "storage8 (sample true, path false)"))), (True, True))
        vk_at = "%s:%d" % (V10_VK_FILE, line(V10_VK, "registerDeviceProfile"))
        c.check("v12 D2: a float-environment member the profileKey serializes is part of the same vector",
                [(s, f) for s, f, _t in by("vulkan")], [("vk:gpu", "floatEnvironment.preservesInfNan")])
        c.check("v12 D2: the vulkan finding names the member's values and the registration",
                ("floatEnvironment.preservesInfNan (sample false, path true)" in by("vulkan")[0][2],
                 "the registration at %s" % vk_at in by("vulkan")[0][2]), (True, True))
        c.check("v12 D2: tpu: the one registration writes fp64 yes, the sample says no",
                [(s, f) for s, f, _t in by("tpu")], [("tpu:v4", "fp64")])
        c.check("v10 V3: no contradiction where a registration can give the sample's value: nnapi (two registrations give "
                "int8 both values; a runtime-valued fp16 and a guarded atomics are any value), hexagon (a switch whose "
                "cases write fp64 both ways); mlx has a readable registration that would contradict and one the reader "
                "could not read, so it is not checked at all",
                [(e, [x for x in by(e)]) for e in ("nnapi", "hexagon", "mlx")], [("nnapi", []), ("hexagon", []), ("mlx", [])])
        c.check("v10 V3: exactly the engines with a contradiction are listed, and the engine with an unread registration "
                "is the one the reader says it did not check",
                (sorted(set(x["engine"] for x in found)), len(found), declared["unreadEngines"], declared["unreadAnyEngine"]),
                (["acl", "tpu", "vulkan"], 4, ["mlx"], False))
        c.check("v10 V3: the same mlx registration without the unreadable one would contradict (int8 sample no, every "
                "registration yes): the engine is skipped only because a registration was not read",
                [(x["sample"], x["fact"]) for x in cj.sample_contradictions(dict(declared, unreadEngines=[]))
                 if x["engine"] == "mlx"], [("mlx:edge", "int8")])
        # no chip decides this check: the tpu registration is in no chip's compile database, and still contradicts
        listed = sorted(f for f in V10_SAMPLE_SOURCES if f != V10_TPU_FILE)
        v9_chip_build(repo, "cpu", listed, None, V9_CONFIG)
        tpu_reg = declared["engines"]["tpu"]["registered"][0]
        c.check("v10 V3: a registration the chip does not compile is still a registration of its engine: the tpu one is "
                "not built on chip cpu (not in the compile database), is not in the cpu profile set, and the sample still "
                "contradicts it (the check reads the engine's registrations on every chip)",
                (cj.registration_scope(declared, tpu_reg, "cpu")[0],
                 [p["id"] for p in cj.engine_profiles(declared, "tpu", "cpu")], [p["id"] for p in
                                                                                 cj.engine_profiles(declared, "tpu")],
                 [(x["sample"], x["fact"]) for x in cj.sample_contradictions(declared) if x["engine"] == "tpu"]),
                ("not-built", ["tpu:v4"], ["tpu:v4", "tpu:ctx"], [("tpu:v4", "fp64")]))
        lines = cj.profile_table_lines(declared)
        neon = lines.index([l for l in lines if l.startswith("  acl:neon [canonical")][0])
        c.check("v10 V3: `profiles` prints the contradiction under its canonical sample",
                [l for l in lines[neon:neon + 6] if l.startswith("    contradicts registered: ")][:1],
                ["    contradicts registered: " + t for s, _f, t in by("acl") if s == "acl:neon"])
        c.check("v10 V3: `profiles` ends with the contradiction count per engine and names the engine not checked",
                lines[-2:], ["sample contradictions (SAMPLE_CONTRADICTS_REGISTERED): 4 (acl 2, tpu 1, vulkan 1); "
                             "list mutations not executed (LIST_MUTATION_UNEXECUTED): 0",
                             "sample contradictions are not checked for mlx: a registration of it was not read"])
        rf = cj.parse_row_facts(xc_facts())
        cen = cj.parse_census(xc_census().split("\n"))
        ms = {"laneA": models()["laneA"]}
        rows = cj.join_rows(rf, ms, None, cen.expected)
        base = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None)
        full = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None, None, declared)
        other = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None, None, declared, samples=False)
        extra = [d for d in full["defects"] if d.get("class") == "SAMPLE_CONTRADICTS_REGISTERED"]
        c.check("v10 V3: SAMPLE_CONTRADICTS_REGISTERED is a closed class; crosscheck(profiles=...) adds one DEFECT per "
                "contradiction (row `-`, direction sampleContradiction) to the report's count; without profiles, or with "
                "samples=False (a later chip of one run: the check is chip-independent), nothing is added",
                (cj.check_class("SAMPLE_CONTRADICTS_REGISTERED"), "SAMPLE_CONTRADICTS_REGISTERED" in cj.CROSSCHECK_CLASSES,
                 len(extra), full["defectCount"] - base["defectCount"], set(d["row"] for d in extra),
                 set(d["direction"] for d in extra), base.get("sampleContradictions"), len(full["sampleContradictions"]),
                 other["sampleContradictions"], other["defectCount"] - base["defectCount"]),
                ("SAMPLE_CONTRADICTS_REGISTERED", True, 4, 4, {"-"}, {"sampleContradiction"}, None, 4, None, 0))
        text = cj.render_crosscheck(full)
        first = extra[0]
        c.check("v10 V3: the defect is filed under the lane its engine is (the engine key when the census has no such "
                "lane) and names the sample, where it is and the contradiction; the rendering counts them by engine "
                "and prints each as a DEFECT line; the report is JSON",
                (first["lane"], first["detail"].startswith("canonical sample acl:neon (%s:" % cj.PROFILE_CPP),
                 first["detail"].endswith(" contradicts the registered profiles: " + texts["acl:neon"]),
                 "SAMPLE_CONTRADICTS_REGISTERED: 4 (a canonical sample that no single registered path can be, over the "
                 "whole profileKey vector; chip-independent): acl 2, tpu 1, vulkan 1" in text,
                 "DEFECT acl - [sampleContradiction]: canonical sample acl:neon (" in text,
                 "SAMPLE_CONTRADICTS_REGISTERED" in text.split("\n")[2],
                 json.loads(json.dumps(full))["sampleContradictions"][0]["fact"]),
                ("acl", True, True, True, True, True, "atomics,bf16,matrixUnitTypes,storage8"))
        out, saved = io.StringIO(), sys.stdout
        sys.stdout = out
        try:
            code = cj.main(["--repo", repo, "profiles"])
        finally:
            sys.stdout = saved
        c.check("v10 V3: `profiles` shows the contradiction lines (exit 0: it is a table, crosscheck is the gate)",
                (code, "    contradicts registered: %s" % texts["acl:neon"] in out.getvalue().split("\n")),
                (0, True))


V10_SM_CPP = PROFILE_CPP_TEXT.split("namespace {\n", 1)[0] + '''void applySm(int smMajor, int smMinor, DeviceProfile& profile) {
  const int sm = smMajor * 10 + smMinor;
  profile.matrixUnitTypes.clear();
  if (sm >= 70) profile.matrixUnitTypes.push_back(DataType::HALF);
  if (sm >= 75) profile.matrixUnitTypes.push_back(DataType::INT8);
  if (sm >= 80) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
  if (sm >= 89) profile.matrixUnitTypes.push_back(DataType::FLOAT8);
}
void describeAmd(const std::string& arch, DeviceProfile& profile) {
  const bool cdna = arch.compare(0, 4, "gfx9") == 0;
  const bool rdna3 = arch.compare(0, 5, "gfx11") == 0;
  if ((cdna && arch >= "gfx908") || rdna3) profile.matrixUnitTypes.push_back(DataType::HALF);
  if ((cdna && arch >= "gfx90a") || rdna3) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
}
void describeMix(bool a, bool b, DeviceProfile& profile) {
  if (a) profile.matrixUnitTypes.push_back(DataType::HALF);
  if (b) profile.matrixUnitTypes.push_back(DataType::INT8);
}
void describeSure(bool a, DeviceProfile& profile) {
  if (a) profile.matrixUnitTypes.push_back(DataType::HALF);
  profile.matrixUnitTypes.push_back(DataType::INT8);
}
void describeReset(bool a, DeviceProfile& profile) {
  if (a) profile.matrixUnitTypes.push_back(DataType::HALF);
  profile.matrixUnitTypes.clear();
}
void describeUnrelated(bool a, bool b, DeviceProfile& profile) {
  if (a) {
    profile.matrixUnitTypes.push_back(DataType::HALF);
  }
  if (b) {
    profile.matrixUnitTypes.clear();
  }
}
namespace {
DeviceProfile smSample(const char* arch, int sm) {
  DeviceProfile p;
  p.deviceId = arch;
  applySm(sm / 10, sm % 10, p);
  return p;
}
std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  if (engine == kEngineNvrtc) {
    profiles = {smSample("sm_60", 60), smSample("sm_80", 80)};
  }
  return profiles;
}
}  // namespace
'''
V10_SM_REGS = {
    "libnd4j/include/graph/gpu/QuxSm.cpp": '''void registerSm(int ordinal) {
  int smMajor = 0;
  int smMinor = 0;
  quxQuery(ordinal, &smMajor, &smMinor);
  kernelspec::DeviceProfile profile;
  profile.deviceId = "sm";
  kernelspec::applySm(smMajor, smMinor, profile);
  profile.apis.push_back({"qux.mma", 1});
  kernelspec::registerDeviceProfile(kernelspec::kEngineTriton, profile);
}
''',
    "libnd4j/include/graph/vulkan/QuxAmd.cpp": '''void registerAmd(const std::string& arch) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "amd";
  kernelspec::describeAmd(arch, profile);
  kernelspec::registerDeviceProfile(kernelspec::kEngineVulkan, profile);
}
''',
    "libnd4j/include/graph/cpu/QuxMix.cpp": '''void registerMix(bool a, bool b) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "mix";
  kernelspec::describeMix(a, b, profile);
  kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, profile);
}
void registerSure(bool a) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "sure";
  kernelspec::describeSure(a, profile);
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);
}
void registerReset(bool a) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "reset";
  kernelspec::describeReset(a, profile);
  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);
}
void registerUnrelated(bool a, bool b) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "unrelated";
  kernelspec::describeUnrelated(a, b, profile);
  kernelspec::registerDeviceProfile(kernelspec::kEngineHexagon, profile);
}
''',
}


def case_v10_matrix_unit(c):
    """v10 V4: MATRIX_UNIT (= !matrixUnitTypes.empty()) after several conditional push_backs, following the last
    unconditional reset, holds iff the OR of the push guards holds (NVIDIA's applyCudaSmCapabilities: sm >= 70; AMD's
    describeAmdArchitecture: (cdna && arch >= "gfx908") || rdna3); a fold over bound constants still gives yes / no."""
    files = {"libnd4j/include/graph/kernelspec/DeviceProfile.h": PROFILE_HEADER,
             "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": V10_SM_CPP}
    files.update(V10_SM_REGS)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        declared = cj.read_declared_profiles(repo)
        reg = lambda engine: declared["engines"][engine]["registered"][0]["fields"]["matrixUnitTypes"]
        c.check("v10 V4: four conditional push_backs after a clear: non-empty iff the weakest guard holds (the thresholds "
                "sm >= 70 / 75 / 80 / 89 fold into sm >= 70), not whichever push_back came last",
                (reg("triton")["value"], reg("triton")["reason"]),
                (None, "matrixUnitTypes non-empty = sm >= 70"))
        c.check("v10 V4: the guard text is kept for the table: every push_back's own guard, as one OR",
                (reg("triton")["guards"].startswith("any push_back runs: "), "if (sm >= 70)" in reg("triton")["guards"],
                 "if (sm >= 89)" in reg("triton")["guards"]), (True, True, True))
        c.check("v10 V4: AMD: two pushes under `(cdna && arch >= \"gfx908\") || rdna3` and `(cdna && arch >= \"gfx90a\") || "
                "rdna3` are non-empty iff the first holds",
                (reg("vulkan")["value"], reg("vulkan")["reason"]),
                (None, "matrixUnitTypes non-empty = (cdna && arch >= \"gfx908\") || rdna3"))
        c.check("v10 V4: pushes under unrelated guards are non-empty iff either runs (a || b)",
                (reg("mlx")["value"], reg("mlx")["reason"]), (None, "matrixUnitTypes non-empty = a || b"))
        c.check("v10 V4: an unconditional push_back after a conditional one leaves the list non-empty whatever the guard "
                "was (yes); a clear after the conditional push leaves it empty (no); a guarded clear after a guarded push "
                "is the named condition listing the operations in order",
                (reg("nnapi")["value"], reg("acl")["value"], reg("hexagon")["value"],
                 reg("hexagon")["reason"].startswith("matrixUnitTypes after matrixUnitTypes.push_back(DataType::HALF) IF "),
                 "matrixUnitTypes.clear() IF " in reg("hexagon")["reason"]), (True, False, None, True, True))
        samples = dict((p["id"], p["fields"]["matrixUnitTypes"]["value"]) for p in declared["engines"]["nvrtc"]["canonical"])
        c.check("v10 V4: a canonical sample whose capability arguments are bound constants folds every guard: sm_60 pushes "
                "nothing (no matrix unit), sm_80 pushes three (a matrix unit)",
                samples, {"sm_60": False, "sm_80": True})
        table = "\n".join(cj.profile_table_lines(declared))
        c.check("v10 V4: the table names the condition the matrix unit depends on",
                ("MATRIX_UNIT=?(matrixUnitTypes non-empty = sm >= 70" in table,
                 "MATRIX_UNIT=?(matrixUnitTypes non-empty = a || b" in table), (True, True))
        member = {"api": "qux.mma", "revision": 1, "caps": ("MATRIX_UNIT",), "numerics": "EXACT"}
        triton = declared["engines"]["triton"]["registered"][0]
        verdict = cj.evaluate_member(declared, member, triton)
        c.check("v10 V4: a member that needs MATRIX_UNIT is CONDITIONAL on the registered profile, the condition being the "
                "OR of the push guards (never HOLDS for the last push_back's guard alone, never ABSENT)",
                (verdict["verdict"], "matrixUnitTypes non-empty = sm >= 70" in verdict["detail"]),
                (cj.PV_CONDITIONAL, True))
        sm60, sm80 = declared["engines"]["nvrtc"]["canonical"]
        c.check("v10 V4: the capability MATRIX_UNIT is ABSENT on the sample that pushes nothing and HOLDS on the one that "
                "pushes three (folded from the bound constants, not a named condition)",
                (cj._cap_state(declared, sm60, "MATRIX_UNIT")[0], cj._cap_state(declared, sm80, "MATRIX_UNIT")[0]),
                ("ABSENT", "HOLDS"))


V10_MACRO_SOURCES = {
    "MacroTpu.cpp": "#if SD_TPU\n" + v9_reg("macro:tpu") + "#endif\n",
    "MacroNotTpu.cpp": "#ifndef SD_TPU\n" + v9_reg("macro:not-tpu") + "#endif\n",
    "MacroHeader.cpp": "#ifdef SD_FROM_HEADER\n" + v9_reg("macro:header") + "#endif\n",
    "MacroHexagon.cpp": "#ifdef HAVE_HEXAGON_MLIR\n" + v9_reg("macro:hexagon") + "#endif\n",
    "MacroBoth.cpp": "#if defined(SD_TPU) || SD_FROM_HEADER\n" + v9_reg("macro:both") + "#endif\n",
    "MacroSdk.cpp": "#if SDK_MYSTERY\n" + v9_reg("macro:sdk") + "#endif\n",
    "MacroCommand.cpp": "#if SD_ON_COMMAND\n" + v9_reg("macro:command") + "#endif\n",
    "MacroTpuEngine.cpp": "#if SD_TPU\n" + v9_reg("macro:tpu-engine", None, "kEngineTpu") + "#endif\n",
}


def case_v10_project_macros(c):
    """v10 V5: a guard on a project macro (SD_* / HAVE_* / HAS_*) that neither the chip's config.h nor the file's own
    command defines and no `#define` under libnd4j defines is undefined for that translation unit (#ifdef false, #ifndef
    true); a macro a header defines keeps it undecided with that header named; a compiler / SDK macro stays undecided; a
    chip with no config.h decides nothing."""
    files = v9_files(dict((V9_CHIP_DIR + n, t) for n, t in V10_MACRO_SOURCES.items()))
    files["libnd4j/include/system/flags.h"] = "#pragma once\n#define SD_FROM_HEADER 1\n"
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, files)
        listed = [V9_CHIP_DIR + n for n in sorted(V10_MACRO_SOURCES)]
        v9_chip_build(repo, "cpu", listed, {V9_CHIP_DIR + "MacroCommand.cpp": ["-DSD_ON_COMMAND=1"]}, V9_CONFIG)
        v9_chip_build(repo, "hexagon", listed, None, None)
        declared = cj.read_declared_profiles(repo)
        regs = dict((p["id"], p) for e in declared["engines"].values() for p in e["registered"])
        scope = lambda pid, chip: cj.registration_scope(declared, regs[pid], chip)
        cpu = dict((pid, scope(pid, "cpu")[0]) for pid in sorted(regs))
        c.check("v10 V5: on a chip whose config.h is read: an undefined project macro is false for #if / #ifdef and true "
                "for #ifndef; the macro a header defines, a compiler / SDK macro and a disjunction with a header-defined "
                "operand stay undecided; a -D option on the file's command defines it",
                cpu, {"macro:tpu": "not-built", "macro:not-tpu": "built", "macro:header": "unknown",
                      "macro:hexagon": "not-built", "macro:both": "unknown", "macro:sdk": "unknown",
                      "macro:command": "built", "macro:tpu-engine": "not-built"})
        file = V9_CHIP_DIR + "MacroTpu.cpp"
        c.check("v10 V5: the reason of an undefined macro says where it looked",
                scope("macro:tpu", "cpu")[1],
                "#if SD_TPU at %s:1 is false, condition `(SD_TPU)` (SD_TPU is not defined (not in config.h, not on the "
                "compile command, no `#define SD_TPU` under libnd4j))" % file)
        c.check("v10 V5: a macro only a header defines keeps the registration undecided with that header named (the "
                "translation units that include it are not traced)",
                ("libnd4j/include/system/flags.h:2" in scope("macro:header", "cpu")[1],
                 "SD_FROM_HEADER is `#define`d at libnd4j/include/system/flags.h:2" in scope("macro:header", "cpu")[1]),
                (True, True))
        c.check("v10 V5: a non-project macro is undecided as before, never undefined",
                scope("macro:sdk", "cpu")[1].startswith("#if SDK_MYSTERY at"), True)
        c.check("v10 V5: a chip with a build tree and no config.h decides nothing from macros (any macro may be defined "
                "there): every guard of this tree is undecided, the reason naming the missing config.h",
                (sorted(set(scope(pid, "hexagon")[0] for pid in ("macro:tpu", "macro:not-tpu", "macro:hexagon"))),
                 "chip hexagon has no libnd4j/blasbuild/hexagon/include/config.h" in scope("macro:tpu", "hexagon")[1]),
                (["unknown"], True))
        in_set = [p["id"] for p in cj.engine_profiles(declared, "acl", "cpu")]
        c.check("v10 V5: the cpu profile set holds the registrations an undefined macro leaves compiled or undecided, not "
                "the ones it turns off",
                sorted(i for i in in_set if i.startswith("macro:")),
                ["macro:both", "macro:command", "macro:header", "macro:not-tpu", "macro:sdk"])
        census = lambda text, chip: cj.parse_census(["ROWFACTS_ARTIFACT " + chip, text])

        def drift(text, chip):
            report = {"defects": []}
            cj._crosscheck_profile_sets(report, census(text, chip), declared)
            return [d["detail"] for d in report["defects"]]

        tpu = "COVERAGE_CHECKABLE_LANE tpu DELEGATION profiles=3"
        c.check("v10 V5: a lane whose only registration an undefined macro turns off has exactly its canonical samples on "
                "that chip: a larger census count is PROFILE_SET_DRIFT (no tolerance for the guarded registration); on a "
                "chip that cannot say the registration stays and the larger count is fine",
                (len(drift(tpu, "cpu")), "the census counts 3 profiles; the declared set is the 2 canonical samples (no "
                                         "registration is compiled on chip cpu:" in drift(tpu, "cpu")[0],
                 "SD_TPU is not defined" in drift(tpu, "cpu")[0], drift(tpu, "hexagon")),
                (1, True, True, []))
        c.check("v10 V5: the table says why the registration is not built",
                any(l.startswith("  macro:tpu [registered, %s:" % file) and "not built for chip cpu (#if SD_TPU at" in l
                    for l in cj.profile_table_lines(declared, "cpu")), True)
        c.check("v10 V5: eval_preprocessor: undefined names make #if 0 / defined() false and #ifndef true; the header "
                "that defines a name makes it undecided naming the header",
                [cj.eval_preprocessor(e, {}, undefined, defined_in)[0] for e, undefined, defined_in in (
                    ("(SD_X)", ("SD_X",), None), ("defined(SD_X)", ("SD_X",), None), ("!defined(SD_X)", ("SD_X",), None),
                    ("(SD_X >= 3)", ("SD_X",), None), ("(SD_X)", (), None), ("(SD_X)", (), {"SD_X": "a.h:2"}))],
                [False, False, True, False, None, None])
        c.check("v10 V5: the undecided reason names the header that defines the macro, and the trace the join does not do",
                cj.eval_preprocessor("(SD_X)", {}, (), {"SD_X": "a.h:2"})[1],
                "condition `(SD_X)` depends on SD_X, which neither config.h nor the compile command defines (SD_X is "
                "`#define`d at a.h:2, which the join does not trace (the translation units that include it are not "
                "known))")


# ---------------------------------------------------------------------------
# v11: the member-access class proof (T1), the class-template-id proof (T2) and the seven lane facts the fallback readers
# derive from their own C++ definitions (T3)
# ---------------------------------------------------------------------------
V11_USE_FILE = "libnd4j/include/graph/kernelspec/Use.cpp"
V11_USE_FILE_2 = "libnd4j/include/graph/kernelspec/Use2.cpp"


def case_v11_member_access_proofs(c):
    """v11 T1 / T2: a spelling used through `.` / `->` on a name declared with it (a function parameter: its parameter list,
    constructor-initializer and body; a block-scope local: the rest of its block) is a class (or a pointer), never an
    arithmetic scalar, so Value and Index differ; the proof is refused where the scope is not provably that of the
    declaration.  A spelling that is a template-id of a class template the graph sources declare differs from every
    arithmetic scalar, unless an alias template of that name exists."""
    def bridge(value, extra=None, before=""):
        with tempfile.TemporaryDirectory() as repo:
            got = v10_caps(repo, v10_lane("struct TLane", "  using Value = %s;\n  using Index = LongType;\n" % value, before),
                           None, extra)
        return got["capabilities"][cj.LANE_INDEX_BRIDGE], got

    shape = ("#if HAVE_OPENVINO\nusing OvValue = ext::Output<ext::Node>;\nstruct Bitcast : ext::Op {\n"
             "  Bitcast(const OvValue& value, ext::Type target) : ext::Op({value}), target_(target) {\n"
             "    if (value.get_element_type() != 1) {}\n  }\n};\n#endif\n")
    cap, got = bridge("OvValue", before=shape)
    c.check("v11 T1: the openvino shape (an alias hop, a constructor parameter, a constructor-initializer `({x})` whose braces "
            "are not the body, member access in the body) proves the alias a class: no bridge (False), the reason names the "
            "spelling, its resolution and the place of the access",
            (cap["value"], "'OvValue' (= ext::Output<ext::Node>) is used through member access at %s:5, so it is a class (or "
                           "a pointer), and 'LongType' an arithmetic scalar" % V10_LANE_FILE in cap["reason"]), (False, True))
    positives = {}
    for label, text in (
            ("a block-scope local", "int f() {\n  ext::Thing v;\n  return v.size();\n}\n"),
            ("a pointer local", "int f(int n) {\n  ext::Thing* p = nullptr;\n  return p->size();\n}\n"),
            ("a function parameter", "int f(const ext::Thing& v) { return v.size(); }\n"),
            ("a local of an inner block's enclosing block", "int f(int n) {\n  ext::Thing v;\n  if (n) {\n    v.f();\n  }\n"
                                                              "  return 0;\n}\n")):
        positives[label] = bridge("ext::Thing", {V11_USE_FILE: text})[0]["value"]
    c.check("v11 T1: a block local `X v; v.f();`, a pointer `X* p; p->f();` and a parameter used through member access: "
            "no bridge (False)", positives, dict((k, False) for k in positives))
    negatives = {}
    for label, value, extra, before in (
            ("redeclared in an inner block", "ext::Thing",
             {V11_USE_FILE: "int f(const ext::Thing& v) {\n  {\n    Other v;\n    v.g();\n  }\n  return 0;\n}\n"}, ""),
            ("redeclared by a lambda parameter", "ext::Thing",
             {V11_USE_FILE: "int f(const ext::Thing& v) {\n  auto l = [](Other v) { return v.g(); };\n  return 0;\n}\n"}, ""),
            ("redeclared by a structured binding", "ext::Thing",
             {V11_USE_FILE: "int f(const ext::Thing& v) {\n  auto [a, v] = pair();\n  return v.g();\n}\n"}, ""),
            ("a template parameter spelled like the type", "Thing",
             {V11_USE_FILE: "template <typename Thing> int f(Thing v) { return v.g(); }\n"}, ""),
            ("a same-named variable of another function", "ext::Thing",
             {V11_USE_FILE: "int g(Other v) { return v.x; }\nint f(const ext::Thing& v) { return 0; }\n"}, ""),
            ("a use after the function ends", "ext::Thing",
             {V11_USE_FILE: "int f(const ext::Thing& v) { return 0; }\nint k = v.size();\n"}, ""),
            ("a prototype has no body", "ext::Thing", {V11_USE_FILE: "int f(const ext::Thing& v);\nint k = v.size();\n"}, ""),
            ("an alias-name site in another file", "OvValue",
             {V11_USE_FILE: "int f(const OvValue& v) { return v.size(); }\n"}, "using OvValue = ext::Thing;\n"),
            ("an alias-name site before its definition", "OvValue", None,
             "int f(const OvValue& v) { return v.size(); }\nusing OvValue = ext::Thing;\n"),
            ("another entity of the alias name in the file", "OvValue", None,
             "struct OvValue {};\nusing OvValue = ext::Thing;\nint f(const OvValue& v) { return v.size(); }\n"),
            ("a site in a comment", "ext::Thing",
             {V11_USE_FILE: "// int f(const ext::Thing& v) { return v.size(); }\nint k = 0;\n"}, ""),
            ("a site in a string literal", "ext::Thing",
             {V11_USE_FILE: "const char* s = \"int f(const ext::Thing& v) { return v.size(); }\";\n"}, ""),
            ("a class member is no block local", "ext::Thing",
             {V11_USE_FILE: "struct S {\n  ext::Thing v;\n  int g() { return v.size(); }\n};\n"}, "")):
        negatives[label] = bridge(value, extra, before)[0]["value"]
    c.check("v11 T1: the proof is refused (undecided, never False) for a redeclaration (inner block, lambda parameter, "
            "structured binding), a template parameter spelled like the type, another function's variable, a use past the "
            "function, a prototype, an alias-name site in another file or before its definition or beside another entity of "
            "the name, a comment, a string literal and a class member", negatives, dict((k, None) for k in negatives))
    cap, got = bridge("ext::Thing", {V11_USE_FILE: "int f(const ext::Thing& v) { return v.size(); }\n"})
    c.check("v11 T1: the reason names the file:line of the access and that file is an input of the join",
            ("'ext::Thing' is used through member access at %s:1, so it is a class (or a pointer)" % V11_USE_FILE in cap["reason"],
             V11_USE_FILE in got["files"]), (True, True))
    template_text = "template <typename T>\nstruct Box { T value; };\n"
    templates = {}
    for label, value, extra in (
            ("a declared class template", "Box<int>", {V11_USE_FILE: template_text}),
            ("a declared class template in a project namespace", "kernelspec::Box<int>", {V11_USE_FILE: template_text}),
            ("an alias template of the name", "Al<int>", {V11_USE_FILE: "template <class T> using Al = LongType;\n"}),
            ("a class template and an alias template of one name", "Mix<int>",
             {V11_USE_FILE: "template <class T> struct Mix {};\n", V11_USE_FILE_2: "template <class T> using Mix = LongType;\n"}),
            ("an SDK-external template-id", "ext::Output<ext::Node>", {}),
            ("an external namespace holding a declared template", "dnnl::Box<int>", {V11_USE_FILE: template_text}),
            ("a partial specialization is no primary template", "Part<int>",
             {V11_USE_FILE: "template <typename T> struct Part<T*> {};\n"}),
            ("a template of that name that is only used", "Used<int>", {V11_USE_FILE: "int f() { Used<int> u; return 0; }\n"})):
        templates[label] = bridge(value, extra)[0]["value"]
    c.check("v11 T2: a template-id of a class template the graph sources declare (bare or in a project namespace) differs from "
            "an arithmetic scalar (False); an alias template of the name, an SDK-external template-id, an external namespace, "
            "a partial specialization and an undeclared template stay unknown",
            templates, {"a declared class template": False, "a declared class template in a project namespace": False,
                        "an alias template of the name": None, "a class template and an alias template of one name": None,
                        "an SDK-external template-id": None, "an external namespace holding a declared template": None,
                        "a partial specialization is no primary template": None,
                        "a template of that name that is only used": None})
    cap = bridge("Box<int>", {V11_USE_FILE: template_text})[0]
    c.check("v11 T2: the reason names the class template's declaration",
            "'Box<int>' is a template-id of the class template declared at %s:1" % V11_USE_FILE in cap["reason"], True)


V11_TRAITS = '''struct LaneTableTraits {
  bool wholeSpace = false;
  int foldOrder = 0;
  bool dataDependentExtents = false;
  bool floatOnlyIndexArithmetic = false;
  bool guardNormalizedInt32Controls = true;
  LaneTableTraits sizingDataDependentExtents() const {
    LaneTableTraits result = *this;
    result.dataDependentExtents = true;
    return result;
  }
  LaneTableTraits withFloatOnly(bool on) const {
    LaneTableTraits result = *this;
    result.floatOnlyIndexArithmetic = on;
    return result;
  }
  LaneTableTraits declared(int kind) const {
    LaneTableTraits result = *this;
    return result;
  }
};
'''
V11_IWH_H = '''template <typename Lane, typename = void>
struct HasWholeSpaceCoordinates : std::false_type {};
template <typename Lane>
struct HasWholeSpaceCoordinates<
    Lane, std::void_t<decltype(std::declval<Lane&>().wholeSpaceCoordinatesReason(
                          std::declval<const CoordinateCompactionContract&>())),
                      decltype(std::declval<Lane&>().wholeSpaceCoordinates(
                          std::declval<const typename Lane::Value&>(),
                          std::declval<const CoordinateCompactionContract&>()))>> : std::true_type {};
namespace indexed_write {
template <typename Lane>
bool wholeOperandSelection(const KernelLane<Lane>& tables, const CompactionProgram& program, CompactionPart part) {
  if (part != CompactionPart::SELECT) return false;
  for (TensorOp op : tokens(program.c))
    if (!kernel_templates::requireTokens(tables.tensors, {op}).empty()) return false;
  return true;
}
template <typename Lane>
RouteVerdict admitWholeOperandSelection(Lane& lane, const KernelLane<Lane>& tables, const CompactionProgram& program) {
  return admitUse(lane, tables, d, stage, use, tokens);
}
}  // namespace indexed_write
template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::COMPACTION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  const CompactionProgram program = dispatchCompactionProgram(d);
  if constexpr (LaneWholeSpace<Lane>::value) {
    if constexpr (HasWholeSpaceCoordinates<Lane>::value) {
      if (indexed_write::wholeSpaceCoordinateStage(program, part)) return lane.wholeSpaceCoordinatesReason(program.c);
    }
    if (part != CompactionPart::SELECT) return indexed_write::wholeSpaceReason(tables.tensors.laneName(), d.kind);
    if (indexed_write::wholeOperandSelection(tables, program, part))
      return indexed_write::admitWholeOperandSelection(lane, tables, program);
  }
  const RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, use, tokens);
  return indexed_write::admitPosition(lane, tables, d, stage, shape);
}
'''
V11_IWH_CPP = '''std::vector<TensorOp> compactionStageTokens(const CompactionProgram& program, CompactionPart part) {
  std::vector<TensorOp> tokens{TensorOp::COPY};
  switch (part) {
    case CompactionPart::SELECT: add({TensorOp::SELECT}); break;
    default: break;
  }
  return tokens;
}
'''
V11_RDT = '''template <typename Lane>
bool contractExpandsFor(const KernelLane<Lane>& tables, const DeviceProfile& device, MatmulProgramKind association,
                        const std::vector<const SlotOperand*>& operands, DataType compute, ContractGeometry geometry,
                        const std::vector<ContractSignature>& requested) {
  if (!tables.tensors.emitsContract(geometry)) return true;
  return false;
}
'''
V11_CENTRAL = {cj.IWH_HEADER: V11_IWH_H, cj.IWH_SOURCE: V11_IWH_CPP, cj.ROW_DISPATCH_TEMPLATES: V11_RDT}
V11_KERNEL_TEMPLATES = "libnd4j/include/graph/kernelspec/KernelTemplates.h"
V11_MAKE = '''LaneTableTraits makeTraits(bool sizing) {
  LaneTableTraits traits{false, 1};
  LaneTableTraits result = traits.declared(2);
  if (sizing) result = result.sizingDataDependentExtents();
  return result;
}
LaneTableTraits makeOverridden() {
  LaneTableTraits result{};
  result = result.sizingDataDependentExtents();
  result.dataDependentExtents = false;
  return result;
}
'''


def v11_caps(repo, traits_expr, hook_text=None, central=None, extra=None, lane_extra=""):
    """read_lane_capabilities(triton) on a tree holding LaneTableTraits, the central whole-space admission, and a lane whose
    KernelLane registration takes `traits_expr` as its traits."""
    members = "  using Value = int;\n  using Index = int;\n" + (hook_text or "")
    lane_text = ("struct TLane {\n%s};\n" % members + lane_extra + v12_registered_lane("TLane", traits_expr))
    files = {V10_LANE_FILE: lane_text, V11_KERNEL_TEMPLATES: V11_TRAITS}
    files.update(V11_CENTRAL if central is None else central)
    files.update(extra or {})
    tree(repo, files)
    return cj.read_lane_capabilities(repo, "triton")


V11_HOOK_REASON = "  RouteVerdict wholeSpaceCoordinatesReason(const CoordinateCompactionContract& c);\n"
V11_HOOK_COORDS = "  Value wholeSpaceCoordinates(const Value& v, const CoordinateCompactionContract& c);\n"


def case_v11_lane_fact_readers(c):
    """v11 T3: the seven lane facts only coverage_source answered, read from their C++ definitions: the three LaneTableTraits
    bool members (positional index and default from the struct, chain methods that set them, the registered KernelLane's own
    traits), and the four per-call facts (central whole-space COMPACTION admission, contractExpandsFor)."""
    names = [n for n, _m in cj.TRAIT_FACT_MEMBERS]

    def traits(expr, extra=None, lane_extra="", central=None):
        with tempfile.TemporaryDirectory() as repo:
            raw = v11_caps(repo, expr, extra=extra, lane_extra=lane_extra, central=central)
        return dict((n, cj.own_capability_fact(raw, n)["verdict"]) for n in names), raw

    d, t = "HOLDS", "ABSENT"
    got = {}
    for label, expr, extra in (
            ("positional", "kernelspec::LaneTableTraits{false, 1, true, false, false}", None),
            ("chain methods and the default", "kernelspec::LaneTableTraits{}.sizingDataDependentExtents().withFloatOnly(true)"
                                              ".declared(3)", None),
            ("every member at its default", "kernelspec::LaneTableTraits{false, 1}", None),
            ("a non-literal positional argument", "kernelspec::LaneTableTraits{false, 1, flag}", None),
            ("a method that is not a LaneTableTraits method", "kernelspec::LaneTableTraits{}.mystery()", None),
            ("a setter argument that is no literal", "kernelspec::LaneTableTraits{}.withFloatOnly(flag)", None),
            ("a function whose condition the call binds to true", "kernelspec::makeTraits(true)", {V11_USE_FILE: V11_MAKE}),
            ("a function whose condition the call binds to false", "kernelspec::makeTraits(false)",
             {V11_USE_FILE: V11_MAKE}),
            ("a function whose condition the call does not bind", "kernelspec::makeTraits(flag)", {V11_USE_FILE: V11_MAKE}),
            ("a function that overrides the member afterwards", "makeOverridden()", {V11_USE_FILE: V11_MAKE})):
        got[label] = traits(expr, extra)[0]
    c.check("v11 T3: LANE_DATA_DEPENDENT_EXTENTS / LANE_FLOAT_ONLY_INDEX_ARITHMETIC / LANE_GUARD_NORMALIZED_INT32_CONTROLS: a "
            "member set positionally (its index read from the struct, the default overridden), by a chain method, left at the "
            "struct's default (the guard member defaults to true here), or set by a function called with literal arguments "
            "(an `if (param)` decided by the call, a later assignment honoured)",
            got, {"positional": {names[0]: d, names[1]: t, names[2]: t},
                  "chain methods and the default": {names[0]: d, names[1]: d, names[2]: d},
                  "every member at its default": {names[0]: t, names[1]: t, names[2]: d},
                  "a non-literal positional argument": {names[0]: "UNDECIDABLE", names[1]: t, names[2]: d},
                  "a method that is not a LaneTableTraits method": dict((n, "UNDECIDABLE") for n in names),
                  "a setter argument that is no literal": {names[0]: t, names[1]: "UNDECIDABLE", names[2]: d},
                  "a function whose condition the call binds to true": {names[0]: d, names[1]: t, names[2]: d},
                  "a function whose condition the call binds to false": {names[0]: t, names[1]: t, names[2]: d},
                  "a function whose condition the call does not bind": {names[0]: "UNDECIDABLE", names[1]: t, names[2]: d},
                  "a function that overrides the member afterwards": {names[0]: t, names[1]: t, names[2]: d}})
    verdicts, raw = traits("kernelspec::LaneTableTraits{false, 1, flag}")
    fact = cj.own_capability_fact(raw, names[0])
    c.check("v11 T3: an undecided traits member says which argument and where",
            ("positional argument 2" in fact["detail"], "(%s:" % V10_LANE_FILE in fact["detail"]), (True, True))
    verdicts, raw = traits("kernelspec::LaneTableTraits{false, 1}", lane_extra=(
        "static kernelspec::LaneTableTraits other() { return kernelspec::LaneTableTraits{}.sizingDataDependentExtents(); }\n"))
    c.check("v11 T3: the traits are the registered KernelLane's third initializer; another traits expression of the lane file "
            "is not its registration", verdicts[names[0]], "ABSENT")
    with tempfile.TemporaryDirectory() as repo:
        files = {V10_LANE_FILE: "struct TLane { using Value = int; using Index = int; };\n"
                                + v12_registered_lane("TLane", "kernelspec::LaneTableTraits{}")}
        tree(repo, files)
        missing = cj.read_lane_capabilities(repo, "triton")
    c.check("v11 T3: a tree without struct LaneTableTraits leaves the members UNDECIDABLE, never ABSENT",
            (cj.own_capability_fact(missing, names[0])["verdict"], cj.own_capability_fact(missing, names[1])["verdict"]),
            ("UNDECIDABLE", "UNDECIDABLE"))
    # the per-call facts
    def calls(hook_text, whole, central=None):
        with tempfile.TemporaryDirectory() as repo:
            raw = v11_caps(repo, "kernelspec::LaneTableTraits{}", hook_text, central)
        return dict((n, cj.own_call_fact(raw, n, whole, "EMIT")["verdict"]) for n in cj.CALL_FACT_NAMES), raw
    both = V11_HOOK_REASON + V11_HOOK_COORDS
    position, _ = calls(both, False)
    whole_hook, raw_hook = calls(both, True)
    whole_plain, _ = calls("", True)
    whole_half, _ = calls(V11_HOOK_REASON, True)
    whole_arity, raw_arity = calls("  RouteVerdict wholeSpaceCoordinatesReason(int a, int b);\n" + V11_HOOK_COORDS, True)
    ws, ops, pos, con = (cj.LANE_WS_COORDS, cj.COMPACTION_SELECT_OPERANDS, cj.COMPACTION_SELECT_POSITION,
                         cj.CONTRACT_EXPANDED_FOR_CALL)
    c.check("v11 T3: a POSITION lane: the hook is never consulted (ABSENT, declared or not), the selection by operands is "
            "never taken (ABSENT), the SELECT stage runs per position (HOLDS), the contract is decided per call",
            position, {con: "PER_CALL", ws: "ABSENT", ops: "ABSENT", pos: "HOLDS"})
    c.check("v11 T3: a WHOLE lane with the hook (both members the trait detects) decides every one per call",
            whole_hook, dict((n, "PER_CALL") for n in cj.CALL_FACT_NAMES))
    c.check("v11 T3: a WHOLE lane without the hook, or with only one of the two members, declines the coordinate stage "
            "(ABSENT); the selection and its fall-through are per call",
            (whole_plain, whole_half), ({con: "PER_CALL", ws: "ABSENT", ops: "PER_CALL", pos: "PER_CALL"},) * 2)
    arity = cj.own_call_fact(raw_arity, ws, True, "EMIT")
    c.check("v11 T3: a hook member declared with another arity than the trait calls it with is UNDECIDABLE, naming both",
            (whole_arity[ws], "2 parameters" in arity["detail"] and "calls it with 1" in arity["detail"]),
            ("UNDECIDABLE", True))
    c.check("v11 T3: the detail of the contract fact names the lane's CONTRACT mode and where contractExpandsFor is",
            (cj.own_call_fact(raw_hook, con, True, "EXPAND")["detail"].endswith("this lane's CONTRACT mode is EXPAND"),
             cj.own_call_fact(raw_hook, con, True, "EMIT")["where"][0].startswith(cj.ROW_DISPATCH_TEMPLATES)), (True, True))
    broken = dict(V11_CENTRAL)
    broken[cj.IWH_HEADER] = V11_IWH_H.replace("if constexpr (LaneWholeSpace<Lane>::value)", "if (true)")
    shape, raw_shape = calls(both, True, broken)
    fact = cj.own_call_fact(raw_shape, ws, True, "EMIT")
    c.check("v11 T3: a central admission that no longer has the expected shape gives UNDECIDABLE for every per-call fact, "
            "naming the blocking file:line",
            (shape, fact["where"][0].startswith(cj.IWH_HEADER + ":"), "LaneWholeSpace" in fact["detail"]),
            (dict((n, "UNDECIDABLE") for n in cj.CALL_FACT_NAMES), True, True))
    moved = dict(V11_CENTRAL)
    moved[cj.IWH_HEADER] = V11_IWH_H.replace("  const RouteVerdict why = indexed_write::admitUse",
                                              "  const RouteVerdict why = indexed_write::wholeOperandSelection(tables, program, part);\n"
                                              "  const RouteVerdict why2 = indexed_write::admitUse")
    shape, raw_shape = calls(both, True, moved)
    c.check("v11 T3: the selection used outside the LaneWholeSpace branch is a changed shape (UNDECIDABLE)",
            set(shape.values()), {"UNDECIDABLE"})
    shape, _raw = calls(both, True, {})
    c.check("v11 T3: a tree without the central sources is UNDECIDABLE, saying which file is missing",
            (set(shape.values()), "is not among the graph sources" in cj.own_call_fact(_raw, ws, True, "EMIT")["detail"]),
            ({"UNDECIDABLE"}, True))
    model_lane = model("L", "emit", "emit", whole=True, caps=raw_hook)
    c.check("v11 T3: the model answers the facts from the fallback reader when coverage_source is silent (the lane's own "
            "wholeSpace is the presentation)",
            (model_lane.fact(cj.CONTRACT_EXPANDED_FOR_CALL)["verdict"], model_lane.fact(cj.LANE_WS_COORDS)["verdict"],
             model_lane.fact(cj.COMPACTION_SELECT_POSITION)["verdict"], model_lane.fact(names[0])["verdict"]),
            ("PER_CALL", "PER_CALL", "PER_CALL", "ABSENT"))


def v12_bridge(value, extra=None, before=""):
    """The LANE_INDEX_BRIDGE capability (and the read result) of a lane whose Value is `value` and Index LongType."""
    with tempfile.TemporaryDirectory() as repo:
        got = v10_caps(repo, v10_lane("struct TLane", "  using Value = %s;\n  using Index = LongType;\n" % value, before),
                       None, extra)
    return got["capabilities"][cj.LANE_INDEX_BRIDGE], got


def case_v12_sound_proofs(c):
    """v12 D3: the final-key sites of the nested-name-specifier and member-access proofs count anywhere only when spelled fully
    qualified (a namespace alias expanded through its one definition); a site spelled through the alias counts only in the
    alias's own file, after its one definition, where the file declares no other entity of the alias's name.  A site inside
    the argument list of a function-like macro invocation (a macro the graph sources define, or any ALL_CAPS callee) is
    refused."""
    ns = "namespace dg = ext::graph;\n"
    member = "int f(const dg::Tensor& v) { return v.size(); }\n"
    nested = "int k = dg::Tensor::kind;\n"
    cases = {}
    for label, extra in (
            ("alias-spelled member access in the alias's own file after its definition", {V11_USE_FILE: ns + member}),
            ("alias-spelled nested-name-specifier in the alias's own file after its definition", {V11_USE_FILE: ns + nested}),
            ("alias-spelled member access in another file", {V11_USE_FILE: ns, V11_USE_FILE_2: member}),
            ("alias-spelled nested-name-specifier in another file", {V11_USE_FILE: ns, V11_USE_FILE_2: nested}),
            ("alias-spelled member access before the definition", {V11_USE_FILE: member + ns}),
            ("another entity of the alias name in the alias's file", {V11_USE_FILE: "struct dg {};\n" + ns + member}),
            ("a second definition of the alias to another target",
             {V11_USE_FILE: ns + member, V11_USE_FILE_2: "namespace dg = other::graph;\n"}),
            ("the fully qualified spelling in another file (member access)",
             {V11_USE_FILE: ns, V11_USE_FILE_2: "int f(const ext::graph::Tensor& v) { return v.size(); }\n"}),
            ("the fully qualified spelling in another file (nested-name-specifier)",
             {V11_USE_FILE: ns, V11_USE_FILE_2: "int k = ext::graph::Tensor::kind;\n"})):
        cases[label] = v12_bridge("dg::Tensor", extra)[0]["value"]
    c.check("v12 D3: a final key spelled through a namespace alias: the alias-spelled site counts only in the alias's file "
            "after its one definition (no other entity of the name there); the fully qualified spelling counts anywhere",
            cases, {"alias-spelled member access in the alias's own file after its definition": False,
                    "alias-spelled nested-name-specifier in the alias's own file after its definition": False,
                    "alias-spelled member access in another file": None,
                    "alias-spelled nested-name-specifier in another file": None,
                    "alias-spelled member access before the definition": None,
                    "another entity of the alias name in the alias's file": None,
                    "a second definition of the alias to another target": None,
                    "the fully qualified spelling in another file (member access)": False,
                    "the fully qualified spelling in another file (nested-name-specifier)": False})
    cap, _got = v12_bridge("dg::Tensor", {V11_USE_FILE: ns, V11_USE_FILE_2: "int f(const ext::graph::Tensor& v) { return v.size(); }\n"})
    c.check("v12 D3: the reason names the expanded spelling and the place of the access",
            "'dg::Tensor' (= ext::graph::Tensor) is used through member access at %s:1" % V11_USE_FILE_2 in cap["reason"], True)
    macros = {}
    for label, text in (
            ("no macro", "int f(const ext::Thing& v) { return v.size(); }\n"),
            ("the name inside an ALL_CAPS macro's arguments", "int f(const ext::Thing& v) { SD_USE(v); return v.size(); }\n"),
            ("the name inside an expression in an ALL_CAPS macro's arguments",
             "int f(const ext::Thing& v) { SD_USE(1 + g(v)); return v.size(); }\n"),
            ("a lower-case function that is no macro", "int f(const ext::Thing& v) { use(v); return v.size(); }\n"),
            ("the name in the arguments of a macro the graph sources define", "int f(const ext::Thing& v) { use(v); return v.size(); }\n"),
            ("a declaration inside a macro's arguments", "DECLARE_FN(int f(const ext::Thing& v)) { return v.size(); }\n"),
            ("the name outside any macro call, a macro call that does not name it",
             "int f(const ext::Thing& v) { SD_USE(1); return v.size(); }\n")):
        extra = {V11_USE_FILE: text}
        if label == "the name in the arguments of a macro the graph sources define":
            extra[V11_USE_FILE_2] = "#define use(x) (void)(x)\n"
        macros[label] = v12_bridge("ext::Thing", extra)[0]["value"]
    c.check("v12 D3: a region in which the name appears inside the argument list of a function-like macro invocation (a macro "
            "the graph sources #define, or any ALL_CAPS callee) is refused; a lower-case function that is no macro, a macro "
            "call that does not name it, and an ordinary region still prove",
            macros, {"no macro": False, "the name inside an ALL_CAPS macro's arguments": None,
                     "the name inside an expression in an ALL_CAPS macro's arguments": None,
                     "a lower-case function that is no macro": False,
                     "the name in the arguments of a macro the graph sources define": None,
                     "a declaration inside a macro's arguments": None,
                     "the name outside any macro call, a macro call that does not name it": False})
    nss = {}
    for label, text in (("a plain use", "int k = ext::Thing::kind;\n"),
                        ("inside an ALL_CAPS macro's arguments", "int k = SD_ENUM(ext::Thing::kind);\n"),
                        ("inside the arguments of a nested ALL_CAPS macro", "int k = g(SD_ENUM(1, ext::Thing::kind));\n"),
                        ("on a preprocessor line", "#define KIND ext::Thing::kind\n")):
        nss[label] = v12_bridge("ext::Thing", {V11_USE_FILE: text})[0]["value"]
    c.check("v12 D3: a nested-name-specifier inside a function-like macro's arguments, or on a preprocessor line, is no proof",
            nss, {"a plain use": False, "inside an ALL_CAPS macro's arguments": None,
                  "inside the arguments of a nested ALL_CAPS macro": None, "on a preprocessor line": None})


def case_v12_joint_samples(c):
    """v12 D2: a sample is consistent only when ONE registration path gives every profileKey member either a run-time value
    (any) or exactly the sample's constant.  Two paths that each give one of two members the sample's value, and the other one
    something else, no longer hide the sample (the v10 "known limit"): the facts were checked one by one over the union of
    the paths."""
    cpp_head = PROFILE_CPP_TEXT.split("namespace {\n", 1)[0]
    hexagon_two = V10_HEXAGON.replace("profile.fp64 = false;", "profile.fp64 = false;\n      profile.int8 = true;").replace(
        "profile.fp64 = true;", "profile.fp64 = true;\n      profile.int8 = false;")
    tpu_guard = '''void registerTpu(bool x) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "tpu:ctx";
  profile.fp64 = true;
  if (x) {
    profile.fp64 = false;
    profile.int8 = %s;
  }
  kernelspec::registerDeviceProfile(kernelspec::kEngineTpu, profile);
}
'''
    hexagon_file = "libnd4j/include/graph/cpu/HexagonSwitch.cpp"

    def found(samples_text, sources, engines):
        with tempfile.TemporaryDirectory() as repo:
            repo = os.path.realpath(repo)
            files = v10_sample_files({"libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": cpp_head + samples_text})
            files.update(sources)
            tree(repo, files)
            declared = cj.read_declared_profiles(repo)
            return [x for x in cj.sample_contradictions(declared) if x["engine"] in engines]

    two_path = V10_SAMPLES.replace("v68.fp64 = false;", "v68.fp64 = false;\n    v68.int8 = false;")
    got = found(two_path, {hexagon_file: hexagon_two}, ("hexagon",))
    c.check("v12 D2: a switch whose cases give (fp64 no, int8 yes) and (fp64 yes, int8 no) cannot be the sample (fp64 no, int8 "
            "no): every member is producible, no path produces both; one finding, with each path's differing member",
            [(x["sample"], x["fact"], len(x["paths"]), [[d[0] for d in p["differs"]] for p in x["paths"]]) for x in got],
            [("hexagon:v68", "fp64,int8", 2, [["int8"], ["fp64"]])])
    got = found(V10_SAMPLES, {hexagon_file: hexagon_two}, ("hexagon",))
    c.check("v12 D2: the sample (fp64 no, int8 yes by default) is one of those paths: consistent", got, [])
    got = found(V10_SAMPLES, {V10_TPU_FILE: tpu_guard % "false"}, ("tpu",))
    c.check("v12 D2: a guarded write forks the path (fp64 yes) / (fp64 no, int8 no): the sample (fp64 no, int8 yes by default) "
            "is neither", [(x["sample"], x["fact"], len(x["paths"])) for x in got], [("tpu:v4", "fp64,int8", 2)])
    got = found(V10_SAMPLES, {V10_TPU_FILE: tpu_guard % "probe()"}, ("tpu",))
    c.check("v12 D2: a run-time-valued member of a path is any value: the path (fp64 no, int8 ?) is the sample", got, [])
    got = found(V10_SAMPLES.replace("v4.fp64 = false;", "v4.fp64 = false;\n    v4.matrixUnitTypes = {DataType::FLOAT32, DataType::INT32};"),
                {V10_TPU_FILE: V10_TPU.replace("profile.fp64 = true;", "profile.fp64 = false;\n  profile.matrixUnitTypes = "
                                               "{INT32, FLOAT32};")}, ("tpu",))
    c.check("v12 D2: a type set compares as a set of type names (qualifiers dropped, order ignored)", got, [])
    got = found(V10_SAMPLES.replace("v4.fp64 = false;", "v4.fp64 = false;\n    v4.matrixUnitTypes = {DataType::FLOAT32};"),
                {V10_TPU_FILE: V10_TPU.replace("profile.fp64 = true;", "profile.fp64 = false;\n  profile.matrixUnitTypes = "
                                               "{INT32, FLOAT32};")}, ("tpu",))
    c.check("v12 D2: a type set that differs is a differing member of the one finding",
            [(x["sample"], x["fact"]) for x in got], [("tpu:v4", "matrixUnitTypes")])
    twice = V10_TPU.replace("profile.fp64 = true;", "if (a) { profile.int8 = false; }\n  if (b) { profile.fp64 = false; }")
    got = found(V10_SAMPLES.replace("v4.fp64 = false;", "v4.fp64 = false;\n    v4.int8 = false;"), {V10_TPU_FILE: twice}, ("tpu",))
    c.check("v12 D2: the guards of two different statements are independent paths: the path where both hold gives the sample "
            "(fp64 no, int8 no)", got, [])
    helper = '''void applyHalf(kernelspec::DeviceProfile& profile, bool flag) {
  if (flag) {
    profile.fp64 = false;
  }
}
void registerTpu(bool a, bool b) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "tpu:ctx";
  applyHalf(profile, a);
  applyHalf(profile, b);
  kernelspec::registerDeviceProfile(kernelspec::kEngineTpu, profile);
}
'''
    got = found(V10_SAMPLES, {V10_TPU_FILE: helper}, ("tpu",))
    c.check("v12 D2: a helper called twice decides its guard anew each time (no correlation between the calls)", got, [])


V12_ACCESSOR_BASE = ("template <class D>\nstruct JitBase {\n"
                     "  static const kernelspec::KernelLane<JitBase>& tables() {\n"
                     "    static const kernelspec::KernelLane<JitBase> t{a, b, kernelspec::LaneTableTraits{}"
                     ".sizingDataDependentExtents()};\n    return t;\n  }\n};\n")


def case_v12_registered_traits(c):
    """v12 D4: the registered traits come only from the registration chain: registerLaneTables(<engine>, &accessor) -> the
    KernelLane the accessor returns (its static local, a `return Class::tables();` through a base class, a namespace-qualified
    accessor) -> its third initializer.  A chain that cannot be followed is UNDECIDABLE with the blocking line; no other
    LaneTableTraits expression of the lane files stands in for it.  An emitting lane's differing traits are an informational
    drift line, never the verdict."""
    names = [n for n, _m in cj.TRAIT_FACT_MEMBERS]
    dde = names[0]

    def read(lane_text, extra=None):
        with tempfile.TemporaryDirectory() as repo:
            files = {V10_LANE_FILE: lane_text, V11_KERNEL_TEMPLATES: V11_TRAITS}
            files.update(V11_CENTRAL)
            files.update(extra or {})
            tree(repo, files)
            raw = cj.read_lane_capabilities(repo, "triton")
        return cj.own_capability_fact(raw, dde), raw

    plain = "kernelspec::LaneTableTraits{}"
    sizing = "kernelspec::LaneTableTraits{}.sizingDataDependentExtents()"
    head = "struct TLane { using Value = int; using Index = int; };\n"
    got = {}
    got["static local of the accessor"] = read(head + v12_registered_lane("TLane", sizing))[0]["verdict"]
    got["an accessor with a lambda holding its own returns"] = read(head + (
        "const kernelspec::KernelLane<TLane>& tritonKernelLane() {\n"
        "  static const auto exprs = [] { Table lane; return lane; }();\n"
        "  static const kernelspec::KernelLane<TLane> tables{exprs, exprs, %s};\n  return tables;\n}\n" % sizing) +
        reg("TLane", "tritonKernelLane"))[0]["verdict"]
    got["a return of Class::tables() found in the base class"] = read(
        V12_ACCESSOR_BASE + "struct TLane : JitBase<TLane> { using Value = int; using Index = int; };\n"
        "inline const kernelspec::KernelLane<TLane>& tritonKernelLane() { return TLane::tables(); }\n" +
        reg("TLane", "tritonKernelLane"))[0]["verdict"]
    got["a namespace-qualified accessor"] = read(head + "namespace tl {\n" + v12_registered_lane(
        "TLane", sizing).split("void init()")[0] + "}\n" +
        "void init() { registerLaneTables(kEngineTriton, &tl::tritonKernelLane); }\n")[0]["verdict"]
    got["an accessor that returns another accessor"] = read(head + (
        "const kernelspec::KernelLane<TLane>& inner() { static const kernelspec::KernelLane<TLane> t{a, b, %s}; return t; }\n"
        "const kernelspec::KernelLane<TLane>& tritonKernelLane() { return inner(); }\n" % sizing) +
        reg("TLane", "tritonKernelLane"))[0]["verdict"]
    c.check("v12 D4: the registered KernelLane is followed from registerLaneTables through its accessor (a static local, a "
            "lambda that has returns of its own, Class::tables() found in a base class, a namespace-qualified accessor, "
            "another accessor)", got, dict((k, "HOLDS") for k in got))
    blocked = {}
    other = "static kernelspec::LaneTableTraits other() { return kernelspec::LaneTableTraits{}.sizingDataDependentExtents(); }\n"
    for label, text in (
            ("no registerLaneTables call: another traits expression of the lane files decides nothing",
             head + other + "const kernelspec::KernelLane<TLane>& tritonKernelLane() { static const kernelspec::KernelLane<TLane> t"
                            "{a, b, " + sizing + "}; return t; }\n"),
            ("a registered name with no accessor definition",
             head + other + "void init() { registerLaneTables<TLane>(kEngineTriton, &nowhere); }\n"),
            ("an accessor returning a file-level variable",
             head + "static const kernelspec::KernelLane<TLane> lane{a, b, " + sizing + "};\n"
             "const kernelspec::KernelLane<TLane>& tritonKernelLane() { return lane; }\n" + reg("TLane", "tritonKernelLane")),
            ("an accessor with two different returns",
             head + "const kernelspec::KernelLane<TLane>& tritonKernelLane(bool x) { return x ? p() : q(); }\n" +
             reg("TLane", "tritonKernelLane"))):
        fact, raw = read(text)
        blocked[label] = (fact["verdict"], bool(fact["where"] or fact["detail"]))
    c.check("v12 D4: a registration chain the reader cannot follow is UNDECIDABLE (never a guess from another LaneTableTraits "
            "expression of the lane files)", dict((k, v[0]) for k, v in blocked.items()),
            dict((k, "UNDECIDABLE") for k in blocked))
    fact, _raw = read(head + "void init() { registerLaneTables<TLane>(kEngineTriton, &nowhere); }\n")
    c.check("v12 D4: the undecided reason names the blocking accessor and the registration line",
            ("nowhere" in fact["detail"], "the registration at %s:" % V10_LANE_FILE in fact["detail"]), (True, True))
    emitting = "struct ELane { using Value = int; using Index = int; };\n" \
               "static const kernelspec::KernelLane<ELane> emit{a, b, " + sizing + "};\n"
    fact, raw = read(head + emitting + v12_registered_lane("TLane", plain))
    c.check("v12 D4: an emitting lane's own KernelLane traits are not the registered traits: the verdict is the registered "
            "one (ABSENT) and the difference is one informational drift line naming both",
            (fact["verdict"], len(raw["traitsDrift"]), "KernelLane<ELane>" in raw["traitsDrift"][0],
             "dataDependentExtents = true" in raw["traitsDrift"][0], "set it false" in raw["traitsDrift"][0]),
            ("ABSENT", 1, True, True, True))
    fact, raw = read(head + emitting.replace(sizing, plain) + v12_registered_lane("TLane", plain))
    c.check("v12 D4: an emitting lane whose traits agree with the registered ones is no drift", raw["traitsDrift"], [])


V12_DESCRIBER_FILE = "libnd4j/include/graph/kernelspec/impl/Fx.cpp"
V12_DESCRIBERS = """DispatchProgramMetadata describe(int kind) {
  DispatchProgramMetadata result;
  switch (kind) {
    case 1: {
      result.semantic = "RESAMPLE/1";
      result.attributes.push_back(textAttribute("nearest_index_rule", rule));
      result.attributes.push_back(intsAttribute("size", {2}));
      if (flag) result.attributes.push_back(intsAttribute("flag_only", {1}));
      break;
    }
    case 2: {
      result.semantic = "EARLY/1";
      result.attributes.push_back(intsAttribute("first", {1}));
      if (quick) break;
      result.attributes.push_back(intsAttribute("late", {1}));
      break;
    }
    case 3: {
      result.semantic = "WHOLE/1";
      result.attributes = {intsAttribute("a", {1}), intsAttribute("b", {2})};
      break;
    }
    case 4: {
      result.semantic = "AUTO/1";
      result.attributes.push_back(intsAttribute("compute_type", {1}));
      result.attributes.push_back(intsAttribute("input_shape_0", {1}));
      result.attributes.push_back(intsAttribute("value_baked_inputs", {1}));
      break;
    }
    case 5: {
      result.semantic = "HANDED/1";
      result.attributes.push_back(intsAttribute("h", {1}));
      describeMore(result);
      break;
    }
  }
  return result;
}
"""


def v12_mapping(semantic, constraints=(), projections=(), **extra):
    m = {"semantic": semantic, "route": "DELEGATE", "api": "vendor.api", "entry": "e", "source": "map.cpp:10",
         "computeTypes": [], "storageTypes": [], "typeConditions": [],
         "constraints": constraints if isinstance(constraints, dict) else [
             dict({"kind": "INTEGERS", "conditions": [], "unread": None}, **k) for k in constraints],
         "attributes": [{"target": t, "source": s, "literal": None, "unread": None} for t, s in projections]}
    m.update(extra)
    return m


def case_v12_mapping_reads(c):
    """v12 D1: the delegation half reads every coverage-relevant ProgramApiMapping field.  constraints are named per-call
    conditions (never DELEGATED outright); a mapping that neither constrains nor projects an attribute its region always
    states never resolves (both file:lines); capabilities are evaluated per declared profile; a CONTRACT row must be one of
    the offered tuples; operands / results / variadic* are not read."""
    describers = cj.read_region_describers({V12_DESCRIBER_FILE: V12_DESCRIBERS})
    c.check("v12 D1 describers: the names a case states on every path are `always`; a braceless `if (c) push(...)` is "
            "`sometimes`", (sorted(describers["RESAMPLE/1"]["always"]), sorted(describers["RESAMPLE/1"]["sometimes"])),
            (["nearest_index_rule", "size"], ["flag_only"]))
    c.check("v12 D1 describers: a push after an early `break` of the same case is `sometimes`",
            (sorted(describers["EARLY/1"]["always"]), sorted(describers["EARLY/1"]["sometimes"])),
            (["first"], ["late"]))
    c.check("v12 D1 describers: `result.attributes = {...}` states each element, no blocking part",
            (sorted(describers["WHOLE/1"]["always"]), describers["WHOLE/1"]["blocking"]), (["a", "b"], []))
    c.check("v12 D1 describers: a helper handed the region is a blocking part naming its line",
            (sorted(describers["HANDED/1"]["always"]), len(describers["HANDED/1"]["blocking"]),
             "describeMore" in describers["HANDED/1"]["blocking"][0][1]), (["h"], 1, True))
    c.check("v12 D1 describers: another case's pushes never leak into a case",
            "nearest_index_rule" in describers["EARLY/1"]["always"], False)

    # --- the nearest_index_rule shape: a TEXT attribute (half_pixel_floor/1 | op_rule/1) the region states
    onednn = v12_mapping("RESAMPLE/1", constraints=[{"name": "nearest_index_rule", "kind": "TEXT",
                                                     "values": ["half_pixel_floor/1"]}],
                         projections=[("size_t", "size"), ("f", "flag_only")], source="onednn.cpp:20")
    acl = v12_mapping("RESAMPLE/1", projections=[("rule", "nearest_index_rule"), ("size_t", "size"), ("f", "flag_only")],
                      source="acl.cpp:30")
    for m in (onednn, acl):
        m["attributeResolution"] = cj.attribute_resolution(m, describers)
    c.check("v12 D1 attributes: a mapping that consumes every stated name (a constraint or a projection source) RESOLVES",
            (onednn["attributeResolution"]["state"], acl["attributeResolution"]["state"]), ("RESOLVES", "RESOLVES"))
    got_onednn = cj.resolve_region({"mappings": [onednn]}, "RESAMPLE/1", None, None, "F32", "onednn", {})
    got_acl = cj.resolve_region({"mappings": [acl]}, "RESAMPLE/1", None, None, "F32", "acl", {})
    c.check("v12 D1 constraints: the oneDNN mapping that constrains nearest_index_rule = half_pixel_floor/1 is CONDITIONAL "
            "on CONSTRAINT:nearest_index_rule=half_pixel_floor/1, never DELEGATED; the ACL mapping that projects it "
            "unconstrained is DELEGATED",
            (got_onednn["verdict"], got_onednn["conditions"], got_acl["verdict"], got_acl["conditions"]),
            (cj.CONDITIONAL, ["CONSTRAINT:nearest_index_rule=half_pixel_floor/1"], cj.DELEGATED, []))

    # --- compute_type / storage_type are decided by the dispatch's own types through dataTypes
    ctx = {"dataTypes": {"FLOAT32": 5, "HALF": 3}}
    typed = v12_mapping("X/1", constraints=[{"name": "compute_type", "values": [5]}])
    fit = lambda m, compute, storage=None, **kw: cj.mapping_fit_detail(m, compute, storage, None, kw.get("b"), kw.get("ctx"))[:2]
    c.check("v12 D1 constraints: a compute_type constraint is decided by the dispatch's compute type (admitted: FIT, "
            "another type: NO, unstated: COMPUTE_TYPE)",
            (fit(typed, "FLOAT32", ctx=ctx), fit(typed, "HALF", ctx=ctx)[0], fit(typed, None, ctx=ctx)),
            (("FIT", []), "NO", ("FIT", ["COMPUTE_TYPE"])))
    c.check("v12 D1 constraints: an unread or run-time constraint is a named condition, never decided",
            (fit(v12_mapping("X/1", constraints=[{"name": "p", "kind": "TEXT", "values": None, "opaque": "str of a run-time "
                                                  "value"}]), None),
             fit(v12_mapping("X/1", constraints=[{"name": "q", "kind": "REALS", "values": [0.5]}]), None)),
            (("FIT", ["CONSTRAINT:p=<text built at run time>"]), ("FIT", ["CONSTRAINT:q=0.5"])))

    # --- attributes: NEVER_RESOLVES with both file:lines, UNDECIDABLE with the blocking line
    never = v12_mapping("WHOLE/1", constraints=[{"name": "a", "values": [1]}], source="map.cpp:99")
    never["attributeResolution"] = cj.attribute_resolution(never, describers)
    r = never["attributeResolution"]
    c.check("v12 D1 attributes: an attribute the describer always states that the mapping neither constrains nor projects is "
            "NEVER_RESOLVES carrying the describer's file:line and the mapping's",
            (r["state"], r["attribute"], r["describer"].startswith(V12_DESCRIBER_FILE + ":"), r["mapping"]),
            ("NEVER_RESOLVES", "b", True, "map.cpp:99"))
    gone = cj.resolve_region({"mappings": [never]}, "WHOLE/1", None, None, "F32", "vendor", {})
    c.check("v12 D1 attributes: a NEVER_RESOLVES mapping is out of the fit (NATIVE) and listed with both file:lines",
            (gone["verdict"], [(n["mapping"], n["attribute"], n["describer"].startswith(V12_DESCRIBER_FILE))
                               for n in gone["neverResolves"]]), (cj.NATIVE, [("map.cpp:99", "b", True)]))
    partial = v12_mapping("EARLY/1", projections=[("f", "first")], source="map.cpp:50")
    r = cj.attribute_resolution(partial, describers)
    c.check("v12 D1 attributes: a name stated on some paths only and not consumed is UNDECIDABLE naming the line",
            (r["state"], "late is stated only on some paths" in r["blocking"], V12_DESCRIBER_FILE in r["blocking"]),
            ("UNDECIDABLE", True, True))
    c.check("v12 D1 attributes: a mapping's own unread constraint is UNDECIDABLE, naming why",
            cj.attribute_resolution(v12_mapping("EARLY/1", projections=[("f", "first"), ("l", "late")],
                                                constraints={"unread": "built from a loop"}), describers)["blocking"],
            "the mapping's own constraints or projections are not all read: built from a loop")
    c.check("v12 D1 attributes: a helper handed the region blocks the decision with its line",
            "describeMore" in cj.attribute_resolution(v12_mapping("HANDED/1", projections=[("h", "h")]),
                                                      describers)["blocking"], True)
    c.check("v12 D1 attributes: the call's own facts (compute_type, input_shape_N, the forwarded value-read facts) need no "
            "consumer; an unknown region key is UNDECIDABLE",
            (cj.attribute_resolution(v12_mapping("AUTO/1"), describers)["state"],
             cj.attribute_resolution(v12_mapping("NOPE/1"), describers)["state"]), ("RESOLVES", "UNDECIDABLE"))
    undecidable = v12_mapping("EARLY/1", projections=[("f", "first")], source="map.cpp:50")
    undecidable["attributeResolution"] = cj.attribute_resolution(undecidable, describers)
    verdict, conds, _why = cj.mapping_fit_detail(undecidable, None, None)
    c.check("v12 D1 attributes: an UNDECIDABLE mapping fits under the named condition ATTRIBUTE_NAMES:<describer file:line>",
            (verdict, len(conds), conds[0].startswith("ATTRIBUTE_NAMES:" + V12_DESCRIBER_FILE + ":")), ("FIT", 1, True))

    # --- capabilities: per declared device profile, or DEVICE_CAPABILITY:<names> with no profile
    capable = v12_mapping("X/1", capabilities={"mask": 3, "names": ["INT8", "MATRIX_UNIT"], "markerBits": [], "unread": None,
                                               "conditions": []})
    declared = declared_of("L", [])
    both = fprofile("p_both", caps=("INT8", "MATRIX_UNIT"))
    some = fprofile("p_some", caps=("INT8",))
    runtime = fprofile("p_rt", caps=("MATRIX_UNIT",), runtime_caps={"INT8": "has()"})
    cap = lambda profiles: fit(capable, None, b="v", ctx={"profiles": {"v": profiles}, "declared": declared})
    c.check("v12 D1 capabilities: a backend with no declared profile: DEVICE_CAPABILITY:<names>",
            fit(capable, None, b="v", ctx={"profiles": {}, "declared": declared}),
            ("FIT", ["DEVICE_CAPABILITY:INT8,MATRIX_UNIT"]))
    c.check("v12 D1 capabilities: per declared profile, the best profile decides (one profile has every capability: FIT "
            "unconditionally; none has: NO; a runtime-valued one: DEVICE_CAPABILITY)",
            (cap([some, both]), cap([some])[0], cap([some, runtime])),
            (("FIT", []), "NO", ("FIT", ["DEVICE_CAPABILITY:INT8,MATRIX_UNIT"])))

    # --- contracts: (a, b, accumulator, result) must match one offered tuple
    def tup(a, b, acc, res, quant="NONE"):
        return {"left": a, "right": b, "accumulator": acc, "result": res, "leftQuant": quant, "rightQuant": quant}
    contract = v12_mapping("CONTRACT/1", contracts=[tup("FLOAT32", "FLOAT32", "FLOAT32", "FLOAT32"),
                                                     tup("HALF", "HALF", "FLOAT32", "HALF")])
    ct = lambda m, dtype, compute, storage: cj.mapping_fit_detail(m, compute, storage, dtype)[:2]
    c.check("v12 D1 contracts: a CONTRACT row fits only when its (a, b, accumulator, result) match one tuple",
            (ct(contract, "F32", "FLOAT32", "FLOAT32"), ct(contract, "F16", "FLOAT32", "HALF")[0],
             ct(contract, "F16", "FLOAT32", "FLOAT32")[0], ct(contract, "F32", "DOUBLE", "FLOAT32")[0],
             ct(contract, "F64", "DOUBLE", "DOUBLE")[0], ct(contract, "F32", None, None)),
            (("FIT", []), "FIT", "NO", "NO", "NO", ("FIT", ["COMPUTE_TYPE"])))
    c.check("v12 D1 contracts: no tuple offered is NO; only quantized tuples a named condition; a mapping read before v12 "
            "(no `contracts` field) is not judged",
            (ct(v12_mapping("CONTRACT/1", contracts=[]), "F32", "FLOAT32", "FLOAT32")[0],
             ct(v12_mapping("CONTRACT/1", contracts=[tup("INT8", "INT8", "INT32", "INT32", quant="BLOCK")]), "F32",
                "FLOAT32", "FLOAT32"),
             ct(v12_mapping("CONTRACT/1"), "F32", "FLOAT32", "FLOAT32")),
            ("NO", ("FIT", ["TYPE_CONDITION:quantized contract tuple"]), ("FIT", [])))

    # --- operands / results / variadic* are not read
    c.check("v12 D1: operands / results / variadicOperands / variadicResults are not read (they bind positions, not a fact "
            "of a dtype)",
            fit(v12_mapping("X/1", operands=[{"index": 0}], results=[], variadicOperands=True, variadicResults=True), None),
            ("FIT", []))


V12_TEMPLATES_H = ("libnd4j/include/graph/kernelspec/KernelTemplates.h", """
namespace sd {
namespace kernelspec {
using DeviceCapabilityMask = uint32_t;
enum class DeviceCapability { FP16 = 0, INT8 = 1, MATRIX_UNIT = 2 };
enum class ProgramRoute { TRANSLATE = 0, DELEGATE = 1 };
struct ProgramAttribute {
  enum class Kind { INTEGERS = 0, REALS, TEXT };
  std::string name;
  Kind kind = Kind::INTEGERS;
  std::vector<LongType> integers;
  std::vector<double> reals;
  std::string text;
};
struct ProgramAttributeMap {
  std::string target;
  std::string source;
  ProgramAttribute literal;
};
struct ProgramApiMapping {
  std::string semantic;
  ProgramRoute route = ProgramRoute::TRANSLATE;
  std::string api;
  std::string entry;
  int revision = 0;
  std::vector<int> operands;
  std::vector<int> results;
  std::vector<ProgramAttributeMap> attributes;
  std::vector<ProgramAttribute> constraints;
  DeviceCapabilityMask capabilities = 0;
  std::vector<DataType> computeTypes;
  std::vector<DataType> storageTypes;
  bool variadicOperands = false;
};
}  // namespace kernelspec
}  // namespace sd
""")

V12_PROVIDER = """
  ProgramApiMapping rule;
  rule.semantic = "RESAMPLE/1";
  rule.route = ProgramRoute::DELEGATE;
  rule.api = "fx.resample";
  rule.entry = "fx_nearest";
  rule.constraints = {ProgramAttribute{"nearest_index_rule", ProgramAttribute::Kind::TEXT, {}, {}, "half_pixel_floor/1"},
                      ProgramAttribute{"storage_type", ProgramAttribute::Kind::INTEGERS, {5}, {}, ""}};
  rule.attributes = {ProgramAttributeMap{"size_t", "size", {}}};
  rule.capabilities = (1u << static_cast<int>(DeviceCapability::INT8)) | (1u << static_cast<int>(DeviceCapability::FP16));
  ops.push_back(delegate(rule, fxPrimitive()));
  for (int i = 0; i < 2; ++i) {
    ProgramApiMapping each;
    each.semantic = "RESAMPLE/1";
    each.route = ProgramRoute::DELEGATE;
    each.api = "fx.resample";
    each.entry = "fx_each";
    std::string name = "input_storage_" + std::to_string(i);
    each.constraints = {ProgramAttribute{name, ProgramAttribute::Kind::INTEGERS, {i}, {}, ""}};
    ops.push_back(delegate(each, fxPrimitive()));
  }
"""


def case_v12_delegation_reader(c):
    """v12 D1 (the reader): the delegation inventory reads every coverage-relevant ProgramApiMapping field -- constraints
    (name, kind, values; a name built at run time is reported as opaque), attributes (target / source), capabilities
    (the mask and the DeviceCapability names), contracts -- with nothing left unread, and the DataType ordinals
    (`dataTypes`) the join decides a compute_type / storage_type constraint against.  (The pre-v12 cases of
    coverage_delegation_fixture.py pin the type fields only; coverage_delegation.py `selftest` cuts each mapping to the keys
    its expectation states, so these cases pin the rest.)"""
    import coverage_delegation as cd
    import coverage_delegation_fixture as dfx
    fx_ops = dfx.FX_OPS
    got = cd.read_inventory(dfx.files(V12_TEMPLATES_H, (fx_ops, dfx.provider(V12_PROVIDER)))).result()
    c.check("v12 D1 reader: nothing the reader met is left unresolved", got["unresolved"], [])
    mappings = got["backends"]["fx"]["mappings"]
    c.check("v12 D1 reader: the constraint's name, kind and values (a TEXT is its one string, INTEGERS its ordinals)",
            [(k["name"], k["kind"], k["values"]) for k in mappings[0]["constraints"]],
            [("nearest_index_rule", "TEXT", ["half_pixel_floor/1"]), ("storage_type", "INTEGERS", [5])])
    c.check("v12 D1 reader: an attribute projection's target and source",
            [(a["target"], a["source"]) for a in mappings[0]["attributes"]], [("size_t", "size")])
    c.check("v12 D1 reader: the capability mask and the DeviceCapability names it sets",
            (mappings[0]["capabilities"]["mask"], mappings[0]["capabilities"]["names"]), (3, ["FP16", "INT8"]))
    c.check("v12 D1 reader: a constraint name built at run time through std::to_string is read per iteration",
            [[k["name"] for k in m["constraints"]] for m in mappings[1:]],
            [["input_storage_0"], ["input_storage_1"]])
    c.check("v12 D1 reader: the DataType ordinals are carried for the join's compute_type / storage_type decision",
            (got["dataTypes"]["FLOAT32"], got["dataTypes"]["HALF"]), (5, 3))
    c.check("v12 D1 reader: operands / results (and variadic*) bind positions, not a fact of a dtype: the record carries "
            "neither",
            [k for k in ("operands", "results", "variadicOperands", "variadicResults") if k in mappings[0]], [])


def case_v12_eager_declines(c):
    """v12 D1 crosscheck: a census mapping-miss decline of an eager vendor against the join's per-dtype verdict, deciding
    against the mapping's constraint when the census names the region's value."""
    rule = {"name": "nearest_index_rule", "kind": "TEXT", "values": ["half_pixel_floor/1"]}
    delegation_ = {"backends": {"onednn": {"family": "eager", "engine": "onednn", "mappings": [
        {"api": "onednn.resample", "entry": "resampling_nearest", "constraints": [
            rule, {"name": "run_time", "kind": "TEXT", "values": None, "opaque": "a run-time text"}]}]}}}
    miss = 'API mapping semantic constraint does not match: mapping onednn.resample/resampling_nearest requires '
    cells = {
        "r_agree": (miss + 'nearest_index_rule = "half_pixel_floor/1"; the region states "op_rule/1"', "CONDITIONAL", []),
        "r_delegated": (miss + 'nearest_index_rule = "half_pixel_floor/1"; the region states "op_rule/1"', "DELEGATED", []),
        "r_misread": (miss + 'nearest_index_rule = "other"; the region states "op_rule/1"', "CONDITIONAL", []),
        "r_same": (miss + 'nearest_index_rule = "half_pixel_floor/1"; the region states "half_pixel_floor/1"',
                   "CONDITIONAL", []),
        "r_opaque": (miss + 'run_time = "x"; the region states "y"', "CONDITIONAL", []),
        "r_native": (miss + 'nearest_index_rule = "half_pixel_floor/1"; the region states "op_rule/1"', "NATIVE", []),
        "r_other": ("API mapping omits semantic attribute q", "CONDITIONAL", ["ATTRIBUTE_NAMES:fx.cpp:3"]),
        "r_unconstrained": ("mapping onednn.resample/resampling_nearest constrains attribute 'q', which this RESAMPLE/1 "
                            "region does not project", "CONDITIONAL", ["CONSTRAINT:q=1"])}
    lines = ["COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE oneDNN 12 %s F32 %s" % (row, reason)
             for row, (reason, _v, _c) in sorted(cells.items())]
    lines.append("COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE oneDNN 12 r_noprogram F32 " + cells["r_agree"][0])
    census = cj.parse_census(lines)
    rows = dict((row, {"backends": {"onednn": {"delegationRecord": {"verdict": v, "conditions": conds,
                                                                      "dtypeVerdicts": {"F32": v}}}}})
                for row, (_r, v, conds) in cells.items())
    report = {"defects": []}
    cj._crosscheck_eager_declines(report, rows, census, delegation_)
    per = {}
    for d in report["defects"]:
        per[d["row"]] = d["detail"]
    got = report["eagerDeclines"]["onednn"]
    c.check("v12 D1 crosscheck: every census eager decline is one cell with one class",
            (got["cells"], got["classes"]),
            (9, {"AGREE": 2, "DEFECT": 3, "NAMED_CONDITION:CONSTRAINT": 2, "NAMED_CONDITION:ATTRIBUTE_NAMES": 1,
                 "NO_PROGRAM": 1}))
    c.check("v12 D1 crosscheck: the census names the region's value, so the join decides against the constraint: the "
            "mapping requires v, the region states w != v, AGREE; the join DELEGATING it, a reader value other than the "
            "census's, or the same value on both sides are DEFECTs",
            sorted(per), ["r_delegated", "r_misread", "r_same"])
    c.check("v12 D1 crosscheck: the reader's value is the one the census prints (a misread names both)",
            ('the reader holds nearest_index_rule = "half_pixel_floor/1"' in per["r_misread"],
             'requires "other"' in per["r_misread"], "delegates" in per["r_delegated"]), (True, True, True))
    text = cj.render_crosscheck(dict(report, chip="cpu", lanes={}, rowsWithoutFacts={}, enginesNotJoined=[],
                                     delegation={}, defectCount=len(report["defects"])))
    c.check("v12 D1 crosscheck: the render names the eager decline classes",
            "eager mapping-miss declines onednn (oneDNN): 9 cells" in text, True)


# ---------------------------------------------------------------------------
# v13 (T1): the device-fact functions (kernelspec/DeviceClassFacts.cpp).  A registered builder and the canonical sample of the
# same device class apply ONE definition per class, and the profile reader executes it: a call that writes fields of the
# profile it is handed, the `HostCpuLane` switch on an enum argument, struct arguments (a brace-initialisation, a named
# constexpr), run-time-valued arguments (a probe, a device name), a function nested in a function, and a list assigned from
# a function that returns a static vector.  The trees below hold the source of the real files statement for statement
# (DeviceClassFacts.cpp whole; each builder, sample helper, canonicalProfiles branch and element list as the tree has it);
# only the builders' longer prose comments are left out, so the form the reader meets is the form the tree has.
# ---------------------------------------------------------------------------
V13_HEADER = '''enum class DeviceCapability : uint8_t {
  FP16 = 0,    // half-precision arithmetic
  BF16,        // bfloat16 arithmetic
  FP8,         // fp8 (e4m3 / e5m2) arithmetic or storage conversion
  FP64,        // double-precision arithmetic
  INT64,       // 64-bit integer arithmetic
  INT8,        // 8-bit integer arithmetic
  STORAGE16,   // 16-bit storage loads / stores
  SUBGROUP,    // subgroup (warp / wave) collectives
  ATOMICS,     // device atomics on the statement's type
  MATRIX_UNIT,  // a matrix unit (tensor core / XMX / MMA) for the statement's operand types
  STORAGE8,     // 8-bit storage loads / stores (Vulkan storageBuffer8BitAccess)
  INT8_DOT      // packed 8-bit integer dot product into an int32 accumulator
};
enum class QuantFormat : uint8_t {
  NONE = 0,
  GGML_Q4_0,
  GGML_Q4_1,
  GGML_Q4_K
};
struct FloatEnvironment {
  bool arithmeticPreservesSubnormals = true;          // arithmetic / transcendental operands and results
  bool comparisonsPreserveSubnormals = true;          // CMP_*, TRUTH, MIN / MAX, SELECT predicates
  bool conversionsPreserveSubnormals = true;          // FLOAT32 <-> DOUBLE / FP8 conversions
  bool halfConversionsPreserveSubnormals = true;      // HALF <-> FLOAT32 conversions
  bool bfloat16ConversionsPreserveSubnormals = true;  // BFLOAT16 <-> FLOAT32 conversions
  bool preservesSignedZero = true;                    // -0.0 kept through arithmetic and conversion
  bool preservesInfNan = true;                        // infinities / NaNs kept through arithmetic

  // The conversion-leg fact for float format `type` (FLOAT32 has no leg).
  bool conversionLegPreserves(DataType type) const {
    if (type == DataType::FLOAT32) return true;
    if (type == DataType::HALF) return halfConversionsPreserveSubnormals;
    if (type == DataType::BFLOAT16) return bfloat16ConversionsPreserveSubnormals;
    return conversionsPreserveSubnormals;
  }

  // True when every fact is native's.
  bool native() const {
    return arithmeticPreservesSubnormals && comparisonsPreserveSubnormals && conversionsPreserveSubnormals &&
           halfConversionsPreserveSubnormals && bfloat16ConversionsPreserveSubnormals && preservesSignedZero &&
           preservesInfNan;
  }
};
struct DeviceApi {
  std::string name;
  int revision = 0;
};
struct DeviceProfile {
  std::string engine;           // the kEngineXxx lane this device runs
  std::string deviceId;         // "cuda:sm_89", "vulkan:<vendor>:<device>:<driver>", "nnapi:google-edgetpu"
  std::string acceleratorName;  // human-readable device / driver name
  int ordinal = -1;
  // Storage / compute types the device holds; empty means every type.
  std::vector<DataType> storageTypes;
  std::vector<DataType> computeTypes;
  bool fp16 = true;
  bool bf16 = true;
  bool fp8 = false;
  bool fp64 = true;
  bool int64 = true;
  bool int8 = true;
  bool storage16 = true;
  bool storage8 = false;
  bool int8Dot = false;
  bool subgroups = true;
  bool atomics = true;
  bool hostMemory = false;
  FloatEnvironment floatEnvironment;  // subnormal / signed-zero handling (FloatEnvironment)
  int subgroupSize = 0;          // 0: unknown / not applicable
  int maxWorkgroupSize = 0;      // 0: unknown / not applicable
  LongType maxGroupCountX = 0;
  LongType sharedMemoryBytes = 0;  // 0: unknown / not applicable
  LongType fusedWorkingSetBytes = 0;
  LongType registerFileBytes = 0;
  LongType maxScanTileWidth = 0;
  int maxFusedOps = 0;
  LongType positionsPerProgram = 0;
  std::vector<DataType> matrixUnitTypes;   // operand types a matrix unit takes
  std::vector<DataType> atomicTypes;       // types with device atomics; empty means every type
  std::vector<QuantFormat> quantizedFormats;
  bool readsQuantFormat(QuantFormat format) const;
  std::vector<DeviceApi> apis;
  bool hasApi(const std::string& name, int revision) const;
  bool unrestricted() const;
};
bool registerDeviceProfile(const std::string& engine, const DeviceProfile& profile);
'''
V13_PROFILE_CPP = '''namespace {

bool containsType(const std::vector<DataType>& types, DataType type) {
  return std::find(types.begin(), types.end(), type) != types.end();
}

void appendTypes(std::ostringstream& key, const char* label, const std::vector<DataType>& types) {
  key << label << "=[";
  for (size_t i = 0; i < types.size(); ++i) key << (i > 0 ? "," : "") << static_cast<int>(types[i]);
  key << "];";
}

}  // namespace

bool DeviceProfile::has(DeviceCapability capability) const {
  switch (capability) {
    case DeviceCapability::FP16: return fp16;
    case DeviceCapability::BF16: return bf16;
    case DeviceCapability::FP8: return fp8;
    case DeviceCapability::FP64: return fp64;
    case DeviceCapability::INT64: return int64;
    case DeviceCapability::INT8: return int8;
    case DeviceCapability::STORAGE16: return storage16;
    case DeviceCapability::SUBGROUP: return subgroups;
    case DeviceCapability::ATOMICS: return atomics;
    case DeviceCapability::MATRIX_UNIT: return unrestricted() || !matrixUnitTypes.empty();
    // Fail closed for a named profile; an unnamed one withholds nothing.
    case DeviceCapability::STORAGE8: return unrestricted() || storage8;
    case DeviceCapability::INT8_DOT: return unrestricted() || int8Dot;
  }
  return false;
}

std::string DeviceProfile::profileKey() const {
  // kCapabilityAbi's serialized capability contract (DeviceProfile.h): the
  // members below, in its order. Exporter and runtime read only this text.
  std::ostringstream key;
  key << kCapabilityAbi << ";engine=" << engine << ";device=" << deviceId << ";accel=" << acceleratorName << ";";
  appendTypes(key, "storage", storageTypes);
  appendTypes(key, "compute", computeTypes);
  key << "caps=" << fp16 << bf16 << fp8 << fp64 << int64 << int8 << storage16 << storage8 << int8Dot << subgroups << atomics << hostMemory << ";";
  key << "float=" << floatEnvironment.arithmeticPreservesSubnormals << floatEnvironment.comparisonsPreserveSubnormals
      << floatEnvironment.conversionsPreserveSubnormals << floatEnvironment.halfConversionsPreserveSubnormals
      << floatEnvironment.bfloat16ConversionsPreserveSubnormals << floatEnvironment.preservesSignedZero
      << floatEnvironment.preservesInfNan << ";";
  key << "subgroup=" << subgroupSize << ";workgroup=" << maxWorkgroupSize << ";shared=" << sharedMemoryBytes
      << ";workingSet=" << fusedWorkingSetBytes << ";registers=" << registerFileBytes << ";";
  // Only a profile that sets it (the host CPU Triton target) carries it, so
  // every other device's key is unchanged.
  if (positionsPerProgram > 0) key << "positions=" << positionsPerProgram << ";";
  appendTypes(key, "matrix", matrixUnitTypes);
  appendTypes(key, "atomic", atomicTypes);
  key << "quant=[";
  for (size_t i = 0; i < quantizedFormats.size(); ++i)
    key << (i > 0 ? "," : "") << quantFormatName(quantizedFormats[i]);
  key << "];apis=[";
  for (const auto& api : apis) key << api.name.size() << ':' << api.name << ':' << api.revision << ';';
  key << ']';
  return key.str();
}

namespace {

// A host CPU: every type, no subgroups or shared memory; `matrixTypes` are
// the types its vector / matrix extension multiplies natively.
DeviceProfile hostSample(const char* id, const char* name, std::vector<DataType> matrixTypes, bool bf16) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  p.bf16 = bf16;
  p.subgroups = false;
  // Byte loads / stores always; no host lane emits a packed int8 dot
  // (VNNI / SDOT) today.
  p.storage8 = true;
  p.int8Dot = false;
  p.matrixUnitTypes = std::move(matrixTypes);
  return p;
}

// A host CPU as `lane` runs on it: the one fact function the registered device applies
// (DeviceClassFacts.h), with the sample's constants for the two ISA facts a registered device
// probes (`isa`).
DeviceProfile hostCpuSample(const char* id, const char* name, HostCpuLane lane, const HostCpuIsa& isa) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  applyHostCpuDeviceFacts(p, lane, isa);
  return p;
}

// An ARM Compute Library device: the one fact function the registered device applies, with the
// sample's constants for the three ISA facts the linked runtime reports (HALF arithmetic and the
// int8 kernels on every sample, BFLOAT16 as `bf16`).
DeviceProfile aclNeonSample(const char* id, const char* name, bool bf16) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  applyAclNeonDeviceFacts(p, AclNeonIsa{true, bf16, true});
  return p;
}

std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  if (engine == kEngineNnapi) {
    // Both samples apply the one fact function the registered device applies
    // (applyNnapiDeviceFacts, DeviceClassFacts.h); the Edge TPU is the device the Q4_K
    // CONV_2D path targets.
    DeviceProfile edgeTpu;
    edgeTpu.deviceId = "nnapi:google-edgetpu";
    edgeTpu.acceleratorName = "Google Edge TPU";
    applyNnapiDeviceFacts(edgeTpu, true);
    DeviceProfile gpu;
    gpu.deviceId = "nnapi:gpu";
    gpu.acceleratorName = "NNAPI GPU";
    applyNnapiDeviceFacts(gpu, false);
    // Neither sample states an NNAPI feature level, so neither lists
    // "android.nnapi": the registered device lists it only from the level its
    // device enumerates (nnapiDeviceApis, VendorDeviceApis.h), and a sample
    // does not invent that level.
    profiles = {edgeTpu, gpu};
  } else if (engine == kEngineCpuMlir) {
    // The registered host device applies the same fact function (CpuIRBuilder::hostDeviceProfile);
    // the lane has no matrix unit, whatever the ISA's vector extension multiplies.
    const HostCpuLane lane = HostCpuLane::CPU_MLIR;
    profiles = {hostCpuSample("cpu:x86-64-avx2", "x86-64 AVX2", lane, HostCpuIsa{true, false}),
                hostCpuSample("cpu:x86-64-avx512", "x86-64 AVX-512", lane, HostCpuIsa{true, true}),
                hostCpuSample("cpu:aarch64-neon", "AArch64 NEON", lane, HostCpuIsa{true, false}),
                hostCpuSample("cpu:aarch64-sve", "AArch64 SVE", lane, HostCpuIsa{true, true})};
  } else if (engine == kEngineAcl) {
    DeviceProfile neon = aclNeonSample("acl:neon", "Arm Compute Library NEON", false);
    DeviceProfile neonSve2 = aclNeonSample("acl:neon-sve2", "Arm Compute Library NEON+SVE2", true);
    // The registered ACL device lists its APIs from the runtime it links
    // (buildAclDeviceProfile, AclGraphBackend.cpp); the samples list what that
    // function answers for the release the lane targets, so a mapped call
    // resolves on a sample exactly where it does on a v25.04 device.
    neon.apis = aclDeviceApis(kAclTargetRuntime.major, kAclTargetRuntime.minor);
    neonSve2.apis = aclDeviceApis(kAclTargetRuntime.major, kAclTargetRuntime.minor);
    profiles = {neon, neonSve2};
  } else if (engine == kEngineOneDnnGraph) {
    // The registered device (buildOneDnnGraphDeviceProfile, OneDnnGraphBackend.cpp) applies the
    // same fact function, which also carries its storage / compute type sets: the SDK-free
    // oneDnnGraphStorageTypes() (OneDnnElements.h), so this canonicalProfiles() runs without
    // libnd4j's oneDNN backend compiled in.

    // The sample host: AVX512_CORE_BF16 without AMX_FP16, so oneDnnIsaComputes admits BFLOAT16, not HALF.
    constexpr HostCpuIsa kOneDnnSampleIsa = {/*fp16=*/false, /*bf16=*/true};
    DeviceProfile cpu =
        hostCpuSample("onednn:x86-cpu", "oneDNN Graph x86 CPU", HostCpuLane::ONEDNN_GRAPH, kOneDnnSampleIsa);
    // The registered device lists the same APIs (oneDnnGraphDeviceApis,
    // VendorDeviceApis.h), so a mapped call resolves on this sample where it
    // resolves on that device.
    cpu.apis = oneDnnGraphDeviceApis();
    profiles = {cpu};
  } else if (engine == kEngineOpenVino) {
    // The CPU sample applies the fact function the registered CPU device applies
    // (buildOpenVinoCpuDeviceProfile, OpenVinoGraphBackend.cpp), claiming HALF and BFLOAT16
    // arithmetic where that device probes the machine for each.
    DeviceProfile cpu =
        hostCpuSample("openvino:CPU", "OpenVINO CPU", HostCpuLane::OPENVINO, HostCpuIsa{true, true});
    DeviceProfile gpu = hostSample("openvino:GPU", "OpenVINO GPU", {DataType::HALF, DataType::FLOAT32}, false);
    gpu.fp64 = false;
    DeviceProfile npu = hostSample("openvino:NPU", "OpenVINO NPU", {DataType::HALF, DataType::INT8}, false);
    npu.fp64 = false;
    npu.int64 = false;
    npu.computeTypes = {DataType::HALF, DataType::FLOAT32, DataType::INT8, DataType::INT32};
    // The registered device enumerates the linked SDK's opsets at run time
    // (openVinoAvailableApis); these samples are built where no OpenVINO is
    // linked and list the opsets of the pinned release (openVinoPinnedDeviceApis,
    // VendorDeviceApis.h). The list is the SDK's, not the device's, so every
    // sample carries it.
    cpu.apis = openVinoPinnedDeviceApis();
    gpu.apis = openVinoPinnedDeviceApis();
    npu.apis = openVinoPinnedDeviceApis();
    profiles = {cpu, gpu, npu};
  } else if (engine == kEngineMlx) {
    // Each sample applies the fact function the registered MLX device of its backend applies
    // (applyMlxDeviceFacts, DeviceClassFacts.h; buildMlxDeviceProfile, MlxGraphBackend.cpp): the
    // Metal path's facts, including its float environment, and the CPU backend's.
    DeviceProfile apple;
    apple.deviceId = "mlx:apple-m";
    apple.acceleratorName = "Apple M-series (MLX)";
    applyMlxDeviceFacts(apple, MlxBackendKind::METAL);
    DeviceProfile cpu;
    cpu.deviceId = "mlx:cpu";
    cpu.acceleratorName = "MLX (CPU backend)";
    applyMlxDeviceFacts(cpu, MlxBackendKind::CPU);
    // The registered MLX device lists the same API (mlxDeviceApis, VendorDeviceApis.h).
    apple.apis = mlxDeviceApis();
    cpu.apis = mlxDeviceApis();
    profiles = {apple, cpu};
  }
  return profiles;
}

}  // namespace
'''
V13_FACTS_H = '''enum class HostCpuLane : uint8_t { CPU_MLIR, TRITON_CPU, ONEDNN_GRAPH, OPENVINO, MLX };

struct HostCpuIsa {
  bool fp16;
  bool bf16;
};

constexpr HostCpuIsa kHostCpuLibraryIsa = {true, true};

void applyHostCpuDeviceFacts(DeviceProfile& profile, HostCpuLane lane, const HostCpuIsa& isa);

// The ISA facts the ARM Compute Library runtime reports for the CPU it runs on.
struct AclNeonIsa {
  bool fp16;   // HelperCapability::FLOAT16_COMPUTE
  bool bf16;   // HelperCapability::BFLOAT16_COMPUTE
  bool int8;   // HelperCapability::INT8_COMPUTE
};

void applyAclNeonDeviceFacts(DeviceProfile& profile, const AclNeonIsa& isa);

void applyNnapiDeviceFacts(DeviceProfile& profile, bool edgeTpu);

// The backend a registered MLX device runs on.
enum class MlxBackendKind : uint8_t { CPU, METAL, CUDA };

void applyMlxDeviceFacts(DeviceProfile& profile, MlxBackendKind kind);
'''
V13_FACTS_CPP = '''namespace sd {
namespace kernelspec {

void applyHostCpuDeviceFacts(DeviceProfile& profile, HostCpuLane lane, const HostCpuIsa& isa) {
  profile.hostMemory = true;
  profile.fp16 = isa.fp16;
  profile.bf16 = isa.bf16;
  profile.fp8 = false;
  profile.fp64 = true;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.matrixUnitTypes.clear();
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  switch (lane) {
    case HostCpuLane::CPU_MLIR:
      break;
    case HostCpuLane::TRITON_CPU:
      profile.matrixUnitTypes = {DataType::FLOAT32, DataType::DOUBLE};
      break;
    case HostCpuLane::ONEDNN_GRAPH:
      profile.storageTypes = oneDnnGraphStorageTypes();
      profile.computeTypes = {DataType::FLOAT32};
      // The operand types the lane's CONTRACT covers (OneDnnGraphKernelExprLane.cpp: FLOAT32, then
      // oneDnnIsaHalfTypes' BFLOAT16 and HALF where the ISA computes them), in that order.
      profile.matrixUnitTypes = {DataType::FLOAT32};
      if (isa.bf16) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
      if (isa.fp16) profile.matrixUnitTypes.push_back(DataType::HALF);
      break;
    case HostCpuLane::OPENVINO:
      profile.matrixUnitTypes = {DataType::FLOAT32};
      break;
    case HostCpuLane::MLX:
      profile.matrixUnitTypes = {DataType::FLOAT32};
      break;
  }
}

void applyAclNeonDeviceFacts(DeviceProfile& profile, const AclNeonIsa& isa) {
  profile.hostMemory = true;
  profile.storageTypes = aclStorageTypes();
  profile.computeTypes = {DataType::FLOAT32, DataType::INT32, DataType::BOOL};
  profile.fp16 = isa.fp16;
  profile.bf16 = isa.bf16;
  profile.fp8 = false;
  profile.fp64 = false;
  profile.int64 = false;
  profile.int8 = isa.int8;
  profile.storage16 = isa.fp16;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  // The operand types the lane's CONTRACT takes onto NEGEMM (AclKernelExprLane.cpp's aclTensorTable):
  // FLOAT32 directly, HALF and BFLOAT16 widened to it and narrowed back.
  profile.matrixUnitTypes = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
}

void applyNnapiDeviceFacts(DeviceProfile& profile, bool edgeTpu) {
  profile.hostMemory = false;
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.fp16 = true;
  profile.bf16 = false;
  profile.fp8 = false;
  profile.fp64 = false;
  profile.int64 = false;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.floatEnvironment = FloatEnvironment();
  profile.matrixUnitTypes = {DataType::FLOAT32};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  if (edgeTpu) profile.quantizedFormats.push_back(QuantFormat::GGML_Q4_K);
}

void applyMlxDeviceFacts(DeviceProfile& profile, MlxBackendKind kind) {
  if (kind == MlxBackendKind::CPU) {
    applyHostCpuDeviceFacts(profile, HostCpuLane::MLX, kHostCpuLibraryIsa);
    return;
  }
  profile.hostMemory = false;
  profile.storageTypes.clear();
  profile.computeTypes.clear();
  profile.fp16 = true;
  profile.bf16 = true;
  profile.fp8 = false;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = true;
  profile.subgroupSize = 32;
  profile.atomics = true;
  profile.matrixUnitTypes = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32};
  profile.atomicTypes.clear();
  profile.quantizedFormats.clear();
  profile.floatEnvironment = FloatEnvironment();
  if (kind == MlxBackendKind::METAL) {
    // Metal has no f64. Its matrix-unit types are simdgroup_matrix's operand
    // types: tokenContract's CONTRACT EMIT (MlxKernelExprLane.cpp's
    // mlxTensorTable, which also covers CONTRACT to FLOAT32-accumulation only).
    profile.fp64 = false;
    // Metal's float comparisons and cast-to-bool read a subnormal float32 /
    // bfloat16 operand as zero (ml-explore/mlx#4205). The central walk decides every
    // float CMP_* / TRUTH on bit patterns for this device (KernelExprEmitter.h's
    // emitPredicateOnBits over MlxExprLane::exprConversionLane) and expands
    // MIN / MAX into SELECT over those comparisons; a native MAX / MIN /
    // ARGMAX / ARGMIN reduction over floats declines here (TensorLaneTable's
    // comparison-flush rule).
    profile.floatEnvironment.comparisonsPreserveSubnormals = false;
    // Metal's ALU also flushes a subnormal float32 arithmetic/transcendental
    // RESULT to a zero of the same sign (same ml-explore/mlx#4205 hardware
    // behavior as the comparison leg above; this is NOT the same fact and must
    // not be inferred from comparisonsPreserveSubnormals -- the SDK can flush
    // one leg without the other). EXP(x) for very negative x (e.g. sdExp's own
    // -88 clamp bound, KernelExpr.cpp) rounds to a FLOAT32 result below 2^-126
    // and is flushed here to exactly 0 rather than kept as the true subnormal
    // native preserves. Declared false (rather than left at the true default)
    // so central admission's declared-numeric-property bound (DeviceProfile.h's
    // FloatEnvironment doc, floatEnvironmentNumericProperties) applies: every
    // row whose FLOAT32 compute runs an arithmetic/transcendental op on this
    // device is reported, next to its proof line, as admitted only within
    // "operands and result inside the smallest FLOAT32 normal of native's" --
    // not silently treated as bit-exact with native. This does NOT by itself
    // resolve the specific 0 * infinity = NaN divergence that the
    // flushed-to-zero EXP-derived factor in softplus_bp / selu_bp /
    // LogSigmoidDerivative's backward row can reach when the OTHER multiplicand
    // (the upstream gradient) is itself infinite: that is a special-value
    // (NaN-vs-finite/infinite) mismatch, never covered by a magnitude bound, and
    // remains a separately-tracked gap in those three rows' composition (see
    // KernelPrimitiveValueTest's MLX inf-gradient cases for softplus_bp /
    // selu_bp / log_sigmoid_bp) -- declaring this fact here only stops every
    // OTHER FLOAT32 arithmetic/transcendental row on this device from being
    // wrongly held to raw-bit-exact comparison against native.
    profile.floatEnvironment.arithmeticPreservesSubnormals = false;
  } else {
    // MLX's CUDA backend runs on the same device CUDA itself does, which holds
    // f64; its matrix units are tensor cores plus cuBLAS fp32.
    profile.fp64 = true;
  }
}

}  // namespace kernelspec
}  // namespace sd
'''
V13_ACL_ELEMENTS = '''const std::vector<DataType>& aclStorageTypes() {
  using K = ElementKind;
  static const std::vector<DataType> types = {
      dataTypeOf(K::BOOL), dataTypeOf(K::F16), dataTypeOf(K::BF16), dataTypeOf(K::F32), dataTypeOf(K::F64),
      dataTypeOf(K::S8),   dataTypeOf(K::S16), dataTypeOf(K::S32),  dataTypeOf(K::S64), dataTypeOf(K::U8),
      dataTypeOf(K::U16),  dataTypeOf(K::U32), dataTypeOf(K::U64)};
  return types;
}
'''
V13_ONEDNN_ELEMENTS = '''const std::vector<DataType>& oneDnnGraphStorageTypes() {
  using K = ElementKind;
  static const std::vector<DataType> types = {
      dataTypeOf(K::BOOL), dataTypeOf(K::F8E4M3FN), dataTypeOf(K::F8E5M2), dataTypeOf(K::F16), dataTypeOf(K::BF16),
      dataTypeOf(K::F32),  dataTypeOf(K::S8),       dataTypeOf(K::S32),    dataTypeOf(K::U8)};
  return types;
}
'''
V13_ACL_BUILDER = '''namespace {
kernelspec::DeviceProfile buildAclDeviceProfile() {
  using sd::ops::platforms::HelperCapability;
  const auto info = sd::ops::platforms::armcompute::ArmComputeVersionProvider::getInfo();
  const auto has = [&](HelperCapability bit) { return (info.capabilities & bit) != HelperCapability::NONE; };

  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineAcl;
  // The host has exactly one ACL/NEON device; an unplaced slot
  // (targetDeviceId -1) resolves through findDeviceProfile to
  // AffinityManager::currentDeviceId(), which is 0 on this host, so this
  // profile's ordinal must be 0, not the DeviceProfile default of -1 (a
  // negative ordinal is a coverage-sample marker, and registerDeviceProfile
  // throws if asked to register one as a real device).
  profile.ordinal = 0;
  profile.deviceId = has(HelperCapability::SVE2) ? "acl:neon+sve2"
                     : has(HelperCapability::SVE) ? "acl:neon+sve"
                                                   : "acl:neon";
  profile.acceleratorName = "ARM Compute Library (NEON)";
  // The capability facts are the NEON device class's
  // (kernelspec::applyAclNeonDeviceFacts, DeviceClassFacts.h), which the
  // canonical ACL samples apply too, with the runtime's ISA probes:
  //  - BOOL (held as U8), INT8 and UINT8 are one byte (aclStorageTypes /
  //    aclStorageElements), so 8-bit storage holds: deviceTypeRejection requires
  //    STORAGE8 for every 8-bit storage type, BOOL included. The lane emits no
  //    int8 dot;
  //  - the typed primitive lane has no INT64 vendor arithmetic and no FP64.
  kernelspec::applyAclNeonDeviceFacts(
      profile, kernelspec::AclNeonIsa{has(HelperCapability::FLOAT16_COMPUTE), has(HelperCapability::BFLOAT16_COMPUTE),
                                      has(HelperCapability::INT8_COMPUTE)});
  profile.apis = kernelspec::aclDeviceApis(info.runtime.majorVersion, info.runtime.minorVersion);
  return profile;
}
const bool kAclDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, buildAclDeviceProfile());
}  // namespace
'''
V13_NNAPI_BUILDER = '''void NnapiGraphBackend::populateNnapiDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineNnapi;
  // NNAPI exposes exactly one selected accelerator to this process (the
  // device resolveRequiredAcceleratorDevice() picked); registerDeviceProfile
  // throws on a negative ordinal (DeviceProfile.cpp), and an unplaced slot
  // (targetDeviceId -1) resolves through findDeviceProfile to
  // AffinityManager::currentDeviceId() rather than this ordinal, so 0 both
  // satisfies the constructor contract and names this backend's one device.
  profile.ordinal = 0;
  const bool isEdgeTpu = !selectedDeviceName_.empty() &&
                         selectedDeviceName_.find("edgetpu") != std::string::npos;
  profile.deviceId = isEdgeTpu ? "nnapi:google-edgetpu" : "nnapi:gpu";
  profile.acceleratorName = selectedDeviceName_.empty() ? "nnapi" : selectedDeviceName_;
  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);
  // A versioned vendor ABI is available only when the selected device
  // enumerates that feature level; table registration alone proves nothing.
  static_assert(kernelspec::kNnapiFeatureLevel6 == ANEURALNETWORKS_FEATURE_LEVEL_6,
                "VendorDeviceApis.h's feature level 6 must equal the SDK's enumerator");
  profile.apis = kernelspec::nnapiDeviceApis(selectedDeviceFeatureLevel_);
  nnapiDeviceProfile_ = profile;
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);
}
'''
V13_ONEDNN_BUILDER = '''namespace {
kernelspec::DeviceProfile buildOneDnnGraphDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineOneDnnGraph;
  // registerDeviceProfile throws on ordinal < 0 (DeviceProfile.cpp); this is
  // the one CPU host device findDeviceProfile resolves an unplaced slot
  // (targetDeviceId -1, "auto") to via AffinityManager::currentDeviceId().
  profile.ordinal = 0;
  profile.deviceId = "cpu";
  profile.acceleratorName = "oneDNN Graph CPU engine";
  kernelspec::applyHostCpuDeviceFacts(
      profile, kernelspec::HostCpuLane::ONEDNN_GRAPH,
      kernelspec::HostCpuIsa{kernelspec::oneDnnIsaComputes(DataType::HALF),
                             kernelspec::oneDnnIsaComputes(DataType::BFLOAT16)});
  // The one SDK-free list the canonical oneDNN Graph sample reads too (VendorDeviceApis.h).
  profile.apis = kernelspec::oneDnnGraphDeviceApis();
  return profile;
}
const bool kOneDnnGraphDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineOneDnnGraph, buildOneDnnGraphDeviceProfile());
}  // namespace
'''
V13_OPENVINO_BUILDER = '''static const bool kCpuHasNativeFp16 = cpuHasNativeFp16();
static const bool kCpuHasNativeBf16 = cpuHasNativeBf16();

static kernelspec::DeviceProfile buildOpenVinoCpuDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineOpenVino;
  profile.deviceId = "openvino:cpu";
  profile.acceleratorName = "OpenVINO CPU plugin";
  profile.ordinal = 0;
  // The host class's facts for HostCpuLane::OPENVINO
  // (kernelspec::applyHostCpuDeviceFacts, DeviceClassFacts.h), which the
  // canonical OpenVINO CPU sample applies too, with this TU's ISA probes:
  //  - fp16 / bf16 are the device facts (this CPU's ISA computes the type),
  //    not whether the GLOBAL CPU plugin property defaults to it: that stays
  //    pinned to f32 for determinism.
  kernelspec::applyHostCpuDeviceFacts(profile, kernelspec::HostCpuLane::OPENVINO,
                                      kernelspec::HostCpuIsa{kCpuHasNativeFp16, kCpuHasNativeBf16});
  profile.apis = openVinoAvailableApis();
  // floatEnvironment (DeviceProfile.h) is the all-preserved default
  // (arithmetic, comparisons and conversions keep subnormals; signed zero,
  // infinities and NaNs kept), and that is this backend's configured fact,
  // not an absence of evidence.
  return profile;
}

static const bool kOpenVinoDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineOpenVino, buildOpenVinoCpuDeviceProfile());
'''
V13_MLX_BUILDER = '''static const char* mlxBackendLabel() {
  if (mx::default_device().type == mx::Device::cpu) return "CPU";
#if defined(__APPLE__)
  return "Metal";
#else
  return "CUDA";
#endif
}

namespace {

kernelspec::DeviceProfile buildMlxDeviceProfile(const mx::Device& device) {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineMlx;
  profile.ordinal = device.index;
  profile.deviceId = std::string("mlx:") + (device.type == mx::Device::cpu ? "CPU" : mlxBackendLabel()) +
                     ":" + std::to_string(device.index);
  // The device's capability facts are its backend kind's
  // (kernelspec::applyMlxDeviceFacts, DeviceClassFacts.h), the function the
  // canonical MLX samples apply too: every MLX backend holds int8 / uint8
  // arrays and the lane emits no packed int8 dot; Metal has no f64 and flushes
  // subnormals; MLX's CUDA backend runs on the same device CUDA itself does.
#if defined(__APPLE__)
  const kernelspec::MlxBackendKind acceleratorKind = kernelspec::MlxBackendKind::METAL;
  const char* acceleratorName = "Apple Silicon (Metal)";
#else
  const kernelspec::MlxBackendKind acceleratorKind = kernelspec::MlxBackendKind::CUDA;
  const char* acceleratorName = "MLX (CUDA backend)";
#endif
  const bool cpuBackend = device.type == mx::Device::cpu;
  kernelspec::applyMlxDeviceFacts(profile, cpuBackend ? kernelspec::MlxBackendKind::CPU : acceleratorKind);
  profile.acceleratorName = cpuBackend ? "MLX (CPU backend)" : acceleratorName;
  profile.apis = kernelspec::mlxDeviceApis();
  return profile;
}

const bool kMlxDeviceProfileRegistered = [] {
  bool registered = false;
  try {
    const auto type = mx::default_device().type;
    const int count = mx::device_count(type);
    for (int ordinal = 0; ordinal < count; ++ordinal) {
      const mx::Device device(type, ordinal);
      if (mx::is_available(device))
        registered |= kernelspec::registerDeviceProfile(kernelspec::kEngineMlx, buildMlxDeviceProfile(device));
    }
  } catch (const std::exception& e) {
    DSP_DIAG(BACKEND, "MLX device enumeration failed: %s", e.what());
  }
  return registered;
}();
}  // namespace
'''
V13_HOSTCPU_H = '''struct HostCpuFacts {
  std::string arch = "unknown";
  std::string cpu = "generic";
  std::string isa = "scalar";  // widest recognized vector ISA, '+'-joined
  bool fp16 = false;
  bool bf16 = false;
  std::string detectionError;  // non-empty iff detectHost() itself failed
};

HostCpuFacts detectHostCpuFacts();

void applyHostCpuFacts(const HostCpuFacts& facts, kernelspec::HostCpuLane lane, kernelspec::DeviceProfile& profile);
'''
V13_HOSTCPU_CPP = '''void applyHostCpuFacts(const HostCpuFacts& facts, kernelspec::HostCpuLane lane, kernelspec::DeviceProfile& profile) {
  // profileKey() emits the ';' separated capability ABI boundary: no member
  // value may carry a ';'. A detection failure is part of the accelerator's
  // identity, so it names itself with its own marker instead of the
  // boundary's member separator.
  profile.acceleratorName += " " + facts.cpu + " (" + facts.isa + ")";
  if (!facts.detectionError.empty()) {
    profile.acceleratorName += ", host detection failed: " + facts.detectionError;
  }
  kernelspec::applyHostCpuDeviceFacts(profile, lane, kernelspec::HostCpuIsa{facts.fp16, facts.bf16});
}
'''
V13_CPUIR = '''const kernelspec::DeviceProfile& CpuIRBuilder::hostDeviceProfile() {
  static const kernelspec::DeviceProfile profile = [] {
    kernelspec::DeviceProfile host;
    host.engine = kernelspec::kEngineCpuMlir;
    host.ordinal = 0;
    const HostCpuFacts facts = detectHostCpuFacts();
    host.deviceId = "cpu:" + facts.arch + ":" + facts.cpu + ":" + facts.isa;
    host.acceleratorName = "host CPU";
    applyHostCpuFacts(facts, kernelspec::HostCpuLane::CPU_MLIR, host);
    return host;
  }();
  return profile;
}
'''
V13_MLIR_BACKEND = '''MlirCpuGraphBackend::MlirCpuGraphBackend() {
  static std::once_flag hostProfileRegistered;
  std::call_once(hostProfileRegistered, []() {
    kernelspec::registerDeviceProfile(kernelspec::kEngineCpuMlir, CpuIRBuilder::hostDeviceProfile());
  });
}
MlirCpuGraphBackend::~MlirCpuGraphBackend() = default;
'''
V13_TRITON_CPU = '''constexpr int kTritonCpuDeviceOrdinal = 0;

kernelspec::DeviceProfile buildTritonCpuDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineTriton;
  profile.ordinal = kTritonCpuDeviceOrdinal;
  profile.maxFusedOps = kMaxRangeOps;
  profile.positionsPerProgram = kPositionsPerProgram;

  const HostCpuFacts facts = detectHostCpuFacts();
  // The pipeline's host-feature decisions (dot -> FMA, bf16 promote/decompose,
  // TritonCpuTarget::pipelineFeatures) change the compiled code, so they are
  // part of the device identity (profileKey): an artifact built under one
  // feature set is never reused on a host that would compile differently.
  profile.deviceId = "cpu:" + facts.arch + ":" + facts.cpu + ":triton-cpu:" +
                     TritonCpuTarget::pipelineFeatures().identity;
  profile.acceleratorName = "host CPU (triton-cpu JIT)";
  applyHostCpuFacts(facts, kernelspec::HostCpuLane::TRITON_CPU, profile);
  return profile;
}

TritonCpuGraphBackend::TritonCpuGraphBackend() {
  if (TritonCpuTarget::isReady()) {
    kernelspec::registerDeviceProfile(kernelspec::kEngineTriton, buildTritonCpuDeviceProfile());
  }
  selfCheckPassed_ = runSelfCheck();
}
'''
V13_TREE = {
    "libnd4j/include/graph/kernelspec/DeviceProfile.h": V13_HEADER,
    "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp": V13_PROFILE_CPP,
    "libnd4j/include/graph/kernelspec/DeviceClassFacts.h": V13_FACTS_H,
    "libnd4j/include/graph/kernelspec/impl/DeviceClassFacts.cpp": V13_FACTS_CPP,
    "libnd4j/include/graph/kernelspec/impl/AclElements.cpp": V13_ACL_ELEMENTS,
    "libnd4j/include/graph/kernelspec/impl/OneDnnElements.cpp": V13_ONEDNN_ELEMENTS,
    "libnd4j/include/graph/cpu/AclGraphBackend.cpp": V13_ACL_BUILDER,
    "libnd4j/include/graph/cpu/NnapiGraphBackend.cpp": V13_NNAPI_BUILDER,
    "libnd4j/include/graph/cpu/OneDnnGraphBackend.cpp": V13_ONEDNN_BUILDER,
    "libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp": V13_OPENVINO_BUILDER,
    "libnd4j/include/graph/cpu/MlxGraphBackend.cpp": V13_MLX_BUILDER,
    "libnd4j/include/graph/cpu/HostCpuDeviceProfile.h": V13_HOSTCPU_H,
    "libnd4j/include/graph/cpu/HostCpuDeviceProfile.cpp": V13_HOSTCPU_CPP,
    "libnd4j/include/graph/cpu/CpuIRBuilder.cpp": V13_CPUIR,
    "libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp": V13_MLIR_BACKEND,
    "libnd4j/include/graph/gpu/TritonCpuGraphBackend.cpp": V13_TRITON_CPU,
}


def v13_files(edits=(), extra=None):
    """The v13 tree {rel: text}; `edits` are (file name suffix, old, new) text edits (the old text must be in the one file the
    suffix names: a silent no-op edit would pin nothing), `extra` more files."""
    files = dict(V13_TREE)
    for suffix, old, new in edits:
        rel = [r for r in files if r.endswith(suffix)]
        if len(rel) != 1 or old not in files[rel[0]]:
            raise AssertionError("v13 edit does not apply: %s / %r" % (suffix, old))
        files[rel[0]] = files[rel[0]].replace(old, new, 1)
    files.update(extra or {})
    return files


V13_FLOAT = dict(("floatEnvironment." + n, True) for n in (
    "arithmeticPreservesSubnormals", "comparisonsPreserveSubnormals", "conversionsPreserveSubnormals",
    "halfConversionsPreserveSubnormals", "bfloat16ConversionsPreserveSubnormals", "preservesSignedZero",
    "preservesInfNan"))
V13_SIZES = dict((n, 0) for n in ("subgroupSize", "maxWorkgroupSize", "sharedMemoryBytes", "fusedWorkingSetBytes",
                                  "registerFileBytes", "positionsPerProgram"))
V13_ACL_STORAGE = tuple("dataTypeOf(K::%s)" % k for k in ("BOOL", "F16", "BF16", "F32", "F64", "S8", "S16", "S32", "S64",
                                                           "U8", "U16", "U32", "U64"))
V13_ONEDNN_STORAGE = tuple("dataTypeOf(K::%s)" % k for k in ("BOOL", "F8E4M3FN", "F8E5M2", "F16", "BF16", "F32", "S8",
                                                              "S32", "U8"))


def v13_vector(**members):
    """The profileKey vector (identity members and apis left out) of a profile that starts from the header's defaults and
    sets `members` (a float-environment member is passed as `**{"floatEnvironment.<name>": value}`)."""
    out = dict(V13_FLOAT, **V13_SIZES)
    out.update(storageTypes=(), computeTypes=(), matrixUnitTypes=(), atomicTypes=(), quantizedFormats=(), fp16=True,
               bf16=True, fp8=False, fp64=True, int64=True, int8=True, storage16=True, storage8=False, int8Dot=False,
               subgroups=True, atomics=True, hostMemory=False)
    out.update(members)
    return out


def v13_host(fp16, bf16, **members):
    """What applyHostCpuDeviceFacts leaves of a profile, read off DeviceClassFacts.cpp: host memory, every scalar type, byte and
    16-bit storage, no FP8, no int8 dot, no subgroup, no atomic, the native float environment, every type set cleared."""
    return v13_vector(hostMemory=True, fp16=fp16, bf16=bf16, fp8=False, fp64=True, int64=True, int8=True, storage16=True,
                      storage8=True, int8Dot=False, subgroups=False, atomics=False, **members)


def v13_acl(bf16, fp16=True, int8=True):
    """What applyAclNeonDeviceFacts leaves: host memory, the ACL storage table, FLOAT32 / INT32 / BOOL compute, no FP64 /
    INT64, `isa` for fp16 / bf16 / int8 (16-bit storage follows fp16), byte storage, FLOAT32 / HALF / BFLOAT16 matrix unit."""
    return v13_vector(hostMemory=True, storageTypes=V13_ACL_STORAGE,
                      computeTypes=("DataType::FLOAT32", "DataType::INT32", "DataType::BOOL"), fp16=fp16, bf16=bf16,
                      fp8=False, fp64=False, int64=False, int8=int8, storage16=fp16, storage8=True, int8Dot=False,
                      subgroups=False, atomics=False,
                      matrixUnitTypes=("DataType::FLOAT32", "DataType::HALF", "DataType::BFLOAT16"))


def v13_nnapi(edge):
    """What applyNnapiDeviceFacts leaves: no host memory, no type lists, FP16 and INT8 yes, BFLOAT16 / FP64 / INT64 no, a
    FLOAT32 matrix unit, and GGML_Q4_K only on the Edge TPU."""
    return v13_vector(hostMemory=False, fp16=True, bf16=False, fp8=False, fp64=False, int64=False, int8=True,
                      storage16=True, storage8=True, int8Dot=False, subgroups=False, atomics=False,
                      matrixUnitTypes=("DataType::FLOAT32",),
                      quantizedFormats=("QuantFormat::GGML_Q4_K",) if edge else ())


def v13_mlx_accelerator(metal):
    """What applyMlxDeviceFacts leaves for an MLX accelerator: no host memory, subgroups of 32, atomics, a HALF / BFLOAT16 /
    FLOAT32 matrix unit; Metal has no FP64 and flushes subnormals in arithmetic and comparisons, CUDA keeps both."""
    return v13_vector(hostMemory=False, fp16=True, bf16=True, fp8=False, fp64=not metal, int64=True, int8=True,
                      storage16=True, storage8=True, int8Dot=False, subgroups=True, subgroupSize=32, atomics=True,
                      matrixUnitTypes=("DataType::HALF", "DataType::BFLOAT16", "DataType::FLOAT32"),
                      **{"floatEnvironment.comparisonsPreserveSubnormals": not metal,
                         "floatEnvironment.arithmeticPreservesSubnormals": not metal})


def v13_samples(declared, engine):
    """[(id, profileKey vector without the apis)] of the engine's canonical samples."""
    out = []
    for sample in declared["engines"][engine]["canonical"]:
        vec = cj._sample_vector(sample)
        vec.pop("apis", None)
        out.append((sample["id"], vec))
    return out


def v13_registrations(declared, engine):
    """[(constants, run-time reasons, variants)] of the engine's registrations: the members every path of the registration gives
    one value, the reason each other member names, the profileKey vectors of its paths (apis left out)."""
    entry = declared["engines"][engine]
    regs = list(entry["registered"]) + [d["record"] for d in entry["deduped"] if d.get("record") is not None]
    out = []
    for reg in regs:
        known = [n for n in reg["key"] if n not in cj._IDENTITY_MEMBERS]
        variants = [dict((n, v) for n, v in variant.items() if n != "apis") for variant in reg["variants"]]
        out.append((dict((n, reg["key"][n]["value"]) for n in known if reg["key"][n]["static"]),
                    dict((n, reg["key"][n]["reason"]) for n in known if not reg["key"][n]["static"]), variants))
    return out


def v13_without(vector, *names):
    return dict((n, v) for n, v in vector.items() if n not in names)


def v13_declared(edits=(), extra=None):
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, v13_files(edits, extra))
        return cj.read_declared_profiles(repo)


def v13_found(declared):
    return [(x["engine"], x["sample"], x["fact"]) for x in cj.sample_contradictions(declared)]


def v13_closest(declared, engine, sample):
    """[(member, sample value, path value)] of the path of a registration that differs from the sample in the fewest members
    (the finding's `fact` is the union over every path), None when the sample is not contradicted."""
    for x in cj.sample_contradictions(declared):
        if x["engine"] == engine and x["sample"] == sample:
            return x["paths"][0]["differs"]
    return None


V13_OPENVINO_ACCELERATORS = [("openvino", "openvino:GPU", "atomics,fp64,hostMemory,matrixUnitTypes"),
                             ("openvino", "openvino:NPU", "atomics,computeTypes,fp64,hostMemory,int64,matrixUnitTypes")]


def case_v13_fact_function_samples(c):
    """v13 T1: a canonical sample that applies a device-fact function (`applyHostCpuDeviceFacts(p, lane, isa)` through a
    helper that is handed the lane and the isa, `applyAclNeonDeviceFacts(p, AclNeonIsa{..})`, `applyNnapiDeviceFacts(p, true)`,
    `applyMlxDeviceFacts(p, MlxBackendKind::X)` and the host function it applies in turn) is read at the vector the function
    leaves: every member the function writes, over the header's defaults, with the lane an enum argument selects."""
    declared = v13_declared()
    ids = lambda engine: [s for s, _v in v13_samples(declared, engine)]
    vec = lambda engine: [v for _s, v in v13_samples(declared, engine)]
    c.check("v13 T1: the engines the fact functions describe have their samples, in source order",
            [(e, ids(e)) for e in ("acl", "cpumlir", "mlx", "nnapi", "onednngraph", "openvino")],
            [("acl", ["acl:neon", "acl:neon-sve2"]),
             ("cpumlir", ["cpu:x86-64-avx2", "cpu:x86-64-avx512", "cpu:aarch64-neon", "cpu:aarch64-sve"]),
             ("mlx", ["mlx:apple-m", "mlx:cpu"]), ("nnapi", ["nnapi:google-edgetpu", "nnapi:gpu"]),
             ("onednngraph", ["onednn:x86-cpu"]), ("openvino", ["openvino:CPU", "openvino:GPU", "openvino:NPU"])])
    c.check("v13 T1: acl: the two samples apply applyAclNeonDeviceFacts with AclNeonIsa{true, bf16, true} (a brace-initialised "
            "struct argument, its members decide fp16 / bf16 / int8 and the 16-bit storage that follows fp16); the storage "
            "list is the one aclStorageTypes() returns, the compute and matrix-unit lists the function's own",
            vec("acl"), [v13_acl(False), v13_acl(True)])
    c.check("v13 T1: cpumlir: HostCpuLane::CPU_MLIR is decided by the switch (no case writes a list: no matrix unit), the "
            "isa is a brace-initialised HostCpuIsa{a, b}",
            vec("cpumlir"), [v13_host(True, False), v13_host(True, True), v13_host(True, False), v13_host(True, True)])
    c.check("v13 T1: nnapi: the bool argument decides the Edge TPU's GGML_Q4_K (a push_back under `if (edgeTpu)`)",
            vec("nnapi"), [v13_nnapi(True), v13_nnapi(False)])
    c.check("v13 T1: onednn: the named constexpr HostCpuIsa kOneDnnSampleIsa = {fp16 false, bf16 true} decides `if (isa.bf16)` "
            "and `if (isa.fp16)` of the ONEDNN_GRAPH case, the type lists are oneDnnGraphStorageTypes() and the case's own",
            vec("onednngraph"),
            [v13_host(False, True, storageTypes=V13_ONEDNN_STORAGE, computeTypes=("DataType::FLOAT32",),
                      matrixUnitTypes=("DataType::FLOAT32", "DataType::BFLOAT16"))])
    gpu = v13_vector(fp16=True, bf16=False, fp8=False, fp64=False, int64=True, int8=True, storage16=True, storage8=True,
                     int8Dot=False, subgroups=False, atomics=True, hostMemory=False,
                     matrixUnitTypes=("DataType::HALF", "DataType::FLOAT32"))
    npu = v13_vector(fp16=True, bf16=False, fp8=False, fp64=False, int64=False, int8=True, storage16=True, storage8=True,
                     int8Dot=False, subgroups=False, atomics=True, hostMemory=False,
                     computeTypes=("DataType::HALF", "DataType::FLOAT32", "DataType::INT8", "DataType::INT32"),
                     matrixUnitTypes=("DataType::HALF", "DataType::INT8"))
    c.check("v13 T1: openvino: the CPU sample applies the OPENVINO case (a FLOAT32 matrix unit); the GPU and NPU samples do not "
            "apply it (hostSample): host memory no, atomics yes, their own lists",
            vec("openvino"), [v13_host(True, True, matrixUnitTypes=("DataType::FLOAT32",)), gpu, npu])
    c.check("v13 T1: mlx: applyMlxDeviceFacts(.., MlxBackendKind::METAL) is the accelerator branch (the float environment is "
            "reset and then flushes arithmetic and comparisons), MlxBackendKind::CPU applies the host function in turn with the "
            "named constant kHostCpuLibraryIsa = {true, true} and the MLX lane",
            vec("mlx"), [v13_mlx_accelerator(True), v13_host(True, True, matrixUnitTypes=("DataType::FLOAT32",))])
    c.check("v13 T1: no sample member is run-time valued: every profileKey member of every sample is a constant",
            [(e, s["id"], sorted(n for n, k in s["key"].items() if not k["static"]))
             for e in ("acl", "cpumlir", "mlx", "nnapi", "onednngraph", "openvino")
             for s in declared["engines"][e]["canonical"] if [n for n, k in s["key"].items() if not k["static"]]], [])


def case_v13_builders_equal_samples(c):
    """v13 T1: the registered builders apply the same functions with the probed arguments; every member the function fixes
    is the sample's constant, every member that depends on a probe (a `has(HelperCapability::..)`, the ISA constants, a
    kEngine-specific device name, `oneDnnIsaComputes`, a probed backend kind) is run-time valued and says which probe, and
    nothing is guessed: no sample contradicts a registration except the two OpenVINO accelerators (hostSample) the host-class
    builder cannot produce."""
    declared = v13_declared()
    reg = lambda engine, index=0: v13_registrations(declared, engine)[index]
    consts, runtime, variants = reg("acl")
    c.check("v13 T1: acl: AclNeonIsa{has(FP16_COMPUTE), has(BF16_COMPUTE), has(INT8_COMPUTE)} makes fp16, bf16, int8 and the "
            "16-bit storage run-time valued, each naming its probe; every other member is the sample's constant (the "
            "type lists, the matrix unit, host memory, no FP64 / INT64)",
            (consts, runtime, len(variants)),
            (v13_without(v13_acl(False), "fp16", "bf16", "int8", "storage16"),
             {"bf16": "has(HelperCapability::BFLOAT16_COMPUTE)", "fp16": "has(HelperCapability::FLOAT16_COMPUTE)",
              "int8": "has(HelperCapability::INT8_COMPUTE)", "storage16": "has(HelperCapability::FLOAT16_COMPUTE)"}, 1))
    consts, runtime, variants = reg("cpumlir")
    c.check("v13 T1: cpumlir: applyHostCpuFacts(facts, CPU_MLIR, host) -> applyHostCpuDeviceFacts(.., HostCpuIsa{facts.fp16, "
            "facts.bf16}) (a function handed a function's argument): fp16 / bf16 run-time valued (the probe's members), the "
            "rest the host class with no matrix unit",
            (consts, runtime, len(variants)),
            (v13_without(v13_host(True, True), "fp16", "bf16"), {"bf16": "facts.bf16", "fp16": "facts.fp16"}, 1))
    consts, runtime, variants = reg("triton")
    c.check("v13 T1: triton-cpu: the same host function with the TRITON_CPU lane (FLOAT32 and DOUBLE matrix unit); the probe's "
            "fp16 / bf16 and the schedule constant the file does not define are run-time valued",
            (consts, runtime),
            (v13_without(v13_host(True, True, matrixUnitTypes=("DataType::FLOAT32", "DataType::DOUBLE")), "fp16", "bf16",
                         "positionsPerProgram"),
             {"bf16": "facts.bf16", "fp16": "facts.fp16", "positionsPerProgram": "kPositionsPerProgram"}))
    consts, runtime, variants = reg("nnapi")
    c.check("v13 T1: nnapi: the device name decides isEdgeTpu, a run-time value: the Edge TPU's quantized format is the one run-time "
            "member (two paths: with and without GGML_Q4_K), everything else the class's constant",
            (consts, sorted(runtime), sorted(set(v["quantizedFormats"] for v in variants))),
            (v13_without(v13_nnapi(False), "quantizedFormats"), ["quantizedFormats"],
             [(), ("QuantFormat::GGML_Q4_K",)]))
    consts, runtime, variants = reg("onednngraph")
    c.check("v13 T1: onednn: HostCpuIsa{oneDnnIsaComputes(HALF), oneDnnIsaComputes(BFLOAT16)} (probes): fp16, bf16 and the "
            "16-bit matrix-unit types that follow them are run-time valued, one path per combination in the function's "
            "order (FLOAT32, then BFLOAT16, then HALF); the storage and compute lists are constants",
            (consts, runtime, sorted(set(v["matrixUnitTypes"] for v in variants))),
            (v13_without(v13_host(True, True, storageTypes=V13_ONEDNN_STORAGE, computeTypes=("DataType::FLOAT32",)),
                         "fp16", "bf16", "matrixUnitTypes"),
             {"bf16": "kernelspec::oneDnnIsaComputes(DataType::BFLOAT16)",
              "fp16": "kernelspec::oneDnnIsaComputes(DataType::HALF)",
              "matrixUnitTypes": "matrixUnitTypes.push_back(DataType::HALF)"},
             sorted([("DataType::FLOAT32",), ("DataType::FLOAT32", "DataType::BFLOAT16"),
                     ("DataType::FLOAT32", "DataType::HALF"),
                     ("DataType::FLOAT32", "DataType::BFLOAT16", "DataType::HALF")])))
    consts, runtime, variants = reg("openvino")
    c.check("v13 T1: openvino: HostCpuIsa{kCpuHasNativeFp16, kCpuHasNativeBf16} (two run-time constants): fp16 and bf16 are "
            "run-time valued, the OPENVINO lane's FLOAT32 matrix unit and the host class the constants",
            (consts, runtime, len(variants)),
            (v13_without(v13_host(True, True, matrixUnitTypes=("DataType::FLOAT32",)), "fp16", "bf16"),
             {"bf16": "kCpuHasNativeBf16", "fp16": "kCpuHasNativeFp16"}, 1))
    consts, runtime, variants = reg("mlx")
    shape = lambda v: (v["hostMemory"], v["fp64"], v["floatEnvironment.comparisonsPreserveSubnormals"],
                       v["floatEnvironment.arithmeticPreservesSubnormals"], v["subgroups"])
    c.check("v13 T1: mlx: `cpuBackend ? MlxBackendKind::CPU : acceleratorKind` is a probed value (and the accelerator is a "
            "build-time choice): the registration is the union of the CPU backend, Metal and CUDA; the members that differ "
            "between them are run-time valued, the others constants",
            (sorted(runtime), sorted(consts)),
            (["atomics", "floatEnvironment.arithmeticPreservesSubnormals", "floatEnvironment.comparisonsPreserveSubnormals",
              "fp64", "hostMemory", "matrixUnitTypes", "storage8", "subgroupSize", "subgroups"],
             sorted(v13_without(v13_vector(), "atomics", "floatEnvironment.arithmeticPreservesSubnormals",
                                "floatEnvironment.comparisonsPreserveSubnormals", "fp64", "hostMemory", "matrixUnitTypes",
                                "storage8", "subgroupSize", "subgroups"))))
    paths = set(shape(v) for v in variants)
    kinds = [(True, True, True, True, False), (False, False, False, False, True), (False, True, True, True, True)]
    c.check("v13 T1: mlx: the union holds a path for each backend kind, exactly as the function leaves it: the CPU backend "
            "(host memory, no subgroups, native floats), Metal (no FP64, flushes) and CUDA (FP64, native floats)",
            [kind for kind in kinds if kind in paths], kinds)
    c.check("v13 T1: builder == sample for every member of every registration: no sample of acl, cpumlir, nnapi, onednn, mlx "
            "contradicts a registration; only the OpenVINO GPU and NPU accelerators (hostSample, not the host class the "
            "registered CPU device is) do, and each names the members that differ",
            v13_found(declared), V13_OPENVINO_ACCELERATORS)


def case_v13_fact_function_forms(c):
    """v13 T1: what each form of the fact functions is made to say is falsifiable.  A wrong sample constant, a wrong builder
    constant, a lane the switch decides differently and a write on the wrong side of the function's float-environment reset
    each change exactly the members the source changes; a run-time-valued argument (a lane no one decided) is never guessed."""
    sample_lane = ("impl/DeviceProfile.cpp", "    const HostCpuLane lane = HostCpuLane::CPU_MLIR;\n",
                   "    const HostCpuLane lane = HostCpuLane::TRITON_CPU;\n")
    found = v13_found(v13_declared([sample_lane]))
    c.check("v13 T1: a sample on the wrong lane (TRITON_CPU: a FLOAT32 / DOUBLE matrix unit) contradicts the CPU_MLIR builder in "
            "that member and no other, per sample",
            found, [("cpumlir", s, "matrixUnitTypes") for s in (
                "cpu:x86-64-avx2", "cpu:x86-64-avx512", "cpu:aarch64-neon", "cpu:aarch64-sve")] + V13_OPENVINO_ACCELERATORS)
    declared = v13_declared([("impl/DeviceProfile.cpp", "    applyNnapiDeviceFacts(gpu, false);\n",
                              "    applyNnapiDeviceFacts(gpu, false);\n    gpu.int8 = false;\n")])
    c.check("v13 T1: a sample that overrides one member after the call (nnapi:gpu int8) contradicts the builder, whose int8 is "
            "the constant the function fixes on both of its paths: the nearest path differs in int8 alone (the finding "
            "also lists the Edge TPU path's quantized format, the union over the paths)",
            (v13_found(declared), v13_closest(declared, "nnapi", "nnapi:gpu")),
            ([("nnapi", "nnapi:gpu", "int8,quantizedFormats")] + V13_OPENVINO_ACCELERATORS, [("int8", False, True)]))
    declared = v13_declared([("AclGraphBackend.cpp", """AclNeonIsa{has(HelperCapability::FLOAT16_COMPUTE), has(HelperCapability::BFLOAT16_COMPUTE),
                                      has(HelperCapability::INT8_COMPUTE)}""", "AclNeonIsa{true, true, true}")])
    consts, runtime, _v = v13_registrations(declared, "acl")[0]
    c.check("v13 T1: a builder that hands constants instead of probes is a constant vector (no run-time member), and the sample "
            "whose bf16 differs (acl:neon: false) contradicts it, the one that agrees (acl:neon-sve2) does not",
            (consts == v13_acl(True), runtime, v13_found(declared)),
            (True, {}, [("acl", "acl:neon", "bf16")] + V13_OPENVINO_ACCELERATORS))
    declared = v13_declared([("CpuIRBuilder.cpp", "applyHostCpuFacts(facts, kernelspec::HostCpuLane::CPU_MLIR, host);",
                              "applyHostCpuFacts(facts, pickLane(facts), host);")])
    consts, runtime, _v = v13_registrations(declared, "cpumlir")[0]
    c.check("v13 T1: a lane that is a run-time value is never guessed: the switch of the function is read as every case, so what "
            "a case writes that another does not (the matrix unit, the oneDNN type lists) is run-time valued, and what every "
            "case writes the same (host memory, FP64, the float environment) stays a constant",
            (sorted(runtime), consts["hostMemory"], consts["fp64"], consts["atomics"],
             consts["floatEnvironment.preservesInfNan"]),
            (["bf16", "computeTypes", "fp16", "matrixUnitTypes", "storageTypes"], True, True, False, True))
    declared = v13_declared([("DeviceClassFacts.cpp", "    case HostCpuLane::MLX:\n      profile.matrixUnitTypes = {DataType::FLOAT32};\n"
                              "      break;\n", "")])
    c.check("v13 T1: the switch selects the case whose label equals the enumerator and no other: with the MLX case gone the MLX "
            "lane has no case, so mlx:cpu keeps the empty list the function's clear() left",
            dict(v13_samples(declared, "mlx"))["mlx:cpu"]["matrixUnitTypes"], ())
    declared = v13_declared([("impl/DeviceProfile.cpp", "constexpr HostCpuIsa kOneDnnSampleIsa = {/*fp16=*/false, /*bf16=*/true};",
                              "constexpr HostCpuIsa kOneDnnSampleIsa = {/*fp16=*/true, /*bf16=*/true};")])
    c.check("v13 T1: the fields of a named constexpr struct decide the sample (both 16-bit types now: BFLOAT16 then HALF, the "
            "function's order), and a registration whose probes cover that combination still agrees",
            (dict(v13_samples(declared, "onednngraph"))["onednn:x86-cpu"]["matrixUnitTypes"],
             [f for f in v13_found(declared) if f[0] == "onednngraph"]),
            (("DataType::FLOAT32", "DataType::BFLOAT16", "DataType::HALF"), []))
    before = ("NnapiGraphBackend.cpp", "  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);\n",
              "  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n"
              "  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);\n")
    after = ("NnapiGraphBackend.cpp", "  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);\n",
             "  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);\n"
             "  profile.floatEnvironment.comparisonsPreserveSubnormals = false;\n")
    member = "floatEnvironment.comparisonsPreserveSubnormals"
    declared_before, declared_after = v13_declared([before]), v13_declared([after])
    c.check("v13 T1: `profile.floatEnvironment = FloatEnvironment();` puts the float environment back to its defaults: a write "
            "before the call does not survive it, one after the call does (and then contradicts both nnapi samples, whose "
            "nearest path differs in that member alone)",
            (v13_registrations(declared_before, "nnapi")[0][0][member], v13_found(declared_before),
             v13_registrations(declared_after, "nnapi")[0][0][member],
             [f for f in v13_found(declared_after) if f[0] == "nnapi"],
             [v13_closest(declared_after, "nnapi", s) for s in ("nnapi:google-edgetpu", "nnapi:gpu")]),
            (True, V13_OPENVINO_ACCELERATORS, False,
             [("nnapi", "nnapi:google-edgetpu", member + ",quantizedFormats"), ("nnapi", "nnapi:gpu", member + ",quantizedFormats")],
             [[(member, True, False)], [(member, True, False)]]))


def case_v13_flush_reader(c):
    """v13 T1: the DEVICE_COMPARISONS_FLUSH reader follows the fact function: `profile.floatEnvironment.<p> = ..;` in a function
    that takes the profile as a `DeviceProfile&` parameter and never names an engine belongs to the engines of the profiles the
    function is applied to (the builder that sets the engine and calls it, nested helpers included), under the function's own
    guards and the call's."""
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v13_files())
        flush = cj.read_device_flush(os.path.realpath(repo))
    mlx = flush["engines"]["mlx"]
    facts = "libnd4j/include/graph/kernelspec/impl/DeviceClassFacts.cpp"
    lines = V13_FACTS_CPP.split("\n")
    at = lambda needle: "%s:%d" % (facts, 1 + [i for i, l in enumerate(lines) if needle in l][0])
    c.check("v13 T1: the MLX facts are per device: the write is the function's, guarded by `if (kind == MlxBackendKind::METAL)` and "
            "by the early return of the CPU kind, and says so; the engine is the one of the builder that applies it",
            (sorted(flush["engines"]), mlx["verdict"], mlx["where"][:1] == [at(
                "comparisonsPreserveSubnormals = false")], "inside `if (kind == MlxBackendKind::METAL)` (%s)" % at(
                    "if (kind == MlxBackendKind::METAL)") in mlx["detail"],
             "early return in `if (kind == MlxBackendKind::CPU)`" in mlx["detail"]),
            (["mlx"], "PER_DEVICE", True, True, True))
    orphan = "void applyOrphanFacts(DeviceProfile& profile) {\n  profile.floatEnvironment.preservesInfNan = false;\n}\n"
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v13_files(extra={"libnd4j/include/graph/cpu/Orphan.cpp": orphan}))
        err = raises(lambda: cj.read_device_flush(os.path.realpath(repo)), cj.JoinError)
    c.check("v13 T1: a fact function no builder applies is an error naming the function (its engine is never guessed)",
            err is not None and "applyOrphanFacts" in str(err) and "no profile builder applies" in str(err), True)
    local = "void f() {\n  DeviceProfile profile;\n  profile.floatEnvironment.preservesInfNan = false;\n}\n"
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, v13_files(extra={"libnd4j/include/graph/cpu/Local.cpp": local}))
        err = raises(lambda: cj.read_device_flush(os.path.realpath(repo)), cj.JoinError)
    c.check("v13 T1: a write on a local profile before any `.engine = kernelspec::kEngine<X>;` is still an error",
            err is not None and "not through the `DeviceProfile&` parameter" in str(err), True)


# ---------------------------------------------------------------------------
# v13 (T2): every NEVER_RESOLVES / UNDECIDABLE record carries the registration push site and the builder of ITS OWN mapping.
# The reader (coverage_delegation.py) stamps a mapping where it enters a list; a by-value copy of a listed mapping (a range-for
# variable, a by-value parameter) is a new mapping and is stamped where the copy is listed, not where the original was.
# ---------------------------------------------------------------------------
V13_ORIGIN_HELPERS = """
ProgramApiMapping fxRegion(const char* semantic, const char* entry, DataType storage, DataType accumulator) {
  ProgramApiMapping mapping;
  mapping.semantic = semantic;
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = "fx.region";
  mapping.entry = entry;
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  return mapping;
}

ProgramApiMapping fxRegion(const char* semantic, const char* entry, DataType storage) {
  return fxRegion(semantic, entry, storage, DataType::FLOAT32);
}

ProgramApiMapping fxRenamed(ProgramApiMapping mapping, const char* entry) {
  mapping.entry = entry;
  return mapping;
}

std::vector<ProgramApiMapping> fxTable() {
  std::vector<ProgramApiMapping> table;
  table.push_back(fxRegion("REDUCE/1", "fx_sum", DataType::FLOAT32));
  table.push_back(fxRegion("REDUCE/1", "fx_max", DataType::DOUBLE));
  return table;
}
"""

V13_ORIGIN_BODY = """
  for (ProgramApiMapping copy : fxTable()) {
    copy.api = "fx.copy";
    ops.push_back(delegate(copy, fxPrimitive()));
  }
  ProgramApiMapping base = fxRegion("FILL/1", "fx_fill", DataType::INT32);
  ops.push_back(delegate(base, fxPrimitive()));
  ops.push_back(delegate(fxRenamed(base, "fx_fill_again"), fxPrimitive()));
"""


def case_v13_mapping_origin_reader(c):
    """v13 T2 (the reader): a mapping record states its OWN registration -- `source`, the push that listed THIS mapping, and
    `registrar` / `registrarFunction`, the function that listed it -- and its builder -- `builder` / `builderFunction`, the outermost
    function that returned it, `builderChain`, every returning function from the one that created it outward, `builtAt`, the
    statement that created it.  A by-value copy of a listed mapping (a range-for variable over a returned table; a by-value
    parameter) is a new mapping, listed where the copy is: it is never reported at the original's push, nor under the original's
    registrar, and it never changes the builders of the original."""
    import coverage_delegation as cd
    import coverage_delegation_fixture as dfx
    text = dfx.provider(V13_ORIGIN_BODY, helpers=V13_ORIGIN_HELPERS)
    at = lambda needle: "%s:%d" % (dfx.FX_OPS, dfx.line_of(text, needle))
    got = cd.read_inventory(dfx.files((dfx.FX_OPS, text))).result()
    c.check("v13 T2 reader: nothing the reader met is left unresolved", got["unresolved"], [])
    mappings = got["backends"]["fx"]["mappings"]
    registrar, four, three = at("std::vector<DelegatedOp> fxOps()"), at("DataType accumulator) {"), at("DataType storage) {")
    renamed, created = at("ProgramApiMapping fxRenamed("), at("ProgramApiMapping mapping;")
    chain = ["fxRegion " + four, "fxRegion " + three]
    got_origin = [(m["entry"], m["source"], m["registrarFunction"], m["registrar"], m["builderFunction"], m["builder"],
                   m["builtAt"], m["builderChain"]) for m in mappings]
    c.check("v13 T2 reader: each mapping is reported at its OWN push and builder: the range-for copies of the table the helper "
            "listed at its own pushes are listed at `ops.push_back(delegate(copy` of fxOps (not at the table's pushes, not under "
            "fxTable); the by-value-parameter copy is listed at its own push (not at the original's `delegate(base`) and its "
            "outermost builder is fxRenamed, while the original keeps the builders it had",
            got_origin,
            [("fx_sum", at("ops.push_back(delegate(copy"), "fxOps", registrar, "fxRegion", three, created, chain),
             ("fx_max", at("ops.push_back(delegate(copy"), "fxOps", registrar, "fxRegion", three, created, chain),
             ("fx_fill", at("ops.push_back(delegate(base"), "fxOps", registrar, "fxRegion", three, created, chain),
             ("fx_fill_again", at("ops.push_back(delegate(fxRenamed(base"), "fxOps", registrar, "fxRenamed", renamed, created,
              chain + ["fxRenamed " + renamed])])
    table_pushes = [at('table.push_back(fxRegion("REDUCE/1", "fx_sum"'), at('table.push_back(fxRegion("REDUCE/1", "fx_max"')]
    c.check("v13 T2 reader: no mapping is reported at a push of the table the copies were made from",
            [m["source"] in table_pushes for m in mappings], [False, False, False, False])


V13_NEVER_FILE = "libnd4j/include/graph/kernelspec/impl/Fx.cpp"
V13_DESCRIBERS = """DispatchProgramMetadata describe(int kind) {
  DispatchProgramMetadata result;
  switch (kind) {
    case 1: {
      result.semantic = "gemm";
      result.attributes.push_back(intsAttribute("a", {1}));
      result.attributes.push_back(intsAttribute("b", {2}));
      break;
    }
    case 2: {
      result.semantic = "reduce";
      result.attributes.push_back(intsAttribute("x", {1}));
      if (flag) result.attributes.push_back(intsAttribute("y", {1}));
      break;
    }
  }
  return result;
}
"""


def v13_resolution_delegation():
    """One eager backend whose mappings share a registration push site and a builder in places: two NEVER_RESOLVES `gemm`
    mappings (the F32 one and the F16 one, one push site, one builder), and four UNDECIDABLE `reduce` mappings: two from one
    push site, one from another push site of the same builder, one from an inventory read before v13 (no builder)."""
    def mapping(semantic, compute, storage, source, builder=None, api="vendor.api", entry="e", constraints=(), projections=()):
        out = {"route": "DELEGATE", "api": api, "entry": entry, "typeConditions": [], "semantic": semantic, "computeTypes": compute,
               "storageTypes": storage, "source": source,
               "constraints": [dict({"kind": "INTEGERS", "conditions": [], "unread": None}, name=n, values=[1])
                               for n in constraints],
               "attributes": [{"target": t, "source": s, "literal": None, "unread": None} for t, s in projections]}
        if builder:
            out.update(builder)
        return out

    gemm_origin = {"registrar": "vendor.cpp:20", "registrarFunction": "addGemm", "builder": "build.cpp:10",
                   "builderFunction": "buildGemm", "builderChain": ["buildGemmCore build.cpp:5", "buildGemm build.cpp:10"],
                   "builtAt": "build.cpp:7"}
    reduce_origin = {"registrar": "vendor.cpp:40", "registrarFunction": "addReduce", "builder": "build.cpp:20",
                     "builderFunction": "buildReduce", "builderChain": ["buildReduce build.cpp:20"], "builtAt": "build.cpp:22"}
    x = (("x_t", "x"),)
    return {"format": "coverage-delegation/1", "unresolved": [], "backends": {"vendorA": {
        "family": "eager", "engine": None, "sdkGuard": None, "mappings": [
            mapping("gemm", ["FLOAT32"], ["FLOAT32"], "vendor.cpp:30", gemm_origin, constraints=("a",)),
            mapping("gemm", ["HALF"], ["HALF"], "vendor.cpp:30", gemm_origin, constraints=("a",)),
            mapping("reduce", ["FLOAT32"], ["HALF"], "vendor.cpp:50", reduce_origin, entry="e1", projections=x),
            mapping("reduce", ["FLOAT32"], ["HALF"], "vendor.cpp:50", reduce_origin, api="vendor.api2", entry="e2",
                    projections=x),
            mapping("reduce", ["FLOAT32"], ["HALF"], "vendor.cpp:51", reduce_origin, entry="e3", projections=x),
            mapping("reduce", ["FLOAT32"], ["HALF"], "old.cpp:9", None, entry="e4", projections=x)]}}}


def case_v13_resolution_origin(c):
    """v13 T2 (the join): every NEVER_RESOLVES / UNDECIDABLE record carries the registration push site (`source`, also `mapping`)
    and the builder of ITS OWN mapping -- in a delegation record's `neverResolves`, in the `attributeResolution` of an
    UNDECIDABLE match, in the backend inventory (NEVER one record per mapping, UNDECIDABLE one per push site and builder) and in
    the markdown -- never the first mapping's.  Two mappings that share a push site and a builder are two records when their
    types differ.  An inventory read before v13 (a `source` and nothing else) is reported with the source and `builder not stated`."""
    describers = cj.read_region_describers({V13_NEVER_FILE: V13_DESCRIBERS})
    deleg = cj.prepare_delegation(v13_resolution_delegation(), describers)
    mappings = deleg["backends"]["vendorA"]["mappings"]
    c.check("v13 T2: the resolution of each mapping carries its own push site (`mapping` = `source`) and builder; a mapping read "
            "before v13 carries the source only",
            [(m["attributeResolution"]["state"], m["attributeResolution"]["mapping"], m["attributeResolution"]["source"],
              m["attributeResolution"].get("builder")) for m in mappings],
            [("NEVER_RESOLVES", "vendor.cpp:30", "vendor.cpp:30", "build.cpp:10")] * 2 +
            [("UNDECIDABLE", "vendor.cpp:50", "vendor.cpp:50", "build.cpp:20"),
             ("UNDECIDABLE", "vendor.cpp:50", "vendor.cpp:50", "build.cpp:20"),
             ("UNDECIDABLE", "vendor.cpp:51", "vendor.cpp:51", "build.cpp:20"),
             ("UNDECIDABLE", "old.cpp:9", "old.cpp:9", None)])
    rows = cj.join_rows(parse_ok(), models(), deleg)
    never = rows["d_gemm"]["backends"]["vendorA"]["delegationRecord"]["neverResolves"]
    c.check("v13 T2: a delegation record lists one NEVER_RESOLVES record per mapping -- the F32 and the F16 mapping share a push "
            "site and a builder and are two records -- each with its own push site, registrar, builder, chain and statement",
            sorted((n["storageTypes"], n["source"], n["mapping"], n["registrarFunction"], n["registrar"], n["builderFunction"],
                    n["builder"], n["builderChain"], n["builtAt"], n["attribute"]) for n in never),
            [(["FLOAT32"], "vendor.cpp:30", "vendor.cpp:30", "addGemm", "vendor.cpp:20", "buildGemm", "build.cpp:10",
              ["buildGemmCore build.cpp:5", "buildGemm build.cpp:10"], "build.cpp:7", "b"),
             (["HALF"], "vendor.cpp:30", "vendor.cpp:30", "addGemm", "vendor.cpp:20", "buildGemm", "build.cpp:10",
              ["buildGemmCore build.cpp:5", "buildGemm build.cpp:10"], "build.cpp:7", "b")])
    record = rows["d_reduce"]["backends"]["vendorA"]["delegationRecord"]
    c.check("v13 T2: every UNDECIDABLE match carries the record of its own mapping (entry, state, push site, builder); the one "
            "read before v13 has no builder",
            sorted((m["attributeResolution"]["entry"], m["attributeResolution"]["state"], m["source"],
                    m["attributeResolution"]["source"], m["attributeResolution"].get("builder"))
                   for m in record["matches"]),
            [("e1", "UNDECIDABLE", "vendor.cpp:50", "vendor.cpp:50", "build.cpp:20"),
             ("e2", "UNDECIDABLE", "vendor.cpp:50", "vendor.cpp:50", "build.cpp:20"),
             ("e3", "UNDECIDABLE", "vendor.cpp:51", "vendor.cpp:51", "build.cpp:20"),
             ("e4", "UNDECIDABLE", "old.cpp:9", "old.cpp:9", None)])
    result = cj.run_join(parse_ok(), models(), {}, deleg)
    inventory = result["backends"]["vendorA"]["attributeResolution"]
    c.check("v13 T2: the backend inventory counts the states, lists every NEVER_RESOLVES mapping and groups the UNDECIDABLE ones "
            "by push site and builder (two mappings from one push site and builder are one group of two)",
            (inventory["counts"], [(n["storageTypes"], n["source"], n["builder"]) for n in inventory["neverResolves"]],
             [(g["semantic"], g["mappings"], g["apis"], g["source"], g.get("builder")) for g in inventory["undecidable"]]),
            ({"NEVER_RESOLVES": 2, "UNDECIDABLE": 4},
             [(["FLOAT32"], "vendor.cpp:30", "build.cpp:10"), (["HALF"], "vendor.cpp:30", "build.cpp:10")],
             [("reduce", 2, ["vendor.api", "vendor.api2"], "vendor.cpp:50", "build.cpp:20"),
              ("reduce", 1, ["vendor.api"], "vendor.cpp:51", "build.cpp:20"),
              ("reduce", 1, ["vendor.api"], "old.cpp:9", None)]))
    text = cj.render_matrix({"cpu": result})
    describer = never[0]["describer"]
    gemm = "registered at `vendor.cpp:30` by `addGemm` (`vendor.cpp:20`); built by `buildGemm` (`build.cpp:10`), statement " \
           "`build.cpp:7`, through `buildGemmCore build.cpp:5` -> `buildGemm build.cpp:10`; the describer at `%s` always " \
           "states `b`, which the mapping neither constrains nor projects" % describer
    c.check("v13 T2: the markdown names, per mapping, the push site and the builder: one NEVER_RESOLVES line per mapping, one "
            "UNDECIDABLE line per push site and builder (the count of mappings in it), `builder not stated` for a record read "
            "before v13",
            ("- backend `vendorA`: NEVER_RESOLVES 2, UNDECIDABLE 4" in text,
             "  - NEVER_RESOLVES gemm `vendor.api`/`e` (compute FLOAT32, storage FLOAT32): " + gemm in text,
             "  - NEVER_RESOLVES gemm `vendor.api`/`e` (compute HALF, storage HALF): " + gemm in text,
             "  - UNDECIDABLE reduce: 2 mappings (`vendor.api`, `vendor.api2`): registered at `vendor.cpp:50` by `addReduce`" in text,
             "  - UNDECIDABLE reduce: 1 mapping (`vendor.api`): registered at `vendor.cpp:51` by `addReduce`" in text,
             "  - UNDECIDABLE reduce: 1 mapping (`vendor.api`): registered at `old.cpp:9`; builder not stated: " in text,
             "## Delegation mappings that never resolve their region, or whose attribute names are undecidable" in text),
            (True,) * 7)
    header = "## Delegation mappings that never resolve their region, or whose attribute names are undecidable"
    c.check("v13 T2: the mappings are read from source, not from a chip: the section is stated once however many chips are "
            "rendered, after the chip sections",
            (cj.render_matrix({"cpu": result, "cuda": result}).count(header),
             cj.render_matrix({"cpu": result, "cuda": result}).index(header) > cj.render_matrix({"cpu": result}).index("## Chip `cpu`")),
            (1, True))
    unread = cj.run_join(parse_ok(), models(), {}, v13_resolution_delegation())
    c.check("v13 T2: a join whose delegation was never passed through prepare_delegation (no central describers read) states no "
            "inventory and renders no such section: its output is what it was; the per-chip section never carries the inventory",
            ("attributeResolution" in unread["backends"]["vendorA"],
             "never resolve their region" in cj.render_matrix({"cpu": unread}),
             "never resolve their region" in "\n".join(cj.render_chip(result))), (False, False, False))


# ---------------------------------------------------------------------------
# v14 (T1): every statement that changes a DeviceProfile list member (storageTypes, computeTypes, matrixUnitTypes, atomicTypes,
# quantizedFormats, apis) is executed or reported, never skipped.  Before v14 the reader knew `clear` / `push_back` /
# `emplace_back` only: the `insert(end(), {..})` statements of VulkanDeviceContext.cpp's vulkanDeviceProfile left the Vulkan
# storage / compute type sets without the types they add, and any other form (resize, erase, a sort, a reference bound to the
# list, ..) changed a list without the reader noticing.  v14_fix_off() is that reader: every probe below is run with it too, and
# a fixture that still gives the wanted answer with it pins nothing.
# ---------------------------------------------------------------------------
V14_PROFILE_HEAD = V13_PROFILE_CPP.split("namespace {\n\n// A host CPU", 1)[0]
V14_HEADER_REL = "libnd4j/include/graph/kernelspec/DeviceProfile.h"
V14_PROFILE_REL = "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp"
V14_DT = "DataType::"


@contextlib.contextmanager
def v14_fix_off():
    """The profile reader as it was before v14: the only list statements it executes are `clear` / `push_back` / `emplace_back`
    on a list member (scan_list_refs files nothing else), a list statement it does not know is skipped without a trace, a
    local DeviceApi list ignores every method but `push_back` / `emplace_back` / `clear`, and a reference or pointer bound to the
    profile is no name of it."""
    scan, noop, alias, bind = cj._ProfileReader.scan_list_refs, cj._LIST_NOOP, cj._PROFILE_ALIAS, cj._PROFILE_ALIAS_BIND
    never = cj.re.compile(r"(?!)")

    def legacy(self, code, start, end, is_target, statement=True):
        return [o for o in scan(self, code, start, end, is_target, statement)
                if o["kind"] == "method" and o["method"] in ("clear", "push_back", "emplace_back")]

    cj._ProfileReader.scan_list_refs = legacy
    cj._LIST_NOOP = noop | frozenset(("clear", "insert", "emplace", "assign", "erase", "resize", "swap", "pop_back", "pop_front"))
    cj._PROFILE_ALIAS, cj._PROFILE_ALIAS_BIND = never, never
    try:
        yield
    finally:
        cj._ProfileReader.scan_list_refs = scan
        cj._LIST_NOOP = noop
        cj._PROFILE_ALIAS, cj._PROFILE_ALIAS_BIND = alias, bind


V14_BLANK_SAMPLE = '''DeviceProfile blankSample(const char* id) {
  DeviceProfile p;
  p.deviceId = id;
  return p;
}

'''


def v14_files(extra, samples=""):
    """A tree: the header and DeviceProfile.cpp of the v13 tree (has() / profileKey() as the tree has them) with only the
    canonicalProfiles branches `samples` (and the sample helper blankSample), plus the files `extra` {rel: text}."""
    cpp = V14_PROFILE_HEAD + ("namespace {\n%sstd::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {\n"
                              "  std::vector<DeviceProfile> profiles;\n%s  return profiles;\n}\n}  // namespace\n" % (
                                  V14_BLANK_SAMPLE, samples))
    files = {V14_HEADER_REL: V13_HEADER, V14_PROFILE_REL: cpp}
    files.update(extra)
    return files


def v14_declared(files):
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, files)
        try:
            return cj.read_declared_profiles(repo)
        finally:
            cj._PROFILE_CACHE.pop(repo, None)


def v14_reg(declared, engine, pid):
    """The one registered (or deduped) profile of `engine` whose device id is `pid`."""
    entry = declared["engines"][engine]
    regs = list(entry["registered"]) + [d["record"] for d in entry["deduped"] if d.get("record") is not None]
    found = [p for p in regs if p["id"] == pid]
    if len(found) != 1:
        raise AssertionError("v14: %d registered profiles of %s with the id %s (%s)" % (
            len(found), engine, pid, [p["id"] for p in regs]))
    return found[0]


def v14_sample(declared, engine, pid):
    found = [p for p in declared["engines"][engine]["canonical"] if p["id"] == pid]
    if len(found) != 1:
        raise AssertionError("v14: %d canonical samples of %s with the id %s" % (len(found), engine, pid))
    return found[0]


def v14_line(text, anchor, needle):
    """The 1-based line of the first `needle` after the first `anchor` in `text`."""
    at = text.index(needle, text.index(anchor))
    return text.count("\n", 0, at) + 1


def v14_pairs(reg, *members):
    """The distinct profileKey vectors of the paths of a registration, restricted to `members`, in a stable order."""
    return sorted(set(tuple(v.get(m) for m in members) for v in reg["variants"]), key=repr)


# libnd4j/include/graph/vulkan/VulkanDeviceContext.cpp:66-228 as the tree has them (lines 82-111, the type lists, character for
# character), the builder's longer prose comments left out; the registration is :1273-1278.
V14_VULKAN_REL = "libnd4j/include/graph/vulkan/VulkanDeviceContext.cpp"
V14_VULKAN_CPP = '''namespace {

std::string vulkanHexWord(uint32_t value) {
  std::ostringstream text;
  text << std::hex << value;
  return text.str();
}

kernelspec::DeviceProfile vulkanDeviceProfile(int deviceId, const VkPhysicalDeviceProperties& identity,
                                              const VulkanDeviceCaps& caps) {
  using sd::DataType;
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineVulkan;
  profile.deviceId = "vulkan:" + vulkanHexWord(identity.vendorID) + ":" + vulkanHexWord(identity.deviceID) + ":" +
                     vulkanHexWord(identity.driverVersion);
  profile.acceleratorName = identity.deviceName;
  profile.ordinal = deviceId;

  profile.storageTypes = {DataType::FLOAT32, DataType::INT32, DataType::UINT32};
  profile.computeTypes = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::INT32, DataType::UINT32};
  if (caps.fp16 && caps.storage16) profile.storageTypes.push_back(DataType::HALF);
  if (caps.storage16 && caps.int16) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::BFLOAT16, DataType::INT16, DataType::UINT16});
  }
  if (caps.int16) profile.computeTypes.insert(profile.computeTypes.end(), {DataType::INT16, DataType::UINT16});
  if (caps.fp64) {
    profile.storageTypes.push_back(DataType::DOUBLE);
    profile.computeTypes.push_back(DataType::DOUBLE);
  }
  if (caps.int64) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::INT64, DataType::UINT64});
    profile.computeTypes.insert(profile.computeTypes.end(), {DataType::INT64, DataType::UINT64});
  }
  if (caps.storage8) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::BOOL, DataType::INT8, DataType::UINT8,
                                                             DataType::FLOAT8, DataType::FLOAT8_E5M2});
  }
  if (caps.int8) profile.computeTypes.insert(profile.computeTypes.end(), {DataType::BOOL, DataType::INT8, DataType::UINT8});

  profile.fp16 = caps.fp16;
  profile.bf16 = caps.storage16 && caps.int16;
  profile.fp8 = caps.storage8;
  profile.fp64 = caps.fp64;
  profile.int64 = caps.int64;
  profile.int8 = caps.int8;
  profile.storage16 = caps.storage16;
  profile.storage8 = caps.storage8;
  profile.int8Dot = caps.int8Dot;
  constexpr uint8_t kF16 = 1u, kF32 = 2u, kF64 = 4u;
  const auto preserved = [](uint8_t mask, uint8_t widths) { return (mask & widths) == widths; };
  const uint8_t computeWidths = static_cast<uint8_t>(kF32 | (caps.fp64 ? kF64 : 0u));
  const bool computeDenorms = preserved(caps.denormPreserveMask, computeWidths);
  const bool computeInfNan = preserved(caps.signedZeroInfNanPreserveMask, computeWidths);
  profile.floatEnvironment.arithmeticPreservesSubnormals = computeDenorms;
  profile.floatEnvironment.comparisonsPreserveSubnormals = computeDenorms && computeInfNan;
  profile.floatEnvironment.conversionsPreserveSubnormals = computeDenorms;
  profile.floatEnvironment.halfConversionsPreserveSubnormals =
      preserved(caps.denormPreserveMask, static_cast<uint8_t>(kF16 | kF32)) &&
      preserved(caps.signedZeroInfNanPreserveMask, kF16);
  const bool halfLegNativeExact =
      preserved(caps.denormPreserveMask, static_cast<uint8_t>(kF16 | kF32)) &&
      preserved(caps.signedZeroInfNanPreserveMask, kF16);
  if (!halfLegNativeExact) {
    profile.floatEnvironment.halfConversionsPreserveSubnormals = true;
  }
  profile.floatEnvironment.bfloat16ConversionsPreserveSubnormals = true;
  profile.floatEnvironment.preservesSignedZero = computeInfNan;
  profile.floatEnvironment.preservesInfNan = computeInfNan;
  profile.subgroups = caps.subgroupSize > 0;
  profile.atomics = true;
  profile.atomicTypes = {DataType::INT32, DataType::UINT32};
  profile.subgroupSize = static_cast<int>(caps.subgroupSize);
  uint32_t workgroup = caps.maxComputeWorkGroupInvocations;
  if (caps.maxComputeWorkGroupSizeX != 0 && (workgroup == 0 || caps.maxComputeWorkGroupSizeX < workgroup))
    workgroup = caps.maxComputeWorkGroupSizeX;
  profile.maxWorkgroupSize = static_cast<int>(workgroup);
  profile.sharedMemoryBytes = static_cast<LongType>(caps.maxComputeSharedMemorySize);
  profile.maxGroupCountX = static_cast<LongType>(caps.maxComputeWorkGroupCount[0]);
  return profile;
}

}  // namespace

bool VulkanDeviceContext::initialize() {
  {
    VkPhysicalDeviceProperties identity = {};
    vkGetPhysicalDeviceProperties(physicalDevice_, &identity);
    profile_ = vulkanDeviceProfile(deviceId_, identity, caps_);
    kernelspec::registerDeviceProfile(kernelspec::kEngineVulkan, profile_);
  }
  return true;
}
'''
# a sample that is the device with every guard of the builder true (so a path gives exactly its lists), and one that holds BFLOAT16
# without INT16 / UINT16 (the builder adds the three together)
V14_VULKAN_SAMPLES = '''  if (engine == kEngineVulkan) {
    DeviceProfile full;
    full.deviceId = "vulkan:full";
    full.storageTypes = {DataType::FLOAT32, DataType::INT32, DataType::UINT32, DataType::HALF, DataType::BFLOAT16,
                         DataType::INT16, DataType::UINT16, DataType::DOUBLE, DataType::INT64, DataType::UINT64,
                         DataType::BOOL, DataType::INT8, DataType::UINT8, DataType::FLOAT8, DataType::FLOAT8_E5M2};
    full.computeTypes = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::INT32, DataType::UINT32,
                         DataType::INT16, DataType::UINT16, DataType::DOUBLE, DataType::INT64, DataType::UINT64,
                         DataType::BOOL, DataType::INT8, DataType::UINT8};
    full.atomicTypes = {DataType::INT32, DataType::UINT32};
    DeviceProfile split;
    split.deviceId = "vulkan:bf16-without-int16";
    split.storageTypes = {DataType::FLOAT32, DataType::INT32, DataType::UINT32, DataType::BFLOAT16};
    split.computeTypes = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::INT32, DataType::UINT32};
    split.atomicTypes = {DataType::INT32, DataType::UINT32};
    profiles = {full, split};
  }
'''


def v14_vulkan_oracle():
    """{(guard bits): (storageTypes, computeTypes)} of vulkanDeviceProfile for each of the 2^7 settings of its seven guards
    (fp16 && storage16, storage16 && int16, int16, fp64, int64, storage8, int8), the statements applied in source order: what
    the builder computes, not what the reader reports."""
    out = {}
    for g1, g2, g3, g4, g5, g6, g7 in itertools.product((False, True), repeat=7):
        storage = ["FLOAT32", "INT32", "UINT32"]
        compute = ["FLOAT32", "HALF", "BFLOAT16", "INT32", "UINT32"]
        if g1:
            storage += ["HALF"]
        if g2:
            storage += ["BFLOAT16", "INT16", "UINT16"]
        if g3:
            compute += ["INT16", "UINT16"]
        if g4:
            storage += ["DOUBLE"]
            compute += ["DOUBLE"]
        if g5:
            storage += ["INT64", "UINT64"]
            compute += ["INT64", "UINT64"]
        if g6:
            storage += ["BOOL", "INT8", "UINT8", "FLOAT8", "FLOAT8_E5M2"]
        if g7:
            compute += ["BOOL", "INT8", "UINT8"]
        out[(g1, g2, g3, g4, g5, g6, g7)] = (tuple(V14_DT + t for t in storage), tuple(V14_DT + t for t in compute))
    return out


def v14_vulkan_probe():
    declared = v14_declared(v14_files({V14_VULKAN_REL: V14_VULKAN_CPP}, V14_VULKAN_SAMPLES))
    reg = declared["engines"]["vulkan"]["registered"][0]
    pairs = v14_pairs(reg, "storageTypes", "computeTypes")
    table = cj.profile_table_lines(declared)
    return {"registrations": len(declared["engines"]["vulkan"]["registered"]),
            "where": reg["where"], "variants": len(reg["variants"]), "pairs": pairs,
            "atomicTypes": (reg["key"]["atomicTypes"]["static"], reg["key"]["atomicTypes"]["value"]),
            "storageStatic": reg["key"]["storageTypes"]["static"], "computeStatic": reg["key"]["computeTypes"]["static"],
            "contradicted": [(x["engine"], x["sample"]) for x in cj.sample_contradictions(declared)],
            "unexecuted": declared["unexecutedListMutations"], "summary": table[-1]}


def case_v14_vulkan_inserts(c):
    """v14 T1: VulkanDeviceContext.cpp's vulkanDeviceProfile (lines 82-111 verbatim) adds types to the storage and compute lists
    with `insert(end(), {..})` under seven independent guards.  Each of the 2^7 paths has exactly the lists the builder computes for
    it (the types a guard adds are in the path iff the guard holds, in source order), the sample that is the device with every guard
    true is no contradiction, and the sample with BFLOAT16 but not INT16 / UINT16 (the builder adds the three together) is."""
    oracle = v14_vulkan_oracle()
    want_pairs = sorted(set(oracle.values()), key=repr)
    got = v14_vulkan_probe()
    c.check("v14 T1 vulkan: the registration is read once, at the registerDeviceProfile statement (:1273-1278's form, "
            "`profile_ = vulkanDeviceProfile(..)`)",
            (got["registrations"], got["where"].startswith(V14_VULKAN_REL + ":")), (1, True))
    c.check("v14 T1 vulkan: the seven type guards and `if (!halfLegNativeExact)` (a float-environment write) are 2^8 paths; the "
            "storage and compute lists of them are the 2^7 the builder computes (insert statements included, in source order): "
            "no list pair is missing and none is invented",
            (got["variants"], len(want_pairs), got["pairs"] == want_pairs), (256, 128, True))
    storage = set(p[0] for p in got["pairs"])
    compute = set(p[1] for p in got["pairs"])
    c.check("v14 T1 vulkan: 32 distinct storage lists (five guards add to it) and 16 compute lists (four do); the smallest is the "
            "unconditional list, the largest holds every type of every guard",
            (len(storage), len(compute), min(storage, key=len), max(storage, key=len), min(compute, key=len),
             max(compute, key=len)),
            (32, 16, tuple(V14_DT + t for t in ("FLOAT32", "INT32", "UINT32")),
             tuple(V14_DT + t for t in ("FLOAT32", "INT32", "UINT32", "HALF", "BFLOAT16", "INT16", "UINT16", "DOUBLE", "INT64",
                                        "UINT64", "BOOL", "INT8", "UINT8", "FLOAT8", "FLOAT8_E5M2")),
             tuple(V14_DT + t for t in ("FLOAT32", "HALF", "BFLOAT16", "INT32", "UINT32")),
             tuple(V14_DT + t for t in ("FLOAT32", "HALF", "BFLOAT16", "INT32", "UINT32", "INT16", "UINT16", "DOUBLE", "INT64",
                                        "UINT64", "BOOL", "INT8", "UINT8"))))

    c.check("v14 T1 vulkan: the types one insert adds travel together: BFLOAT16 / INT16 / UINT16 in a storage list, the BOOL / INT8 "
            "/ UINT8 / FLOAT8 / FLOAT8_E5M2 five (storage8), and INT64 is in the storage list iff it is in the compute list "
            "(one guard adds it to both) while BOOL is in the one and not the other on some path (storage8 and int8 are two "
            "guards)",
            (all(((V14_DT + "BFLOAT16") in s) == ((V14_DT + "INT16") in s) == ((V14_DT + "UINT16") in s) for s in storage),
             all(((V14_DT + "BOOL") in s) == ((V14_DT + "FLOAT8_E5M2") in s) == ((V14_DT + "UINT8") in s) for s in storage),
             all(((V14_DT + "INT64") in p[0]) == ((V14_DT + "INT64") in p[1]) for p in got["pairs"]),
             any(((V14_DT + "BOOL") in p[0]) != ((V14_DT + "BOOL") in p[1]) for p in got["pairs"]),
             any(((V14_DT + "BOOL") in p[0]) and ((V14_DT + "BOOL") not in p[1]) for p in got["pairs"]),
             any(((V14_DT + "BOOL") in p[1]) and ((V14_DT + "BOOL") not in p[0]) for p in got["pairs"])),
            (True, True, True, True, True, True))
    c.check("v14 T1 vulkan: the lists are run-time valued (the guards read the device), atomicTypes is the one constant the "
            "builder writes, and no list statement is left unexecuted",
            (got["storageStatic"], got["computeStatic"], got["atomicTypes"], got["unexecuted"]),
            (False, False, (True, (V14_DT + "INT32", V14_DT + "UINT32")), []))
    c.check("v14 T1 vulkan: the sample that is the device with every guard true is no contradiction (a path gives its lists), "
            "the sample with BFLOAT16 but not INT16 / UINT16 is, and the summary line counts no unexecuted list statement",
            (got["contradicted"], got["summary"]),
            ([("vulkan", "vulkan:bf16-without-int16")],
             "sample contradictions (SAMPLE_CONTRADICTS_REGISTERED): 1 (vulkan 1); list mutations not executed "
             "(LIST_MUTATION_UNEXECUTED): 0"))
    with v14_fix_off():
        old = v14_vulkan_probe()
    c.check("v14 T1 vulkan: fixture discrimination: the reader before v14 skipped the insert statements, so only the two push_back "
            "guards (HALF, DOUBLE) shape the lists (4 list pairs of the 128), no path has the BFLOAT16 / INT64 / BOOL ... types, "
            "the full-device sample is wrongly a contradiction, and the paths differ from the builder's",
            (old["pairs"] == want_pairs, len(old["pairs"]),
             any((V14_DT + "BFLOAT16") in p[0] or (V14_DT + "INT64") in p[0] or (V14_DT + "BOOL") in p[0] for p in old["pairs"]),
             ("vulkan", "vulkan:full") in old["contradicted"]), (False, 4, False, True))


V14_FORMS_REL = "libnd4j/include/graph/cpu/QuxForms.cpp"


def v14_body(lines, p, indent="  "):
    return "".join("%s%s\n" % (indent, l.replace("@P@", p)) for l in lines)


def v14_inline(name, lines, p="profile"):
    """A registering function whose own statements build the profile `p` (the reader's statement-events path)."""
    return ("void register_%s(bool a, bool b) {\n  kernelspec::DeviceProfile %s;\n  %s.deviceId = \"%s\";\n%s"
            "  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, %s);\n}\n\n") % (
                name, p, p, name, v14_body(lines, p), p)


def v14_callee(name, lines, alias="device"):
    """A registering function that hands its profile to `apply_<name>(a, b, DeviceProfile& <alias>)`, whose statements build
    it under another name (the reader's interpreted-callee path)."""
    return ("void apply_%s(bool a, bool b, kernelspec::DeviceProfile& %s) {\n%s}\n\n"
            "void register_%s(bool a, bool b) {\n  kernelspec::DeviceProfile profile;\n  profile.deviceId = \"%s\";\n"
            "  apply_%s(a, b, profile);\n  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);\n}\n\n") % (
                name, alias, v14_body(lines, alias), name, name, name)


def v14_source(forms, helpers=""):
    """The registration file of `forms` [(name, statements)]: per form an inline registration `<name>_inline` and one through a
    callee, `<name>_callee`, with the same statements (`@P@` is the profile's name in each)."""
    text = helpers
    for name, lines in forms:
        text += v14_inline(name + "_inline", lines) + v14_callee(name + "_callee", lines)
    return text


# Every list form the reader executes, applied to one profile: the lists after them are fully known.
V14_PLAIN = (
    "@P@.storageTypes = {DataType::FLOAT32};",
    "@P@.storageTypes.insert(@P@.storageTypes.end(), {DataType::INT32, DataType::UINT32});",
    "@P@.storageTypes.insert(@P@.storageTypes.begin(), DataType::HALF);",
    "@P@.storageTypes.insert(@P@.storageTypes.cend(), DataType::INT16);",
    "@P@.storageTypes.emplace(@P@.storageTypes.end(), DataType::UINT16);",
    "@P@.storageTypes.emplace_back(DataType::INT8);",
    "@P@.computeTypes.assign({DataType::FLOAT32, DataType::HALF});",
    "@P@.computeTypes.insert(@P@.computeTypes.end(), 2, DataType::DOUBLE);",
    "@P@.computeTypes.insert(@P@.computeTypes.end(), @P@.storageTypes.begin(), @P@.storageTypes.end());",
    "@P@.atomicTypes.push_back(DataType::INT32);",
    "@P@.atomicTypes.clear();",
    "@P@.atomicTypes.insert(@P@.atomicTypes.end(), {DataType::UINT32});",
    "@P@.matrixUnitTypes.assign(3, DataType::HALF);",
    "@P@.quantizedFormats.push_back(QuantFormat::GGML_Q4_0);",
    "@P@.quantizedFormats.insert(@P@.quantizedFormats.begin(), QuantFormat::NONE);",
)
V14_PLAIN_WANT = {
    "storageTypes": tuple(V14_DT + t for t in ("HALF", "FLOAT32", "INT32", "UINT32", "INT16", "UINT16", "INT8")),
    "computeTypes": tuple(V14_DT + t for t in ("FLOAT32", "HALF", "DOUBLE", "DOUBLE", "HALF", "FLOAT32", "INT32", "UINT32",
                                               "INT16", "UINT16", "INT8")),
    "atomicTypes": (V14_DT + "UINT32",),
    "matrixUnitTypes": (V14_DT + "HALF",) * 3,
    "quantizedFormats": ("QuantFormat::NONE", "QuantFormat::GGML_Q4_0"),
}
# Under guards the reader cannot decide: one path with the statement, one without.
V14_GUARDED = (
    "if (a) @P@.storageTypes.insert(@P@.storageTypes.end(), {DataType::INT64});",
    "if (b) {",
    "  @P@.computeTypes.insert(@P@.computeTypes.begin(), {DataType::BOOL, DataType::INT8});",
    "}",
)
V14_APIS = (
    '@P@.apis.push_back({"form.api", 1});',
    '@P@.apis.emplace_back("form.api", 2);',
    '@P@.apis.insert(@P@.apis.end(), {{"form.api", 3}, {"form.api", 4}});',
    '@P@.apis.emplace(@P@.apis.end(), "form.api", 5);',
    'if (a) @P@.apis.push_back({"form.api", 6});',
)
V14_LOOP = (
    "@P@.storageTypes = {DataType::FLOAT32};",
    "for (DataType t : kTypes) {",
    "  @P@.storageTypes.insert(@P@.storageTypes.end(), {t});",
    "}",
)
V14_MATRIX = (
    "if (a) @P@.matrixUnitTypes.insert(@P@.matrixUnitTypes.end(), {DataType::HALF});",
)


def v14_samples():
    """canonicalProfiles branch whose two samples apply V14_PLAIN: `first` as a local variable, the second as the element
    profiles[1] of the list (an item the list builds from a call, as hostSample(..) is in the tree)."""
    return ('  if (engine == kEngineNnapi) {\n    DeviceProfile first;\n    first.deviceId = "sample:first";\n'
            + v14_body(V14_PLAIN, "first", "    ")
            + '    profiles = {first, blankSample("sample:second")};\n'
            + v14_body(V14_PLAIN, "profiles[1]", "    ") + "  }\n")


def v14_members(rec, members):
    return dict((m, (rec["key"][m]["static"], rec["key"][m]["value"])) for m in members)


def v14_forms_probe():
    forms = [("plain", V14_PLAIN), ("guarded", V14_PLAIN + V14_GUARDED), ("apis", V14_APIS),
             ("assign", ('@P@.apis.push_back({"form.api", 1});', '@P@.apis.assign({{"form.api", 7}});')),
             ("clear", ('@P@.apis.push_back({"form.api", 1});', "@P@.apis.clear();", '@P@.apis.push_back({"form.api", 8});')),
             ("loop", V14_LOOP), ("matrix", V14_MATRIX)]
    declared = v14_declared(v14_files({V14_FORMS_REL: v14_source(forms, "extern DataType kTypes[];\n\n")}, v14_samples()))
    out = {"unexecuted": [(r["field"], r["where"]) for r in declared["unexecutedListMutations"]]}
    for path in ("inline", "callee"):
        plain = v14_reg(declared, "acl", "plain_" + path)
        guarded = v14_reg(declared, "acl", "guarded_" + path)
        out[path] = {
            "plain": v14_members(plain, V14_PLAIN_WANT),
            "guarded": v14_pairs(guarded, "storageTypes", "computeTypes"),
            "guardedStatic": [guarded["key"][m]["static"] for m in ("storageTypes", "computeTypes", "atomicTypes")],
            "apis": [(e["api"], e["revision"], bool(e["guards"])) for e in v14_reg(declared, "acl", "apis_" + path)["apis"]],
            "assign": [(e["api"], e["revision"], bool(e["guards"])) for e in v14_reg(declared, "acl", "assign_" + path)["apis"]],
            "clear": [(e["api"], e["revision"]) for e in v14_reg(declared, "acl", "clear_" + path)["apis"]],
            "apisRuntime": [v14_reg(declared, "acl", n + "_" + path).get("apisRuntime") is not None
                            for n in ("apis", "assign", "clear")],
            "loop": v14_members(v14_reg(declared, "acl", "loop_" + path), ("storageTypes",)),
            "matrix": (lambda f: (f["value"], f["reason"], "if (a)" in f["guards"]))(
                v14_reg(declared, "acl", "matrix_" + path)["fields"]["matrixUnitTypes"])}
    for pid in ("sample:first", "sample:second"):
        out[pid] = v14_members(v14_sample(declared, "nnapi", pid), V14_PLAIN_WANT)
    return out


def case_v14_executed_forms(c):
    """v14 T1: every list statement form the tree uses (and the forms of the same statements the reader can follow) is
    executed, in the registering function (statement events), in a callee that takes the profile by reference under another name
    (the interpreter) and in a canonical sample (the local variable and the profiles[N] element): `insert` at end() / begin() /
    cend() of one value, a braced list, a count and a value or an iterator range of a list it knows, `emplace`, `emplace_back`,
    `assign`, `clear`, and on `apis` the same with entries; under a guard the reader cannot decide the statement is one path."""
    want_plain = dict((m, (True, v)) for m, v in V14_PLAIN_WANT.items())
    s, comp = V14_PLAIN_WANT["storageTypes"], V14_PLAIN_WANT["computeTypes"]
    bi = (V14_DT + "BOOL", V14_DT + "INT8")
    want_guarded = sorted(set([(s, comp), (s + (V14_DT + "INT64",), comp), (s, bi + comp),
                               (s + (V14_DT + "INT64",), bi + comp)]), key=repr)
    want_apis = [("form.api", n, n == 6) for n in range(1, 7)]
    got = v14_forms_probe()
    for path in ("inline", "callee"):
        g = got[path]
        where = "the registering function's own statements" if path == "inline" else "a callee taking the profile as `device`"
        c.check("v14 T1 forms (%s): every unguarded form leaves the exact lists (insert at end / begin / cend, a braced list, "
                "emplace, emplace_back, assign of a braced list and of a count and a value, an iterator range of a list the "
                "reader knows, clear, push_back): %s" % (path, where), g["plain"], want_plain)
        c.check("v14 T1 forms (%s): under `if (a)` / `if (b) { .. }` the insert is one path of two: four storage / compute "
                "list pairs, the lists run-time valued, the unguarded atomicTypes still a constant" % path,
                (g["guarded"], g["guardedStatic"]), (want_guarded, [False, False, True]))
        c.check("v14 T1 forms (%s): `apis`: push_back, emplace_back, insert(end(), {{..}, {..}}), emplace(end(), name, "
                "revision) are entries in order, the guarded one carrying its guard; assign({..}) replaces the list; clear() "
                "then push_back leaves one entry; none of them is a run-time apis" % path,
                (g["apis"], g["assign"], g["clear"], g["apisRuntime"]),
                (want_apis, [("form.api", 7, False)], [("form.api", 8)], [False, False, False]))
        c.check("v14 T1 forms (%s): an insert in a loop the reader cannot count is a named condition (the list is not a constant), "
                "as a push_back in one always was" % path, g["loop"], {"storageTypes": (False, None)})
        c.check("v14 T1 forms (%s): the capability fact MATRIX_UNIT (= !matrixUnitTypes.empty()) follows an insert under a guard: "
                "run-time valued, non-empty under that guard (not the `no matrix unit` the empty default says)" % path,
                g["matrix"], (None, "matrixUnitTypes non-empty", True))
    c.check("v14 T1 forms: the same forms in a canonical sample: the local variable `first` and the element profiles[1] end with the "
            "exact lists",
            (got["sample:first"], got["sample:second"]), (want_plain, want_plain))
    c.check("v14 T1 forms: every form above is executed: no list statement is reported as not executed",
            got["unexecuted"], [])
    with v14_fix_off():
        old = v14_forms_probe()
    c.check("v14 T1 forms: fixture discrimination: before v14 the insert / emplace / assign forms were skipped, so the lists, the "
            "guarded paths, the apis entries, the loop and MATRIX_UNIT all differ from what the statements compute, on both paths "
            "and in the samples",
            (old["inline"]["plain"] != want_plain, old["callee"]["plain"] != want_plain,
             old["inline"]["guarded"] != want_guarded, old["callee"]["guarded"] != want_guarded,
             old["inline"]["apis"] != want_apis, old["callee"]["apis"] != want_apis,
             old["inline"]["assign"] != [("form.api", 7, False)], old["callee"]["assign"] != [("form.api", 7, False)],
             old["inline"]["loop"] != {"storageTypes": (False, None)}, old["callee"]["loop"] != {"storageTypes": (False, None)},
             old["inline"]["matrix"] != (None, "matrixUnitTypes non-empty", True),
             old["callee"]["matrix"] != (None, "matrixUnitTypes non-empty", True),
             old["sample:first"] != want_plain, old["sample:second"] != want_plain),
            (True,) * 14)


V14_UNEXEC_REL = "libnd4j/include/graph/cpu/QuxUnexecuted.cpp"
V14_UNEXEC_HELPERS = "void growTypes(std::vector<DataType>& types) { types.push_back(DataType::HALF); }\n\n"
# (name, statements, field, the statement the reader reports (its first line), why (a part of the reason), the statement's text)
# Every one changes (or may change) a list member in a form the reader does not execute: the member is UNDECIDABLE on the paths the
# statement is on, and the statement is listed with its file:line.
V14_UNEXEC = (
    ("resize", ("@P@.storageTypes.resize(2);",), "storageTypes", "@P@.storageTypes.resize(2);",
     "the method `resize` is not a form this reader executes", "@P@.storageTypes.resize(2);"),
    ("erase", ("@P@.storageTypes.erase(@P@.storageTypes.begin());",), "storageTypes",
     "@P@.storageTypes.erase(@P@.storageTypes.begin());", "the method `erase` is not a form this reader executes",
     "@P@.storageTypes.erase(@P@.storageTypes.begin());"),
    ("pop", ("@P@.storageTypes.pop_back();",), "storageTypes", "@P@.storageTypes.pop_back();",
     "the method `pop_back` is not a form this reader executes", "@P@.storageTypes.pop_back();"),
    ("swap", ("std::vector<DataType> other;", "@P@.storageTypes.swap(other);"), "storageTypes", "@P@.storageTypes.swap(other);",
     "the method `swap` is not a form this reader executes", "@P@.storageTypes.swap(other);"),
    ("sort", ("std::sort(@P@.storageTypes.begin(), @P@.storageTypes.end());",), "storageTypes",
     "std::sort(@P@.storageTypes.begin()", "an iterator of the list is handed to `sort(...)`",
     "std::sort(@P@.storageTypes.begin(), @P@.storageTypes.end());"),
    ("element", ("@P@.storageTypes[0] = DataType::HALF;",), "storageTypes", "@P@.storageTypes[0] = DataType::HALF;",
     "an element of the list is assigned", "@P@.storageTypes[0] = DataType::HALF;"),
    ("back", ("@P@.storageTypes.back() = DataType::HALF;",), "storageTypes", "@P@.storageTypes.back() = DataType::HALF;",
     "an element of the list is assigned through `back()`", "@P@.storageTypes.back() = DataType::HALF;"),
    ("reference", ("auto& types = @P@.storageTypes;", "types.push_back(DataType::HALF);"), "storageTypes",
     "auto& types = @P@.storageTypes;", "a non-const reference or pointer is bound to the list",
     "auto& types = @P@.storageTypes;"),
    ("address", ("std::vector<DataType>* types = &@P@.storageTypes;",), "storageTypes",
     "std::vector<DataType>* types = &@P@.storageTypes;", "the address of the list is taken",
     "std::vector<DataType>* types = &@P@.storageTypes;"),
    ("helper", ("growTypes(@P@.storageTypes);",), "storageTypes", "growTypes(@P@.storageTypes);",
     "the list is handed to `growTypes(...)` (argument 1), which this reader does not know to only read it",
     "growTypes(@P@.storageTypes);"),
    ("middle", ("@P@.storageTypes.insert(@P@.storageTypes.begin() + 1, DataType::HALF);",), "storageTypes",
     "@P@.storageTypes.insert(@P@.storageTypes.begin() + 1", "is not the begin() or end() of `@P@.storageTypes`",
     "@P@.storageTypes.insert(@P@.storageTypes.begin() + 1, DataType::HALF);"),
    ("compound", ("@P@.storageTypes += extra;",), "storageTypes", "@P@.storageTypes += extra;",
     "a compound assignment (`+=`) is not a form this reader executes", "@P@.storageTypes += extra;"),
    ("rangefor", ("for (auto& t : @P@.storageTypes) {", "  t = DataType::HALF;", "}"), "storageTypes",
     "for (auto& t : @P@.storageTypes) {", "a range-for binds a non-const reference to the elements",
     "for (auto& t : @P@.storageTypes)"),
    ("count", ("@P@.storageTypes.assign(a ? 2 : 3, DataType::HALF);",), "storageTypes",
     "@P@.storageTypes.assign(a ? 2 : 3", "the count does not fold to a small integer",
     "@P@.storageTypes.assign(a ? 2 : 3, DataType::HALF);"),
    ("copy", ("std::vector<DataType> other;", "@P@.storageTypes.assign(other.begin(), other.end());"), "storageTypes",
     "@P@.storageTypes.assign(other.begin()", "are not a list this reader knows",
     "@P@.storageTypes.assign(other.begin(), other.end());"),
    ("chained", ("@P@.computeTypes = @P@.storageTypes = {DataType::HALF};",), "storageTypes",
     "@P@.computeTypes = @P@.storageTypes = {DataType::HALF};", "an assignment inside an expression",
     "@P@.computeTypes = @P@.storageTypes = {DataType::HALF};"),
    ("apisbegin", ('@P@.apis.insert(@P@.apis.begin(), {"x.api", 1});',), "apis", '@P@.apis.insert(@P@.apis.begin(), {"x.api", 1});',
     "is not the end() of `@P@.apis`", '@P@.apis.insert(@P@.apis.begin(), {"x.api", 1});'),
    ("apiserase", ("@P@.apis.erase(@P@.apis.begin());",), "apis", "@P@.apis.erase(@P@.apis.begin());",
     "the method `erase` is not a form this reader executes", "@P@.apis.erase(@P@.apis.begin());"),
    ("guarded", ("@P@.storageTypes = {DataType::FLOAT32};", "if (a) @P@.storageTypes.resize(2);"), "storageTypes",
     "if (a) @P@.storageTypes.resize(2);", "the method `resize` is not a form this reader executes",
     "@P@.storageTypes.resize(2);"),
)


def v14_unexec_text():
    return v14_source([(n, lines) for n, lines, _f, _s, _w, _t in V14_UNEXEC], V14_UNEXEC_HELPERS)


def v14_unexec_probe():
    text = v14_unexec_text()
    declared = v14_declared(v14_files({V14_UNEXEC_REL: text}))
    out = {"declared": declared}
    for name, lines, field, flagged, why, stmt in V14_UNEXEC:
        for path, p in (("inline", "profile"), ("callee", "device")):
            rec = v14_reg(declared, "acl", "%s_%s" % (name, path))
            anchor = ("void register_%s_inline(" if path == "inline" else "void apply_%s_callee(") % name
            where = "%s:%d" % (V14_UNEXEC_REL, v14_line(text, anchor, flagged.replace("@P@", p)))
            records = rec.get("unexecuted", [])
            out[(name, path)] = {
                "undecided": rec.get("apisRuntime") is not None if field == "apis" else not rec["key"][field]["static"],
                "everyPathAny": all((v.get("apis") if field == "apis" else v.get(field)) is None for v in rec["variants"]),
                "paths": v14_pairs(rec, field),
                "records": [(r["field"], r["where"], r["text"]) for r in records],
                "whyFound": [why.replace("@P@", p) in r["reason"] for r in records],
                "guards": [r["guards"] for r in records],
                "wantRecords": [(field, where, stmt.replace("@P@", p))]}
    return out


def case_v14_unexecuted_forms(c):
    """v14 T1, fail closed: a statement that changes a list member in a form the reader does not execute (resize, erase, pop_back,
    swap, a sort, an element assigned, a reference / pointer / helper that may change the list, an insert at a position other than
    begin() / end(), a compound or chained assignment, a range-for with a reference, a count that does not fold, an
    iterator range of a list it does not know; on apis the begin() insert and erase) makes the member UNDECIDABLE on its paths (the
    profileKey member run-time valued, every path any) and is kept with its file:line and text, in the registering function and in a
    callee alike; under a guard only the paths the statement is on lose the member."""
    got = v14_unexec_probe()
    for name, lines, field, flagged, why, stmt in V14_UNEXEC:
        for path in ("inline", "callee"):
            g = got[(name, path)]
            # a statement under a guard (or in a loop body the interpreter takes as a guard) is on some paths only: the paths it is
            # not on keep the list
            some = name == "guarded" or (name, path) == ("rangefor", "callee")
            c.check("v14 T1 fail closed (%s, %s): `%s` is UNDECIDABLE%s, listed once with its file:line and text, the reason naming "
                    "the form" % (name, path, field, " on the paths the statement is on" if some else ""),
                    (g["undecided"], g["everyPathAny"], sorted(g["paths"], key=repr) if some else None, g["records"],
                     g["whyFound"]),
                    (True, not some, sorted([(None,), (("DataType::FLOAT32",),)] if name == "guarded" else [(None,), ((),)],
                                            key=repr) if some else None, g["wantRecords"], [True]))
    guarded = got[("guarded", "inline")]
    c.check("v14 T1 fail closed: the guard of a guarded statement is kept with it (the path that runs it lost the list, the path "
            "that does not keeps it)",
            ("if (a)" in guarded["guards"][0], "if (a)" in got[("guarded", "callee")]["guards"][0]), (True, True))
    declared = got["declared"]
    want_all = sorted(r for g in got.values() if isinstance(g, dict) and "wantRecords" in g for r in g["wantRecords"])
    n = len(want_all)
    agg = declared["unexecutedListMutations"]
    c.check("v14 T1 fail closed: the reader's aggregate lists every statement once (%d: each form in the registering function and "
            "in its callee), with the profiles that build it" % n,
            (sorted((r["field"], r["where"], r["text"]) for r in agg), len(agg),
             all(r["profiles"] and r["profiles"][0]["engine"] == "acl" for r in agg)), (want_all, n, True))
    lines = cj.profile_table_lines(declared)
    prefix = "list mutation not executed (LIST_MUTATION_UNEXECUTED): "
    shown = [l for l in lines if l.startswith(prefix)]
    c.check("v14 T1 fail closed: `profiles` prints one line per statement (field, text, file:line, reason) and the summary line "
            "counts them",
            (len(shown), all(sum(1 for l in shown if l.startswith("%s%s `%s` (%s)" % (prefix, f, t, w))) == 1
                             for f, w, t in want_all),
             lines[-1].endswith("; list mutations not executed (LIST_MUTATION_UNEXECUTED): %d" % n)), (n, True, True))
    doc = cj.profiles_document(declared)
    one = next(p for p in doc["engines"]["acl"]["registered"] if p["id"] == "resize_inline")
    c.check("v14 T1 fail closed: the JSON document carries the counter, every statement with its file:line, and per profile its own "
            "statements and its paths (the lists any)",
            (doc["counters"]["LIST_MUTATION_UNEXECUTED"], sorted((r["field"], r["where"], r["text"])
                                                                 for r in doc["unexecutedListMutations"]) == want_all,
             [(r["field"], r["where"]) for r in one["unexecuted"]] == [(r["field"], r["where"]) for r in agg
                                                                      if r["text"] == "profile.storageTypes.resize(2);"
                                                                      and r["profiles"][0]["profile"] == "resize_inline"],
             all(v["storageTypes"] is None for v in one["variants"]), json.loads(json.dumps(doc)) == doc),
            (n, True, True, True, True))
    with tempfile.TemporaryDirectory() as repo:
        repo = os.path.realpath(repo)
        tree(repo, v14_files({V14_UNEXEC_REL: v14_unexec_text()}))
        out_json = os.path.join(repo, "profiles.json")
        out, saved = io.StringIO(), sys.stdout
        sys.stdout = out
        try:
            code = cj.main(["--repo", repo, "profiles", "--json", out_json])
        finally:
            sys.stdout = saved
            cj._PROFILE_CACHE.pop(repo, None)
        with open(out_json) as f:
            written = json.load(f)
    c.check("v14 T1 fail closed: `profiles --json FILE` prints the table with the counter and writes the document with it",
            (code, out.getvalue().rstrip("\n").split("\n")[-1].endswith("list mutations not executed (LIST_MUTATION_UNEXECUTED): "
                                                                      "%d" % n),
             written["counters"]["LIST_MUTATION_UNEXECUTED"], len(written["unexecutedListMutations"])), (0, True, n, n))
    rf = cj.parse_row_facts(xc_facts())
    cen = cj.parse_census(xc_census().split("\n"))
    ms = {"laneA": models()["laneA"]}
    rows = cj.join_rows(rf, ms, None, cen.expected)
    full = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None, None, declared)
    base = cj.crosscheck(rows, ms, cen, rf, xc_decl(), None)
    text = cj.render_crosscheck(full)
    c.check("v14 T1 fail closed: the crosscheck report carries the statements (JSON data, none without declared profiles) and the "
            "rendering counts them and prints each with its file:line",
            (len(full["unexecutedListMutations"]), "unexecutedListMutations" in base,
             "LIST_MUTATION_UNEXECUTED: %d (a statement that changes a DeviceProfile list member" % n in text,
             all("  %s `%s` (%s)" % (f, t, w) in text for f, w, t in want_all),
             json.loads(json.dumps(full))["unexecutedListMutations"][0]["where"].startswith(V14_UNEXEC_REL + ":")),
            (n, False, True, True, True))
    with v14_fix_off():
        old = v14_unexec_probe()
    forms = [(name, path) for name, *_ in V14_UNEXEC for path in ("inline", "callee")]
    c.check("v14 T1 fail closed: fixture discrimination: before v14 none of these statements was noticed: no member is UNDECIDABLE, "
            "no statement is kept, the aggregate is empty (the counter would read 0) -- for every form on both paths",
            ([f for f in forms if old[f]["undecided"] or old[f]["records"]], old["declared"]["unexecutedListMutations"]),
            ([], []))


V14_READS_REL = "libnd4j/include/graph/cpu/QuxReads.cpp"
V14_READS = (
    "@P@.storageTypes = {DataType::FLOAT32, DataType::INT32};",
    "std::vector<DataType> other;",
    "std::vector<DataType> copy = @P@.storageTypes;",
    "const bool found = std::find(@P@.storageTypes.begin(), @P@.storageTypes.end(), DataType::HALF) != @P@.storageTypes.end();",
    "const size_t count = @P@.storageTypes.size();",
    "const bool none = @P@.storageTypes.empty();",
    "const bool same = @P@.storageTypes == @P@.computeTypes;",
    "const bool listed = containsType(@P@.storageTypes, DataType::HALF);",
    "const DataType first = @P@.storageTypes.front();",
    "@P@.storageTypes.reserve(8);",
    "@P@.storageTypes.shrink_to_fit();",
    "for (DataType t : @P@.storageTypes) {",
    "  use(t);",
    "}",
    "for (const auto& t : @P@.storageTypes) {",
    "  use(t);",
    "}",
    "for (size_t i = 0; i < @P@.storageTypes.size(); ++i) {",
    "  use(@P@.storageTypes[i]);",
    "}",
    "for (auto it = @P@.storageTypes.cbegin(); it != @P@.storageTypes.cend(); ++it) {",
    "  use(*it);",
    "}",
    "if (@P@.storageTypes.empty()) {",
    "  @P@.computeTypes.push_back(DataType::HALF);",
    "}",
)


@contextlib.contextmanager
def v14_flag_everything():
    """An over-strict reader: every reference to a list that is a read or a capacity call is reported as a form it does not
    execute.  The reads fixture must fail with it, as the fail-closed fixture fails with v14_fix_off()."""
    classify = cj._ProfileReader.classify_list_ref

    def strict(self, code, lo, o, e, hi, statement):
        occ = classify(self, code, lo, o, e, hi, statement)
        if occ["kind"] in ("read", "noop"):
            return {"kind": "unexecuted", "why": "flag everything"}
        return occ

    cj._ProfileReader.classify_list_ref = strict
    try:
        yield
    finally:
        cj._ProfileReader.classify_list_ref = classify


def v14_reads_probe():
    forms = [("reads", V14_READS)]
    declared = v14_declared(v14_files({V14_READS_REL: v14_source(forms, "void use(DataType type) {}\n\n")}))
    out = {"unexecuted": [(r["field"], r["where"]) for r in declared["unexecutedListMutations"]]}
    for path in ("inline", "callee"):
        rec = v14_reg(declared, "acl", "reads_" + path)
        out[path] = {"storage": (rec["key"]["storageTypes"]["static"], rec["key"]["storageTypes"]["value"]),
                     "compute": sorted(set(v14_pairs(rec, "computeTypes")), key=repr),
                     "records": rec.get("unexecuted", [])}
    return out


def case_v14_reads_are_not_flagged(c):
    """v14 T1: a reference to a list that only reads it is no list mutation: a copy, std::find with begin() / end() and a comparison with
    end(), size() / empty() / front(), `==` with another list, a call of a tree function whose parameter is `const&` or by value,
    reserve / shrink_to_fit, range-for by value or `const&`, a const-iterator loop, an index read.  The list stays what it was, and
    nothing is reported."""
    got = v14_reads_probe()
    want_compute = sorted(set([((), ), ((V14_DT + "HALF",),)]), key=repr)
    for path in ("inline", "callee"):
        g = got[path]
        c.check("v14 T1 reads (%s): the reads change nothing (the list is the constant it was, no statement is reported); the one "
                "push_back under `if (<read>)` is a guarded path as before" % path,
                (g["storage"], g["compute"], g["records"]),
                ((True, (V14_DT + "FLOAT32", V14_DT + "INT32")), want_compute, []))
    c.check("v14 T1 reads: no list statement is reported as not executed in the reads' tree", got["unexecuted"], [])
    with v14_flag_everything():
        strict = v14_reads_probe()
    c.check("v14 T1 reads: fixture discrimination: a reader that reported every read (the over-strict direction) would fail this "
            "fixture: statements reported, the list no longer a constant",
            (strict["unexecuted"] != [], strict["inline"]["storage"] != got["inline"]["storage"],
             strict["callee"]["storage"] != got["callee"]["storage"]), (True, True, True))


V14_ALIAS_REL = "libnd4j/include/graph/cpu/QuxAlias.cpp"
V14_ALIAS_FORMS = (
    ("alias", ("kernelspec::DeviceProfile& other = @P@;", "other.storageTypes.push_back(DataType::HALF);")),
    ("pointer", ("kernelspec::DeviceProfile* other = &@P@;", "other->storageTypes.push_back(DataType::HALF);")),
    ("constalias", ("const kernelspec::DeviceProfile& other = @P@;", "const bool none = other.storageTypes.empty();")),
)


def v14_alias_probe():
    text = v14_source(V14_ALIAS_FORMS)
    declared = v14_declared(v14_files({V14_ALIAS_REL: text}))
    out = {"records": sorted((r["field"], r["where"], r["text"]) for r in declared["unexecutedListMutations"])}
    for name, _lines in V14_ALIAS_FORMS:
        for path in ("inline", "callee"):
            rec = v14_reg(declared, "acl", "%s_%s" % (name, path))
            out[(name, path)] = {
                "storage": (rec["key"]["storageTypes"]["static"], rec["key"]["storageTypes"]["value"]),
                "everyListUndecided": all(not rec["key"][f]["static"] for f in ("storageTypes", "computeTypes", "matrixUnitTypes",
                                                                                  "atomicTypes", "quantizedFormats"))
                                      and rec.get("apisRuntime") is not None,
                "records": [(r["field"], r["where"], r["text"]) for r in rec.get("unexecuted", ())]}
    return out, text


def case_v14_aliases(c):
    """v14 T1: a name the profile goes by.  In a function the interpreter reads (a callee taking the profile by reference) a
    non-const reference or pointer bound to the profile is another name of it: what is done through it is done to the profile
    (`other.storageTypes.push_back(..)`, `other->storageTypes.push_back(..)`); a const one changes nothing.  In the statements a
    function builds a profile with, a statement through such a name is not followed, so the binding makes every list member
    UNDECIDABLE and is kept (one statement, `<every list member>`); the const alias is a read."""
    got, text = v14_alias_probe()
    half = (V14_DT + "HALF",)
    bind = {"alias": "kernelspec::DeviceProfile& other = %s;", "pointer": "kernelspec::DeviceProfile* other = &%s;"}
    want = {}
    for name in ("alias", "pointer"):
        where = "%s:%d" % (V14_ALIAS_REL, v14_line(text, "void register_%s_inline(" % name, bind[name] % "profile"))
        want[(name, "inline")] = {"storage": (False, None), "everyListUndecided": True,
                                  "records": [(cj._EVERY_LIST_MEMBER, where, bind[name] % "profile")]}
        want[(name, "callee")] = {"storage": (True, half), "everyListUndecided": False, "records": []}
    for path in ("inline", "callee"):
        want[("constalias", path)] = {"storage": (True, ()), "everyListUndecided": False, "records": []}
    got_forms = dict((k, v) for k, v in got.items() if k != "records")
    c.check("v14 T1 aliases: the interpreter follows a non-const reference / pointer bound to the profile (the callee's list is "
            "exactly what the statements through it leave); the statements a function builds a profile with do not, so the "
            "binding makes the lists UNDECIDABLE and is kept with its file:line; a const alias is a read, in both",
            got_forms, want)
    c.check("v14 T1 aliases: the aggregate lists the two bindings once each (the callee's are followed, not reported)",
            got["records"], sorted(r for k, v in want.items() for r in v["records"]))
    with v14_fix_off():
        old, _text = v14_alias_probe()
    c.check("v14 T1 aliases: fixture discrimination: before v14 a name other than the profile's own was no name of it, so the "
            "statements through it were skipped without a trace: the lists stay the constants they were, nothing is kept",
            (old[("alias", "inline")]["storage"], old[("alias", "callee")]["storage"], old[("pointer", "callee")]["storage"],
             old["records"]), ((True, ()), (True, ()), (True, ()), []))


V14_LOCAL_REL = "libnd4j/include/graph/cpu/QuxLocalApis.cpp"
V14_LOCAL = '''std::vector<kernelspec::DeviceApi> pushedApis(bool a) {
  std::vector<kernelspec::DeviceApi> apis;
  apis.push_back({"local.api", 1});
  apis.insert(apis.end(), {{"local.api", 2}});
  return apis;
}
std::vector<kernelspec::DeviceApi> plainApis(bool a) {
  std::vector<kernelspec::DeviceApi> apis;
  apis.push_back({"local.api", 1});
  apis.emplace_back("local.api", 2);
  return apis;
}
std::vector<kernelspec::DeviceApi> loopedApis(bool a) {
  std::vector<kernelspec::DeviceApi> apis;
  for (bool x : kFlags) {
    apis.clear();
  }
  apis.push_back({"local.api", 1});
  return apis;
}
void registerPushed(bool a) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "pushed";
  profile.apis = pushedApis(a);
  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);
}
void registerPlain(bool a) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "plain";
  profile.apis = plainApis(a);
  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);
}
void registerLooped(bool a) {
  kernelspec::DeviceProfile profile;
  profile.deviceId = "looped";
  profile.apis = loopedApis(a);
  kernelspec::registerDeviceProfile(kernelspec::kEngineAcl, profile);
}
'''


def v14_local_probe():
    declared = v14_declared(v14_files({V14_LOCAL_REL: V14_LOCAL}))
    out = {}
    for pid in ("pushed", "plain", "looped"):
        rec = v14_reg(declared, "acl", pid)
        out[pid] = ([(e["api"], e["revision"]) for e in rec["apis"]], rec.get("apisRuntime") is not None,
                    cj.profile_key(rec)[1])
    out["records"] = [(r["field"], r["where"], r["text"], [x["origin"] for x in r["profiles"]])
                      for r in declared["unexecutedListMutations"]]
    return out


def case_v14_local_lists(c):
    """v14 T1: a DeviceApi list a value function builds locally (`std::vector<DeviceApi> apis; ..; return apis;`) is fail-closed too:
    a method on it the reader does not execute (insert here) or a `clear()` in a loop it cannot count makes the profile that takes
    the list a run-time `apis` and keeps the statement; a list built with the forms it executes is read exactly."""
    got = v14_local_probe()
    text = V14_LOCAL
    insert_line = v14_line(text, "pushedApis(bool a)", "apis.insert(apis.end()")
    clear_line = v14_line(text, "loopedApis(bool a)", "apis.clear();")
    want = {"pushed": ([], True, ["apis"]), "plain": ([("local.api", 1), ("local.api", 2)], False, []),
            "looped": ([], True, ["apis"]),
            "records": sorted([("apis", "%s:%d" % (V14_LOCAL_REL, insert_line), 'apis.insert(apis.end(), {{"local.api", 2}});',
                                ["value function"]),
                               ("apis", "%s:%d" % (V14_LOCAL_REL, clear_line), "apis.clear();", ["value function"])],
                              key=lambda r: (r[1], r[2]))}
    got["records"] = sorted(got["records"], key=lambda r: (r[1], r[2]))
    c.check("v14 T1 local lists: an insert on a local list, a clear() in a loop the reader cannot count: the profile's apis are "
            "run-time valued (no partial list), each statement is kept with its file:line; the list built with push_back / "
            "emplace_back is read exactly",
            got, want)
    with v14_fix_off():
        old = v14_local_probe()
    c.check("v14 T1 local lists: fixture discrimination: before v14 the insert was skipped (the list was one entry, as if complete) "
            "and the loop's clear() was not looked at: the profiles are not run-time valued, nothing is kept",
            (old["pushed"], old["looped"][1], old["records"]), (([("local.api", 1)], False, []), False, []))


def case_v14_delegation_resolution_section(c):
    """v14 T2: the attribute-resolution section of a prepared delegation is renderable without a chip join (coverage_matrix states
    it when no row-facts file exists): render_delegation_resolution is the very section render_matrix states once after the chip
    sections -- the same lines, the header first and the blank line last -- and a delegation that was not given the central
    describers states nothing (never a header over nothing)."""
    describers = cj.read_region_describers({V13_NEVER_FILE: V13_DESCRIBERS})
    deleg = cj.prepare_delegation(v13_resolution_delegation(), describers)
    section = cj.render_delegation_resolution(deleg)
    header = "## Delegation mappings that never resolve their region, or whose attribute names are undecidable"
    text = cj.render_matrix({"cpu": cj.run_join(parse_ok(), models(), {}, deleg)})
    c.check("v14 T2: render_delegation_resolution renders the section render_matrix states after the chip sections: the same lines "
            "(header first, the blank line last), the backend's counts, one line per NEVER_RESOLVES mapping and per UNDECIDABLE "
            "push site and builder",
            (section[0], section[-1], text.endswith("\n".join(section) + "\n"),
             "- backend `vendorA`: NEVER_RESOLVES 2, UNDECIDABLE 4" in section,
             sum(1 for line in section if line.startswith("  - NEVER_RESOLVES ")),
             sum(1 for line in section if line.startswith("  - UNDECIDABLE "))),
            (header, "", True, True, 2, 3))
    c.check("v14 T2: a delegation not given the central describers (no attributeResolution on a mapping), one with no backend and no "
            "delegation at all state nothing: []",
            (cj.render_delegation_resolution(v13_resolution_delegation()),
             cj.render_delegation_resolution({"format": "coverage-delegation/1", "backends": {}, "unresolved": []}),
             cj.render_delegation_resolution({}), cj.render_delegation_resolution(None)), ([], [], [], []))
    two = cj.prepare_delegation(v13_resolution_delegation(), describers)
    two["backends"]["vendorB"] = dict(two["backends"]["vendorA"])
    both = cj.render_delegation_resolution(two)
    c.check("v14 T2: one section for any number of backends: the header once, one `- backend` line per backend in name order",
            (both.count(header), [line for line in both if line.startswith("- backend ")]),
            (1, ["- backend `vendorA`: NEVER_RESOLVES 2, UNDECIDABLE 4", "- backend `vendorB`: NEVER_RESOLVES 2, UNDECIDABLE 4"]))


V15_FILE = "libnd4j/include/graph/kernelspec/impl/Fx15.cpp"
V15_SOURCE = """enum class OrderKind : uint8_t { FULL_SORT = 0, PAIR_SORT = 1, PAIR_TAD_SORT = 2, TOP_K = 3 };

bool resolve(const DispatchProgramMetadata& region, const std::vector<ProgramApiMapping>& mappings, ResolvedProgramCall& call) {
  return true;
}

// (a) one function describes four keys; the pooling / convolution key is chosen by a guard the later `if (window)` repeats
DispatchProgramMetadata describeShared(int kind, bool window) {
  DispatchProgramMetadata result;
  switch (kind) {
    case 1: {
      result.semantic = "RESAMPLE/1";
      result.attributes = {intsAttribute("method", {1}), intsAttribute("kernel", {1}), intsAttribute("strides", {1}),
                           textAttribute("arithmetic", a)};
      break;
    }
    case 2: {
      result.semantic = window ? "POOL/1" : "CONVOLUTION/1";
      result.attributes = {intsAttribute("kernel", {1}), intsAttribute("strides", {1})};
      if (window) result.attributes.push_back(intsAttribute("pool", {1}));
      break;
    }
    case 3: {
      result.semantic = "SCALAR_FILL/1";
      result.attributes = {intsAttribute("shape", {1}), intsAttribute("blank", {1}), intsAttribute("integer_value", {v})};
      break;
    }
    case 4: {
      result.semantic = "CTC/1";
      result.attributes = {intsAttribute("blank", {1})};
      break;
    }
  }
  return result;
}

// (b) a path that states the pair attribute is a pair sort: its order_kind is one of two ordinals
bool projectOrder(const OrderContract& c, DispatchProgramMetadata& result) {
  const bool pair = c.kind == OrderKind::PAIR_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  result.semantic = "ORDER/1";
  result.attributes = {intsAttribute("order_kind", {static_cast<LongType>(c.kind)}), intsAttribute("axes", {1})};
  if (pair) result.attributes.push_back(intsAttribute("order_pair_storage", {1}));
  return true;
}

bool projectElementwise(const Plan& plan, DispatchProgramMetadata& result) {
  result.semantic = "ELEMENTWISE/1";
  if (plan.activation) {
    result.attributes = {intsAttribute("elementwise_body", {0}), intsAttribute("activation", {1})};
    return true;
  }
  result.attributes = {intsAttribute("elementwise_body", {1}), intsAttribute("unary_op", {2})};
  return true;
}

// (c) two producers of one key: the whole region of an eager helper, and the per-token region of a lane's mapping table
DispatchProgramMetadata wholeContract(const Contract& c) {
  DispatchProgramMetadata result;
  result.semantic = "CONTRACT/1";
  result.attributes = {intsAttribute("transpose", {1}), intsAttribute("tile", {2}), intsAttribute("extent", {2}),
                       intsAttribute("left_address", {3})};
  return result;
}

bool resolveRegions(const std::vector<ProgramApiMapping>& mappings, const Contract& c, DispatchProgramMetadata& region) {
  region.semantic = "CONTRACT/1";
  region.attributes = {intsAttribute("transpose", {1}), intsAttribute("tile", {2})};
  return true;
}

// a counted loop states one name per value of its variable
DispatchProgramMetadata describeLoop(const Contract& c) {
  DispatchProgramMetadata result;
  result.semantic = "LOOP/1";
  result.attributes = {intsAttribute("base", {1})};
  for (size_t k = 0; k < 3; ++k) {
    result.attributes.push_back(intsAttribute("input_aligned_shape_" + std::to_string(k), {1}));
  }
  return result;
}

// a local string that is a ternary of two names states one of them
bool projectBinary(const Stream& a, const Stream& b, DispatchProgramMetadata& result) {
  const bool boundIsA = a.bound;
  const std::string shapeName = boundIsA ? "aligned_shape_1" : "aligned_shape_0";
  result.semantic = "BIN/1";
  result.attributes = {intsAttribute(shapeName, {1})};
  return true;
}

// attribute vectors built by other functions
std::vector<ProgramAttribute> selectAttributes(DataType t) {
  std::vector<ProgramAttribute> attributes = {programText("policy", p), programInts("storage", {1})};
  for (size_t k = 0; k < 2; ++k) {
    attributes.push_back(programInts("input_aligned_shape_" + std::to_string(k), {1}));
  }
  return attributes;
}

bool projectSelect(const Row& r, DispatchProgramMetadata& result) {
  result.semantic = "SEL/1";
  result.attributes = selectAttributes(r.type);
  return true;
}

std::vector<ProgramAttribute> epilogueAttributes(const Epilogue& d) {
  if (!d.recognised()) return {};
  return {integers("epilogue_family", {1}), integers("epilogue_bias", {2})};
}

bool projectEpilogue(const Row& r, DispatchProgramMetadata& result) {
  result.semantic = "EPI/1";
  result.attributes = {intsAttribute("base", {1})};
  for (auto& attribute : epilogueAttributes(r.epilogue)) result.attributes.push_back(std::move(attribute));
  return true;
}

// a key built from literal pieces and a run-time piece names a family of keys
bool resolveView(const Step& step, const std::vector<ProgramApiMapping>& mappings, ResolvedProgramCall& call) {
  DispatchProgramMetadata region;
  const char* name = step.reshape ? "RESHAPE" : "PERMUTE";
  region.semantic = std::string("VIEW/") + name + "/1";
  region.attributes = {intsAttribute("input_shape", {1}), intsAttribute("axes", {1})};
  return resolve(region, mappings, call);
}
"""

V15_BUSY = "DispatchProgramMetadata describeBusy(const Plan& p) {\n  DispatchProgramMetadata result;\n  int n = 0;\n" + "".join(
    "  if (p.a%d) ++n;\n" % i for i in range(14)) + """  result.semantic = "BUSY/1";
  result.attributes = {intsAttribute("only", {1})};
  return result;
}
"""


def v15_with(switch, value, fn):
    """`fn()` with the coverage_join switch `switch` set to `value` (the pre-v15 behaviour of one fix), restored afterwards."""
    old = getattr(cj, switch)
    setattr(cj, switch, value)
    try:
        return fn()
    finally:
        setattr(cj, switch, old)


def v15_mapping(semantic, constraints=(), projections=()):
    return v12_mapping(semantic, [{"name": n, "values": list(v)} for n, v in constraints],
                       [(p, p) for p in projections])


def case_v15_describer_paths(c):
    """v15 R1: a mapping is read against the paths of the describers that can build a region it matches.  (a) only the paths whose
    own semantic is the mapping's; (b) a path the mapping's constraints or projections contradict is dropped; (c) each region
    producer is a describer in its own right, and the lane resolves through the producer its route takes.  Each fix has a switch a
    fixture turns off to prove the fixture fails without it; what stays UNDECIDABLE names the row-level condition."""
    describers = cj.read_region_describers({V15_FILE: V15_SOURCE})

    def read(mapping, family=None):
        return cj.attribute_resolution(mapping, cj.read_region_describers({V15_FILE: V15_SOURCE}), family)

    def state(mapping, family=None):
        r = read(mapping, family)
        return r["state"], r.get("cause")

    conv = v15_mapping("CONVOLUTION/1", projections=("kernel", "strides"))
    pool_ok = v15_mapping("POOL/1", projections=("kernel", "strides", "pool"))
    pool_omits = v15_mapping("POOL/1", projections=("kernel", "strides"))
    fill = v15_mapping("SCALAR_FILL/1", projections=("shape", "blank", "integer_value"))
    ctc = v15_mapping("CTC/1", projections=("blank",))
    maps_a = (conv, pool_ok, pool_omits, fill, ctc)
    c.check("v15 R1 (a): the function that describes four keys is read per key: POOL's `pool`, RESAMPLE's `method` / `arithmetic` "
            "and SCALAR_FILL's `shape` / `integer_value` are not stated by the CONVOLUTION / CTC regions (the guard `window` "
            "correlates the key with the later `if (window)`), so those mappings RESOLVE and a POOL mapping that omits `pool` "
            "NEVER_RESOLVES",
            [state(m) for m in maps_a],
            [("RESOLVES", None), ("RESOLVES", None), ("NEVER_RESOLVES", "OMITS"), ("RESOLVES", None), ("RESOLVES", None)])
    c.check("v15 R1 (a): the omitted name and its describer line are the POOL path's own",
            (read(pool_omits)["attribute"], read(pool_omits)["describer"]),
            ("pool", "%s:%d" % (V15_FILE, V15_SOURCE.split("\n").index(
                "      if (window) result.attributes.push_back(intsAttribute(\"pool\", {1}));") + 1)))
    off = v15_with("R1_SEMANTIC_FILTER", False, lambda: [state(m) for m in maps_a])
    c.check("v15 R1 (a): with the semantic filter off (every path of the function answers for every key: RESAMPLE's path states "
            "the names the CONVOLUTION mapping reads and `arithmetic` besides) the mappings those other paths can reach are "
            "UNDECIDABLE -- the v14 reading; the mappings no other path can match (they project `pool` / `shape`) still resolve",
            [s for s, _cause in off], ["UNDECIDABLE", "RESOLVES", "UNDECIDABLE", "RESOLVES", "UNDECIDABLE"])

    order_sort = v15_mapping("ORDER/1", constraints=[("order_kind", [0])], projections=("axes",))
    order_pair = v15_mapping("ORDER/1", constraints=[("order_kind", [1])], projections=("axes", "order_pair_storage"))
    order_topk = v15_mapping("ORDER/1", constraints=[("order_kind", [3])], projections=("axes",))
    order_bad = v15_mapping("ORDER/1", constraints=[("order_kind", [1])], projections=("axes",))
    order_free = v15_mapping("ORDER/1", projections=("order_kind", "axes"))
    ew_act = v15_mapping("ELEMENTWISE/1", constraints=[("elementwise_body", [0])], projections=("activation",))
    ew_never = v15_mapping("ELEMENTWISE/1", constraints=[("no_such_attribute", [1])], projections=("elementwise_body",))
    maps_b = (order_sort, order_pair, order_topk, order_bad, order_free, ew_act, ew_never)
    c.check("v15 R1 (b): a path the mapping's constraints contradict is dropped -- a sort mapping pinned to FULL_SORT is not blocked "
            "by the pair path's `order_pair_storage` (the path's order_kind is PAIR_SORT / PAIR_TAD_SORT by its guard), a pair "
            "mapping needs it, an unpinned one does not know which path it meets (UNDECIDABLE), a constraint on an attribute no path "
            "states leaves no path (NEVER_RESOLVES, cause CONSTRAINT)", [state(m) for m in maps_b],
            [("RESOLVES", None), ("RESOLVES", None), ("RESOLVES", None), ("NEVER_RESOLVES", "OMITS"),
             ("UNDECIDABLE", "PATH_NAMES"), ("RESOLVES", None), ("NEVER_RESOLVES", "CONSTRAINT")])
    c.check("v15 R1 (b): the pair mapping that omits `order_pair_storage` and the never-matching constraint say why",
            (read(order_bad)["attribute"], read(order_bad)["unconsumed"][0].split(" (")[0],
             "no_such_attribute" in read(ew_never)["blocking"] and "never states" in read(ew_never)["blocking"]),
            ("order_pair_storage", "order_pair_storage", True))
    c.check("v15 R1 (b): what stays UNDECIDABLE names its row-level condition and where the name is stated",
            (read(order_free)["condition"], read(order_free)["attribute"], "reached only when `pair`" in read(order_free)["blocking"]),
            ("resolves iff the region states no `order_pair_storage`", "order_pair_storage", True))
    off = v15_with("R1_PRUNE_CONSTRAINTS", False, lambda: [state(m) for m in maps_b])
    c.check("v15 R1 (b): with the constraint pruning off the pinned mappings are UNDECIDABLE again (the unpinned path blocks them) "
            "and the never-matching constraint is only an omission", off,
            [("UNDECIDABLE", "PATH_NAMES"), ("RESOLVES", None), ("UNDECIDABLE", "PATH_NAMES"), ("UNDECIDABLE", "PATH_NAMES"),
             ("UNDECIDABLE", "PATH_NAMES"), ("UNDECIDABLE", "PATH_NAMES"), ("NEVER_RESOLVES", "OMITS")])

    dense = v15_mapping("CONTRACT/1", projections=("transpose", "tile"))
    whole = v15_mapping("CONTRACT/1", projections=("transpose", "tile", "extent", "left_address"))
    families = ("eager", "graph", None)
    c.check("v15 R1 (c): the region producers are separate describers and `state` is the SLOT one for every family (the producer "
            "that returns the region of the whole dispatch is what a census route is made of): the per-token mapping (it omits "
            "`extent`, `left_address`) NEVER_RESOLVES the slot's region whatever the lane's family, a mapping of the whole region "
            "resolves it on all of them",
            [state(dense, f) for f in families] + [state(whole, f) for f in families],
            [("NEVER_RESOLVES", "OMITS")] * 3 + [("RESOLVES", None)] * 3)
    got = read(dense, "eager")
    c.check("v15 R1 (c): the verdict names the producer it is of and carries one verdict per producer",
            (got["producer"].split("::")[-1], [(p["producer"].split("::")[-1], p["state"]) for p in got["perProducer"]]),
            ("wholeContract", [("wholeContract", "NEVER_RESOLVES"), ("resolveRegions", "RESOLVES")]))
    off = v15_with("R1_PRODUCER_SPLIT", False, lambda: [state(dense, "eager"), state(dense, "graph")])
    c.check("v15 R1 (c): with the producers merged (one describer per key) both are UNDECIDABLE", off,
            [("UNDECIDABLE", "PATH_NAMES"), ("UNDECIDABLE", "PATH_NAMES")])
    both = [read(dense), read(whole)]
    c.check("v16 R1: each producer is read for itself and labelled by it: the per-token mapping NEVER_RESOLVES the slot (SLOT) and "
            "RESOLVES per token (PER_TOKEN); the mapping of the whole region RESOLVES the slot and can never resolve a per-token "
            "region (it projects `extent`, `left_address`, which that region never states)",
            ([(r["slot"]["state"], r["slot"]["producer"].split("::")[-1], r["perToken"]["state"],
               r["perToken"]["producer"].split("::")[-1], r["perToken"].get("cause")) for r in both]),
            [("NEVER_RESOLVES", "wholeContract", "RESOLVES", "resolveRegions", None),
             ("RESOLVES", "wholeContract", "NEVER_RESOLVES", "resolveRegions", "CONSTRAINT")])
    off = v15_with("R1_SLOT_LEVEL", False, lambda: [state(dense, "eager"), state(dense, "graph")])
    c.check("v16 R1 fix off: with the better of the two producers deciding (the reading a graph lane's table gives when the per-token "
            "producer counts as a route) the per-token mapping RESOLVES on a graph lane", off,
            [("NEVER_RESOLVES", "OMITS"), ("RESOLVES", None)])

    loop_ok = v15_mapping("LOOP/1", projections=("base", "input_aligned_shape_0", "input_aligned_shape_1", "input_aligned_shape_2"))
    loop_short = v15_mapping("LOOP/1", projections=("base", "input_aligned_shape_0", "input_aligned_shape_1"))
    c.check("v15 R1: a counted loop states one exact name per value of its variable (the mapping that omits the last NEVER_RESOLVES)",
            (state(loop_ok), state(loop_short), read(loop_short)["attribute"]),
            (("RESOLVES", None), ("NEVER_RESOLVES", "OMITS"), "input_aligned_shape_2"))
    bin_both = v15_mapping("BIN/1", projections=("aligned_shape_0", "aligned_shape_1"))
    bin_one = v15_mapping("BIN/1", projections=("aligned_shape_0",))
    names = sorted(sorted(p["names"]) for p in cj.read_region_describers({V15_FILE: V15_SOURCE})["BIN/1"]["producers"][0]["paths"])
    c.check("v15 R1: a local string defined as a ternary of two names states one of them per path (the paths agree with the guard "
            "the ternary reads): the mapping of one of them resolves for that path, a mapping that projects both can match "
            "neither; with the projection pruning off the first meets the other path too (UNDECIDABLE, with the condition)",
            (names, state(bin_both), state(bin_one),
             v15_with("R1_PRUNE_CONSTRAINTS", False, lambda: read(bin_one)["condition"])),
            ([["aligned_shape_0"], ["aligned_shape_1"]], ("NEVER_RESOLVES", "CONSTRAINT"), ("RESOLVES", None),
             "resolves iff the region states no `aligned_shape_1`"))
    sel_ok = v15_mapping("SEL/1", projections=("policy", "storage", "input_aligned_shape_0", "input_aligned_shape_1"))
    sel_short = v15_mapping("SEL/1", projections=("policy", "storage", "input_aligned_shape_0"))
    epi_all = v15_mapping("EPI/1", projections=("base", "epilogue_family", "epilogue_bias"))
    epi_base = v15_mapping("EPI/1", projections=("base",))
    c.check("v15 R1: the attribute vector another function builds is read through the call (`result.attributes = f(...)`, `for (auto& a : "
            "f(...)) result.attributes.push_back(std::move(a))`): every name of each of its returns is the region's",
            (state(sel_ok), state(sel_short), state(epi_all), state(epi_base), read(epi_base)["condition"]),
            (("RESOLVES", None), ("NEVER_RESOLVES", "OMITS"), ("RESOLVES", None), ("UNDECIDABLE", "PATH_NAMES"),
             "resolves iff the region states none of `epilogue_bias`, `epilogue_family`"))
    view_ok = v15_mapping("VIEW/RESHAPE/1", projections=("input_shape", "axes"))
    view_short = v15_mapping("VIEW/PERMUTE/1", projections=("input_shape",))
    c.check("v15 R1: a key built from literal pieces and a run-time piece (`std::string(\"VIEW/\") + name + \"/1\"`) describes the whole "
            "family of keys it matches: only a producer that takes the lane's mapping table builds it, so the SLOT reading has no "
            "producer to read (UNDECIDABLE, never refuted from a producer nobody read) and the PER_TOKEN reading is the mapping's",
            ([state(m, "graph") for m in (view_ok, view_short)],
             [(read(m, "graph")["perToken"]["state"], read(m, "graph")["perToken"].get("cause")) for m in (view_ok, view_short)]),
            ([("UNDECIDABLE", "NO_SLOT_PRODUCER")] * 2, [("RESOLVES", None), ("NEVER_RESOLVES", "OMITS")]))

    busy = {"libnd4j/include/graph/kernelspec/impl/Busy.cpp": V15_BUSY}
    got = cj.read_region_describers(busy)["BUSY/1"]["producers"][0]
    c.check("v15 R1: fourteen independent guards no later guard reads leave one path (a restriction nothing reads is dropped)",
            (got["failed"], len(got["paths"])), (None, 1))
    got = v15_with("R1_PRUNE_DEAD_RESTRICTIONS", False, lambda: cj.read_region_describers(busy)["BUSY/1"]["producers"][0])
    c.check("v15 R1: without dropping dead restrictions the same function exceeds the path budget and is read by the v14 reader "
            "(cause LEGACY)", (got["failed"] is not None and "distinct states" in got["failed"],
                               cj.attribute_resolution(v15_mapping("BUSY/1", projections=("only",)),
                                                       v15_with("R1_PRUNE_DEAD_RESTRICTIONS", False,
                                                                lambda: cj.read_region_describers(busy)))["cause"]),
            (True, "LEGACY"))

    deleg = {"format": "coverage-delegation/1", "backends": {
        "eagerA": {"family": "eager", "engine": None, "mappings": [dict(dense, source="m.cpp:1"), dict(whole, source="m.cpp:2")]},
        "graphA": {"family": "graph", "engine": "x", "mappings": [dict(dense, source="m.cpp:1")]}}}
    cj.prepare_delegation(deleg, describers)
    c.check("v15 R1: prepare_delegation reads each mapping against the SLOT producer for every backend (an eager helper and a graph "
            "lane read the per-token mapping alike); the PER_TOKEN reading is kept beside it",
            ([m["attributeResolution"]["state"] for m in deleg["backends"]["eagerA"]["mappings"]],
             [m["attributeResolution"]["state"] for m in deleg["backends"]["graphA"]["mappings"]],
             [m["attributeResolution"]["perToken"]["state"] for m in deleg["backends"]["graphA"]["mappings"]]),
            (["NEVER_RESOLVES", "RESOLVES"], ["NEVER_RESOLVES"], ["RESOLVES"]))
    fresh = {"format": "coverage-delegation/1", "backends": {"graphA": {"family": "graph", "engine": "x", "mappings": [
        dict(dense, source="m.cpp:1")]}}}
    v15_with("R1_SLOT_LEVEL", False, lambda: cj.prepare_delegation(fresh, describers))
    c.check("v16 R1 fix off: with the better of the two producers deciding, prepare_delegation reads the graph lane's per-token "
            "mapping as RESOLVES", [m["attributeResolution"]["state"] for m in fresh["backends"]["graphA"]["mappings"]],
            ["RESOLVES"])
    inventory = cj.attribute_resolution_inventory(deleg["backends"]["eagerA"]["mappings"])
    c.check("v15 R1: the backend inventory counts the causes and the NEVER_RESOLVES record names the cause, the producer and its "
            "verdicts", (inventory["causes"], inventory["neverResolves"][0]["cause"],
                         inventory["neverResolves"][0]["producer"].split("::")[-1],
                         [v.split("::")[-1] for v in inventory["neverResolves"][0]["producerVerdicts"]]),
            ({"NEVER_RESOLVES": {"OMITS": 1}}, "OMITS", "wholeContract",
             ["wholeContract: NEVER_RESOLVES (OMITS)", "resolveRegions: RESOLVES"]))
    free = dict(order_free)
    free["attributeResolution"] = read(order_free)
    verdict, conds, _why = cj.mapping_fit_detail(free, None, None)
    c.check("v15 R1: an UNDECIDABLE mapping fits under the named condition ATTRIBUTE_NAMES:<line> (<row-level condition>)",
            (verdict, len(conds), conds[0].startswith("ATTRIBUTE_NAMES:"),
             conds[0].endswith("(resolves iff the region states no `order_pair_storage`)")), ("FIT", 1, True, True))


# ---------------------------------------------------------------------------
# The census route is the SLOT producer's; route-aware and atom-aware outcomes; rowCells; identity kinds
# ---------------------------------------------------------------------------
V16_FILE = "libnd4j/include/graph/kernelspec/impl/Fx16.cpp"
V16_SOURCE = """// the producer of the region of the whole dispatch (a bare GEMM): it states neither left_storage, right_storage nor initial
bool projectMatmul(const Dispatch& d, DispatchProgramMetadata& result) {
  if (!d.matmulParts.empty()) return false;
  result.semantic = "CONTRACT/1";
  result.attributes = {intsAttribute("transpose", {1}), intsAttribute("contraction_order", {d.kind}),
                       intsAttribute("axes", {-1, -2}), intsAttribute("extent", {2}), intsAttribute("left_address", {3})};
  return true;
}

// the producer of a lane's per-token region: one CONTRACT/1 region per right operand, built for the lane's own mapping table
bool resolveContractRegions(const std::vector<ProgramApiMapping>& mappings, const Dispatch& d, DispatchProgramMetadata& region) {
  region.semantic = "CONTRACT/1";
  region.attributes = {intsAttribute("axes", {-1, -2}), intsAttribute("contraction_order", {1}),
                       intsAttribute("right_storage", {1}), intsAttribute("initial", {0}), intsAttribute("left_storage", {1})};
  return true;
}

// a key only the producer of the region of the whole dispatch builds
bool projectOnly(const Dispatch& d, DispatchProgramMetadata& result) {
  result.semantic = "SLOTONLY/1";
  result.attributes = {intsAttribute("only", {1})};
  return true;
}
"""


def v16_dense(**extra):
    """The dense CONTRACT/1 mapping of an accelerator lane: it pins the axes, the contraction order, the storage of both operands and
    the accumulator's initial value, and declares the one type tuple (FLOAT32, FLOAT32)."""
    constraints = [{"name": "axes", "values": [-1, -2]}, {"name": "contraction_order", "values": [1]},
                   {"name": "left_storage", "kind": "TEXT", "values": None, "opaque": True},
                   {"name": "right_storage", "kind": "TEXT", "values": None, "opaque": True},
                   {"name": "initial", "kind": "REALS", "values": [0.0]}]
    return v12_mapping("CONTRACT/1", constraints=constraints, computeTypes=["FLOAT32"], storageTypes=["FLOAT32"], **extra)


def v16_token_only(**extra):
    """A mapping that resolves a per-token CONTRACT/1 region and never the region of the whole dispatch: it pins `axes` (both
    producers state it) and projects the names only the per-token region states."""
    return v12_mapping("CONTRACT/1", constraints=[{"name": "axes", "values": [-1, -2]}],
                       projections=[("o", "contraction_order"), ("r", "right_storage"), ("i", "initial"), ("l", "left_storage")],
                       **extra)


def v16_whole(**extra):
    """A mapping that resolves the region of the whole dispatch (a bare GEMM): it projects every name that region states."""
    return v12_mapping("CONTRACT/1", projections=[(n, n) for n in ("transpose", "contraction_order", "axes", "extent", "left_address")],
                       **extra)


def v16_map(semantic, route="DELEGATE", constraints=(), states=None, conditions=(), source=None, **extra):
    """A mapping record whose region reading is stated by hand: its constraints (name, values) and, per constraint, the state it has
    against the slot-level producer (STATIC_TRUE | STATIC_FALSE | SLOT_NEVER | PER_SAMPLE)."""
    m = {"semantic": semantic, "route": route, "api": "api", "entry": "e", "computeTypes": None, "storageTypes": None,
         "typeConditions": list(conditions), "source": source or "f:%s" % semantic,
         "constraints": [{"name": n, "values": v, "kind": "INTEGERS", "conditions": [], "unread": None} for n, v in constraints],
         "attributes": [],
         "attributeResolution": {"state": "RESOLVES", "constraintStates": dict(
             (n, {"state": s, "where": "slot.cpp:1", "why": "stated by hand"}) for n, s in (states or {}).items())}}
    m.update(extra)
    return m


def v16_facts(specs):
    """Row facts of (row, dtype, region, compute, storage, [(part region, compute, storage)]) rows."""
    lines = header()
    for name, dtype, region, compute, storage, parts in sorted(specs, key=lambda s: (s[0], s[1])):
        lines += ["ROWFACT %s %s MATMUL -" % (name, dtype), "ROWREGION %s %s %s" % (name, dtype, region),
                  "ROWTYPES %s %s %s %s" % (name, compute, storage, dtype)]
        for i, (semantic, part_compute, part_storage) in enumerate(parts):
            lines += ["ROWREGION_PART %s %s %d %s" % (name, dtype, i, semantic),
                      "ROWTYPES_PART %s %d %s %s %s" % (name, i, part_compute, part_storage, dtype)]
        lines += tokens(name, dtype, [("-", "READ")]) + cols(name, dtype)
    return cj.parse_row_facts("\n".join(lines) + "\n")


def v16_delegation(mappings, family="graph"):
    return {"format": "coverage-delegation/1", "backends": {"vendorG": {
        "family": family, "engine": "laneA", "sdkGuard": None, "mappings": list(mappings)}}, "unresolved": []}


def v16_census(routes, row_cells=False, identity_cells=None, lane_routes=None, cells_json=True):
    """The census of cells `routes` {(row, dtype): route}: COVERAGE lines, the cells.json of one declarable identity per row (or of
    `identity_cells`: [(identity, row, dtype, route)]) and, with `row_cells`, one rowCells object per COVERAGE line."""
    cells = sorted(routes)
    lines = ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA"]
    if lane_routes is not None:
        lines.append("COVERAGE_LANE_ROUTES laneA DELEGATION %s" % lane_routes)
    lines += ["COVERAGE laneA %s %s SUPPLY X:y detail" % key for key in cells]
    if not cells_json:
        return f8_load(lines)
    if identity_cells is None:
        identity_cells = [("declarable/%s" % row, row, dtype, routes[(row, dtype)]) for row, dtype in cells]
    identities = sorted(set((i, row) for i, row, _d, _r in identity_cells))
    objects = [row_cell("laneA", row, dtype, routes[(row, dtype)]) for row, dtype in cells] if row_cells else None
    return f8_load(lines, f8_cells_json(identities, [("laneA", i, d, r, "") for i, _row, d, r in identity_cells],
                                        row_cells=objects))


def v16_cross(specs, mappings, census, family="graph", describers=None):
    """The crosscheck of one graph backend (vendorG, engine laneA) with `mappings` over the rows `specs` against `census`; the
    mappings are read against `describers` when they are given."""
    rf = v16_facts(specs)
    deleg = v16_delegation(mappings, family)
    if describers is not None:
        cj.prepare_delegation(deleg, describers)
    ms = {"laneA": models()["laneA"]}
    return cj.crosscheck(cj.join_rows(rf, ms, deleg), ms, census, rf, None, deleg)


def v16_defects(report):
    return sorted((d["row"], d["direction"]) for d in report["defects"] if d["lane"] == "vendorG(delegation)")


def v16_class(report):
    """The one class of a single-row crosscheck of vendorG, and its DEFECT direction and reading (None without one)."""
    s = report["delegation"]["vendorG"]
    defect = next((d for d in report["defects"] if d["lane"] == "vendorG(delegation)"), None)
    return (next(iter(s["classes"])), defect["direction"] if defect else None,
            defect["reading"].split(":")[0] if defect else None)


def case_v16_slot_and_per_token(c):
    """A mapping is read against two producers and each reading is labelled by its producer.  The SLOT producer builds the
    region of the whole dispatch: a census cell's route is made of it, so the delegation half reads it.  The PER_TOKEN producer builds
    one CONTRACT/1 region per right operand inside a lane's own emission: a mapped token inside a TRANSLATED cell, never a route."""
    describers = cj.read_region_describers({V16_FILE: V16_SOURCE})
    dense, token_only = v16_dense(), v16_token_only()

    def read(mapping, family="graph"):
        return cj.attribute_resolution(mapping, cj.read_region_describers({V16_FILE: V16_SOURCE}), family)

    got = read(dense)
    c.check("v16 R1 (1): a dense CONTRACT/1 mapping against the bare-GEMM region of the whole dispatch NEVER_RESOLVES at the "
            "constraint on `left_storage` (an attribute that region never states: CONSTRAINT_NOT_PROJECTED) and RESOLVES per token "
            "(the per-token region states every attribute the mapping constrains)",
            (got["state"], got["cause"], got["attribute"], got["slot"]["state"], got["slot"]["cause"], got["slot"]["attribute"],
             got["slot"]["producer"].split("::")[-1], got["perToken"]["state"], got["perToken"]["producer"].split("::")[-1]),
            ("NEVER_RESOLVES", "CONSTRAINT", "left_storage", "NEVER_RESOLVES", "CONSTRAINT", "left_storage", "projectMatmul",
             "RESOLVES", "resolveContractRegions"))
    c.check("v16 R1 (1): each constraint against the slot producer: `axes` is the value both producers state, `contraction_order` a "
            "function of the sample, the attributes the slot never states are SLOT_NEVER (CONSTRAINT_NOT_PROJECTED)",
            (dict((n, s["state"]) for n, s in got["constraintStates"].items()),
             "CONSTRAINT_NOT_PROJECTED" in got["constraintStates"]["left_storage"]["why"]),
            ({"axes": "STATIC_TRUE", "contraction_order": "PER_SAMPLE", "left_storage": "SLOT_NEVER", "right_storage": "SLOT_NEVER",
              "initial": "SLOT_NEVER"}, True))
    c.check("v16 R1 (1): the PER_TOKEN reading names the conditions it holds under: each constraint's value and the API enumeration",
            got["perToken"]["conditions"],
            ["CONSTRAINT:axes=-1,-2", "CONSTRAINT:contraction_order=1", "CONSTRAINT:left_storage=<text built at run time>",
             "CONSTRAINT:right_storage=<text built at run time>", "CONSTRAINT:initial=0.0", "API_ENUMERATED:vendor.api"])
    only = cj.attribute_resolution(v12_mapping("SLOTONLY/1", projections=[("o", "only")]), describers, "graph")
    c.check("v16 R1 (1): both families read the SLOT producer, and a key no producer that takes the lane's mapping table builds has "
            "no PER_TOKEN reading",
            ([cj.attribute_resolution(dense, describers, f)["state"] for f in ("eager", "graph", None)],
             (only["state"], only["slot"]["state"], only["perToken"])),
            (["NEVER_RESOLVES"] * 3, ("RESOLVES", "RESOLVES", None)))
    off = v15_with("R1_SLOT_LEVEL", False, lambda: [cj.attribute_resolution(dense, describers, f)["state"] for f in ("eager", "graph")])
    c.check("v16 R1 (1) fix off: with the better of the two producers deciding, a graph lane resolves the dense mapping",
            off, ["NEVER_RESOLVES", "RESOLVES"])

    specs = [("g_f16", "F16", "CONTRACT/1", "F32", "F16", ()), ("g_f32", "F32", "CONTRACT/1", "F32", "F32", ())]

    def dtype_detail(mappings):
        deleg = v16_delegation(mappings)
        cj.prepare_delegation(deleg, describers)
        rows = cj.join_rows(v16_facts(specs), {"laneA": models()["laneA"]}, deleg)
        return dict((r, rows[r]["backends"]["vendorG"]["delegationRecord"]["dtypeDetail"]) for r in rows)

    detail = dtype_detail([dense])
    f32, f16 = detail["g_f32"]["F32"], detail["g_f16"]["F16"]
    c.check("v16 R1 (2): the same mapping on a bare-GEMM slot of float storage NEVER resolves it at the constraint on `left_storage`; "
            "on a half-storage slot (HALF storage, a FLOAT32 accumulator) it fails earlier, at the mapping's types: both are NATIVE, "
            "both list a slot NEVER_RESOLVES record, the second at TYPES",
            ((f32["verdict"], f32["cause"], [(n.get("attribute"), n.get("cause")) for n in f32["neverRecords"]]),
             (f16["verdict"], f16["cause"], [(n.get("attribute"), n.get("cause")) for n in f16["neverRecords"]]),
             "NEVER_RESOLVES at left_storage" in f16["neverRecords"][0]["blocking"]),
            (("NATIVE", "NEVER_RESOLVES", [("left_storage", "CONSTRAINT")]), ("NATIVE", "NO_MAPPING", [(None, "TYPES")]), True))
    detail = v15_with("R1_SLOT_LEVEL", False, lambda: dtype_detail([dense]))
    c.check("v16 R1 (2) fix off: with the per-token producer counted as a route the float-storage slot is CONDITIONAL and the "
            "half-storage slot has no slot NEVER_RESOLVES record",
            (detail["g_f32"]["F32"]["verdict"], detail["g_f16"]["F16"]["neverRecords"]), ("CONDITIONAL", []))

    deleg = v16_delegation([dense, token_only])
    cmp = cj.resolution_comparison(deleg, {V16_FILE: V16_SOURCE})["backends"]["vendorG"]
    c.check("v16 R1: the per-backend table has a SLOT column and a PER_TOKEN column (both mappings NEVER resolve the slot's region "
            "and both RESOLVE per token)", (cmp["slot"], cmp["perToken"]),
            ({"NEVER_RESOLVES": 2}, {"RESOLVES": 2}))

    routes = {("g_f32", "F32"): "TRANSLATED"}
    census = v16_census(routes)
    report = v16_cross([specs[1]], [token_only], census, describers=describers)
    s = report["delegation"]["vendorG"]
    c.check("v16 R1 (4): a mapping that resolves only per token, against a census cell that is TRANSLATED, AGREES: no "
            "MAPPING_RESOLVES_CENSUS_DOES_NOT, the cell is counted join NATIVE / census not delegated and listed as a slot "
            "NEVER_RESOLVES row with the attribute the slot never states",
            (s["classes"], v16_defects(report), s["dtypeJoinNativeCensusNot"], s["dtypeJoinConditionalCensusNot"], s["slotNever"]),
            ({"AGREE": 1}, [], 1, 0,
             {"g_f32": {"dtypes": ["F32"], "failing": ["vendor.api/e [map.cpp:10] right_storage (CONSTRAINT)"]}}))
    off = v15_with("R1_SLOT_LEVEL", False, lambda: v16_cross([specs[1]], [token_only], census, describers=describers))
    c.check("v16 R1 (4) fix off: with the per-token producer counted as a route the same mapping over-claims "
            "(MAPPING_RESOLVES_CENSUS_DOES_NOT)", (v16_defects(off), v16_class(off)),
            ([("g_f32", "overClaims")], ("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT")))
    dense_report = v16_cross([specs[1]], [dense], census, describers=describers)
    c.check("v16 R1 (4): the dense mapping against the TRANSLATED cell agrees too, and is listed with its failing attribute",
            (v16_class(dense_report), dense_report["delegation"]["vendorG"]["slotNever"]),
            (("AGREE", None, None),
             {"g_f32": {"dtypes": ["F32"], "failing": ["vendor.api/e [map.cpp:10] left_storage (CONSTRAINT)"]}}))
    both_off = v15_with("R1_SLOT_LEVEL", False, lambda: v15_with("D1_ATOMS", False, lambda: v16_cross(
        [specs[1]], [dense], census, describers=describers)))
    c.check("v16 R1 (4) fix off: with neither the slot-level producer nor the atoms read, the dense mapping is the literal v15 DEFECT",
            v16_class(both_off), ("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT"))
    facts = read(v12_mapping("CONTRACT/1", constraints=[{"name": "input_storage_0", "values": [1]}]))["constraintStates"]
    c.check("v16 R1: a constraint on a fact the call itself carries (input_storage_0, compute_type, ...) has the sample's value: "
            "PER_SAMPLE, never read from the producer's paths",
            (facts["input_storage_0"]["state"], "the call itself states" in facts["input_storage_0"]["why"]), ("PER_SAMPLE", True))

    # (3) a backward pair has no region of the whole dispatch: its parts are tokens of the lane's emission, never a route
    reason = "a_backward_pair_has_no_one-region_projection;_each_part_projects_as_its_own_forward_GEMM_(matmulParts)"
    bp = ("bp", "F32", "NONE:" + reason, "F32", "F32", [("CONTRACT/1", "F32", "F32"), ("CONTRACT/1", "F32", "F32")])
    gemm = ("gemm", "F32", "CONTRACT/1", "F32", "F32", ())
    whole = v16_whole()
    census = v16_census({("bp", "F32"): "TRANSLATED", ("gemm", "F32"): "DELEGATED"})
    report = v16_cross([bp, gemm], [whole], census, describers=describers)
    s = report["delegation"]["vendorG"]
    c.check("v16 R1 (3): a backward-pair row has no slot-level region (its group region is NONE, each part is a forward GEMM of the "
            "lane's emission): it is NATIVE with the reason, agrees with a TRANSLATED cell and is listed as a row with no slot "
            "region; the bare-GEMM row whose region the mapping resolves is DELEGATED and agrees with a DELEGATED cell",
            (s["classes"], s["noSlotRegion"], s["dtypeJoinDelegatedCensusDelegated"], s["dtypeJoinNativeCensusNot"], v16_defects(report)),
            ({"AGREE": 2}, {"bp": reason}, 1, 1, []))
    off = v15_with("R1_GROUP_SLOT_REGION", False, lambda: v16_cross([bp, gemm], [whole], census, describers=describers))
    c.check("v16 R1 (3) fix off: with every part resolved through its own mapping the backward pair is DELEGATED stage by stage and "
            "over-claims against its TRANSLATED cell", v16_defects(off), [("bp", "overClaims")])

    def verdicts(family):
        deleg = v16_delegation([whole], family)
        cj.prepare_delegation(deleg, describers)
        rows = cj.join_rows(v16_facts([bp]), {"laneA": models()["laneA"]}, deleg)
        return rows["bp"]["backends"]["vendorG"]["delegationRecord"]["dtypeVerdicts"]

    c.check("v16 R1 (3): an eager helper still resolves each part of a staged group through its own mapping",
            (verdicts("eager"), verdicts("graph")), ({"F32": "DELEGATED"}, {"F32": "NATIVE"}))

    # the report names every row of both lists on a line of its own, with the whole reason
    many = ([("n%02d" % i, "F32", "CONTRACT/1", "F32", "F32", ()) for i in range(30)] +
            [("z%02d" % i, "F32", "NONE:" + reason, "F32", "F32", [("CONTRACT/1", "F32", "F32"), ("CONTRACT/1", "F32", "F32")])
             for i in range(30)])
    report = v16_cross(many, [dense], v16_census(dict(((spec[0], spec[1]), "TRANSLATED") for spec in many)), describers=describers)
    text = cj.render_crosscheck(report).split("\n")
    never_lines = [line for line in text if line.startswith("delegation vendorG SLOT NEVER_RESOLVES n")]
    region_lines = [line for line in text if line.startswith("delegation vendorG no slot region z")]
    c.check("v16 R1: the report lists every slot NEVER_RESOLVES row and every row without a slot-level region on a line of its own, "
            "with the whole reason",
            (len(never_lines), [line.split(" ")[4] for line in never_lines] == ["n%02d" % i for i in range(30)], len(region_lines),
             all(line.endswith(": " + reason) for line in region_lines)),
            (30, True, 30, True))


def case_v16_route_aware_outcomes(c):
    """A resolved mapping is compared with the census route its own ProgramRoute names (DELEGATE -> DELEGATED, TRANSLATE ->
    MAPPED_TRANSLATE) and each condition atom is decided where the slot-level producer decides it."""
    spec = [("g_row", "F32", "sem", "F32", "F32", ())]

    def run(mappings, route, **kw):
        return v16_class(v16_cross(spec, mappings, v16_census({("g_row", "F32"): route}), **kw))

    delegate, translate = v16_map("sem"), v16_map("sem", route="TRANSLATE")
    table = [(m, r) for m in (delegate, translate) for r in ("DELEGATED", "MAPPED_TRANSLATE", "TRANSLATED", "NATIVE_SUPPLY")]
    c.check("v16 D1 (a): a DELEGATE mapping predicts a census DELEGATED, a TRANSLATE one MAPPED_TRANSLATE; any other census route is "
            "an over-claim", [run([m], r) for m, r in table],
            [("AGREE", None, None)] + [("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT")] * 3 +
            [("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT"), ("AGREE", None, None)] +
            [("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT")] * 2)
    on = [run([m], r) for m, r in table]
    off = v15_with("D1_ROUTE_AWARE", False, lambda: [run([m], r) for m, r in table])
    c.check("v16 D1 (a) fix off: with every mapping read as a DELEGATE one (only a census DELEGATED is a mapped route) the TRANSLATE "
            "mapping agrees with a DELEGATED cell it cannot explain and over-claims against its own MAPPED_TRANSLATE cell",
            ([i for i in range(len(table)) if on[i] != off[i]], off[4], off[5]),
            ([4, 5], ("AGREE", None, None), ("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT")))
    first = v16_map("sem", source="f:first", constraints=[("left_storage", [1])], states={"left_storage": "SLOT_NEVER"})
    c.check("v16 D1 (a): the census route is the first mapping of the table that resolves the slot: a mapping an atom rules out "
            "does not decide, the next one does", run([first, translate], "MAPPED_TRANSLATE"), ("AGREE", None, None))
    for bad in (None, "r"):
        got = raises(lambda: run([v16_map("sem", route=bad)], "DELEGATED"), cj.JoinError)
        c.check("v16 D1 (a): a mapping whose route is neither TRANSLATE nor DELEGATE (%r) fails closed" % (bad,),
                (got is not None, got is not None and "not TRANSLATE or DELEGATE" in str(got)), (True, True))

    holds = v16_map("sem", constraints=[("axes", [-1, -2])], states={"axes": "STATIC_TRUE"})
    never = v16_map("sem", constraints=[("left_storage", [1])], states={"left_storage": "SLOT_NEVER"})
    false = v16_map("sem", constraints=[("contraction_order", [1])], states={"contraction_order": "STATIC_FALSE"})
    sample = v16_map("sem", constraints=[("extent", [2])], states={"extent": "PER_SAMPLE"})
    atoms = (holds, never, false, sample)
    on_translated = [run([m], "TRANSLATED") for m in atoms]
    c.check("v16 D1 (b): against a TRANSLATED census cell an atom that holds is an over-claim, an atom that is false (the slot never "
            "states the attribute; it states another value) AGREES, an atom that depends on the sample is the closed class "
            "CONDITION_UNDECIDABLE_FOR_SAMPLE", on_translated,
            [("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT"), ("AGREE", None, None), ("AGREE", None, None),
             ("CONDITION_UNDECIDABLE_FOR_SAMPLE", None, None)])
    on_delegated = [run([m], "DELEGATED") for m in atoms]
    c.check("v16 D1 (b): against a DELEGATED census cell an atom that holds agrees under the condition, an atom that is false is an "
            "under-claim (the census delegates what no mapping can resolve), an atom that depends on the sample agrees under the "
            "condition", on_delegated,
            [("AGREE_UNDER_CONDITION", None, None), ("DEFECT", "underClaims", "CENSUS_DELEGATES_JOIN_DOES_NOT"),
             ("DEFECT", "underClaims", "CENSUS_DELEGATES_JOIN_DOES_NOT"), ("AGREE_UNDER_CONDITION", None, None)])
    off = v15_with("D1_ATOMS", False, lambda: [run([m], "TRANSLATED") for m in atoms])
    c.check("v16 D1 (b) fix off: with the atoms not decided every claim that waits on one is an over-claim against a TRANSLATED cell",
            off, [("DEFECT", "overClaims", "MAPPING_RESOLVES_CENSUS_DOES_NOT")] * 4)

    report = v16_cross(spec, [never], v16_census({("g_row", "F32"): "TRANSLATED"}))
    s = report["delegation"]["vendorG"]
    c.check("v16 D1 (b): the cells whose atoms are false are counted by reading",
            (s["dtypeConditionFalse"], s["conditionFalseReadings"]), (1, {"SLOT_NEVER": 1}))
    s = v16_cross(spec, [false], v16_census({("g_row", "F32"): "TRANSLATED"}))["delegation"]["vendorG"]
    c.check("v16 D1 (b): a state the slot states another value for reads CONDITION_FALSE_FOR_SAMPLE",
            (s["dtypeConditionFalse"], s["conditionFalseReadings"]), (1, {"CONDITION_FALSE_FOR_SAMPLE": 1}))
    s = v16_cross(spec, [sample], v16_census({("g_row", "F32"): "TRANSLATED"}))["delegation"]["vendorG"]
    c.check("v16 D1 (b): the undecidable cell is counted per backend with the attribute whose value nothing states",
            (s["dtypeConditionUndecidable"], s["conditionUndecidableAtoms"], s["conditionUndecidable"]),
            (1, {"extent": 1}, [{"row": "g_row", "dtype": "F32", "atoms": ["extent"]}]))
    build = v16_map("sem", conditions=["BUILD:defined(X)"])
    c.check("v16 D1 (b): an atom nothing decides (a build define) is undecidable, never guessed",
            run([build], "TRANSLATED"), ("CONDITION_UNDECIDABLE_FOR_SAMPLE", None, None))

    census = v16_census({("g_row", "F32"): "MAPPED_TRANSLATE"})
    unknown = v16_cross([("g_row", "F32", "NONE:experiment", "F32", "F32", ())], [translate], census)
    stated = v16_cross([("g_row", "F32", "NONE:no_projection", "F32", "F32", ())], [translate], census)
    c.check("v16 D1: a group the experiment states no region for (`NONE:experiment`) is REGION_UNKNOWN: counted, never compared with "
            "the census route; a group whose facts state that the slot has no region (NONE:<reason>) is NATIVE, so a census cell routed "
            "through a mapping is an under-claim",
            (v16_class(unknown), unknown["delegation"]["vendorG"]["dtypeRegionUnknown"], v16_class(stated),
             stated["delegation"]["vendorG"]["dtypeRegionUnknown"]),
            (("REGION_UNKNOWN", None, None), 1, ("DEFECT", "underClaims", "CENSUS_DELEGATES_JOIN_DOES_NOT"), 0))


def case_v16_route_split_and_aggregate(c):
    """A route split between the declarable identities of a row matters only between a mapped route and an unmapped one;
    the aggregate decides a row only where the census names no identity of it, and a census with rowCells never falls back."""
    spec = [("g_row", "F32", "sem", "F32", "F32", ())]
    none = v16_map("other")   # the row's region has no mapping: the join says NATIVE

    def split(routes):
        cells = [("declarable/g_%d" % i, "g_row", "F32", r) for i, r in enumerate(routes)]
        report = v16_cross(spec, [none], v16_census({("g_row", "F32"): routes[0]}, identity_cells=cells))
        s = report["delegation"]["vendorG"]
        return s["classes"], s["routeSplits"]

    c.check("v16 D2: a mapped route and an unmapped one among the declarable identities of the row is ROUTE_SPLIT (the pairs are "
            "listed)", split(["TRANSLATED", "DELEGATED"]),
            ({"ROUTE_SPLIT": 1}, [{"row": "g_row", "dtype": "F32", "routes": ["declarable/g_0:TRANSLATED",
                                                                                  "declarable/g_1:DELEGATED"]}]))
    c.check("v16 D2: a split among unmapped routes (TRANSLATED / NATIVE_SUPPLY) is no split for the delegation half: the join's "
            "NATIVE agrees", split(["TRANSLATED", "NATIVE_SUPPLY"]), ({"AGREE": 1}, []))
    c.check("v16 D2: a difference between two mapped routes is no split either (the join does not delegate: an under-claim)",
            split(["DELEGATED", "MAPPED_TRANSLATE"])[0], {"DEFECT": 1})
    off = v15_with("D2_MAPPED_SPLIT_ONLY", False, lambda: split(["TRANSLATED", "NATIVE_SUPPLY"]))
    c.check("v16 D2 fix off: any difference of routes is a split", off[0], {"ROUTE_SPLIT": 1})

    lines = ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA", "COVERAGE_LANE_ROUTES laneA DELEGATION translated=1 mapped_translate=0 "
             "delegated=0 native=0 declined=0", "COVERAGE laneA g_row F32 SUPPLY X:y detail"]
    other = ("declarable/other", "other")
    identity_only = f8_load(lines, f8_cells_json([other], []))
    s = v16_cross(spec, [none], identity_only)["delegation"]["vendorG"]
    c.check("v16 D3: a census of identity cells only that names no identity of the row falls back to the aggregate: delegated=0 "
            "proves the cell is not DELEGATED, which is all it states", (s["classes"], s["routes"], s["evidence"]),
            ({"AGREE": 1}, {"NOT_DELEGATED": 1}, "cells.json"))
    routes = {("g_row", "F32"): "TRANSLATED", ("g_row2", "F32"): "TRANSLATED"}
    text = lines + ["COVERAGE laneA g_row2 F32 SUPPLY X:y detail"]
    cells_text = f8_cells_json([("declarable/g_row", "g_row")], [("laneA", "declarable/g_row", "F32", "TRANSLATED", "")],
                               row_cells=[row_cell("laneA", "g_row", "F32", "TRANSLATED")])
    got = raises(lambda: f8_load(text, cells_text), cj.JoinError)
    c.check("v16 D3: with rowCells a COVERAGE line without a rowCells object is an error, never a fallback to the aggregate or an "
            "identity", (got is not None, got is not None and "COVERAGE laneA g_row2 F32 has no rowCells object" in str(got)),
            (True, True))
    got = raises(lambda: cj.census_cell_route(v16_census({("g_row", "F32"): "TRANSLATED"}, row_cells=True), "laneA", "g_row2", "F32"),
                 cj.JoinError)
    c.check("v16 D3: asking a rowCells census for a cell it has no object for is an error",
            (got is not None, got is not None and "has no rowCells object" in str(got)), (True, True))


def case_v16_row_cells(c):
    """The rowCells array of cells.json is one object per COVERAGE line; every row-keyed reading prefers it; a census without
    it (identity cells only) keeps the identity reading; a malformed object, a COVERAGE line without an object and an object
    without a COVERAGE line are errors."""
    spec = [("g_row", "F32", "sem", "F32", "F32", ())]
    delegate = v16_map("sem")
    identity_says = [("declarable/g_row", "g_row", "F32", "TRANSLATED")]
    census = v16_census({("g_row", "F32"): "DELEGATED"}, row_cells=True, identity_cells=identity_says)
    s = v16_cross(spec, [delegate], census)["delegation"]["vendorG"]
    c.check("v16 N1: the route of a cell is its rowCells object's, even where an identity of the row says another one",
            (s["classes"], s["routes"], s["routeSources"]), ({"AGREE": 1}, {"DELEGATED": 1}, {"ROW_CELLS": 1}))
    census = v16_census({("g_row", "F32"): "DELEGATED"}, row_cells=False, identity_cells=identity_says)
    s = v16_cross(spec, [delegate], census)["delegation"]["vendorG"]
    c.check("v16 N1: a census without rowCells (identity cells only) reads the row's primary declarable identity",
            (s["classes"], s["routes"], s["routeSources"]), ({"DEFECT": 1}, {"TRANSLATED": 1}, {"DECLARABLE_IDENTITY": 1}))
    c.check("v16 N1: the object keeps what the COVERAGE line states: its verdict and cause",
            (lambda cell: (cell["verdict"], cell["cause"], cell["route"]))(
                v16_census({("g_row", "F32"): "DELEGATED"}, row_cells=True).row_cells["laneA"]["g_row"]["F32"]),
            ("SUPPLY", "X:y", "DELEGATED"))

    ids = [("declarable/g_row", "g_row")]
    cells = [("laneA", "declarable/g_row", "F32", "TRANSLATED", "")]
    lines = ["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES laneA", "COVERAGE laneA g_row F32 SUPPLY X:y detail"]

    def load(row_cells, **kw):
        return f8_load(lines, f8_cells_json(ids, cells, row_cells=row_cells, **kw))

    def error(objects):
        got = raises(lambda: load(objects), cj.JoinError)
        return str(got) if got is not None else None

    good = row_cell("laneA", "g_row", "F32", "TRANSLATED")
    c.check("v16 N1: a rowCells census loads", load([good]).row_cells["laneA"]["g_row"]["F32"]["route"], "TRANSLATED")
    missing = dict(good)
    del missing["callFormIArgs"]
    c.check("v16 N1: a missing key is an error that names it", "no `callFormIArgs`" in (error([missing]) or ""), True)
    c.check("v16 N1: a value of the wrong type is an error (a boolean, a string)",
            ("productionAdmitted` that is not a boolean" in (error([dict(good, productionAdmitted="yes")]) or ""),
             "`reason` that is not a string" in (error([dict(good, reason=3)]) or "")), (True, True))
    c.check("v16 N1: a route or a verdict that is not one of the closed sets is an error",
            ("route 'ROUTED'" in (error([dict(good, route="ROUTED")]) or ""), "verdict 'MAYBE'" in (error([dict(good, verdict="MAYBE")]) or "")),
            (True, True))
    c.check("v16 N1: an object that is not an object, an array that is not an array, a cell listed twice are errors",
            ("is not an object" in (error([3]) or ""), raises(lambda: f8_load(lines, f8_cells_json(ids, cells, row_cells="x")),
                                                            cj.JoinError) is not None, "repeats the cell" in (error([good, good]) or "")),
            (True, True, True))
    c.check("v16 N1: a COVERAGE line without a rowCells object, a rowCells object without a COVERAGE line and a pair that disagrees "
            "on the verdict are errors, each naming the cell",
            ("COVERAGE laneA g_row F32 has no rowCells object" in (error([row_cell("laneA", "g_other", "F32", "TRANSLATED")]) or ""),
             "rowCells laneA g_other F32 has no COVERAGE line" in (error([good, row_cell("laneA", "g_other", "F32", "TRANSLATED")]) or ""),
             "COVERAGE laneA g_row F32 is SUPPLY X:y, its rowCells object DECLINE X:y" in (error([dict(good, verdict="DECLINE")]) or "")),
            (True, True, True))
    got = raises(lambda: f8_load(lines, f8_cells_json(ids, cells).replace('"probed": false', '"probed": "no"')), cj.JoinError)
    c.check("v16 N1: an identity cell whose `probed` is not a boolean is an error",
            (got is not None, got is not None and "`probed` that is not a boolean" in str(got)), (True, True))


def case_v16_primary_identity(c):
    """Without rowCells a row's route is the route of its primary declarable identity; a legacy identity decides only where
    the row has no declarable one (LEGACY_IDENTITY_ONLY), and a legacy route that differs by mapped vs unmapped is informational
    (LEGACY_ROUTE_DIFFERS), never a DEFECT."""
    spec = [("g_row", "F32", "sem", "F32", "F32", ())]
    delegate = v16_map("sem")
    cells = {("g_row", "F32"): "DELEGATED"}

    def run(identity_cells):
        census = v16_census(cells, identity_cells=identity_cells)
        report = v16_cross(spec, [delegate], census)
        return report["delegation"]["vendorG"]

    differs = [("declarable/g_row", "g_row", "F32", "DELEGATED"), ("legacy/PAIR/1", "g_row", "F32", "TRANSLATED")]
    s = run(differs)
    c.check("v16 N3: the declarable identity decides (DELEGATED agrees); the legacy identity's route, a mapped/unmapped difference, "
            "is LEGACY_ROUTE_DIFFERS, informational",
            (s["classes"], s["routeSources"], s["dtypeLegacyRouteDiffers"], s["legacyRouteDiffers"]),
            ({"AGREE": 1}, {"DECLARABLE_IDENTITY": 1}, 1,
             [{"row": "g_row", "dtype": "F32", "declarable": [("declarable/g_row", "DELEGATED")],
               "legacy": [("legacy/PAIR/1", "TRANSLATED")]}]))
    s = run([("declarable/g_row", "g_row", "F32", "DELEGATED"), ("legacy/PAIR/1", "g_row", "F32", "MAPPED_TRANSLATE")])
    c.check("v16 N3: a legacy route of the same kind (mapped, mapped) is not reported",
            (s["classes"], s["dtypeLegacyRouteDiffers"]), ({"AGREE": 1}, 0))
    s = run([("legacy/PAIR/1", "g_row", "F32", "DELEGATED")])
    c.check("v16 N3: a row with no declarable identity is decided by its legacy identity, the closed class LEGACY_IDENTITY_ONLY",
            (s["classes"], s["routeSources"], s["dtypeLegacyIdentityOnly"]), ({"AGREE": 1}, {"LEGACY_IDENTITY_ONLY": 1}, 1))
    off = v15_with("N3_PRIMARY_IDENTITY", False, lambda: run(differs))
    c.check("v16 N3 fix off: with every identity deciding, the legacy identity splits the row",
            (off["classes"], off["routeSplits"]),
            ({"ROUTE_SPLIT": 1}, [{"row": "g_row", "dtype": "F32", "routes": ["declarable/g_row:DELEGATED",
                                                                                "legacy/PAIR/1:TRANSLATED"]}]))
    text = cj.render_crosscheck(v16_cross(spec, [delegate], v16_census(cells, identity_cells=differs)))
    c.check("v16 N3: the report states the route sources and the informational classes",
            ("route sources: {\"DECLARABLE_IDENTITY\": 1} | LEGACY_IDENTITY_ONLY cells 0 | LEGACY_ROUTE_DIFFERS cells 1 (informational)" in text,),
            (True,))


# The exprOpName of the ExprOps the idiom rows name (KernelExpr.cpp's exprOpName switch), as the renderer spells them in the lists of
# ROWEXPR and ROWEXPR_TEMPLATE; the lane expression tables are keyed by the enumerator.
V16_EXPR_NAMES = {"input": "INPUT", "gt": "CMP_GT", "lt": "CMP_LT", "select": "SELECT", "scalar": "SCALAR_PARAM",
                  "storage_round": "STORAGE_ROUND", "add": "ADD"}


def v16_expr_names():
    return lambda: dict(V16_EXPR_NAMES)


def case_v16_expr_names(c):
    """The renderer spells the ExprOp lists of ROWEXPR / ROWEXPR_TEMPLATE with exprOpName (`input,gt,select`); the lane
    expression tables, the closure lists and every ExprOp set of the join are keyed by the enumerator (`INPUT,CMP_GT,SELECT`).  The
    reader resolves every list through the name table, so a lane's own cell for the op decides the row."""
    names = v16_expr_names()
    head = ["ROWFACT g_names F32 MAP -", "ROWTOKENS g_names F32 POSITION - READ", "ROWTOKENS g_names F32 WHOLE - READ"]

    def parse(lines, version=1, table=names):
        return cj.parse_row_facts("\n".join((header2() if version == 2 else header()) + lines) + "\n", expr_names=table)

    one = parse(head + ["ROWEXPR g_names F32 input,gt,select"])
    c.check("v16 N4 names: a FORMAT 1 list spelled with exprOpName is kept as ExprOp enumerators, in the line's order",
            (one.rows["g_names"].exprs[0]["items"], sorted(one.rows["g_names"].expr_ops())),
            (["INPUT", "CMP_GT", "SELECT"], ["CMP_GT", "INPUT", "SELECT"]))
    two = parse(head + ["ROWEXPR g_names F32 POSITION - input,gt,select", "ROWEXPR g_names F32 WHOLE - input",
                        "ROWEXPR_TEMPLATE g_names F32 POSITION - add,storage_round", "ROWEXPR_TEMPLATE g_names F32 WHOLE - -"],
                version=2)
    rec = two.rows["g_names"]
    c.check("v16 N4 names: the 6-field ROWEXPR and the ROWEXPR_TEMPLATE lists are resolved alike",
            ([e["items"] for e in rec.expr_sets], [t["answer"]["items"] for t in rec.templates]),
            ([["INPUT", "CMP_GT", "SELECT"], ["INPUT"]], [["ADD", "STORAGE_ROUND"], []]))

    def refuses_table():
        raise AssertionError("the name table was asked for a list spelled with enumerators")

    spelled = parse(head + ["ROWEXPR g_names F32 INPUT,CMP_GT,SELECT"], table=refuses_table)
    c.check("v16 N4 names: a list already spelled with enumerators (the sample form) is taken as written and asks no table",
            spelled.rows["g_names"].exprs[0]["items"], ["INPUT", "CMP_GT", "SELECT"])
    line_no = len(header()) + len(head) + 1
    c.check("v16 N4 names: an exprOpName with no table to resolve it is a malformed line, never matched as written",
            raises(lambda: parse(head + ["ROWEXPR g_names F32 input,gt"], table=None), cj.RowFactsError).errors,
            ["line %d: ExprOp name 'input' is spelled as an exprOpName and the reader has no ExprOp name table "
             "(coverage_source read_facts(repo).expr_names)" % line_no])
    c.check("v16 N4 names: a name that is neither an enumerator nor in the table is a malformed line",
            raises(lambda: parse(head + ["ROWEXPR g_names F32 input,frobnicate"]), cj.RowFactsError).errors,
            ["line %d: ExprOp name 'frobnicate' is neither an ExprOp enumerator nor an exprOpName of KernelExpr.cpp" % line_no])
    c.check("v16 N4 names: two names of one ExprOp in a list are a malformed line",
            raises(lambda: parse(head + ["ROWEXPR g_names F32 gt,CMP_GT"]), cj.RowFactsError).errors,
            ["line %d: two names of one ExprOp in ExprOp name 'gt,CMP_GT'" % line_no])

    # -- the lane's own cell decides: the renderer-spelled row joins against a lane table keyed by the enumerators
    rows = row6("g_names", "F32", "MAP", [("-", "READ")], [("-", "input,gt")])
    text = "\n".join(header2() + rows) + "\n"
    lane_model = {"laneA": model("laneA", "emit", "emit", expr_extra=cells_for(INPUT="TRANSLATED", CMP_GT="TRANSLATED"))}

    def join_names():
        rf = cj.parse_row_facts(text, expr_names=names)
        rec = cj.join_rows(rf, lane_model)["g_names"]["lanes"]["laneA"]
        return rec["verdict"], [(b["primitive"], b["cause"]) for b in rec["blockedBy"]]

    c.check("v16 N4 names: a row whose renderer-spelled ops the lane translates is IMPLEMENTED", join_names(),
            (cj.IMPLEMENTED, []))
    c.check("v16 N4 names fix off: read as written, `input` and `gt` are ops the lane table does not hold (NATIVE)",
            v15_with("EXPR_NAME_RESOLUTION", False, join_names),
            (cj.NATIVE, [("EXPR:input", "NOT_IN_UNIVERSE"), ("EXPR:gt", "NOT_IN_UNIVERSE")]))

    # -- the live table: the tree's exprOpName switch, read on first use; the tree's own facts file reads through it
    repo = os.path.abspath(cj.cs.default_repo())
    live = cj.LiveExprNames(repo)()
    universe = set(cj.cs.read_universe(repo)["expr"])
    c.check("v16 N4 names: the live table maps the renderer's names to ExprOp enumerators of KernelExpr.h",
            ([live[n] for n in ("input", "gt", "lt", "select", "scalar", "storage_round")], set(live.values()) <= universe),
            (["INPUT", "CMP_GT", "CMP_LT", "SELECT", "SCALAR_PARAM", "STORAGE_ROUND"], True))
    with tempfile.TemporaryDirectory() as empty:
        stopped = raises(cj.LiveExprNames(empty), cj.JoinError)
    c.check("v16 N4 names: a tree whose names cannot be read raises at the first list that needs them",
            (stopped is not None, stopped is not None and "could not be read" in str(stopped)), (True, True))
    facts = cj.load_facts(cj.facts_specs(argparse.Namespace(row_facts=None), repo), cj.LiveExprNames(repo))
    ops = [op for rf, _path in facts.values() for r in rf.rows.values() for op in r.expr_ops()]
    c.check("v16 N4 names: every ExprOp of the tree's own facts files is an enumerator of the live ExprOp universe",
            (len(ops) > 0, sorted(set(ops) - universe)), (True, []))


def case_v16_accumulator_free_monoid(c):
    """The renderer spells a REDUCE legality question that names no accumulator (a call whose own REDUCE EXPANDs asks legality(REDUCE,
    monoid) alone) `MONOID@ANY`.  A lane whose per-monoid facts state a verdict under ANY answers it; a lane whose facts state none leaves
    it an undecided lane condition (LANE_CAPABILITY:REDUCE_LEGALITY_WITHOUT_ACCUMULATOR(<monoid>), evaluated both ways), never an
    accumulator the lane's universe does not hold."""
    rows = row6("r_any", "F32", "REDUCE", [("-", "READ")], [("-", "ADD")], monoid_sets=[("-", "SUM@ANY")])
    rf = cj.parse_row_facts("\n".join(header() + rows) + "\n")

    def read(monoids):
        rec = cj.join_rows(rf, {"laneA": model("laneA", "emit", "emit", monoids=monoids)})["r_any"]["lanes"]["laneA"]
        return rec["verdict"], [(b["primitive"], b["cause"]) for b in rec["blockedBy"]], rec["conditions"]

    atom = "LANE_CAPABILITY:REDUCE_LEGALITY_WITHOUT_ACCUMULATOR(SUM)"
    asked = {"SUM": {"F32": {"verdict": "TRANSLATED"}, "UNKNOWN": {"verdict": "DECLINED:UNBOUND_ACCUMULATOR"}}}
    c.check("v16 ANY: the lane's facts state no verdict under ANY: the question is the undecided lane condition (CONDITIONAL, named)",
            read(asked)[0::2], (cj.CONDITIONAL, [atom]))
    c.check("v16 ANY: a lane whose facts state ANY as COMPOSED (REDUCE expanded) implements the pair",
            read(dict(SUM=dict(asked["SUM"], ANY={"verdict": "COMPOSED"}))), (cj.IMPLEMENTED, [], []))
    c.check("v16 ANY: a lane whose facts state ANY as the monoid's native supply declines the pair, with that cause",
            read(dict(SUM=dict(asked["SUM"], ANY={"verdict": "SUPPLIED:MONOID"})))[:2],
            (cj.NATIVE, [("MONOID:SUM@ANY", "SUPPLIED:MONOID")]))
    c.check("v16 ANY fix off: the missing key is an accumulator the lane's universe does not hold (NATIVE)",
            v15_with("ANY_ACCUMULATOR_NAMED", False, lambda: read(asked)[:2]),
            (cj.NATIVE, [("MONOID:SUM@ANY", "ACCUMULATOR_NOT_IN_UNIVERSE")]))
    c.check("v16 ANY: an accumulator that is no label and not ANY is still outside the lane's universe",
            [cj.monoid_pair_prim({"verdicts": asked}, "SUM", acc).fn({})[1] for acc in ("FLOAT64", "F64")],
            ["ACCUMULATOR_NOT_IN_UNIVERSE"] * 2)


def case_v16_format2_contract(c):
    """An UNDECLARED answer is stated in both expression columns for exactly the dtypes a ROWEXPR_UNDECLARED line names,
    each as the line of laneSet `-`; a ROWFACTS_FORMAT 2 file is never an input of the experiment (its renderer states every column
    the experiment synthesizes)."""
    def violations(expr, template, naming=True, expr_sets=("-",)):
        lines = ["ROWFACT h F32 MAP -", "ROWFACT h F16 MAP X"]
        for d in ("F32", "F16"):
            lines += ["ROWTOKENS h %s POSITION - READ" % d, "ROWTOKENS h %s WHOLE - READ" % d]
        lines += ["ROWEXPR h F32 %s - ADD" % p for p in ("POSITION", "WHOLE")]
        lines += ["ROWEXPR h F16 %s %s %s" % (p, ls, expr) for p in ("POSITION", "WHOLE") for ls in expr_sets]
        lines += ["ROWMONOID h F32,F16 %s - -" % p for p in ("POSITION", "WHOLE")]
        lines += ["ROWEXPR_TEMPLATE h F32 %s - -" % p for p in ("POSITION", "WHOLE")]
        lines += ["ROWEXPR_TEMPLATE h F16 %s - %s" % (p, template) for p in ("POSITION", "WHOLE")]
        if naming:
            lines.append("ROWEXPR_UNDECLARED h F16 dispatch-declined")
        return [v["message"] for v in f2_parse(*lines).violations]

    c.check("v16 FORMAT.md: both columns UNDECLARED for the dtype the ROWEXPR_UNDECLARED line names: no violation",
            violations("UNDECLARED", "UNDECLARED"), [])
    c.check("v16 FORMAT.md: a ROWEXPR_UNDECLARED dtype whose ROWEXPR_TEMPLATE states a list is a violation",
            violations("UNDECLARED", "ADD"), ["ROWEXPR_UNDECLARED names dtype F16, which has no ROWEXPR_TEMPLATE UNDECLARED answer"])
    c.check("v16 FORMAT.md: a ROWEXPR_TEMPLATE UNDECLARED answer with a ROWEXPR that states a list is a violation of the ROWEXPR side",
            violations("ADD", "UNDECLARED"), ["ROWEXPR_UNDECLARED names dtype F16, which has no ROWEXPR UNDECLARED answer"])
    c.check("v16 FORMAT.md: both columns UNDECLARED and no ROWEXPR_UNDECLARED line naming the reason is two violations",
            violations("UNDECLARED", "UNDECLARED", naming=False),
            ["dtype F16 has ROWEXPR UNDECLARED answers and no ROWEXPR_UNDECLARED line naming the reason",
             "dtype F16 has ROWEXPR_TEMPLATE UNDECLARED answers and no ROWEXPR_UNDECLARED line naming the reason"])
    c.check("v16 FORMAT.md: an UNDECLARED answer under a lane condition is a violation (the line of laneSet `-` states it)",
            violations("UNDECLARED", "UNDECLARED", expr_sets=("-", "IDIOM_MAX")),
            ["ROWEXPR UNDECLARED answer under laneSet IDIOM_MAX (an UNDECLARED answer is the line of laneSet `-`)"] * 2)
    refused = raises(lambda: cj.experiment_columns("\n".join(header2()) + "\n", cj.parse_declaration([])), cj.JoinError)
    c.check("v16 FORMAT.md: the experiment refuses a ROWFACTS_FORMAT 2 input",
            (refused is not None, refused is not None and "ROWFACTS_FORMAT 2" in str(refused)), (True, True))
    c.check("v16 FORMAT.md: a FORMAT 1 sample is still an input of the experiment",
            raises(lambda: cj.experiment_columns("\n".join(header()) + "\n", cj.parse_declaration([])), cj.JoinError), None)


def case_v16_idiom_rowexpr(c):
    """A row whose `select(compare(a, b), a, b)` a lane may map as a SelectCompareIdiom states its ROWEXPR under the idiom lane
    conditions (FORMAT 2: one line per laneSet of IDIOM_MAX / IDIOM_MIN / IDIOM_MAX_SWAPPED), spelled with exprOpName.  The join takes the
    lane's own idiom facts: absent, the line that asks the comparison and the select; mapped, the line without them; behind a run-time
    probe, the named condition LANE_CAPABILITY:<idiom>.  A FORMAT 1 line states the superset of every program unconditionally, so a
    lane that maps the idiom reads NATIVE (ROWEXPR_SUPERSET) against a census that implements the row."""
    names = v16_expr_names()
    spec = [("maximum", "input,gt,select", "IDIOM_MAX", "input"), ("minimum", "input,lt,select", "IDIOM_MIN", "input"),
            ("relu", "input,scalar,lt,select,storage_round", "IDIOM_MAX_SWAPPED", "input,scalar,storage_round")]
    blocks = []
    for name, plain, idiom, picked in spec:
        blocks += row6(name, "F32", "MAP", [("-", "READ")], [("-", plain), (idiom, picked)])
    rf2 = cj.parse_row_facts("\n".join(header2() + blocks) + "\n", expr_names=names)
    blocks1 = []
    for name, plain, _idiom, _picked in spec:
        blocks1 += (["ROWFACT %s F32 MAP -" % name, "ROWREGION %s F32 NONE:fixture" % name] + tokens(name, "F32", [("-", "READ")]) +
                    cols(name, "F32", expr=plain))
    rf1 = cj.parse_row_facts("\n".join(header() + blocks1) + "\n", expr_names=names)
    c.check("v16 N4 idiom: the FORMAT 2 file states the idiom lines per row (no violation); the lane-set universe of each row is its idiom",
            (rf2.format, rf2.violations, [sorted(rf2.rows[n].expr_universe("F32", "POSITION")) for n, *_rest in spec]),
            (2, [], [["IDIOM_MAX"], ["IDIOM_MIN"], ["IDIOM_MAX_SWAPPED"]]))
    cells = cells_for(INPUT="TRANSLATED", CMP_GT="SUPPLIED", CMP_LT="SUPPLIED", SELECT="SUPPLIED", SCALAR_PARAM="TRANSLATED",
                      STORAGE_ROUND="TRANSLATED")
    every = {"MAX": True, "MIN": True, "MAX_SWAPPED": True}
    # a lane that registers the MAX and MIN idioms unconditionally and MAX_SWAPPED only after a run-time probe (the shape of the
    # oneDNN graph lane)
    onednn = dict(every, MAX_SWAPPED=None)
    lanes = {"maps": model("maps", "emit", "emit", caps=caps_raw(idioms=every), expr_extra=cells),
             "none": model("none", "emit", "emit", caps=caps_raw(), expr_extra=cells),
             "probe": model("probe", "emit", "emit", caps=caps_raw(idioms=dict((k, None) for k in every)), expr_extra=cells),
             "onednn": model("onednn", "emit", "emit", caps=caps_raw(idioms=onednn), expr_extra=cells)}

    def read(rf):
        joined = cj.join_rows(rf, lanes)
        return dict((lane, [(joined[n]["lanes"][lane]["verdict"], [b["primitive"] for b in joined[n]["lanes"][lane]["blockedBy"]],
                             joined[n]["lanes"][lane]["conditions"]) for n, *_rest in spec]) for lane in lanes)

    two = read(rf2)
    c.check("v16 N4 idiom: a lane that maps the idiom needs neither the comparison nor the select (IMPLEMENTED on all three rows)",
            two["maps"], [(cj.IMPLEMENTED, [], [])] * 3)
    c.check("v16 N4 idiom: a lane that registers no idiom is asked the comparison and the select (NATIVE, both blockers named)",
            two["none"], [(cj.NATIVE, ["EXPR:CMP_GT", "EXPR:SELECT"], []), (cj.NATIVE, ["EXPR:CMP_LT", "EXPR:SELECT"], []),
                          (cj.NATIVE, ["EXPR:CMP_LT", "EXPR:SELECT"], [])])
    c.check("v16 N4 idiom: a lane whose idiom is behind a run-time probe is CONDITIONAL on the named idiom of the row",
            [(v, cond) for v, _b, cond in two["probe"]],
            [(cj.CONDITIONAL, ["LANE_CAPABILITY:IDIOM_MAX"]), (cj.CONDITIONAL, ["LANE_CAPABILITY:IDIOM_MIN"]),
             (cj.CONDITIONAL, ["LANE_CAPABILITY:IDIOM_MAX_SWAPPED"])])
    c.check("v16 N4 idiom: maximum and minimum resolve without the comparison and the select on a lane that registers MAX and MIN "
            "unconditionally; relu reads CONDITIONAL on the probe of MAX_SWAPPED",
            [(v, cond) for v, _b, cond in two["onednn"]],
            [(cj.IMPLEMENTED, []), (cj.IMPLEMENTED, []), (cj.CONDITIONAL, ["LANE_CAPABILITY:IDIOM_MAX_SWAPPED"])])
    one = read(rf1)
    c.check("v16 N4 idiom: the FORMAT 1 line is the superset of every program: the lane that maps the idiom is NATIVE on it",
            one["maps"], [(cj.NATIVE, ["EXPR:CMP_GT", "EXPR:SELECT"], []), (cj.NATIVE, ["EXPR:CMP_LT", "EXPR:SELECT"], []),
                          (cj.NATIVE, ["EXPR:CMP_LT", "EXPR:SELECT"], [])])
    census = cj.parse_census(["ROWFACTS_ARTIFACT cpu", "COVERAGE_LANES maps"] +
                             ["COVERAGE maps %s F32 CENTRAL_TYPED_ADMISSION" % name for name, *_rest in spec])
    ms = {"maps": lanes["maps"]}
    report2 = cj.crosscheck(cj.join_rows(rf2, ms), ms, census, rf2, None, None)
    report1 = cj.crosscheck(cj.join_rows(rf1, ms), ms, census, rf1, None, None)
    c.check("v16 N4 idiom: against a census that implements the three rows, the FORMAT 2 lines AGREE and the FORMAT 1 superset is "
            "three ROWEXPR_SUPERSET defects",
            (report2["lanes"]["maps"]["classes"], report2["defects"],
             report1["lanes"]["maps"]["classes"], sorted(d["row"] for d in report1["defects"]),
             set(d["reading"].split(":")[0] for d in report1["defects"])),
            ({"AGREE": 3}, [], {"DEFECT": 3}, ["maximum", "minimum", "relu"], {"ROWEXPR_SUPERSET"}))


def case_never_resolves_per_token(c):
    """A NEVER_RESOLVES (SLOT) line states the PER_TOKEN reading, so a dense CONTRACT/1 mapping the whole-dispatch route never
    selects but resolveContractRegions resolves as a mapped token is not read as a dead mapping."""
    live = cj._per_token_phrase({"perToken": {"state": "RESOLVES", "producer": "RowDispatch.cpp::resolveContractRegions",
                                              "conditions": ["API_ENUMERATED:acl.neon.negemm"]}})
    dead = cj._per_token_phrase({"perToken": {"state": "NEVER_RESOLVES", "producer": "RowDispatch.cpp::resolveContractRegions"}})
    c.check("never resolves: a PER_TOKEN-resolving mapping says so, a dead one says it is dead on both routes, none says nothing",
            ("PER_TOKEN RESOLVES via RowDispatch.cpp::resolveContractRegions under API_ENUMERATED:acl.neon.negemm" in live,
             "SLOT" in live,
             "never resolves either" in dead and "RowDispatch.cpp::resolveContractRegions" in dead,
             cj._per_token_phrase({}), cj._per_token_phrase({"perToken": None})),
            (True, True, True, "", ""))


# ---------------------------------------------------------------------------
# h-join-tooling (v16 false-verdict fixes): one block per defect, each reading the C++ truth it is pinned to
# ---------------------------------------------------------------------------
# AttentionStageHooks.cpp's platformHelperRejection, reduced to what the reader verifies: the helperEngines() loop and its
# unconditional skips.  Line 9 is the ENGINE_MLIR skip; the ENGINE_ARM `continue` of line 11 sits under `if (env.flag())`
# (not unconditional) and line 1 is a comment.
HJT_REJECTION_SRC = (
    "// comment: if (engine == samediff::ENGINE_ARM) continue;  is not code\n"
    "std::string platformHelperRejection(const RowDispatch& d) {\n"
    "  auto& env = Environment::getInstance();\n"
    "  const samediff::Engine* engines = nullptr;\n"
    "  const int count = ops::platforms::KernelDispatchHelper::helperEngines(engines);\n"
    "  for (int i = 0; i < count; ++i) {\n"
    "    const samediff::Engine engine = engines[i];\n"
    "    // Not probed: the MLIR helper's isUsable admits the row through the CPU-MLIR lane\n"
    "    if (engine == samediff::ENGINE_MLIR) continue;\n"
    "    if (env.flag()) {\n"
    "      if (engine == samediff::ENGINE_ARM) continue;\n"
    "    }\n"
    "    if (!helperEngineEnabled(engine)) continue;\n"
    "  }\n"
    "  return \"\";\n"
    "}\n")


def hjt_engine_map(skipped):
    """The two LANE_COVERAGE providers of case_helper_providers with the given centrallySkippedEngines."""
    return {"registrations": [],
            "lanePhaseProviders": [
                {"provider": "CPU-MLIR eager helpers", "phase": "LANE_COVERAGE", "where": "m.cpp:1",
                 "engines": ["ENGINE_MLIR"], "laneEngines": ["CpuMlir"], "guard": {"macro": "HAVE_MLIR", "where": "m.cpp:1"}},
                {"provider": "ACL eager helpers (derived)", "phase": "LANE_COVERAGE", "where": "a.cpp:1",
                 "engines": ["ENGINE_ARM"], "laneEngines": ["Acl"],
                 "guard": {"macro": "HAVE_ARMCOMPUTE", "where": "c.cmake:1"}}],
            "centrallySkippedEngines": skipped}


def case_hjt_w3_central_skip(c):
    """W3: the CPU-MLIR eager helper (ENGINE_MLIR) is skipped unasked by platformHelperRejection (AttentionStageHooks.cpp),
    so it preempts no lane; the join read it as a source on every non-provider lane (15 false CONDITIONAL conv / pool /
    resize cells on hexagon, levelzero and vulkan)."""
    rel = cj.HELPER_REJECTION_FILE
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict(PROVIDER_FILES, **{rel: HJT_REJECTION_SRC}))
        em = cj.read_engine_map(repo)
        c.check("W3 reader: the engines platformHelperRejection skips unasked are READ from its loop (the nested ENGINE_ARM "
                "continue and the comment are not skips)", em["centrallySkippedEngines"],
                [{"engine": "ENGINE_MLIR", "number": 14, "where": "%s:9" % rel, "function": "platformHelperRejection"}])
        c.check("W3 reader: the file is among the files the engine map read", rel in em["files"], True)
        derived = cj.derived_providers(em, {"cpu_mlir": None, "acl": None})
        c.check("W3 reader: a derived provider states the statement that skips its engine, or None",
                dict((d["label"], d["centrallySkipped"]) for d in derived),
                {"ENGINE_MLIR": "%s:9" % rel, "ENGINE_ARM": None})
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, PROVIDER_FILES)
        c.check("W3 reader: a tree without AttentionStageHooks.cpp has no central decline to read",
                cj.read_engine_map(repo)["centrallySkippedEngines"], [])
    for what, src in (("a renamed function", HJT_REJECTION_SRC.replace("platformHelperRejection", "platformHelperVeto")),
                      ("a loop over a different bound", HJT_REJECTION_SRC.replace("i < count", "i <= count")),
                      ("a loop whose engines come from elsewhere", HJT_REJECTION_SRC.replace("(engines);", "(other);"))):
        with tempfile.TemporaryDirectory() as repo:
            tree(repo, dict(PROVIDER_FILES, **{rel: src}))
            err = raises(lambda: cj.read_engine_map(repo), cj.JoinError)
            c.check("W3 reader: %s is an error naming the file, never an empty skip list" % what,
                    err is not None and rel in str(err), True)
    rf = cj.parse_row_facts(text_of(window_rows()))
    ms = {"cpu_mlir": model("cpu_mlir", "emit", "emit"), "acl": model("acl", "emit", "emit"),
          "other": model("other", "emit", "emit", expr_extra=cells_for(EXP=("SUPPLIED", "supply")))}
    ms["cpu_mlir"].flush_composition = ms["acl"].flush_composition
    skip = [{"engine": "ENGINE_MLIR", "number": 14, "where": "AttentionStageHooks.cpp:9", "function": "platformHelperRejection"}]
    old = cj.join_rows(rf, ms, None, None, hjt_engine_map([]))
    new = cj.join_rows(rf, ms, None, None, hjt_engine_map(skip))
    src = lambda rows, r: [(s["label"], s["state"]) for s in rows[r]["platformHelperSources"].get("F32", [])]
    c.check("W3 join: with no skip the ENGINE_MLIR helper is a source of the row (the old reading, still the reading of a "
            "source that does not skip it)", src(old, "w_impl"), [("ENGINE_MLIR", "HOLDS"), ("ENGINE_ARM", "HOLDS")])
    c.check("W3 join: a skipped engine is no source of any row; the ACL helper (not skipped) still is",
            [src(new, r) for r in ("w_impl", "w_cond", "w_und")],
            [[("ENGINE_ARM", "HOLDS")], [("ENGINE_ARM", "CONDITIONAL")], [("ENGINE_ARM", "UNDECLARED")]])
    c.check("W3 join: the lane that was only conditional on the skipped helper (acl: ENGINE_MLIR) is IMPLEMENTED",
            ((old["w_impl"]["lanes"]["acl"]["verdict"], old["w_impl"]["lanes"]["acl"]["conditions"]),
             (new["w_impl"]["lanes"]["acl"]["verdict"], new["w_impl"]["lanes"]["acl"]["conditions"])),
            ((cj.CONDITIONAL, ["BUILD:HAVE_MLIR", "PLATFORM_HELPER:ENGINE_MLIR"]), (cj.IMPLEMENTED, [])))
    c.check("W3 join: a lane preempted by both helpers keeps only the helper that is asked",
            (old["w_impl"]["lanes"]["other"]["conditions"], new["w_impl"]["lanes"]["other"]["conditions"]),
            (["BUILD:HAVE_ARMCOMPUTE", "BUILD:HAVE_MLIR", "PLATFORM_HELPER:ENGINE_MLIR,ENGINE_ARM"],
             ["BUILD:HAVE_ARMCOMPUTE", "PLATFORM_HELPER:ENGINE_ARM"]))
    c.check("W3 join: the provider's own lane keeps its other helper's condition (cpu_mlir: ENGINE_ARM)",
            new["w_impl"]["lanes"]["cpu_mlir"]["conditions"], ["BUILD:HAVE_ARMCOMPUTE", "PLATFORM_HELPER:ENGINE_ARM"])
    summary = cj.run_join(rf, ms, {}, None, None, hjt_engine_map(skip))["platformHelper"]
    c.check("W3 join: the summary counts no row for the skipped engine and lists it as centrally skipped",
            (summary["rowsWithHelperPerBackend"]["ENGINE_MLIR"],
             dict((d["label"], d["centrallySkipped"]) for d in summary["derivedProviders"])),
            (0, {"ENGINE_MLIR": "AttentionStageHooks.cpp:9", "ENGINE_ARM": None}))


# The live form: platformHelperRejection asks the native-helper oracle, whose live function holds the loop and skips every
# lane-backed helper engine (EagerLaneHelperEngines.h).  Line 8 of the oracle file is the lane skip; the nested one of
# line 10 is not unconditional.
HJT_ORACLE_REJECTION_SRC = (
    "std::string platformHelperRejection(const RowDispatch& d) {\n"
    "  const int engine = nativeHelperEngineFor(d.slot);\n"
    "  if (engine < 0) return \"\";\n"
    "  return \"helper\";\n"
    "}\n")
HJT_ORACLE_SRC = (
    "int liveNativeHelperEngine(const SlotDescriptor& slot) {\n"
    "  auto& env = Environment::getInstance();\n"
    "  const samediff::Engine* engines = nullptr;\n"
    "  const int count = ops::platforms::KernelDispatchHelper::helperEngines(engines);\n"
    "  for (int i = 0; i < count; ++i) {\n"
    "    const samediff::Engine engine = engines[i];\n"
    "    // Not probed: a lane-backed helper engine\n"
    "    if (!eagerLaneOfHelperEngine(engine).empty()) continue;\n"
    "    if (env.flag()) {\n"
    "      if (!eagerLaneOfHelperEngine(engine).empty()) continue;\n"
    "    }\n"
    "  }\n"
    "  return -1;\n"
    "}\n"
    "int nativeHelperEngineFor(const SlotDescriptor& slot) {\n"
    "  const int engine = quietly([&] { return liveNativeHelperEngine(slot); });\n"
    "  return engine;\n"
    "}\n")
HJT_EAGER_LANE_HEADER = (
    "SD_LIB_EXPORT bool registerEagerLaneHelperEngine(samediff::Engine helperEngine, const char* laneEngine);\n")
HJT_EAGER_LANE_REGISTRATION = (
    "void registerDerivedMlirHelpers() {\n"
    "  // registerEagerLaneHelperEngine(samediff::ENGINE_ARM, x); is a comment\n"
    "  kernelspec::registerEagerLaneHelperEngine(samediff::ENGINE_MLIR, kernelspec::kEngineCpuMlir);\n"
    "}\n")


def case_hjt_w3_oracle_central_skip(c):
    """W3, live form: platformHelperRejection asks nativeHelperEngineFor (RuntimeOracles.cpp), whose live function
    liveNativeHelperEngine skips every lane-backed helper engine; the skipped engines are READ from their
    registerEagerLaneHelperEngine registrations, never listed."""
    rel, oracle = cj.HELPER_REJECTION_FILE, cj.HELPER_ORACLE_FILE
    reg = "libnd4j/include/ops/declarable/platform/mlir/mlirRegistration.cpp"
    hdr = "libnd4j/include/graph/kernelspec/EagerLaneHelperEngines.h"
    files = dict(PROVIDER_FILES, **{rel: HJT_ORACLE_REJECTION_SRC, oracle: HJT_ORACLE_SRC,
                                    reg: HJT_EAGER_LANE_REGISTRATION, hdr: HJT_EAGER_LANE_HEADER})
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, files)
        em = cj.read_engine_map(repo)
        c.check("W3 oracle reader: the lane-backed skip of liveNativeHelperEngine skips each registered engine (the nested "
                "skip, the commented registration and the header declaration are not)", em["centrallySkippedEngines"],
                [{"engine": "ENGINE_MLIR", "number": 14, "where": "%s:8" % oracle, "function": "liveNativeHelperEngine",
                  "registeredAt": "%s:3" % reg}])
        c.check("W3 oracle reader: the rejection file, the oracle file and the registration file are among the files read",
                all(f in em["files"] for f in (rel, oracle, reg)), True)
    for what, change, named in (
            ("an oracle that no longer evaluates the live function", {oracle: HJT_ORACLE_SRC.replace(
                "return liveNativeHelperEngine(slot);", "return 0;")}, oracle),
            ("a missing oracle definition", {oracle: HJT_ORACLE_SRC.replace("int nativeHelperEngineFor", "int helperFor")},
             oracle),
            ("a live function without the loop", {oracle: HJT_ORACLE_SRC.replace("i < count", "i <= count")}, oracle)):
        with tempfile.TemporaryDirectory() as repo:
            tree(repo, dict(files, **change))
            err = raises(lambda: cj.read_engine_map(repo), cj.JoinError)
            c.check("W3 oracle reader: %s is an error naming its file, never an empty skip list" % what,
                    err is not None and named in str(err), True)
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict(files, **{reg: "void registerDerivedMlirHelpers() {}\n"}))
        c.check("W3 oracle reader: with no registration the lane-backed skip skips no engine",
                cj.read_engine_map(repo)["centrallySkippedEngines"], [])


HJT_FOLD_GUARD = "defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)"
HJT_FOLD_FN = ("enum class LaneFoldOrder { HOST_CHUNKS, DEVICE_BLOCK };\n"
               "constexpr LaneFoldOrder nativeArtifactFoldOrder() {\n"
               "#if " + HJT_FOLD_GUARD + "\n  return LaneFoldOrder::DEVICE_BLOCK;\n#else\n  return LaneFoldOrder::HOST_CHUNKS;\n#endif\n}\n")
HJT_CMAKE_TOP = ("if(SD_TPU)\n  add_compile_definitions(SD_TPU=1)\nelseif(SD_VULKAN)\n  add_compile_definitions(SD_VULKAN=1)\n"
                 "elseif(SD_CUDA)\n  add_compile_definitions(SD_CUDA=1)\nelse()\n  add_compile_definitions(SD_CPU=1)\nendif()\n"
                 "if(SD_CUDA)\n  setup_cuda_build()\nelseif(SD_VULKAN)\n  setup_vulkan_build()\nelseif(SD_TPU)\n  setup_tpu_build()\n"
                 "endif()\n")
HJT_CMAKE_CHIPS = ("function(setup_cuda_build)\n  add_compile_definitions(SD_CUDA=true)\nendfunction()\n"
                   "function(setup_vulkan_build)\n  add_compile_definitions(SD_VULKAN=1 HAVE_VULKAN=%s)\nendfunction()\n"
                   "function(setup_tpu_build)\n  add_compile_definitions(SD_TPU=1)\nendfunction()\n")
HJT_TRITON_LANE = ("static const kernelspec::KernelLane<TLane> lane{a, b, kernelspec::LaneTableTraits{}"
                   ".withFoldOrder(kernelspec::nativeArtifactFoldOrder())};\n")
HJT_FOLD_CHIPS = ("cpu", "cuda", "tpu", "hexagon", "vulkan", "levelzero")


def hjt_fold_tree(repo, have_vulkan="1", cmake=True):
    files = {"libnd4j/include/graph/kernelspec/KernelLaneTables.h": HJT_FOLD_FN}
    if cmake:
        files["libnd4j/CMakeLists.txt"] = HJT_CMAKE_TOP
        files["libnd4j/cmake/Chips.cmake"] = HJT_CMAKE_CHIPS % have_vulkan
    tree(repo, files)
    rel = "libnd4j/include/graph/gpu/TritonKernelExprLane.cpp"
    return cj._read_fold_order(repo, [(rel, HJT_TRITON_LANE, cj.cs.strip_comments(HJT_TRITON_LANE))])


def case_hjt_t2_artifact_fold(c):
    """T2: the lane whose fold order is nativeArtifactFoldOrder() is PER_ARTIFACT with the value each chip's native artifact takes,
    read from the function's `#if` condition and the chip build files.  The condition used to be required to be the one token
    `defined(SD_CUDA)`, so the real three-arm condition left the fold order UNDECIDABLE (true CPU value HOST_CHUNKS, CUDA
    DEVICE_BLOCK)."""
    host_name, dev_name = cj.LANE_FOLD_ORDER_HOST_CHUNKS, cj.LANE_FOLD_ORDER_DEVICE_BLOCK
    with tempfile.TemporaryDirectory() as repo:
        fold = hjt_fold_tree(repo)
        art = fold.get("artifact") or {}
        c.check("T2 reader: the fold order is the artifact's own and each chip's value is read from the build files",
                (fold["value"], art.get("chips"), art.get("undecided"), art.get("guard")),
                ("ARTIFACT", {"cpu": "HOST_CHUNKS", "cuda": "DEVICE_BLOCK", "tpu": "DEVICE_BLOCK", "hexagon": "HOST_CHUNKS",
                              "vulkan": "DEVICE_BLOCK", "levelzero": "HOST_CHUNKS"}, {}, HJT_FOLD_GUARD))
        raw = {"capabilities": {"foldOrder": fold}}
        host, dev = cj.own_capability_fact(raw, host_name), cj.own_capability_fact(raw, dev_name)
        c.check("T2 fact: PER_ARTIFACT with one `<chip>:<VALUE>` token per decided chip, then the function's condition",
                (host["verdict"], host["detail"] == dev["detail"],
                 host["detail"].startswith("cpu:HOST_CHUNKS cuda:DEVICE_BLOCK tpu:DEVICE_BLOCK hexagon:HOST_CHUNKS "
                                           "vulkan:DEVICE_BLOCK levelzero:HOST_CHUNKS (nativeArtifactFoldOrder: DEVICE_BLOCK "
                                           "when `%s`, else HOST_CHUNKS; " % HJT_FOLD_GUARD)),
                ("PER_ARTIFACT", True, True))
        c.check("T2 fact: the condition holds per chip -- HOST_CHUNKS on cpu / hexagon / levelzero, DEVICE_BLOCK on cuda / tpu / vulkan",
                [(chip, cj.fact_value(host, host_name, chip), cj.fact_value(dev, dev_name, chip)) for chip in HJT_FOLD_CHIPS],
                [("cpu", True, False), ("cuda", False, True), ("tpu", False, True), ("hexagon", True, False),
                 ("vulkan", False, True), ("levelzero", True, False)])
        rf = parse_ok()
        base, own = lane("emit", "emit"), caps_raw(bridge=True, fold="HOST_CHUNKS")
        pa = {host_name: sfact("PER_ARTIFACT", host["detail"]), dev_name: sfact("PER_ARTIFACT", dev["detail"])}
        c.check("T2 join: a row that asks the fold order resolves to the chip's own member",
                [sorted(set(o["laneSet"] for o in cj.eval_dtype(cj.build_lane_model(
                    "L", base, False, None, own, chip, src_facts(facts=pa)), rf.rows["r_fold"], "F32").outcomes.values()))
                 for chip in HJT_FOLD_CHIPS],
                [[host_name], [dev_name], [dev_name], [host_name], [dev_name], [host_name]])
    with tempfile.TemporaryDirectory() as repo:
        fold = hjt_fold_tree(repo, have_vulkan="0")
        c.check("T2 reader: a Vulkan build that stamps HAVE_VULKAN=0 takes the host arm (the `&& HAVE_VULKAN` conjunct is read)",
                (fold["artifact"]["chips"]["vulkan"], fold["artifact"]["chips"]["cuda"]), ("HOST_CHUNKS", "DEVICE_BLOCK"))
    with tempfile.TemporaryDirectory() as repo:
        fold = hjt_fold_tree(repo, cmake=False)
        fact = cj.own_capability_fact({"capabilities": {"foldOrder": fold}}, host_name)
        c.check("T2 fact: chip build files that cannot be read leave the fold order UNDECIDABLE with the reason, never a guess",
                (fact["verdict"], "chip build files" in fact["detail"], "nativeArtifactFoldOrder()" in fact["detail"]),
                ("UNDECIDABLE", True, True))
        no_art = {"capabilities": {"foldOrder": dict((k, v) for k, v in fold.items() if k != "artifact")}}
        c.check("T2 fact: a fold order read without the artifact function is UNDECIDABLE",
                cj.own_capability_fact(no_art, host_name)["verdict"], "UNDECIDABLE")
    partial = {"chips": {"cpu": "HOST_CHUNKS", "cuda": "DEVICE_BLOCK", "tpu": "DEVICE_BLOCK", "hexagon": "HOST_CHUNKS",
                         "vulkan": None, "levelzero": "HOST_CHUNKS"},
               "undecided": {"vulkan": "HAVE_VULKAN is stamped only conditionally"}, "guard": HJT_FOLD_GUARD,
               "ifValue": "DEVICE_BLOCK", "elseValue": "HOST_CHUNKS", "where": "KernelLaneTables.h:4, KernelLaneTables.h:6"}
    fold = dict(cj._decided("ARTIFACT", ["lane.cpp:1"]), artifact=partial)
    host = cj.own_capability_fact({"capabilities": {"foldOrder": fold}}, host_name)
    dev = cj.own_capability_fact({"capabilities": {"foldOrder": fold}}, dev_name)
    c.check("T2 fact: a chip no build decides is named undecided in the detail and is no token",
            ("vulkan:" in host["detail"], "undecided: vulkan (HAVE_VULKAN is stamped only conditionally)" in host["detail"]),
            (False, True))
    c.check("T2 fact: the undecided chip's condition is None (a named condition), the decided chips' are not",
            [(chip, cj.fact_value(host, host_name, chip)) for chip in ("cpu", "vulkan", "cuda")],
            [("cpu", True), ("vulkan", None), ("cuda", False)])
    base, own, rf = lane("emit", "emit"), caps_raw(bridge=True, fold="HOST_CHUNKS"), parse_ok()
    pa = {host_name: sfact("PER_ARTIFACT", host["detail"]), dev_name: sfact("PER_ARTIFACT", dev["detail"])}
    outs = cj.eval_dtype(cj.build_lane_model("L", base, False, None, own, "vulkan", src_facts(facts=pa)),
                         rf.rows["r_fold"], "F32")
    c.check("T2 join: an undecided chip gives both fold-order cases (the join does not default the chip)",
            sorted(set(o["laneSet"] for o in outs.outcomes.values())), [dev_name, host_name])


def case_hjt_t1_seal_derivation(c):
    """T1: a composite op the lane table leaves unassigned is derived by ExprLaneTable::seal() (COMPOSE for a table that declares no
    hosting).  coverage_source.resolve_seal_derivations replaces the DERIVED_BY_SEAL verdict by that outcome; a table that
    declares hosting stays CONDITIONAL on the named condition SEAL_DERIVATION.  The unresolved verdict was a false N (43 rows on
    nvrtc / ptx, which produced the false work item 'implement MIN/MAX on NVRTC/PTX')."""
    atom = cj.cs.SEAL_DERIVATION_ATOM
    rf = parse_ok()
    hosting = cell("COMPOSED", "compose", [(atom, "COMPOSED"), ("!(%s)" % atom, "DERIVED_BY_SEAL")])
    ms = {"unresolved": model("unresolved", "emit", "emit"),
          "proved": model("proved", "emit", "emit", expr_extra={"COMP": cell("COMPOSED", "compose")}),
          "hosting": model("hosting", "emit", "emit", expr_extra={"COMP": hosting})}
    row = cj.join_rows(rf, ms)["r_seal"]["lanes"]
    c.check("T1 join: a derivation the reader leaves unresolved reads NATIVE and seal-blocked (the reading that was false for a "
            "composite the table derives as COMPOSE)", (row["unresolved"]["verdict"], row["unresolved"]["sealBlocked"]),
            (cj.NATIVE, True))
    c.check("T1 join: a derivation the seal() rules prove is COMPOSED: IMPLEMENTED, no seal block",
            (row["proved"]["verdict"], row["proved"]["sealBlocked"], row["proved"]["conditions"]),
            (cj.IMPLEMENTED, False, []))
    c.check("T1 join: a table that declares hosting is CONDITIONAL on the named condition SEAL_DERIVATION, both worlds listed",
            (row["hosting"]["verdict"], row["hosting"]["conditions"],
             sorted((tuple(sorted(k["when"].items())), k["verdict"]) for k in row["hosting"]["cases"])),
            (cj.CONDITIONAL, ["SEAL_DERIVATION"],
             [((("SEAL_DERIVATION", False),), cj.NATIVE), ((("SEAL_DERIVATION", True),), cj.IMPLEMENTED)]))
    c.check("T1 named condition: SEAL_DERIVATION is a member of the closed list and its atom names it",
            ("SEAL_DERIVATION" in cj.NAMED_CONDITIONS, cj.named_condition(atom), cj.condition_text(atom)),
            (True, "SEAL_DERIVATION", "SEAL_DERIVATION"))
    c.check("T1 join: no row of the proved lane is blocked by the seal, so the crosscheck has no seal class to explain",
            [r for r, e in cj.join_rows(rf, {"proved": ms["proved"]}).items() if e["lanes"]["proved"]["sealBlocked"]], [])


def case_hjt_w11_below_expanded(c):
    """W11: BELOW_EXPANDED (ProgramCondition: the lane's BELOW token is EXPAND) is read from the BELOW cell of the lane's tensor table
    exactly as OFFSET_EXPANDED is from OFFSET's.  No reader answered it, so it was UNDECIDABLE ("no source answers
    BELOW_EXPANDED") on every lane and every row naming it was CONDITIONAL on LANE_CAPABILITY:BELOW_EXPANDED."""
    def below_model(below_cell, offset_cell=None, extra=None, name="L", drop=False):
        """below_cell None keeps the fixture lane's own BELOW cell (emit); drop removes the cell (a table that never reads it)."""
        l = lane("emit", "emit", expr_extra=extra)
        if drop:
            l["tensor"].pop("BELOW")
        elif below_cell is not None:
            l["tensor"]["BELOW"] = below_cell
        if offset_cell is not None:
            l["tensor"]["OFFSET"] = offset_cell
        return cj.build_lane_model(name, l, False, None, caps_raw(), "cpu")

    facts = {}
    for key, bc in (("expand", cell("COMPOSED", "expand")), ("emit", cell("TRANSLATED", "emit")),
                    ("supply", cell("SUPPLIED", "supply")), ("reject", cell("REJECTED", "reject")),
                    ("verdict-only", {"verdict": "COMPOSED", "line": "x.cpp:9"}), ("missing", None)):
        facts[key] = below_model(bc, drop=bc is None).fact(cj.BELOW_EXPANDED)
    c.check("below: an expand cell HOLDS, emit / supply / reject are ABSENT",
            [facts[k]["verdict"] for k in ("expand", "emit", "supply", "reject")], ["HOLDS", "ABSENT", "ABSENT", "ABSENT"])
    c.check("below: a cell stating only a COMPOSED verdict is expand too", facts["verdict-only"]["verdict"], "HOLDS")
    c.check("below: a lane whose table has no BELOW cell is UNDECIDABLE with a reason that names the token (not read)",
            (facts["missing"]["verdict"], facts["missing"]["detail"]), ("UNDECIDABLE", "the BELOW token mode is not read"))
    c.check("below: the fact cites the cell's file:line and says how the table states it",
            (facts["expand"]["where"], facts["expand"]["detail"], facts["expand"]["answeredBy"]),
            (["fixture.cpp:1"], "BELOW token mode expand (fixture)", "coverage_join"))
    stablehlo = below_model(cell("TRANSLATED", "emit"), offset_cell=cell("COMPOSED", "expand"))
    c.check("below: each of OFFSET_EXPANDED / BELOW_EXPANDED reads its own cell (OFFSET expands, BELOW is emitted)",
            (stablehlo.fact(cj.OFFSET_EXPANDED)["verdict"], stablehlo.fact(cj.BELOW_EXPANDED)["verdict"],
             stablehlo.facts()["offsetMode"], stablehlo.facts()["belowMode"]), ("HOLDS", "ABSENT", "EXPAND", "EMIT"))
    cond = below_model(cell("COMPOSED", "expand", [(MLX_DEVICE_ATOM, "COMPOSED"), ("!(%s)" % MLX_DEVICE_ATOM, "TRANSLATED")]))
    f = cond.fact(cj.BELOW_EXPANDED)
    atom = f["atoms"][0] if f["atoms"] else None
    c.check("below: a CONDITIONAL cell is a CONDITIONAL fact over the named atoms; expand in the matching world only",
            (f["verdict"], atom is not None and bool(f["fn"]({atom: True})), atom is not None and bool(f["fn"]({atom: False}))),
            ("CONDITIONAL", True, False))
    c.check("below: the fallback readers list the fact and the source's answer, when it gives one, still wins",
            (cj.BELOW_EXPANDED in cj.FALLBACK_FACTS,
             cj.build_lane_model("L", lane("emit", "emit"), False, None, caps_raw(), "cpu", src_facts(facts={
                 cj.BELOW_EXPANDED: sfact("HOLDS", "source says so")})).fact(cj.BELOW_EXPANDED)["answeredBy"]),
            (True, "coverage_source"))
    # the effect on a row: the row states one lane set that holds BELOW_EXPANDED (it asks the expanded BELOW's expression ops) and one
    # that does not
    vocab = VOCAB + (("BELOW_EXPANDED", "TYPE", "-"),)
    blocks = row6("belowrow", "F32", "MAP", [("-", "READ"), ("BELOW_EXPANDED", "READ,BELOW")],
                  [("-", "input"), ("BELOW_EXPANDED", "input,scalar")])
    rf = cj.parse_row_facts("\n".join(["ROWFACTS_FORMAT 2", "ROWFACTS_ARTIFACT cpu"] + vocab_lines(vocab) + blocks) + "\n",
                            expr_names=v16_expr_names())
    cells = cells_for(INPUT="TRANSLATED", SCALAR_PARAM="SUPPLIED")
    ms = {"emits": below_model(cell("TRANSLATED", "emit"), extra=cells, name="emits"),
          "expands": below_model(cell("COMPOSED", "expand"), extra=cells, name="expands"),
          "undecided": below_model(None, extra=cells, name="undecided", drop=True),
          "depends": below_model(cell("COMPOSED", "expand", [(MLX_DEVICE_ATOM, "COMPOSED"),
                                                             ("!(%s)" % MLX_DEVICE_ATOM, "TRANSLATED")]), extra=cells,
                                 name="depends")}
    row = cj.join_rows(rf, ms)["belowrow"]["lanes"]
    c.check("below join: a lane that emits BELOW asks the plain lane set (IMPLEMENTED); one that expands it asks the expanded BELOW's "
            "ops (NATIVE, the supplied SCALAR_PARAM named)",
            [(row[n]["verdict"], [b["primitive"] for b in row[n]["blockedBy"]]) for n in ("emits", "expands")],
            [(cj.IMPLEMENTED, []), (cj.NATIVE, ["EXPR:SCALAR_PARAM"])])
    c.check("below join: a BELOW cell that depends on a device is CONDITIONAL on that named condition, never on BELOW_EXPANDED itself",
            (row["depends"]["verdict"], row["depends"]["conditions"]), (cj.CONDITIONAL, ["DEVICE_PROFILE"]))
    c.check("below join: a lane with no BELOW cell stays CONDITIONAL on the fact (undecided), the reading every lane had before",
            (row["undecided"]["verdict"], row["undecided"]["conditions"]),
            (cj.CONDITIONAL, ["LANE_CAPABILITY:BELOW_EXPANDED"]))


HJT_INT64 = "kernelspec::DeviceCapability::INT64"
HJT_FP64 = "kernelspec::DeviceCapability::FP64"


def hjt_required(texts, at=("tab.h:7",), when=None):
    """A TENSOR cell the table states a require() for (coverage_source cell shape: requires / requiresAt / requiresWhen)."""
    c = cell("TRANSLATED", "emit")
    c["requires"] = list(texts)
    c["requiresAt"] = list(at) if at is not None else []
    c["requiresWhen"] = [[] for _ in texts] if when is None else when
    return c


def hjt_legalizations(by_engine=None, unread=(), of_capability=None):
    return {"names": ["FP64_SOFT_EXACT", "INT64_WORD_PAIR"], "unread": list(unread), "files": [],
            "ofCapability": of_capability if of_capability is not None else {"FP64": "FP64_SOFT_EXACT",
                                                                             "INT64": "INT64_WORD_PAIR"},
            "byEngine": by_engine or {}}


def case_hjt_w12_cell_requirement(c):
    """W12: a lane table's require(op, capability) (TensorLaneTable::require, KernelLaneTables.h:1404) is a device requirement of the op's
    cell: legality() declines the token on a device that lacks the capability (:1731-1741), and the engine's cell admits when ANY
    coverage device profile does (engineLaneCoverage).  The join ignored it: Vulkan's REQUIRE(POSITIONS, INT64) was not on any row."""
    decl = declared_of("L", [fprofile("full", caps=("INT64", "FP64")), fprofile("lacking", caps=())])
    lacking_only = declared_of("L", [fprofile("lacking", caps=()), fprofile("lacking2", caps=("FP64",))])
    runtime_only = declared_of("L", [fprofile("rt", caps=(), runtime_caps={"INT64": "device.int64 (fx.cpp:12)"})])
    req = lambda texts, declared, **kw: cj.cell_requirement(hjt_required(texts, **kw), declared, "L")
    c.check("W12 reader: a cell that states no require() has no requirement", cj.cell_requirement(cell("TRANSLATED", "emit"), decl, "L"),
            None)
    r = req([HJT_INT64], decl)
    c.check("W12 reader: the capability, the require() line and the per-profile verdicts; the best profile decides",
            (r["capabilities"], r["where"], r["best"], [(p["profile"], p["verdict"]) for p in r["profiles"]]),
            (["INT64"], ["tab.h:7"], "HOLDS", [("full", "HOLDS"), ("lacking", "ABSENT")]))
    c.check("W12 reader: a profile without the capability names it, as DeviceProfile::lacks does",
            "lacking lacks INT64" in r["profiles"][1]["detail"], True)
    c.check("W12 reader: no profile has the capability -> ABSENT",
            (req([HJT_INT64], lacking_only)["best"], req([HJT_FP64], lacking_only)["best"]), ("ABSENT", "HOLDS"))
    c.check("W12 reader: a capability only decided at run time is CONDITIONAL, never HOLDS or ABSENT",
            (req([HJT_INT64], runtime_only)["best"], "device.int64" in req([HJT_INT64], runtime_only)["profiles"][0]["detail"]),
            ("CONDITIONAL", True))
    c.check("W12 reader: every capability of a multi-capability requirement must hold (sorted in enum order; the lacking one is cited)",
            (req([HJT_INT64, HJT_FP64], decl)["capabilities"], req([HJT_INT64, HJT_FP64], decl)["best"],
             req([HJT_INT64, HJT_FP64], lacking_only)["profiles"][1]["detail"].endswith("lacks INT64 (fixture INT64)")),
            (["FP64", "INT64"], "HOLDS", True))
    c.check("W12 reader: the cell's own line stands in for a require() whose line the cell does not carry",
            req([HJT_INT64], decl, at=None)["where"], ["fixture.cpp:1"])
    c.check("W12 reader: profiles that were not read leave the requirement the named condition",
            (req([HJT_INT64], None)["best"], req([HJT_INT64], None)["why"]), ("CONDITIONAL", "the device profiles are not read"))
    unread = req(["kCapabilityFromAFunction"], decl)
    c.check("W12 reader: a require() argument that is not a DeviceCapability enumerator is never guessed",
            (unread["best"], unread["unread"], cj.requirement_atom(unread)),
            ("CONDITIONAL", ["kCapabilityFromAFunction"], "DEVICE_CAPABILITY:unread (kCapabilityFromAFunction)"))
    guarded = req([HJT_INT64], decl, when=[["kRuntimeFlag"]])
    c.check("W12 reader: a require() under a run-time condition is CONDITIONAL on it",
            (guarded["best"], guarded["guarded"], cj.requirement_atom(guarded)),
            ("CONDITIONAL", ["kRuntimeFlag"], "DEVICE_CAPABILITY:INT64 when kRuntimeFlag"))
    # ---- the effect on a row: REQUIRE present (satisfied / unsatisfied / undecided) and absent -----------------------------------
    rf = cj.parse_row_facts("\n".join(["ROWFACTS_FORMAT 2", "ROWFACTS_ARTIFACT cpu"] + vocab_lines(VOCAB) + row6(
        "reqrow", "F32", "MAP", [("-", "READ")], [("-", "input")])) + "\n", expr_names=v16_expr_names())
    cells = cells_for(INPUT="TRANSLATED")

    def lane_model(name, texts, declared, legalizations=None):
        l = lane("emit", "emit", expr_extra=cells)
        if texts:
            l["tensor"]["READ"] = hjt_required(texts)
        caps = caps_raw()
        if declared is not None:
            caps = dict(caps, profiles=dict(declared, legalizations=legalizations) if legalizations else declared)
        return cj.build_lane_model(name, l, False, None, caps, "cpu")

    ms = {"absent": lane_model("absent", [], decl),
          "satisfied": lane_model("satisfied", [HJT_INT64], declared_of("satisfied", [fprofile("full", caps=("INT64",)),
                                                                                        fprofile("lacking", caps=())])),
          "unsatisfied": lane_model("unsatisfied", [HJT_INT64], declared_of("unsatisfied", [fprofile("lacking", caps=())])),
          "runtime": lane_model("runtime", [HJT_INT64], declared_of("runtime", [fprofile(
              "rt", caps=(), runtime_caps={"INT64": "device.int64 (fx.cpp:12)"})])),
          "unread": lane_model("unread", [HJT_INT64], None)}
    row = cj.join_rows(rf, ms)["reqrow"]["lanes"]
    c.check("W12 join: no require() -> IMPLEMENTED with no requirement on the lane",
            (row["absent"]["verdict"], ms["absent"].facts()["requirements"]), (cj.IMPLEMENTED, []))
    c.check("W12 join: a require() that some profile satisfies (the census's engine cell takes the best profile) stays IMPLEMENTED",
            (row["satisfied"]["verdict"], row["satisfied"]["conditions"]), (cj.IMPLEMENTED, []))
    c.check("W12 join: a require() that no profile satisfies declines the token: NATIVE, the blocker names the capability",
            (row["unsatisfied"]["verdict"], [(b["primitive"], b["cause"]) for b in row["unsatisfied"]["blockedBy"]]),
            (cj.NATIVE, [("TENSOR:READ", "DEVICE_LACKS_CAPABILITY:INT64")]))
    c.check("W12 join: a require() only a run-time device decides is CONDITIONAL on the named condition DEVICE_PROFILE",
            (row["runtime"]["verdict"], row["runtime"]["conditions"], cj.named_condition(row["runtime"]["conditions"][0])),
            (cj.CONDITIONAL, ["DEVICE_CAPABILITY:INT64"], "DEVICE_PROFILE"))
    c.check("W12 join: unread profiles leave the same named condition (the requirement is never dropped)",
            (row["unread"]["verdict"], row["unread"]["conditions"]), (cj.CONDITIONAL, ["DEVICE_CAPABILITY:INT64"]))
    facts = ms["unsatisfied"].facts()["requirements"]
    c.check("W12 join: the lane's facts carry the requirement, its require() line and every profile's verdict (JSON-serializable)",
            ([(f["table"], f["op"], f["capabilities"], f["where"], f["best"], [p["verdict"] for p in f["profiles"]]) for f in facts],
             json.loads(json.dumps(facts)) == facts),
            ([("tensor", "READ", ["INT64"], ["tab.h:7"], "ABSENT", ["ABSENT"])], True))
    text = cj.render_matrix({"cpu": cj.run_join(rf, {"satisfied": ms["satisfied"], "unsatisfied": ms["unsatisfied"]}, {})})
    c.check("W12 render: the markdown lists each requirement with its line, its best verdict and the per-profile verdicts",
            ("### Device requirements" in text,
             "- `satisfied` TENSOR `READ` requires INT64 (tab.h:7): best HOLDS; full=HOLDS; lacking=ABSENT" in text,
             "- `unsatisfied` TENSOR `READ` requires INT64 (tab.h:7): best ABSENT; lacking=ABSENT" in text), (True, True, True))
    c.check("W12 render: a join whose lanes state no require() has no such section",
            "### Device requirements" in cj.render_matrix({"cpu": cj.run_join(rf, {"absent": ms["absent"]}, {})}), False)
    # ---- an expression-table require() is the same mechanism -------------------------------------------------------------------
    expr_lane = lane("emit", "emit", expr_extra={"INPUT": hjt_required([HJT_FP64])})
    em = cj.build_lane_model("exprreq", expr_lane, False, None, dict(caps_raw(), profiles=declared_of("exprreq", [fprofile(
        "none", caps=())])), "cpu")
    c.check("W12 join: the requirement of an EXPR cell limits that expression op the same way",
            ([(f["table"], f["op"], f["best"]) for f in em.facts()["requirements"]],
             cj.join_rows(rf, {"exprreq": em})["reqrow"]["lanes"]["exprreq"]["verdict"],
             [(b["primitive"], b["cause"]) for b in cj.join_rows(rf, {"exprreq": em})["reqrow"]["lanes"]["exprreq"]["blockedBy"]]),
            ([("expr", "INPUT", "ABSENT")], cj.NATIVE, [("EXPR:INPUT", "DEVICE_LACKS_CAPABILITY:FP64")]))
    c.check("W12 join: a cell the lane does not implement keeps its own cause (the mode answers before the requirement)",
            cj.requirement_prim(cj.prim_from_cell(cell("REJECTED", "reject")), cj.cell_requirement(
                hjt_required([HJT_INT64]), lacking_only, "L")).fn({}), (cj.NOT, "REJECTED"))
    c.check("W12 join: a device-capability blocker exists only in the worlds where the condition is false; a lacking one in every world",
            (cj._condition_blocker({"cause": "DEVICE_CAPABILITY:INT64"}),
             cj._condition_blocker({"cause": "DEVICE_LACKS_CAPABILITY:INT64"})), (True, False))


def case_hjt_directive_continuation(c):
    """A preprocessor directive continues over every line whose RAW text ends in a backslash: line splicing (translation phase 2) precedes
    comment removal, so a backslash inside a block comment that spans a #define's lines continues it, though the comment-stripped text
    has blanked that backslash (VulkanLaneMetadata.h's SD_VULKAN_TENSOR_TRANSLATIONS).  control_context read such a macro's later lines
    as ordinary code of the enclosing function."""
    raw = ("void f() {\n"
           "#define BAIL() /* note \\\n"
           "   more */ \\\n"
           "  if (x) return;\n"
           "  int y = 1;\n"
           "}\n")
    code = cj.cs.strip_comments(raw)
    at = raw.index("int y")
    c.check("directive: the macro body after a continued block comment is not code; `int y` is a top-level statement of f",
            cj.control_context(code, raw, at), [])
    c.check("directive: read from the stripped text alone the same macro body is code (a braceless early return before `int y`)",
            [g[:2] for g in cj.control_context(code, code, at)], [("early-return", "if (x)")])
    plain = raw.replace("/* note \\\n   more */", "/* note more */")
    c.check("directive: a macro with no continued comment is unchanged (the body ends where the backslashes stop)",
            cj.control_context(cj.cs.strip_comments(plain), plain, plain.index("int y")), [])


def case_hjt_w12_engine_legalizations(c):
    """W12: DeviceProfile::lacks(mask) is hasOrLegalizes per capability (DeviceProfile.cpp:216-223): a device without INT64 still meets a
    requirement of it when the engine's lowering declared INT64_WORD_PAIR (registerEngineTypeLegalizations).  Vulkan's REQUIRE(POSITIONS,
    INT64) holds on mali / adreno / moltenvk through VulkanOpLowerings.cpp:1362."""
    lacking = fprofile("lacking", caps=())
    runtime = fprofile("rt", caps=(), runtime_caps={"INT64": "device.int64 (fx.cpp:12)"})
    full = fprofile("full", caps=("INT64",))
    declare = {"l": {"INT64_WORD_PAIR": {"where": ["v.cpp:9"], "guard": ""}}}
    verdict = lambda profile, leg, names=("INT64",), engine="L": cj.profile_requirement_verdict(
        dict(declared_of(engine, [profile]), legalizations=leg), profile, list(names), engine)
    got = verdict(lacking, hjt_legalizations(declare))
    c.check("W12 legalization: a profile without INT64 meets the requirement when the engine declares INT64_WORD_PAIR (and says how)",
            (got["verdict"], "INT64 is not native; met by the engine's legalization (INT64_WORD_PAIR declared at v.cpp:9)" == got["detail"]),
            ("HOLDS", True))
    c.check("W12 legalization: a native INT64 stays 'has' (no legalization is cited); a run-time one is met either way",
            (verdict(full, hjt_legalizations(declare))["detail"], verdict(runtime, hjt_legalizations(declare))["verdict"],
             verdict(runtime, hjt_legalizations(declare))["detail"].startswith("INT64 is decided at run time; met by")),
            ("has(INT64)", "HOLDS", True))
    c.check("W12 legalization: another engine's declaration does not apply; without any declaration the profile lacks INT64",
            (verdict(lacking, hjt_legalizations({"other": declare["l"]}))["verdict"], verdict(lacking, hjt_legalizations())["verdict"],
             cj.profile_requirement_verdict(declared_of("L", [lacking]), lacking, ["INT64"], "L")["verdict"]),
            ("ABSENT", "ABSENT", "ABSENT"))
    c.check("W12 legalization: only the capabilities typeLegalizationOfCapability names are legalized (MATRIX_UNIT is not)",
            verdict(lacking, hjt_legalizations(declare), names=("MATRIX_UNIT",))["verdict"], "ABSENT")
    c.check("W12 legalization: a legalization declared under a condition leaves the requirement CONDITIONAL, citing the condition",
            (lambda g: (g["verdict"], "only under inside `if (kFlag)` (v.cpp:8)" in g["detail"]))(verdict(lacking, hjt_legalizations(
                {"l": {"INT64_WORD_PAIR": {"where": ["v.cpp:9"], "guard": "inside `if (kFlag)` (v.cpp:8)"}}}))),
            ("CONDITIONAL", True))
    c.check("W12 legalization: an unread registerEngineTypeLegalizations call may declare it: CONDITIONAL, never ABSENT",
            (lambda g: (g["verdict"], "unread registerEngineTypeLegalizations call (w.cpp:3: engine argument" in g["detail"]))(
                verdict(lacking, hjt_legalizations(unread=[("w.cpp:3", "engine argument is not a kEngine<X> constant")]))),
            ("CONDITIONAL", True))
    decl = dict(declared_of("L", [lacking]), legalizations=hjt_legalizations(declare))
    r = cj.cell_requirement(hjt_required([HJT_INT64]), decl, "L")
    c.check("W12 legalization: the requirement record lists what the engine legalizes and every profile holds it",
            (r["best"], r["legalized"], [p["verdict"] for p in r["profiles"]]),
            ("HOLDS", ["INT64: INT64_WORD_PAIR declared at v.cpp:9"], ["HOLDS"]))
    # ---- the reader of the declarations --------------------------------------------------------------------------------------
    header = ("enum class DeviceCapability { FP64, INT64 };\n"
              "// a comment naming enum class TypeLegalization { NOT_THIS }\n"
              "enum class TypeLegalization { FP64_SOFT_EXACT, INT64_WORD_PAIR };\n"
              "bool registerEngineTypeLegalizations(const std::string& engine, TypeLegalizationMask legalizations);\n")
    profile_cpp = ("bool registerEngineTypeLegalizations(const std::string& engine, TypeLegalizationMask legalizations) {\n  return true;\n}\n"
                   "bool typeLegalizationOfCapability(DeviceCapability capability, TypeLegalization& legalization) {\n  switch (capability) {\n"
                   "    case DeviceCapability::FP64: legalization = TypeLegalization::FP64_SOFT_EXACT; return true;\n"
                   "    case DeviceCapability::INT64: legalization = TypeLegalization::INT64_WORD_PAIR; return true;\n"
                   "    default: return false;\n  }\n}\n")
    vulkan = ("#if HAVE_VULKAN\nvoid ensure() {\n"
              "  static const bool legalizations = kernelspec::registerEngineTypeLegalizations(\n"
              "      kernelspec::kEngineVulkan,\n"
              "      kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::INT64_WORD_PAIR) |\n"
              "          kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT));\n"
              "  if (kFlag) {\n    kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineGuarded,\n"
              "        kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::INT64_WORD_PAIR));\n  }\n"
              "  kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineGuarded,\n"
              "        kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT));\n"
              "  kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineGuarded,\n"
              "        kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::INT64_WORD_PAIR));\n}\n#endif\n")
    scope = ("#if HAVE_LEVELZERO && HAVE_MLIR\n"
             "[[maybe_unused]] const bool kDeclared = kernelspec::registerEngineTypeLegalizations(\n"
             "    kernelspec::kEngineLevelZero, kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT));\n#endif\n")
    odd = ("void f(const std::string& name, TypeLegalizationMask mask) {\n"
           "  kernelspec::registerEngineTypeLegalizations(name, mask);\n"
           "  kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineOdd, someMask);\n"
           "  kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineOdd,\n"
           "        kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::NOT_DECLARED));\n}\n")
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {cj.DEVICE_PROFILE_HEADER: header, cj.PROFILE_CPP: profile_cpp,
                    "libnd4j/include/graph/vulkan/V.cpp": vulkan, "libnd4j/include/graph/levelzero/Z.cpp": scope,
                    "libnd4j/include/graph/odd/O.cpp": odd})
        leg = cj.read_engine_legalizations(repo)
    flat = dict(((e, n), (s["where"], s["guard"])) for e, per in leg["byEngine"].items() for n, s in per.items())
    c.check("W12 reader: the enumerators of the TypeLegalization enum and the capability each legalizes are read from the tree",
            (leg["names"], leg["ofCapability"]), (["FP64_SOFT_EXACT", "INT64_WORD_PAIR"],
                                                   {"FP64": "FP64_SOFT_EXACT", "INT64": "INT64_WORD_PAIR"}))
    c.check("W12 reader: a call's engine is its kEngine<X> argument and its legalizations the terms of an OR of typeLegalizationBit()",
            (flat[("vulkan", "INT64_WORD_PAIR")], flat[("vulkan", "FP64_SOFT_EXACT")]),
            ((["libnd4j/include/graph/vulkan/V.cpp:3"], ""), (["libnd4j/include/graph/vulkan/V.cpp:3"], "")))
    c.check("W12 reader: a call under an `if` block is conditional; one unconditional call of the same legalization makes it unconditional",
            (flat[("guarded", "INT64_WORD_PAIR")][1] == "", flat[("guarded", "FP64_SOFT_EXACT")][1]), (True, ""))
    only_guarded = {"libnd4j/include/graph/vulkan/V.cpp": vulkan.replace(
        "  kernelspec::registerEngineTypeLegalizations(kernelspec::kEngineGuarded,\n"
        "        kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::INT64_WORD_PAIR));\n}\n#endif\n", "}\n#endif\n")}
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, dict({cj.DEVICE_PROFILE_HEADER: header, cj.PROFILE_CPP: profile_cpp}, **only_guarded))
        guarded = cj.read_engine_legalizations(repo)["byEngine"]["guarded"]["INT64_WORD_PAIR"]
    c.check("W12 reader: a call that sits only under an `if` carries the condition (guard text with file:line)",
            (guarded["guard"].startswith("inside `if (kFlag)` (libnd4j/include/graph/vulkan/V.cpp:7"), guarded["where"]),
            (True, ["libnd4j/include/graph/vulkan/V.cpp:8"]))      # the `if` opens at :7, the call is on :8
    c.check("W12 reader: a file-scope declaration under `#if HAVE_X` is a build guard of the lane's own file, not a condition",
            flat[("levelzero", "FP64_SOFT_EXACT")], (["libnd4j/include/graph/levelzero/Z.cpp:2"], ""))
    c.check("W12 reader: the declaration and the definition are not calls; a call that names its engine or mask another way, or a "
            "legalization the enum does not have, is unread with its file:line, never guessed",
            ([(w.split(":")[0], why.split(":")[0]) for w, why in leg["unread"]], "odd" in leg["byEngine"]),
            ([("libnd4j/include/graph/odd/O.cpp", "the engine argument is not a kEngine<X> constant (or the call has not two arguments)"),
              ("libnd4j/include/graph/odd/O.cpp", "the mask is not an OR of typeLegalizationBit(TypeLegalization"),
              ("libnd4j/include/graph/odd/O.cpp", "the mask is not an OR of typeLegalizationBit(TypeLegalization")], False))
    c.check("W12 reader: the files read are the header, the definition and the files that hold a call",
            sorted(leg["files"]), sorted([cj.DEVICE_PROFILE_HEADER, cj.PROFILE_CPP, "libnd4j/include/graph/vulkan/V.cpp",
                                          "libnd4j/include/graph/levelzero/Z.cpp", "libnd4j/include/graph/odd/O.cpp"]))
    with tempfile.TemporaryDirectory() as repo:
        tree(repo, {cj.DEVICE_PROFILE_HEADER: "enum class DeviceCapability { FP64, INT64 };\n",
                    cj.PROFILE_CPP: "bool x() { return true; }\n", "libnd4j/include/graph/vulkan/V.cpp": vulkan})
        none = cj.read_engine_legalizations(repo)
    c.check("W12 reader: a tree whose DeviceProfile.h has no TypeLegalization enum has no legalization at all (has() alone decides)",
            (none["names"], none["ofCapability"], none["byEngine"], none["unread"]), ([], {}, {}, []))
    c.check("W12 legalization: engine_legalizes answers DECLARED / CONDITIONAL / NONE from the declarations the declared profiles carry",
            [cj.engine_legalizes(dict(declared_of("L", []), legalizations=hjt_legalizations(declare)), "L", cap)[0]
             for cap in ("INT64", "FP64", "MATRIX_UNIT")] + [cj.engine_legalizes(declared_of("L", []), "L", "INT64")[0]],
            ["DECLARED", "NONE", "NONE", "NONE"])


HJT_NPOT = "REDUCE_EXTENT_NOT_POWER_OF_TWO"
HJT_PADDED = "REDUCE_EXTENT_PADDED"


def hjt_gate(shape, tokens, lane_conditions=(), companions=(("REDUCE_FOLDS",),), kind="REDUCE", presentation="WHOLE", row=(),
             where="pp.cpp:280"):
    """One SHAPE-gated entry of the program-primitive table (coverage_source.read_shape_gates)."""
    return {"kind": kind, "presentation": presentation, "shape": list(shape), "row": list(row), "lane": list(lane_conditions),
            "tokens": list(tokens), "companions": [list(c) for c in companions], "where": where}


def hjt_gates(*gates):
    return {"file": "pp.cpp", "blocks": 1, "shape": [HJT_NPOT, HJT_PADDED], "gates": list(gates)}


def case_hjt_t8_shape_gates(c):
    """T8: a table entry whose condition is an extent the dispatch fixes (REDUCE_EXTENT_NOT_POWER_OF_TWO, REDUCE_EXTENT_PADDED, ...) adds
    its tokens to a dispatch of that shape only.  The facts file lists one canonical dispatch per row, whose power-of-two extent never lists
    PAD, so a whole-space lane that expands REDUCE and rejects PAD read IMPLEMENTED for every reduce row.  The gates are read from the
    table (coverage_source.read_shape_gates); each SHAPE condition the group does not hold is the named condition `PER_CALL:<NAME>`."""
    npot = hjt_gate([HJT_NPOT], ["PAD"], ["REDUCE_EXPANDED"], where="pp.cpp:280")
    padded = hjt_gate([HJT_PADDED], ["SELECT", "BELOW"], (), where="pp.cpp:279")
    cells = cells_for(INPUT="TRANSLATED")

    def gate_model(name, gates, whole=True, pad="REJECTED", reduce_mode="expand", select="TRANSLATED", below="TRANSLATED"):
        l = lane(reduce_mode, "emit", select=select, below=below, expr_extra=cells)
        l["tensor"]["PAD"] = cell(pad, "emit" if pad == "TRANSLATED" else "reject")
        return cj.build_lane_model(name, l, whole, ["fixture.cpp:9"] if whole else [], caps_raw(), "cpu", None, None, None, gates)

    def rows(conditions="REDUCE_FOLDS", vocab=None, token_sets=None, kind="REDUCE"):
        block = row6("redrow", "F32", kind, token_sets or [("-", "REDUCE,READ"), ("REDUCE_EXPANDED", "REDUCE,READ,HALVES")],
                     [("-", "input")])
        block[0] = block[0][:-1] + conditions        # the ROWFACT line's conditions column
        return cj.parse_row_facts("\n".join(["ROWFACTS_FORMAT 2", "ROWFACTS_ARTIFACT cpu"] + vocab_lines(vocab or VOCAB) + block) + "\n",
                                  expr_names=v16_expr_names())

    def verdict(model_, rf=None):
        rec = cj.join_rows(rf or rows(), {model_.engine: model_})["redrow"]["lanes"][model_.engine]
        return rec

    both = hjt_gates(npot, padded)
    control = verdict(gate_model("control", None))
    c.check("T8 control: a lane model handed no table keeps the reading the facts file gives (IMPLEMENTED, no condition)",
            (control["verdict"], control["conditions"]), (cj.IMPLEMENTED, []))
    r = verdict(gate_model("whole", both))
    c.check("T8 join: a whole-space lane that expands REDUCE and rejects PAD is CONDITIONAL on the extent not being a power of two",
            (r["verdict"], r["conditions"]), (cj.CONDITIONAL, ["PER_CALL:" + HJT_NPOT]))
    worlds = dict((tuple(sorted(case["when"].items())), case) for case in r["groups"][0]["cases"])
    world = lambda npot_holds, padded_holds: worlds[(("PER_CALL:" + HJT_NPOT, npot_holds), ("PER_CALL:" + HJT_PADDED, padded_holds))]
    c.check("T8 join: the world without the shape is IMPLEMENTED and the world with it is NATIVE on TENSOR:PAD, whose blocker names the "
            "condition it exists under (a padded extent asks SELECT and BELOW, which this lane implements)",
            (world(False, False)["verdict"], world(True, False)["verdict"],
             [(b["primitive"], b.get("when")) for b in world(True, False)["blockedBy"]], world(False, True)["verdict"]),
            (cj.IMPLEMENTED, cj.NATIVE, [("TENSOR:PAD", ["PER_CALL:" + HJT_NPOT])], cj.IMPLEMENTED))
    c.check("T8 join: the named condition is PER_CALL (decided from the dispatch's extents)",
            cj.named_condition("PER_CALL:" + HJT_NPOT), "PER_CALL")
    both_rejected = verdict(gate_model("both", both, below="REJECTED"))
    c.check("T8 join: two gates on one lane are two conditions, each naming the tokens it asks",
            (both_rejected["verdict"], both_rejected["conditions"]),
            (cj.CONDITIONAL, ["PER_CALL:" + HJT_NPOT, "PER_CALL:" + HJT_PADDED]))
    c.check("T8 join: a lane that implements the gate's tokens is asked nothing it lacks (IMPLEMENTED)",
            verdict(gate_model("pad", both, pad="TRANSLATED"))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: the gate of a presentation applies to lanes of that presentation only (a POSITION lane is unaffected)",
            verdict(gate_model("position", both, whole=False))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: a lane condition of the gate decides it (a lane that emits REDUCE holds no REDUCE_EXPANDED: the PAD gate is out)",
            verdict(gate_model("emit", hjt_gates(npot), reduce_mode="emit"))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: the gate of another program kind is not applied",
            verdict(gate_model("kind", both), rows(kind="MAP"))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: a group that holds none of a companion's ROW conditions has no fold, so no extent (the gate is not applied)",
            verdict(gate_model("nofold", both), rows(conditions="-"))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: a gate whose ROW condition the group lacks is not applied; one whose companions are none is never applied",
            (verdict(gate_model("rowcond", hjt_gates(hjt_gate([HJT_NPOT], ["PAD"], ["REDUCE_EXPANDED"], row=["LOSS_PASSES"]))))["verdict"],
             verdict(gate_model("nocompanion", hjt_gates(hjt_gate([HJT_NPOT], ["PAD"], ["REDUCE_EXPANDED"], companions=()))))["verdict"]),
            (cj.IMPLEMENTED, cj.IMPLEMENTED))
    c.check("T8 join: a companion with no ROW condition (a NORM or ATTENTION block) applies to every group of the kind",
            verdict(gate_model("always", hjt_gates(hjt_gate([HJT_NPOT], ["PAD"], ["REDUCE_EXPANDED"], companions=([],)))),
                    rows(conditions="-"))["verdict"], cj.CONDITIONAL)
    c.check("T8 join: a group whose canonical dispatch holds the SHAPE condition already carries the tokens in its ROWTOKENS lines "
            "(the gate is not asked twice)",
            verdict(gate_model("held", both), rows(conditions="REDUCE_FOLDS," + HJT_NPOT + "," + HJT_PADDED))["verdict"], cj.IMPLEMENTED)
    c.check("T8 join: a DISPATCH_DECLINED group asks no token",
            verdict(gate_model("declined", both), rows(conditions="DISPATCH_DECLINED,REDUCE_FOLDS"))["verdict"], cj.IMPLEMENTED)
    # a facts file that names the SHAPE condition in its own vocabulary decides it with its own ROWTOKENS lines (never twice)
    named = VOCAB + ((HJT_NPOT, "PER_CALL", "-"),)
    rf_named = rows(vocab=named, token_sets=[("-", "REDUCE,READ"), ("REDUCE_EXPANDED", "REDUCE,READ,HALVES"),
                                             (HJT_NPOT, "REDUCE,READ"),
                                             ("REDUCE_EXPANDED&" + HJT_NPOT, "REDUCE,READ,HALVES,PAD")])
    rn = verdict(gate_model("named", hjt_gates(npot)), rf_named)
    c.check("T8 join: a vocabulary that names the condition answers it from its own lines, with the one named condition",
            (rn["verdict"], rn["conditions"]), (cj.CONDITIONAL, ["PER_CALL:" + HJT_NPOT]))
    c.check("T8 join: ... and the join added no atom of its own (the file's conditions are the only ones)",
            sorted(set(k for case in rn["cases"] for k in case["when"])), ["PER_CALL:" + HJT_NPOT])
    # ---- the lane's facts and the markdown ----------------------------------------------------------------------------------------
    gated = gate_model("gated", both)
    ok = gate_model("ok", both, pad="TRANSLATED")
    facts = gated.facts()["shapeGates"]
    c.check("T8 facts: the gates the lane does not implement, with the state of each token, the conditions and the table line",
            (facts["status"], facts["file"], [(g["kind"], g["shape"], g["lane"], g["tokens"], g["where"]) for g in facts["gates"]]),
            ("READ", "pp.cpp", [("REDUCE", [HJT_NPOT], ["REDUCE_EXPANDED"], {"PAD": "NOT"}, "pp.cpp:280")]))
    c.check("T8 facts: a lane that implements a gate's tokens does not list it; the record is JSON-serializable",
            (ok.facts()["shapeGates"]["gates"], json.loads(json.dumps(facts)) == facts), ([], True))
    c.check("T8 facts: a conditional token is CONDITIONAL, an absent one NOT_IN_UNIVERSE",
            (gate_model("cond", both, pad="TRANSLATED").token_state("PAD"),
             gate_model("cond2", both).token_state("NO_SUCH_OP"),
             cj.build_lane_model("c3", dict(lane("expand", "emit", expr_extra=cells), tensor=dict(
                 lane("expand", "emit")["tensor"], PAD=cell("COMPOSED", "expand", [(MLX_DEVICE_ATOM, "COMPOSED"),
                                                                                   ("!(%s)" % MLX_DEVICE_ATOM, "REJECTED")]))),
                                 True, [], caps_raw(), "cpu").token_state("PAD")),
            (cj.IMPLEMENTED, "NOT_IN_UNIVERSE", cj.CONDITIONAL))
    unread = cj.build_lane_model("unread", lane("expand", "emit", expr_extra=cells), True, [], caps_raw(), "cpu", None, None, None,
                                 {"error": "ProgramPrimitives.cpp: table moved"})
    none = cj.build_lane_model("none", lane("expand", "emit", expr_extra=cells), True, [], caps_raw(), "cpu")
    c.check("T8 facts: a table that did not read is stated as not read with the reason; a lane handed no table says it applied none",
            ([unread.facts()["shapeGates"][k] for k in ("status", "reason")], none.facts()["shapeGates"]["status"]),
            (["NOT_READ", "ProgramPrimitives.cpp: table moved"], "NOT_APPLIED"))
    c.check("T8 join: a table that did not read applies no gate (the file's own reading stands)",
            verdict(unread)["verdict"], cj.IMPLEMENTED)
    text = cj.render_matrix({"cpu": cj.run_join(rows(), {"gated": gated, "ok": ok, "unread": unread}, {})})
    c.check("T8 render: the markdown lists each unimplemented gate with its table line, its tokens and the groups it applies to",
            ("### Shape-gated tokens" in text,
             "- `gated` WHOLE REDUCE (pp.cpp:280): %s and REDUCE_EXPANDED needs PAD; lane: PAD=NOT; applies to a group that holds "
             "REDUCE_FOLDS" % HJT_NPOT in text,
             "`ok` WHOLE REDUCE" in text, "- shape gates not read: ProgramPrimitives.cpp: table moved" in text), (True, True, False, True))
    c.check("T8 render: a join whose lanes state no gate and read no table has no such section",
            "### Shape-gated tokens" in cj.render_matrix({"cpu": cj.run_join(rows(), {"ok": ok, "none": none}, {})}), False)
    c.check("T8 conditional cells: the join's conditional-cell section names the condition and the rows",
            "- lane `gated`: PER_CALL:%s: 1 rows (redrow)" % HJT_NPOT in text, True)
    c.check("T8 blocker: a blocker that exists only under a shape condition is a condition blocker, so it never reads as what blocks the "
            "dtype in every world",
            (cj._condition_blocker({"cause": "REJECTED", "when": ["PER_CALL:" + HJT_NPOT]}), cj._condition_blocker({"cause": "REJECTED"})),
            (True, False))
    # ---- load_lane_data / source_shape_gates ---------------------------------------------------------------------------------------
    payload_gates = hjt_gates(npot)
    c.check("T8 load: a lanes payload carries its own table (None when it has none: no gate is applied)",
            (cj.source_shape_gates("unused", {"shapeGates": payload_gates}) is payload_gates, cj.source_shape_gates("unused", {})), (True, None))
    with tempfile.TemporaryDirectory() as empty:
        err = cj.source_shape_gates(empty)
    c.check("T8 load: a tree whose table cannot be read gives the reason, never an empty table",
            (sorted(err), "ProgramPrimitives" in err["error"]), (["error"], True))


def case_hjt_dtype_keys(c):
    """BOOL / FP8 keys: the join keys a row's per-dtype verdicts by the census dtype codes (nativeCoverageDtypes: the thirteen KDT mask
    bits, BOOL among them, and the native-only storage types F8, F8_E5M2, UTF8, UTF16, UTF32).  DTYPE_LABELS is the twin of
    coverage_source.read_coverage_dtypes: a tree whose census differs is stated, never silently joined; a DTYPE_<ordinal> label (what
    dtypeLabel() prints for a type that is no mask bit, FP8 included) resolves through array/DataType.h."""
    repo = cj.cs.default_repo()
    real = cj.cs.read_coverage_dtypes(repo)
    st = cj.check_dtype_vocabulary(repo)
    c.check("dtype keys: the census codes of the real tree are exactly the join's table (status READ, no problem)",
            (st["status"], st.get("problems"), st["labels"] == cj.DTYPE_LABELS), ("READ", None, True))
    c.check("dtype keys: BOOL and both FP8 formats are keys with their DataTypes; the native-only storage types are the ones with no mask bit",
            ([cj.DTYPE_LABELS[k] for k in ("BOOL", "F8", "F8_E5M2")], st["nativeOnly"], st["unboundBits"]),
            (["BOOL", "FLOAT8", "FLOAT8_E5M2"], ["UTF8", "UTF16", "UTF32"], []))
    c.check("dtype keys: dtypeLabel's DTYPE_<ordinal> spelling of a type that is no mask bit resolves through DataType.h (strings included); a "
            "mask bit's own ordinal (FP8/F32) and an unnamed BIT_<n> do not",
            ([cj.dtype_name(k) for k in ("DTYPE_50", "DTYPE_51", "DTYPE_52", "DTYPE_2", "DTYPE_19", "DTYPE_9", "BIT_3", "F8", "F8_E5M2", "BOOL")], sorted(st["opaque"])[:3]),
            (["UTF8", "UTF16", "UTF32", None, None, None, None, "FLOAT8", "FLOAT8_E5M2", "BOOL"], ["DTYPE_0", "DTYPE_100", "DTYPE_15"]))
    c.check("dtype keys: an FP8 accumulator is a float compare under its code; an integer is not",
            [cj._compares_floats(k) for k in ("F8", "F8_E5M2", "I32", "BOOL")],
            [True, True, False, False])

    class Rec(object):
        def __init__(self, types):
            self.types = types

        def type_of(self, d):
            return self.types

        def part_type_of(self, d, part):
            return self.types

    c.check("dtype keys: the compute / storage types of a dispatch resolve DTYPE_<ordinal> (a non-mask storage type) and mask codes (FP8), and a row with no "
            "ROWTYPES line takes its dtype's own DataType",
            (cj.dispatch_types(Rec(("F32", "F8")), "F8"), cj.dispatch_types(Rec(("F32", "DTYPE_50")), "UTF8"),
             cj.dispatch_types(Rec(None), "F8_E5M2"), cj.dispatch_types(Rec(None), "BOOL")),
            (("FLOAT32", "FLOAT8"), ("FLOAT32", "UTF8"), (None, "FLOAT8_E5M2"), (None, "BOOL")))

    # ---- a tree whose census differs from the join's table, and trees that cannot be read ------------------------------------------
    def vocab_of(**labels):
        return dict(real, labels=dict(real["labels"], **labels))

    extra = cj.check_dtype_vocabulary("unused", {"dtypeVocabulary": vocab_of(F4="FLOAT4")})
    gone = dict(real, labels=dict((k, v) for k, v in real["labels"].items() if k != "F8_E5M2"))
    missing = cj.check_dtype_vocabulary("unused", {"dtypeVocabulary": gone})
    differ = cj.check_dtype_vocabulary("unused", {"dtypeVocabulary": vocab_of(BOOL="UINT8")})
    c.check("dtype keys: a census code the join lacks, a code the census lacks and a code bound to another DataType are stated as MISMATCH",
            [(r["status"], r["problems"]) for r in (extra, missing, differ)],
            [("MISMATCH", {"onlyInSource": ["F4"]}), ("MISMATCH", {"onlyInJoin": ["F8_E5M2"]}), ("MISMATCH", {"differ": ["BOOL"]})])
    none = cj.check_dtype_vocabulary("unused", {})
    c.check("dtype keys: a lanes payload with no vocabulary is NOT_CHECKED and leaves no DTYPE_<ordinal> binding behind",
            (none["status"], cj.dtype_name("DTYPE_2")), ("NOT_CHECKED", None))
    with tempfile.TemporaryDirectory() as empty:
        unread = cj.check_dtype_vocabulary(empty)
    c.check("dtype keys: a tree whose census cannot be read is NOT_READ with the reason, never an empty vocabulary",
            (unread["status"], "KernelLaneCoverage" in unread["reason"], cj.dtype_name("DTYPE_2")), ("NOT_READ", True, None))

    # ---- the keys of a joined row ---------------------------------------------------------------------------------------------------
    cj.check_dtype_vocabulary(repo)
    dtypes = "F32,BOOL,F8,F8_E5M2"
    head = ["ROWFACTS_FORMAT 2", "ROWFACTS_ARTIFACT cpu"] + vocab_lines(VOCAB)
    block = row6("r_dt", dtypes, "MAP", [("-", "READ")], [("-", "input")])
    rf = cj.parse_row_facts("\n".join(head + block) + "\n", expr_names=v16_expr_names())
    c.check("dtype keys: a facts file may state BOOL, F8 and F8_E5M2 dtypes (known labels: no violation)", rf.violations, [])
    model = cj.build_lane_model("L", lane("expand", "emit", expr_extra=cells_for(INPUT="TRANSLATED")), True, [], caps_raw(), "cpu")
    res = cj.run_join(rf, {"L": model}, {}, expected={"r_dt": ["F32", "BOOL", "F8", "F8_E5M2", "U8"]})
    rec = res["rows"]["r_dt"]["lanes"]["L"]
    c.check("dtype keys: the row's verdicts carry a key per stated dtype, BOOL and FP8 among them (U8: a descriptor dtype with no program)",
            (sorted(rec["dtypeVerdicts"]), rec["dtypeVerdicts"]["U8"]), (["BOOL", "F32", "F8", "F8_E5M2", "U8"], cj.NATIVE))
    vocab = res["dtypeVocabulary"]
    c.check("dtype keys: the chip record counts the rows that state each code and lists the codes no row states",
            (vocab["status"], [vocab["rowsStating"][k] for k in ("F32", "BOOL", "F8", "F8_E5M2", "U8", "I64", "UTF8")],
             vocab["unstated"][-4:], vocab["otherLabels"], json.loads(json.dumps(vocab)) == vocab),
            ("READ", [1, 1, 1, 1, 1, 0, 0], ["U64", "UTF8", "UTF16", "UTF32"], {}, True))
    text = cj.render_matrix({"cpu": res})
    c.check("dtype keys: the markdown states the census codes read, the rows per code, the codes no row states and the storage types "
            "that have no mask bit",
            ("### Dtype keys" in text, "exactly the join's table (18 codes)" in text,
             "rows stating each code: F32 1, F16 0," in text and " BOOL 1," in text and " F8 1, F8_E5M2 1," in text,
             "- no row states: F16, BF16," in text,
             "- storage types with no mask bit (the lane census sweeps the mask bits only, so no lane row is swept at them): "
             "UTF8, UTF16, UTF32" in text), (True, True, True, True, True))
    unknown = cj.parse_row_facts("\n".join(head + row6("r_dt", "F32,F4", "MAP", [("-", "READ")], [("-", "input")])) + "\n",
                                 expr_names=v16_expr_names())
    c.check("dtype keys: a dtype label the census does not print is still a violation of the facts file",
            [v["message"] for v in unknown.violations if "unknown dtype label" in v["message"]], ["unknown dtype label F4"])
    stale = cj.check_dtype_vocabulary("unused", {"dtypeVocabulary": vocab_of(F4="FLOAT4")})
    mismatched = cj.run_join(rf, {"L": model}, {})
    c.check("dtype keys: a MISMATCH is in the chip record and the markdown (the join keeps its own table and says so)",
            (mismatched["dtypeVocabulary"]["problems"], "DIFFER from the join's table: onlyInSource F4" in cj.render_matrix({"cpu": mismatched})),
            ({"onlyInSource": ["F4"]}, True))
    c.check("dtype keys: the vocabulary state is rebound by the next check (READ again for the real tree)",
            (stale["status"], cj.check_dtype_vocabulary(repo)["status"]), ("MISMATCH", "READ"))

    # ---- keyed cells (ADR-0196): a row whose output type is a call argument states "<BASE>><TARGET>" labels -------------------------
    c.check("dtype keys: a keyed label is known when both halves are census codes",
            (cj.known_label("F32>I64"), cj.known_label("BF16>F8_E5M2"), cj.known_label("F32>F4"), cj.known_label("F4>F32"),
             cj.known_label("F32>I64>I32")), (True, True, False, False, False))
    keyed = cj.parse_row_facts("\n".join(head + row6("r_cast", "F32>I64,F32>BOOL,BF16>F8_E5M2", "MAP", [("-", "READ")],
                                                       [("-", "input")])) + "\n", expr_names=v16_expr_names())
    c.check("dtype keys: a facts file may state keyed labels (known: no violation)", keyed.violations, [])
    keyed_res = cj.run_join(keyed, {"L": model}, {}, expected={"r_cast": ["F32>I64", "F32>BOOL", "BF16>F8_E5M2"]})
    c.check("dtype keys: the row's verdicts carry one key per keyed label, and the row states its base codes",
            (sorted(keyed_res["rows"]["r_cast"]["lanes"]["L"]["dtypeVerdicts"]),
             [keyed_res["dtypeVocabulary"]["rowsStating"][k] for k in ("F32", "BF16", "I64")]),
            (["BF16>F8_E5M2", "F32>BOOL", "F32>I64"], [1, 1, 0]))
    bad_pair = cj.parse_row_facts("\n".join(head + row6("r_cast", "F32>I64,F32>F4", "MAP", [("-", "READ")],
                                                         [("-", "input")])) + "\n", expr_names=v16_expr_names())
    c.check("dtype keys: a keyed label with a half the census does not print is a violation",
            [v["message"] for v in bad_pair.violations if "unknown dtype label" in v["message"]], ["unknown dtype label F32>F4"])


CASES = (case_parse, case_malformed, case_violations, case_join, case_columns, case_contract, case_capabilities,
         case_span_and_platform, case_never_resolves_per_token, case_no_program, case_delegation, case_census, case_crosscheck,
         case_delegation_crosscheck, case_render, case_whole_space, case_atoms, case_experiment, case_cli,
         case_inputs, case_monoid, case_lane_facts, case_alt_vocab, case_rowexpr6, case_flush, case_source_readers,
         case_helper_providers, case_claim_causes, case_flush_guards,
         case_offset_expanded, case_acl_filters, case_rowstatic_parse, case_rowstatic_acl, case_mapped_call_vocab,
         case_mapped_call_profiles, case_mapped_call_lane, case_mapped_call_crosscheck, case_experiment_v6,
         case_experiment_v7, case_declared_profiles, case_profile_calls_v8, case_v9_struct_defaults,
         case_v9_canonical_loop, case_v9_export_oneof, case_v9_lvalue_registration, case_v9_triton_and_mlx,
         case_v9_profile_set_drift, case_v9_chip_scope, case_v10_mapped_calls, case_v10_lane_readers,
         case_v10_sample_contradictions, case_v10_matrix_unit, case_v10_project_macros, case_v11_member_access_proofs,
         case_v11_lane_fact_readers, case_v12_sound_proofs, case_v12_registered_traits, case_v12_joint_samples,
         case_v12_mapping_reads, case_v12_delegation_reader, case_v12_eager_declines, case_v13_fact_function_samples,
         case_v13_builders_equal_samples, case_v13_fact_function_forms, case_v13_flush_reader,
         case_v13_mapping_origin_reader, case_v13_resolution_origin, case_v14_vulkan_inserts, case_v14_executed_forms,
         case_v14_unexecuted_forms, case_v14_reads_are_not_flagged, case_v14_aliases, case_v14_local_lists,
         case_v14_delegation_resolution_section, case_v15_describer_paths, case_f8_delegation_routes,
         case_v15_experiment_fixes, case_v15_format2_and_underived, case_v16_slot_and_per_token,
         case_v16_route_aware_outcomes, case_v16_route_split_and_aggregate, case_v16_row_cells, case_v16_primary_identity,
         case_v16_expr_names, case_v16_accumulator_free_monoid, case_v16_format2_contract, case_v16_idiom_rowexpr,
         case_hjt_w3_central_skip, case_hjt_w3_oracle_central_skip, case_hjt_t2_artifact_fold, case_hjt_t1_seal_derivation, case_hjt_w11_below_expanded,
         case_hjt_w12_cell_requirement, case_hjt_directive_continuation, case_hjt_w12_engine_legalizations,
         case_hjt_t8_shape_gates, case_hjt_dtype_keys)


def run_selftest(quiet=False, only=None):
    """Run every case, or with `only` (names or parts of names) just the cases whose name contains one of them."""
    c = Cases(quiet)
    for case in CASES:
        if only and not any(part in case.__name__ for part in only):
            continue
        try:
            case(c)
        except Exception as exc:  # a case that raises is a failure of that case
            c.failures.append(case.__name__)
            print("FAIL %s raised %s: %s" % (case.__name__, type(exc).__name__, exc))
    print("selftest: %d passed, %d failed" % (c.passed, len(c.failures)))
    return 1 if c.failures else 0


def run_without(argv):
    """`--without SWITCH [SWITCH ...] -- <coverage_join.py arguments>`: coverage_join.py's own command line with the named rule
    switches off (the reading of one rule being absent), for the before of a rule's before / after on a real census."""
    split = argv.index("--") if "--" in argv else len(argv)
    for name in argv[:split]:
        if not isinstance(getattr(cj, name, None), bool):
            raise SystemExit("%s is not a boolean switch of coverage_join" % name)
        setattr(cj, name, False)
    return cj.main(argv[split + 1:])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--without"]:
        sys.exit(run_without(sys.argv[2:]))
    sys.exit(run_selftest(only=sys.argv[1:]))

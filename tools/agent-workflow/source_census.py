#!/usr/bin/env python3
"""Source-only implementation census: backend x lane, read from declarations, free on every build.

No JVM, no probe, no census log.  Every number is read from text:

  lanes      coverage_source.read_all_lanes: per engine the ExprOp / TensorOp primitive verdicts and the
             TensorLaneTable::legality(REDUCE, monoid, accumulator) cells;
  helpers    delegation_source.scan_source: the PLATFORM_IMPL / PLATFORM_CHECK eager helpers per platform
             directory (op@engine);
  natives    the declarable-op declarations of libnd4j/include/ops/declarable/headers (DECLARE_*_OP / *_OP_IMPL;
             DECLARE_SYN counted apart) and the legacy op-enum rows of libnd4j/include/loops/legacy_ops.h
             (the (number, Name) tuples of every *_OPS table);
  backends   coverage_join.chip_build: what each native artifact under libnd4j/blasbuild/<chip> compiles (its
             compile database) and config.h; a lane is on a backend when the backend compiles the lane's source
             and the lane's guard holds under config.h plus that source's own -D options
             (coverage_join.eval_preprocessor, three-valued: a guard the text cannot decide is UNDECIDABLE).

Columns per backend x lane (primitive cells):
  implemented   LOWERING lanes: TRANSLATED / COMPOSED / LIBM / CENTRAL / TRANSLATED_OR_SUPPLIED cells;
  supportable   DELEGATION lanes and eager platform helpers: the same cells (a vendor library expresses the
                primitive), and for helpers the op@engine registrations the backend compiles;
  native        SUPPLIED cells: handed back to the native declared op;
  refused       REJECTED / UNASSIGNED cells;
  undecidable   CONDITIONAL / UNDECIDABLE / DERIVED_BY_SEAL / NOT_READ cells, plus every cell of a lane whose
                membership on the backend is undecidable.
Monoid cells (monoid x accumulator) are counted the same way from the reduce verdicts.

Commands:
  table  [--repo R] [--out MD] [--json J]
  record --tag T [--ledger-dir D] [--repo R]    append a `source-summary` ledger entry and write
                                                <ledger-dir>/latest-source-summary.md; ANY failure exits 5
                                                (RECORDER_EXIT), loudly, never 0 and never a test/build code.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import collections
import json
import os
import re
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_DEFAULT = Path("/home/agibsonccc/Documents/GitHub/deeplearning4j")
# Distinct from every wrapper outcome: 1 build/gate/test failure, 2 workflow_die / refused, 3 a coverage_ledger
# recorder, 4 run_test_batch's row-parity delta, 143 a killed batch.
RECORDER_EXIT = 5
FORMAT = "source-summary/1"

IMPLEMENTED_VERDICTS = frozenset(("TRANSLATED", "COMPOSED", "LIBM", "CENTRAL", "TRANSLATED_OR_SUPPLIED"))
NATIVE_VERDICTS = frozenset(("SUPPLIED",))
REFUSED_VERDICTS = frozenset(("REJECTED", "UNASSIGNED"))
UNDECIDABLE_VERDICTS = frozenset(("CONDITIONAL", "UNDECIDABLE", "DERIVED_BY_SEAL", "NOT_READ"))
COLUMNS = ("implemented", "supportable", "native", "refused", "undecidable")

DECL_HEADERS = "libnd4j/include/ops/declarable/headers"
LEGACY_OPS = "libnd4j/include/loops/legacy_ops.h"
_DECL_CALL = re.compile(r"^[ \t]*(DECLARE_\w+|\w+_OP_IMPL)\s*\(\s*(\w+)", re.M)
_NOT_OP_MACROS = frozenset(("DECLARE_TYPES", "DECLARE_SHAPE_FN", "DECLARE_SYN"))
_LEGACY_TABLE = re.compile(r"^#define\s+(\w+_OPS)\b(.*?)(?<!\\)$", re.M | re.S)
_LEGACY_TUPLE = re.compile(r"\(\s*(\d+)\s*,\s*(\w+)\s*\)")


def _tools_path():
    # the overlay copies (when staged) come first; the tree's own modules after them
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    tree = REPO_DEFAULT / "tools" / "agent-workflow"
    if str(tree) not in sys.path:
        sys.path.append(str(tree))


def classify(verdict):
    """One primitive / monoid verdict as a census class; a verdict outside the vocabulary is an error."""
    head = verdict.split(":", 1)[0]
    if head in IMPLEMENTED_VERDICTS:
        return "implemented"
    if head in NATIVE_VERDICTS:
        return "native"
    if head in REFUSED_VERDICTS or head in ("DECLINED", "NOT_APPLICABLE"):
        return "refused"
    if head in UNDECIDABLE_VERDICTS:
        return "undecidable"
    raise ValueError("census: verdict %r is outside the source vocabulary" % verdict)


def lane_counts(lane):
    """{"expr": {class: n}, "tensor": {...}, "monoid": {...}} of one lane; DELEGATION lanes report
    'implemented' as 'supportable'."""
    delegation = lane.get("kind") == "DELEGATION"
    out = {}
    for part in ("expr", "tensor"):
        c = collections.Counter()
        for cell in (lane.get(part) or {}).values():
            c[classify(cell["verdict"])] += 1
        out[part] = c
    c = collections.Counter()
    for per_acc in ((lane.get("monoids") or {}).get("verdicts") or {}).values():
        for cell in per_acc.values():
            c[classify(cell["verdict"])] += 1
    out["monoid"] = c
    if delegation:
        for c in out.values():
            if c.get("implemented"):
                c["supportable"] = c.pop("implemented")
    return {k: dict(v) for k, v in out.items()}


def read_native_declarations(repo):
    """{"declarable": {macro: n}, "declarable_ops": n, "synonyms": n, "legacy": {table: n}, "legacy_rows": n}."""
    by_macro, ops, syn = collections.Counter(), set(), 0
    base = Path(repo) / DECL_HEADERS
    for path in sorted(base.glob("*.h")):
        text = path.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
        for m in _DECL_CALL.finditer(text):
            macro, name = m.group(1), m.group(2)
            if macro == "DECLARE_SYN":
                syn += 1
            elif macro not in _NOT_OP_MACROS:
                by_macro[macro] += 1
                ops.add(name)
    legacy = {}
    text = (Path(repo) / LEGACY_OPS).read_text(encoding="utf-8", errors="replace")
    joined = text.replace("\\\n", " ")
    for line in joined.splitlines():
        m = re.match(r"\s*#\s*define\s+(\w+_OPS)\b(.*)$", line)
        if m:
            legacy[m.group(1)] = len(_LEGACY_TUPLE.findall(m.group(2)))
    return {"declarable": dict(sorted(by_macro.items())), "declarable_ops": len(ops), "synonyms": syn,
            "legacy": dict(sorted(legacy.items())), "legacy_rows": sum(legacy.values()),
            "sources": [DECL_HEADERS + "/*.h", LEGACY_OPS]}


def discover_chips(repo):
    """Every libnd4j/blasbuild/<chip> directory (one native artifact each)."""
    root = Path(repo) / "libnd4j" / "blasbuild"
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.M)
_HEADER_SUFFIXES = (".h", ".hpp", ".hh", ".cuh", ".inc", ".inl")
_INCLUDERS = {}


def includers_of(repo, header):
    """Every repo file under libnd4j/include that includes `header` directly or transitively, by a lexical
    #include closure (an include under an #if counts: an over-approximation, so a lane reached only this way is
    reported ON_VIA_HEADER with the including translation unit named, never plain ON)."""
    key = str(repo)
    if key not in _INCLUDERS:
        root = Path(repo) / "libnd4j" / "include"
        reverse = collections.defaultdict(set)
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in _HEADER_SUFFIXES + (".cpp", ".cu", ".cc", ".mm"):
                continue
            rel = os.path.relpath(path, repo)
            text = path.read_text(encoding="utf-8", errors="replace")
            for inc in _INCLUDE.findall(text):
                for cand in (root / inc, path.parent / inc):
                    if cand.is_file():
                        reverse[os.path.relpath(os.path.normpath(cand), repo)].add(rel)
                        break
        _INCLUDERS[key] = reverse
    reverse = _INCLUDERS[key]
    seen, todo = set(), [header]
    while todo:
        for parent in reverse.get(todo.pop(), ()):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


def lane_membership(cj, repo, chip_info, lane):
    """(state, reason): ON / ON_VIA_HEADER / GUARDED_OFF / NOT_COMPILED / UNDECIDABLE for one lane on one artifact."""
    sources = lane.get("sources") or []
    compiled = [s for s in sources if s in chip_info["sources"]]
    via = None
    # a lane declared ONLY in headers is compiled by the translation units that include them; a lane with a
    # translation unit of its own is never reached through a header it shares with other lanes
    if not compiled and sources and all(s.endswith(_HEADER_SUFFIXES) for s in sources):
        for s in sources:
            if s.endswith(_HEADER_SUFFIXES):
                tus = sorted(t for t in includers_of(repo, s) if t in chip_info["sources"])
                if tus:
                    compiled, via = [tus[0]], (s, len(tus))
                    break
    if not compiled:
        return "NOT_COMPILED", "the artifact compiles none of %s, nor a translation unit including them" % (
            ", ".join(sources))
    on = "ON" if via is None else "ON_VIA_HEADER"
    where = compiled[0] if via is None else "%s includes %s (%d including TUs, lexical)" % (compiled[0], via[0], via[1])
    guard = lane.get("guard")
    if not guard or guard == "none":
        return on, "compiled (%s), no guard" % where
    # the same rule coverage_join.registration_scope applies: config.h plus the TU's own -D options; a project macro
    # neither defines and no tracked source #defines is undefined; one a header defines stays undecided (place named)
    outcomes = []
    for args in chip_info["sources"][compiled[0]]:
        defines = dict(chip_info.get("defines") or {})
        defines.update(cj.command_defines(args))
        undefined, defined_in = cj.undefined_project_macros(repo, [{"expr": guard}], defines,
                                                            chip_info.get("defines") is not None)
        outcomes.append(cj.eval_preprocessor(guard, defines, undefined, defined_in))
    value, reason = next((o for o in outcomes if o[0] is True), None) or next(
        (o for o in outcomes if o[0] is None), None) or outcomes[0]
    if value is None:
        return "UNDECIDABLE", reason
    return (on if value else "GUARDED_OFF"), "%s; %s" % (where, reason)


def compute(repo, chips=None, previous=None):
    """chips: re-read only these artifacts' compile databases (the one a build just produced); every other artifact
    is carried from `previous` (a source-summary entry) and marked with the entry it came from."""
    _tools_path()
    import coverage_source as cs
    import coverage_join as cj
    import delegation_source
    started = time.time()
    lanes = cs.read_all_lanes(str(repo))
    t_lanes = time.time()
    helpers = delegation_source.scan_source(repo)
    t_helpers = time.time()
    natives = read_native_declarations(repo)
    t_natives = time.time()
    counts = {eng: lane_counts(lane) for eng, lane in lanes.items()}
    backends = {}
    t_chips = time.time()
    for chip in discover_chips(repo):
        if chips is not None and chip not in chips:
            carried = (previous or {}).get("backends", {}).get(chip)
            if carried is not None:
                carried = dict(carried)
                carried["carried_from"] = carried.get("carried_from") or {"id": previous.get("id"),
                                                                           "tag": previous.get("tag"),
                                                                           "timestamp": previous.get("timestamp")}
                backends[chip] = carried
                continue
        info = cj.chip_build(str(repo), chip)
        if info["db"] is None:
            backends[chip] = {"artifact": None, "why": info["why"], "lanes": {}, "helpers": {}}
            continue
        rows = {}
        for eng, lane in lanes.items():
            state, reason = lane_membership(cj, str(repo), info, lane)
            rows[eng] = {"kind": lane.get("kind"), "state": state, "reason": reason}
        helper_rows = {}
        for directory, data in helpers["platforms"].items():
            if directory.startswith("graph/"):
                continue
            # eager delegation is declared three ways (delegation_source.scan_source): hand-written PLATFORM_IMPL
            # op@engine pairs, provider registrations, and ProgramApiMapping expressions; each counts when its file is
            # a translation unit of this artifact
            pairs = [k for k, h in data["helpers"].items() if any(f in info["sources"] for f in h["files"])]
            providers = [p for p in data["providers"] if p["file"] in info["sources"]]
            mappings = [m for m in data["mappings"] if m["file"] in info["sources"]]
            declared = (len(data["helpers"]), len(data["providers"]), len(data["mappings"]))
            if any(declared):
                helper_rows[directory] = {"declared": {"pairs": declared[0], "providers": declared[1],
                                                       "mappings": declared[2]},
                                          "compiled": {"pairs": len(pairs), "providers": len(providers),
                                                       "mappings": len(mappings)}}
        generic = [s for s in info["sources"] if s.startswith("libnd4j/include/ops/declarable/generic/")]
        backends[chip] = {"artifact": os.path.relpath(info["db"], str(repo)), "defines": info["defines"] is not None,
                          "lanes": rows, "helpers": helper_rows, "generic_op_tus": len(generic)}
    return {"format": FORMAT, "repo": str(repo), "counts": counts,
            "lane_kinds": {e: l.get("kind") for e, l in lanes.items()},
            "lane_guards": {e: l.get("guard") for e, l in lanes.items()},
            "universe": {"expr": len(next(iter(lanes.values()))["expr"]) if lanes else 0,
                         "tensor": len(next(iter(lanes.values()))["tensor"]) if lanes else 0},
            "natives": natives, "backends": backends,
            "seconds": {"lanes": round(t_lanes - started, 3), "helpers": round(t_helpers - t_lanes, 3),
                        "natives": round(t_natives - t_helpers, 3), "artifacts": round(time.time() - t_chips, 3),
                        "total": round(time.time() - started, 3)}}


def _cell(c, key):
    v = c.get(key, 0)
    return str(v) if v else "·"


def render(data, previous=None):
    w = []
    n = data["natives"]
    w.append("# Source implementation census (backend x lane)")
    w.append("")
    w.append("Read from declarations only (`tools/agent-workflow/source_census.py`): no JVM, no probe, no census log. "
             "Computed in %.2f s (lanes %.2f, helpers %.2f, natives %.2f, artifact compile databases %.2f)." % (
                 data["seconds"]["total"], data["seconds"]["lanes"], data["seconds"]["helpers"],
                 data["seconds"]["natives"], data["seconds"].get("artifacts", 0.0)))
    w.append("")
    w.append("Native ops declared: **%d declarable** (%s; %d DECLARE_SYN synonyms apart) and **%d legacy op-enum "
             "rows** over %d `*_OPS` tables (`%s`)." % (
                 n["declarable_ops"], ", ".join("%s %d" % kv for kv in n["declarable"].items()), n["synonyms"],
                 n["legacy_rows"], len(n["legacy"]), LEGACY_OPS))
    w.append("")
    w.append("`on artifact` = the lane's TABLE source is a translation unit of the artifact and its guard holds; it "
             "is not evidence the lane's graph backend body is compiled. Known gap: the `hexagon` table is SDK-free "
             "(HexagonLaneTables.cpp), but no artifact, local or CI, compiles HexagonGraphBackend.cpp's body "
             "(`#ifdef HAVE_HEXAGON_MLIR`, defined only by the hexagon chip; INC-8887ba05feac).")
    w.append("")
    w.append("Primitive universe: %d ExprOp + %d TensorOp per lane. Cells: `impl` = lowering lane implements it; "
             "`supp` = delegation lane's vendor library supports it; `nat` = supplied back to the native op; "
             "`ref` = rejected/unassigned; `und` = the text cannot decide it. `·` = 0." % (
                 data["universe"]["expr"], data["universe"]["tensor"]))
    w.append("")
    for chip in sorted(data["backends"]):
        b = data["backends"][chip]
        if b.get("artifact") is None:
            w.append("## %s: no compile database (%s)" % (chip, b.get("why")))
            w.append("")
            continue
        w.append("## %s (`%s`; %d generic op TUs compiled)" % (chip, b["artifact"], b["generic_op_tus"]))
        w.append("")
        if b.get("carried_from"):
            w.append("Carried unchanged from source-summary `%s` (%s): this run re-read only the built artifact." % (
                b["carried_from"].get("tag"), b["carried_from"].get("timestamp")))
            w.append("")
        w.append("| lane | kind | on artifact | EXPR impl/supp/nat/ref/und | TENSOR impl/supp/nat/ref/und | "
                 "MONOID impl/supp/nat/ref/und |")
        w.append("|---|---|---|---|---|---|")
        for eng in sorted(b["lanes"]):
            row = b["lanes"][eng]
            if row["state"] == "NOT_COMPILED":
                continue
            c = data["counts"][eng]
            parts = []
            for part in ("expr", "tensor", "monoid"):
                cc = dict(c[part])
                if row["state"] == "UNDECIDABLE":
                    cc = {"undecidable": sum(cc.values())}
                # a lane compiled but guarded off contributes nothing to this artifact
                parts.append("off" if row["state"] == "GUARDED_OFF" else "/".join(_cell(cc, k) for k in COLUMNS))
            w.append("| %s | %s | %s | %s |" % (eng, row["kind"], row["state"], " | ".join(parts)))
        off = sorted(e for e, r in b["lanes"].items() if r["state"] == "NOT_COMPILED")
        w.append("")
        w.append("Lanes this artifact does not compile: %s." % (", ".join(off) or "none"))
        und = [(e, r["reason"]) for e, r in sorted(b["lanes"].items())
               if r["state"] in ("UNDECIDABLE", "GUARDED_OFF", "ON_VIA_HEADER")]
        for e, reason in und:
            w.append("- %s %s: %s" % (e, b["lanes"][e]["state"], reason))
        if b["helpers"]:
            w.append("")
            built = [(d, h) for d, h in sorted(b["helpers"].items()) if any(h["compiled"].values())]
            w.append("Eager platform delegation compiled into this artifact (pairs/providers/mapping expressions, "
                     "compiled of declared): " + (", ".join(
                         "%s %d/%d, %d/%d, %d/%d" % (d, h["compiled"]["pairs"], h["declared"]["pairs"],
                                                     h["compiled"]["providers"], h["declared"]["providers"],
                                                     h["compiled"]["mappings"], h["declared"]["mappings"])
                         for d, h in built) or "none"))
        w.append("")
    if previous is not None:
        w.append("## Delta vs %s" % previous.get("tag"))
        w.append("")
        changes = []
        for chip in sorted(set(data["backends"]) | set(previous.get("backends", {}))):
            old = previous.get("backends", {}).get(chip, {}).get("lanes", {})
            new = data["backends"].get(chip, {}).get("lanes", {})
            for eng in sorted(set(old) | set(new)):
                if old.get(eng, {}).get("state") != new.get(eng, {}).get("state"):
                    changes.append("- %s/%s: %s -> %s" % (chip, eng, old.get(eng, {}).get("state"),
                                                          new.get(eng, {}).get("state")))
        for eng in sorted(set(data["counts"]) | set(previous.get("counts", {}))):
            if data["counts"].get(eng) != previous.get("counts", {}).get(eng):
                changes.append("- lane %s cells: %s -> %s" % (eng, previous.get("counts", {}).get(eng),
                                                               data["counts"].get(eng)))
        if previous.get("natives", {}).get("declarable_ops") != n["declarable_ops"] or \
                previous.get("natives", {}).get("legacy_rows") != n["legacy_rows"]:
            changes.append("- natives: declarable %s -> %s, legacy rows %s -> %s" % (
                previous.get("natives", {}).get("declarable_ops"), n["declarable_ops"],
                previous.get("natives", {}).get("legacy_rows"), n["legacy_rows"]))
        w.extend(changes or ["No change."])
        w.append("")
    return "\n".join(w) + "\n"


def cmd_table(args):
    data = compute(Path(args.repo))
    text = render(data)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.json:
        Path(args.json).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_record(args):
    _tools_path()
    import coverage_ledger
    import coverage_tables
    # git_info frames the tree this census read, which is --repo (coverage_ledger derives its default from its own path)
    coverage_ledger.REPO = Path(args.repo)
    ledger_dir = Path(args.ledger_dir)
    # the table is written before the entry is appended, so the directory must exist first
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_dir / "ledger.jsonl"
    before = coverage_ledger.git_info(["libnd4j/include"])
    entries = coverage_ledger.LedgerView(ledger_path)
    previous = coverage_ledger.previous_entry(entries, "source-summary")
    # --chip X: re-read X only; --carry-artifacts: re-read none (a gate run builds nothing); neither: read all.
    # An artifact with no previous section is always read.
    chips = set(args.chip) if args.chip else (set() if args.carry_artifacts else None)
    data = compute(Path(args.repo), chips, previous)
    entry = {"kind": "source-summary", "timestamp": coverage_ledger.utc_now(), "tag": args.tag,
             "backend": "source", **data}
    entry["id"] = __import__("uuid").uuid4().hex
    entry["parent_id"] = previous.get("id") if previous else None
    entry["git"] = coverage_ledger.git_info(["libnd4j/include"])
    if entry["git"]["source_diff_sha256"] != before["source_diff_sha256"]:
        raise ValueError("libnd4j/include changed during the source census; no entry appended")
    out = ledger_dir / "latest-source-summary.md"
    coverage_tables.write_text_atomic(out, render(data, previous))
    coverage_ledger.append_entry(ledger_path, entry)
    print("RECORDED source-summary backends=%d lanes=%d declarable=%d legacy=%d seconds=%.2f -> %s" % (
        len(data["backends"]), len(data["counts"]), data["natives"]["declarable_ops"], data["natives"]["legacy_rows"],
        data["seconds"]["total"], out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--repo", default=str(REPO_DEFAULT))
    t.add_argument("--out")
    t.add_argument("--json")
    r = sub.add_parser("record")
    r.add_argument("--tag", required=True)
    r.add_argument("--repo", default=str(REPO_DEFAULT))
    r.add_argument("--ledger-dir", default=str(REPO_DEFAULT / ".kompile" / "coverage"))
    r.add_argument("--chip", action="append",
                   help="repeatable: re-read only this artifact (libnd4j/blasbuild/<chip>); the others are carried "
                        "from the previous source-summary entry (all are read when there is none)")
    r.add_argument("--carry-artifacts", dest="carry_artifacts", action="store_true",
                   help="re-read no artifact: every artifact section is carried from the previous entry (a gate run, "
                        "which builds nothing); sources are always re-read")
    args = ap.parse_args(argv)
    if args.cmd == "table":
        return cmd_table(args)
    try:
        return cmd_record(args)
    except Exception:  # every recorder failure is loud and distinct, never a pass
        traceback.print_exc()
        sys.stderr.write("SOURCE_CENSUS_RECORDER_FAILED: exit %d\n" % RECORDER_EXIT)
        return RECORDER_EXIT


if __name__ == "__main__":
    sys.exit(main())

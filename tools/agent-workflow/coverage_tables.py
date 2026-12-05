"""Compact, lossless catalog tables and their row/delegation Markdown views."""
import collections
import base64
import functools
import json
import os
import tempfile
import zlib


def write_text_atomic(path, text):
    """Replace `path` with `text` through a temp file in the same directory and one rename, so a
    concurrent reader or writer sees the old file or one complete new file, never a torn one."""
    handle, temp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(temp, 0o644)
        os.replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise

# Number of fixed columns; a negative value means the last column is free text.
FORMATS = {
    "BUILD": -8, "BUILD_SCALAR": 7, "BUILD_IARG": 5, "BUILD_LITERAL_INT": 0,
    "BUILD_INDEXMOVEMENT": 9, "BUILD_ALIGNMENT": 3, "BUILD_MATMUL": 4,
    "BUILD_SAMPLE_TARGS": 0, "BUILD_SAMPLE_BARGS": 0, "BUILD_SAMPLE_SHAPE": 0,
    "BUILD_SAMPLE_STRING": -3, "BUILD_SAMPLE_CONSTANT": 2,
    # KernelLaneCoverage.cpp: BUILD_SCALAR_BOUND <row> <k> <inputIndex> <default|none>,
    # BUILD_SAMPLE_DTYPE <row> <sweptDtype> <operandIndex> <dtype>.
    "BUILD_SCALAR_BOUND": 4, "BUILD_SAMPLE_DTYPE": 4,
    # KernelLaneCoverage.cpp: BUILD_SAMPLE_EDGES <row> <sweptDtype> <operandIndex> <phase> <count> <values...>, a
    # row's declared operand edges (KernelSpec::operandEdges) at the probe's operand type; <count> values follow
    # (hexfloat, NaN, Infinity or -Infinity), so the record has no fixed column count, like BUILD_SAMPLE_TARGS.
    "BUILD_SAMPLE_EDGES": 0,
    # KernelLaneCoverage.cpp: ROW <engine> <row> <state> compiled= nativeRegion= dtypes=,
    # ROW_TOTAL <engine> rows= implemented= nativeRegion= deviceUnverified= nativeDeferred= native=.
    "ROW": 8, "ROW_TOTAL": 7,
    # KernelLaneCoverage.cpp: ONE_VALUE_WHOLE <engine> cells= probed= refused= unbuilt= dropped= extentCells=
    # extentProbed= extentRefused= extentUnbuilt= extentDropped=, one per lane after its ROW_TOTAL: the one-value
    # conjunction's whole-form probes (its cost share, probed/cells) and the cells it dropped (dropped= counts the
    # CELL_REASON lines carrying " (one-value operands probed whole").
    "ONE_VALUE_WHOLE": 11,
    # KernelLaneCoverage.cpp: CHECKABLE_LANE <engine> <kind> profiles=<n> (SDK-free vendor-lane projection),
    # CHECKABLE_LANE_ERROR <engine> <text...> when that projection's walk throws, and one
    # CHECKABLE_CELL <engine> <row> <dtype> <verdict> [<cause> [<detail...>]] per swept dtype cell of
    # that projection, spelled as a registered lane's COVERAGE cell.
    "CHECKABLE_LANE": 3, "CHECKABLE_LANE_ERROR": -2, "CHECKABLE_CELL": -6,
    # KernelLaneCoverage.cpp (ADR-0194): EXTENT_CELL <engine> <row>@alt<i> <dtype> <verdict> [<cause> [<detail...>]], a
    # registered lane's cell of a row's alternative extent set, spelled as a COVERAGE cell; CHECKABLE_EXTENT_CELL the
    # same for a checkable lane's projection; EXTENT_CALL_FORM <engine> <row>@alt<i> <dtype> <form> [<iArgIndex>=<value>
    # ...], the non-default call such a cell is about; EXTENT_SAMPLE_SHAPE <row>@alt<i> <operandIndex> <rank> <dims...>,
    # the set's operand shapes. None is a row of its own: coverage_ledger.fold_extent_sets folds a set into its row.
    "EXTENT_CELL": -6, "CHECKABLE_EXTENT_CELL": -6, "EXTENT_CALL_FORM": -5, "EXTENT_SAMPLE_SHAPE": 0,
    # KernelLaneCoverage.cpp (ADR-0141): a RowGraph alternative's complete declared call beside its EXTENT_SAMPLE_SHAPE
    # lines, under its census row token <row>@graph...: EXTENT_SAMPLE_ARITY <token> <numInputs>, EXTENT_SAMPLE_TARGS
    # <token> <count> <values...>, EXTENT_SAMPLE_LITERAL_INT <token> <index> <operandIndex> <dtypeCode> <shapeRank>
    # <shape...> <valueCount> <values...> (BUILD_LITERAL_INT's grammar).
    "EXTENT_SAMPLE_ARITY": 2, "EXTENT_SAMPLE_TARGS": 0, "EXTENT_SAMPLE_LITERAL_INT": 0,
    "EXPECTED": 2, "NATIVE": 7, "DENOMINATOR": 3, "NATIVE_LANE": -10,
    "NATIVE_OBSERVED": 7, "OBSERVED": 12, "PRODUCTION": -5,
    "SUMMARY": 3, "ADMISSION_SUMMARY": 3, "LANE_TOTALS": 6,
    "LANE_ROUTES": 7, "LANE_KIND": 2, "DELEGATION_EAGER": 4,
    "DELEGATION_EAGER_ROUTES": 3, "DELEGATION_EAGER_DTYPE": 4, "DELEGATION_EAGER_DTYPE_DECLINE": -5,
    "DELEGATION_DECLINE": -5,
    # KernelSpecConsistency.cpp's eager-vendor numerics facts (ADR-0141/ADR-0159):
    # FMA_POLICY <device> <row> <policy>, SUBNORMAL_FLUSH <device> <row>, ULP <row> <device> <bound>.
    "DELEGATION_FMA_POLICY": 3, "DELEGATION_SUBNORMAL_FLUSH": 2, "DELEGATION_ULP": 3,
    # KernelSpecConsistency.cpp: FOLD_ROUNDINGS <device> <row> <count>, a vendor fold that rounds more often after
    # its fold than its family's count (FoldUlpBounds.h); written only when that count is positive.
    "DELEGATION_FOLD_ROUNDINGS": 3,
    # KernelSpecConsistency.cpp (ADR-0157 "Numerics"): TRANSCENDENTAL_EVALUATOR <device> <row> <evaluator>, a vendor row
    # whose transcendentals the vendor's own evaluator computes (the inventoried gap beside its TRANSCENDENTAL_ULP line).
    "DELEGATION_TRANSCENDENTAL_EVALUATOR": 3,
    # KernelLaneCoverage.cpp: SAMPLE_UNRESOLVED_UNSERVED <row> <kind> <devices> <reason...>.
    "DELEGATION_SAMPLE_UNRESOLVED_UNSERVED": -4,
    "TABLE_LANES": 1, "LANES": 1, "LANE_PROFILES": 0, "LANE_NATIVE_REGIONS": 2,
    "LANE_KIND_AUDIT": -2, "EVIDENCE": 0, "PROFILE": -7, "LANE_EXPORT_REGISTRATION": -2,
    "TENSOR_OP": -4,
    # KernelLaneCoverage.cpp: CALL_FORM <engine> <row> <dtype> <form> [<iArgIndex>=<value> ...], the
    # non-default call (callFormsOf) the preceding COVERAGE cell's verdict is about.
    "CALL_FORM": -5,
    # KernelLaneCoverage.cpp (ADR-0141 2026-11-27): CALL_FORM_DARGS / EXTENT_CALL_FORM_DARGS <engine> <row> <dtype>
    # <dtypeCode...>, the DArgs of the call form line before it when that call passes its own (a free-dArg output
    # cell's D_ARG(0)); the codes are a variable-length tail kept as one field.
    "CALL_FORM_DARGS": -4, "EXTENT_CALL_FORM_DARGS": -4,
    # KernelLaneCoverage.cpp: BASE_NOT_A_CELL <row> <dtype> <why...>, a swept dtype of a row whose dtype cell is
    # output 0 that is no census cell of it: its output-type argument cannot name the dtype, or native writes
    # another type when it does (ADR-0196).
    "BASE_NOT_A_CELL": -3,
    # KernelLaneCoverage.cpp: CELL_MAPPING <engine> <row> <dtype> MAPPED|UNMAPPED|UNKNOWN, whether
    # admission reached a lane program for the preceding COVERAGE / CHECKABLE_CELL cell.
    "CELL_MAPPING": 4,
    # KernelLaneCoverage.cpp: CELL_REASON <engine> <row> <dtype> checkpoint=<CHECKPOINT> routeCause=<cause|->
    # family=<kind|-> <reason...>, the typed admission checkpoint that decided the preceding non-admitted COVERAGE /
    # CHECKABLE_CELL cell, with the cell's whole reason (a SUPPLY cell's included; it may be empty).
    "CELL_REASON": -7,
    # DecodeCriticalOps.h (written by KernelLaneCoverage.cpp): the decode-critical op set. DECODE_CRITICAL <row>
    # evidence=<kind> paths=<paths> because=<text...> marks each member row; the other lines are the set's per-backend
    # summary block: SET members= rows= noRow= alias= measured= derived= conditional= problems=, NO_ROW <op> reason=
    # declarable= evidence= paths= because=<text...>, ALIAS <op> rowName=, LANE <lane> <dtype> cells= admitted=
    # supplied= native= deferred= unverified=, LANE_TOTAL <lane> members= implemented= nativeRegion= deviceUnverified=
    # nativeDeferred= native= unswept= noRow= alias=, END members= rows= noRow= alias=.
    "DECODE_CRITICAL": -4, "DECODE_CRITICAL_SET": 8, "DECODE_CRITICAL_NO_ROW": -6, "DECODE_CRITICAL_ALIAS": 2,
    "DECODE_CRITICAL_LANE": 8, "DECODE_CRITICAL_LANE_TOTAL": 10, "DECODE_CRITICAL_END": 4,
}
MISSING = {"", "-", "none", "None", "NONE", "null"}
# The one admitted set: the verdicts under which a lane itself covers a cell (ADR-0184 section 6;
# KernelLaneCoverage.cpp counts admitted as CENTRAL_TYPED_ADMISSION alone). EMIT is that same outcome
# under its original name, a lane that emits the row, and stays so a report recorded under that name
# reads the same way; the census no longer writes it. Never admitted, each counted in its own column:
# SUPPLY (the lane runs the row's native op as a native region), NATIVE_DEFERRED (a plan mechanism or an
# opaque-native op runs it), DEVICE_BUILD_UNVERIFIED and DECLINE. Every reader imports this set.
ADMIT = frozenset(("CENTRAL_TYPED_ADMISSION", "EMIT"))

# ---- cell causes (KernelLaneCoverage.cpp classifyLaneCoverageCause / typedLaneCoverageCause / engineLaneCoverage) ----

# Cause families whose one suffix is the swept row's own name: the census writes "<FAMILY>:" + row name for them.
# The row is already a column of the cell, so cause_group folds that suffix to ROW_PLACEHOLDER and one cause is one
# group across rows. Any other suffix (a primitive, a device capability, a program family) names the cause itself.
ROW_KEYED_CAUSES = frozenset(("NATIVE_SLOT", "NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED", "CENTRAL_COMPUTE_TYPE",
                              "DTYPE_DOMAIN", "EMISSION_DEFECT"))
ROW_PLACEHOLDER = "<row>"


def cause_group(row, cause):
    """The census cause token of one cell of `row`, its row-name suffix folded to ROW_PLACEHOLDER. Reads the token's
    structure only (the family before the first ':' and an exact comparison of the rest with the row), never the
    cell's reason text."""
    family, separator, rest = cause.partition(":")
    if separator and family in ROW_KEYED_CAUSES and rest == row:
        return family + ":" + ROW_PLACEHOLDER
    return cause


# Provisional admission checkpoint of a cell a lane did not admit, read from its verdict and cause family alone. The
# census does not yet record which checkpoint stopped the cell (the typed COVERAGE_CELL_REASON record will), so a
# family that more than one checkpoint can produce is named by every checkpoint it can come from.
PROVISIONAL_CHECKPOINTS = (
    ("PROBE", frozenset(("NO_ROW", "ROW_DTYPE_MASK", "PROBE_MISSING", "PROBE_INVALID", "PROBE_EMPTY_REASON",
                        "DEVICE_BUILD_UNVERIFIED"))),
    ("NATIVE_DEFERRED", frozenset(("NATIVE_DEFERRED",))),
    ("ROW_DISPATCH or OP_CONTRACT", frozenset(("CENTRAL_NO_PROGRAM",))),
    ("DEVICE", frozenset(("DEVICE_LIMIT",))),
)
# Every other cause is the lane's own admission of a dispatched program: its stage plan, a routing policy or a
# backend stage, which the cause token alone does not tell apart.
LANE_ADMISSION_CHECKPOINT = "STAGE_PLAN, POLICY or BACKEND_STAGE"
SUPPLY_CHECKPOINT = "LANE_SUPPLY"


def provisional_checkpoint(verdict, cause):
    """The provisional checkpoint of one non-admitted cell: SUPPLY_CHECKPOINT for a SUPPLY verdict, else the entry of
    PROVISIONAL_CHECKPOINTS whose families hold the cause's family, else LANE_ADMISSION_CHECKPOINT."""
    if verdict == "SUPPLY":
        return SUPPLY_CHECKPOINT
    family = cause.partition(":")[0]
    for checkpoint, families in PROVISIONAL_CHECKPOINTS:
        if family in families:
            return checkpoint
    return LANE_ADMISSION_CHECKPOINT
KEY_COLUMNS = {"CELL": 3, "BUILD": 1, "NATIVE": 1, "PRODUCTION": 3, "NATIVE_LANE": 3,
               "NATIVE_OBSERVED": 3, "SUMMARY": 1, "ADMISSION_SUMMARY": 1, "LANE_TOTALS": 1,
               "LANE_ROUTES": 1, "LANE_KIND": 1, "DELEGATION_EAGER": 3,
               "DELEGATION_EAGER_ROUTES": 1, "DELEGATION_DECLINE": 3, "DENOMINATOR": 0,
               "DELEGATION_FMA_POLICY": 2, "DELEGATION_SUBNORMAL_FLUSH": 2, "DELEGATION_ULP": 2,
               "DELEGATION_TRANSCENDENTAL_EVALUATOR": 2, "DELEGATION_SAMPLE_UNRESOLVED_UNSERVED": 2,
               "ROW": 2, "ROW_TOTAL": 1, "ONE_VALUE_WHOLE": 1, "CHECKABLE_LANE": 1, "CHECKABLE_LANE_ERROR": 1, "CHECKABLE_CELL": 3,
               "EXTENT_CELL": 3, "CHECKABLE_EXTENT_CELL": 3, "EXTENT_CALL_FORM": 3,
               "TABLE_LANES": 0, "LANES": 0, "LANE_PROFILES": 1, "LANE_NATIVE_REGIONS": 1,
               "LANE_KIND_AUDIT": 1, "EVIDENCE": 0, "PROFILE": 4, "LANE_EXPORT_REGISTRATION": 1,
               "TENSOR_OP": 2, "CALL_FORM": 3, "CALL_FORM_DARGS": 3, "EXTENT_CALL_FORM_DARGS": 3, "CELL_MAPPING": 3, "CELL_REASON": 3, "BASE_NOT_A_CELL": 2,
               "DECODE_CRITICAL": 1, "DECODE_CRITICAL_SET": 0, "DECODE_CRITICAL_NO_ROW": 1,
               "DECODE_CRITICAL_ALIAS": 1, "DECODE_CRITICAL_LANE": 2, "DECODE_CRITICAL_LANE_TOTAL": 1,
               "DECODE_CRITICAL_END": 0}


def parse_tables(text):
    """Intern repeated column values, including long decline reasons, once per entry.

    Each record contains string-pool indexes, not copies of lane/row/dtype/reason.
    Sorting and deduplication also make repeated report sections idempotent.
    """
    records = collections.defaultdict(set)
    latest = collections.defaultdict(dict)
    for line in text.splitlines():
        if line.startswith("COVERAGE "):
            fields = line.split(maxsplit=6)[1:]
            if len(fields) < 4:
                raise ValueError(f"malformed coverage cell: {line}")
            latest["CELL"][tuple(fields[:3])] = tuple(fields + [""] * (6 - len(fields)))
            continue
        name, _, payload = line.partition(" ")
        kind = name.removeprefix("COVERAGE_")
        if name.startswith("COVERAGE_") and kind not in FORMATS and kind != "ERROR":
            raise ValueError(f"unknown coverage record {name}: {line}")
        if not name.startswith("COVERAGE_") or kind not in FORMATS:
            continue
        count = FORMATS[kind]
        fields = payload.split(maxsplit=abs(count) - 1) if count < 0 else payload.split()
        # BUILD's optional reason and PRODUCTION's empty reason are legal; a CHECKABLE_CELL, like a COVERAGE
        # cell, has no cause when admitted and no detail unless its verdict carries one. A ROW recorded before
        # the census carried mapped=/unknown= has six fields.
        minimum = {"BUILD": 7, "PRODUCTION": 4, "NATIVE": 6, "NATIVE_LANE": 9, "ROW": 6,
                   "BUILD_SAMPLE_STRING": 2, "PROFILE": 5, "CALL_FORM": 4, "CHECKABLE_CELL": 4,
                   "CELL_REASON": 6, "EXTENT_CELL": 4, "CHECKABLE_EXTENT_CELL": 4,
                   "EXTENT_CALL_FORM": 4}.get(kind, abs(count))
        if count and (len(fields) < minimum or (count > 0 and len(fields) > count)):
            raise ValueError(f"malformed {name}: {line}")
        if kind == "NATIVE" and len(fields) == 6:
            fields.append("-")
        if kind in {"BUILD", "PRODUCTION", "NATIVE_LANE", "BUILD_SAMPLE_STRING", "PROFILE", "CALL_FORM",
                    "CHECKABLE_CELL", "ROW", "CELL_REASON", "EXTENT_CELL", "CHECKABLE_EXTENT_CELL",
                    "EXTENT_CALL_FORM"}:
            fields += [""] * (abs(count) - len(fields))
        if kind in KEY_COLUMNS:
            latest[kind][tuple(fields[:KEY_COLUMNS[kind]])] = tuple(fields)
        else:
            records[kind].add(tuple(fields))
    for kind, rows in latest.items():
        records[kind].update(rows.values())
    strings = sorted({value for rows in records.values() for row in rows for value in row})
    indexes = {value: index for index, value in enumerate(strings)}
    table = {"strings": strings, "records": {kind: [[indexes[v] for v in row] for row in sorted(rows)]
                                             for kind, rows in sorted(records.items())}}
    payload = json.dumps(table, separators=(",", ":")).encode("utf-8")
    return {"codec": "zlib-base85-json-v1", "data": base64.b85encode(zlib.compress(payload)).decode("ascii")}


@functools.lru_cache(maxsize=4)
def decode_tables(data):
    return json.loads(zlib.decompress(base64.b85decode(data)).decode("utf-8"))


def unpack_tables(table):
    if table.get("codec") == "zlib-base85-json-v1":
        return decode_tables(table["data"])
    return table


def records(entry, kind):
    table = unpack_tables(entry.get("coverage_tables", {}))
    pool = table.get("strings", [])
    return [[pool[index] for index in row] for row in table.get("records", {}).get(kind, [])]


def row_view(entry):
    rows = {}

    def get(name):
        return rows.setdefault(name, {"op": "", "identity": "", "category": "", "build": [],
                                      "expected": set(), "cells": {}, "production": {}, "observed": {}})

    for row in records(entry, "BUILD"):
        get(row[0]).update(op=row[1], identity=row[2], category=row[3], build=row[4:])
    for name, dtype in records(entry, "EXPECTED"):
        get(name)["expected"].add(dtype)
    for lane, name, dtype, verdict, cause, reason in records(entry, "CELL"):
        get(name)["cells"][(lane, dtype)] = (verdict, cause, reason)
    for lane, name, dtype, production, reason in records(entry, "PRODUCTION"):
        get(name)["production"][(lane, dtype)] = (production, reason)
    identities = {row[0]: row for row in records(entry, "NATIVE")}
    for row in records(entry, "OBSERVED"):
        lane, identity, dtype, name = row[:4]
        if name in MISSING:
            name = identities.get(identity, [""] * 7)[6]
        if name not in MISSING:
            stages = get(name)["observed"].setdefault((lane, dtype), set())
            stages.update(stage for stage, flag in zip(("generated", "compiled", "executed", "cached"), row[4:8])
                          if flag == "1")
    for lane, identity, dtype, emitted, built, executed, cached in records(entry, "NATIVE_OBSERVED"):
        name = identities.get(identity, [""] * 7)[6]
        if name not in MISSING:
            stages = get(name)["observed"].setdefault((lane, dtype), set())
            stages.update(stage for stage, flag in zip(("emitted", "compiled", "executed", "cached"),
                                                       (emitted, built, executed, cached)) if flag == "1")
    return rows


def admitted(row):
    return {(lane, dtype) for (lane, dtype), cell in row["cells"].items() if cell[0] in ADMIT}


def md(value):
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(md(v) for v in row) + " |" for row in rows]]


def changes(label, old, new):
    gained, lost = sorted(new - old), sorted(old - new)
    return [f"- {label} gained ({len(gained)}): {', '.join(gained) or 'none'}",
            f"- {label} lost ({len(lost)}): {', '.join(lost) or 'none'}"]


def row_delta(entry, previous):
    if not previous or "coverage_tables" not in previous:
        return ["## Delta", "", "No previous row table; this entry establishes the baseline."]
    old, new = row_view(previous), row_view(entry)
    lines = [f"## Delta vs {previous['tag']}", ""]
    lines += changes("rows", set(old), set(new))
    for name in sorted(set(old) | set(new)):
        before = admitted(old[name]) if name in old else set()
        after = admitted(new[name]) if name in new else set()
        if before == after:
            continue
        lines += changes(f"{name} lanes", {x[0] for x in before}, {x[0] for x in after})
        lines += changes(f"{name} dtype cells", {f"{l}/{d}" for l, d in before}, {f"{l}/{d}" for l, d in after})
    old_ids = {r[0] for r in records(previous, "NATIVE") if r[6] not in MISSING}
    new_ids = {r[0] for r in records(entry, "NATIVE") if r[6] not in MISSING}
    lines += changes("native identities row-covered", old_ids, new_ids)
    return lines


def lineage_header(entry):
    git, artifact = entry.get("git", {}), entry.get("artifact")
    lines = ["## Lineage", "",
             f"Entry `{entry.get('id', 'legacy: no id')}`; parent `{entry.get('parent_id') or 'none'}`; "
             f"recorder `{entry.get('recorder_version', 'legacy')}` sha256={entry.get('recorder_sha256', 'not captured')}",
             f"Git HEAD `{git.get('sha', 'not captured')}`; dirty={git.get('dirty', 'not captured')}; "
             f"status={git.get('status_hash') or 'not captured'}; source-diff={git.get('source_diff_hash') or 'not captured'}",
             f"Source roots: {', '.join(git.get('source_roots', [])) or 'not captured'}",
             f"Report `{entry.get('report', 'not captured')}` sha256={entry.get('report_sha256', 'not captured')}"]
    for key in ("gate_log", "log"):
        if entry.get(key):
            lines.append(f"Log `{entry[key]}` sha256={entry.get(key + '_sha256', 'not captured')}")
    lines.append(f"Artifact `{artifact['path']}` mtime={artifact['mtime']} sha256={artifact['sha256']} "
                 f"({entry.get('artifact_scope', 'recording-time')})" if artifact else
                 "Artifact: unresolved (no matching backend jar in configured Maven repository)")
    if entry.get("backfilled"):
        lines += [f"Backfilled=true; report time={entry['timestamp']}; imported={entry.get('recorded_at')}",
                  git.get("state", ""), f"Import tree: {entry.get('recording_git')}"]
        if entry.get("backfill_metadata"):
            lines.append(f"Historical attribution: {entry['backfill_metadata']}")
    if entry.get("coverage_scope"):
        lines.append(f"Coverage scope: {entry['coverage_scope']}")
    return lines + [""]


def rows_markdown(entry, previous=None):
    rows = row_view(entry)
    native = records(entry, "NATIVE")
    no_row = [r for r in native if r[6] in MISSING]
    summary = [("rows total", len(rows)), ("no-lane rows", sum(not admitted(r) for r in rows.values())),
               ("native identities without row", len(no_row))]
    summary += [(f"category {k or 'not reported'}", v) for k, v in sorted(collections.Counter(
        r["category"] for r in rows.values()).items())]
    lanes = sorted({l for r in rows.values() for l, _ in r["cells"]})
    summary += [(f"lane {lane}", sum(any(l == lane for l, _ in admitted(r)) for r in rows.values())) for lane in lanes]
    for kind in ("DECLARABLE", "LEGACY", "LOGIC"):
        summary += [(f"{kind} identities", sum(r[1] == kind for r in native)),
                    (f"{kind} without row", sum(r[1] == kind for r in no_row))]
    for denom in records(entry, "DENOMINATOR"):
        summary += list(zip(("denominator primary", "denominator legacy", "denominator identities"), denom))
    lines = lineage_header(entry) + [f"# KernelSpec rows — {entry['backend']}", "", f"Tag `{entry['tag']}`; {entry['timestamp']}.", "",
             "Admission and production eligibility are not execution evidence.", ""]
    lines += table(["metric", "count"], summary)
    lines += ["", *row_delta(entry, previous), "", "## Rows", ""]
    body = []
    for name, row in sorted(rows.items()):
        groups = collections.defaultdict(list)
        for (lane, dtype), (verdict, cause, reason) in sorted(row["cells"].items()):
            groups[(lane, verdict, cause, reason)].append(dtype)
        cells = "; ".join(f"{lane} {','.join(types)}: {verdict}" + (f" {cause} {reason}" if cause or reason else "")
                          for (lane, verdict, cause, reason), types in groups.items())
        production = "; ".join(f"{l}/{d}={v[0]} {v[1]}" for (l, d), v in sorted(row["production"].items()))
        observed = "; ".join(f"{l}/{d}: {','.join(sorted(stages))}" for (l, d), stages in sorted(row["observed"].items())
                             if stages)
        count = len({l for l, _ in admitted(row)})
        body.append((name, row["op"], row["identity"], row["category"], count, "NO_LANE" if not count else "",
                     ",".join(sorted(row["expected"])), cells, production or "not reported", observed or "not observed"))
    lines += table(["row", "op", "identityKind", "category", "lanes", "flags", "expected dtypes",
                    "lane / dtype verdict and decline", "production eligibility", "observed stages"], body)
    lines += ["", "## Native identities without KernelSpec row", ""]
    lines += table(["identity", "kind", "primary", "CPU", "CUDA", "dtypes"], [r[:6] for r in no_row])
    for kind in ("SUMMARY", "ADMISSION_SUMMARY", "LANE_TOTALS"):
        lines += ["", f"## COVERAGE_{kind}", ""]
        headers = {"SUMMARY": ["lane", "identities", "emitted identities"],
                   "ADMISSION_SUMMARY": ["lane", "identities", "admitted identities"],
                   "LANE_TOTALS": ["lane", "identities", "rows", "witnessed rows", "supplied cells", "declined cells"]}[kind]
        lines += table(headers, records(entry, kind))
    return lines


def delegation_delta(entry, previous):
    if not previous or "coverage_tables" not in previous:
        return ["## Delta", "", "No previous delegation table; this entry establishes the baseline."]
    old = {tuple(r[:3]): r[3] for r in records(previous, "DELEGATION_EAGER")}
    new = {tuple(r[:3]): r[3] for r in records(entry, "DELEGATION_EAGER")}
    derived = {"/".join(k) for k, v in new.items() if v == "DERIVED" and old.get(k) != "DERIVED"}
    conversions = {"/".join(k) for k, v in new.items() if v == "DERIVED" and old.get(k) == "HAND_WRITTEN"}
    before = {tuple(r[:3]) + (r[4],) for r in records(previous, "DELEGATION_DECLINE")}
    after = {tuple(r[:3]) + (r[4],) for r in records(entry, "DELEGATION_DECLINE")}
    return [f"## Delta vs {previous['tag']}", "", f"- rows newly derived ({len(derived)}): {', '.join(sorted(derived)) or 'none'}",
            f"- hand-written→derived conversions ({len(conversions)}): {', '.join(sorted(conversions)) or 'none'}",
            *changes("declines", {"/".join(r) for r in before}, {"/".join(r) for r in after})]


def delegation_markdown(entry, previous=None):
    eager = records(entry, "DELEGATION_EAGER")
    declines = records(entry, "DELEGATION_DECLINE")
    issues = [i for i in entry.get("catalog", {}).get("issues", []) if i["kind"].startswith("DELEGATION_ROW_SAMPLE_")]
    counts = collections.defaultdict(collections.Counter)
    for device, engine, row, state in eager:
        counts[(device, engine)][state] += 1
    for device, engine, op, count, reason in declines:
        counts[(device, engine)]["declines"] += int(count.removeprefix("count="))
    issue_rows = []
    for issue in issues:
        device, _, row = issue["spec_name"].partition(" ")
        engines = {e for d, e in counts if d == device} or {"not reported"}
        for engine in sorted(engines):
            counts[(device, engine)]["issues"] += 1
            issue_rows.append((device, engine, row, issue["kind"], issue["detail"]))
    lines = lineage_header(entry) + [f"# Eager delegation — {entry['backend']}", "", f"Tag `{entry['tag']}`; {entry['timestamp']}.", ""]
    lines += table(["device", "engine", "derived rows", "hand-written rows", "decline count", "sample issues"],
                   [(d, e, c["DERIVED"], c["HAND_WRITTEN"], c["declines"], c["issues"])
                    for (d, e), c in sorted(counts.items())])
    lines += ["", *delegation_delta(entry, previous), "", "## Device route totals", ""]
    lines += table(["device", "derived", "hand-written"], records(entry, "DELEGATION_EAGER_ROUTES"))
    lines += ["", "## Per-engine rows", ""]
    lines += table(["device", "engine", "row", "state"], eager)
    lines += ["", "## Declines", ""]
    lines += table(["device", "engine", "op", "count", "reason"], declines)
    lines += ["", "## Registration sample issues", ""]
    lines += table(["device", "engine", "row", "kind", "detail"], issue_rows)
    lines += ["", "## Lane routes", ""]
    lines += table(["lane", "kind", "translated", "mapped_translate", "delegated", "native", "declined"],
                   records(entry, "LANE_ROUTES"))
    lines += ["", "## Lane kinds", "", *table(["lane", "kind"], records(entry, "LANE_KIND"))]
    return lines


def render_views(directory, backend, entry, previous):
    for kind, renderer in (("rows", rows_markdown), ("delegation", delegation_markdown)):
        write_text_atomic(directory / f"latest-{kind}-{backend}.md", "\n".join(renderer(entry, previous)) + "\n")

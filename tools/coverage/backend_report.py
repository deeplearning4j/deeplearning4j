#!/usr/bin/env python3
"""Per-backend ((artifact, lane), including native) coverage reporting on top of op_coverage.py's model.

This module never re-derives op_coverage.py's own evidence rules (admission, execution, route,
primitive) -- it only aggregates the model's existing `cells`, `identities`, `coverageLayers` and
`primitives` views into one report per (artifact, lane). Every number here must be traceable to a
field already present in the model; where the model does not carry evidence (e.g. op-level route
dedup, or declarable-op sub-categories finer than LEGACY:<TYPE>), the report says UNAVAILABLE
instead of fabricating a zero or a guess.

    write_backend_reports(model, out_dir)   -> backends/<artifact>__<lane>.md + backends.json
    render_index_section(reports)            -> markdown fragment for summary.md
    cmd_backend(args)                        -> `op_coverage.py backend MODEL --lane X [...]`
"""
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import coverage_trend
import delegation_backends
import op_coverage as oc

BACKEND_SCHEMA = "dl4j.op-coverage.backend-report"
BACKEND_SCHEMA_VERSION = 1

# Cell statuses an op/cell can carry while *admitted* (oc.ADMITTED_STATUSES) but which still
# represent "something executed and it was not clean" -- grouped here as a single worklist bucket
# alongside the statuses that mean "executed without ever being admitted at all"
# (EXECUTED_UNADMITTED, UNLISTED, and NATIVE_SUPPLY_FAIL: a native supply is never an admission).
# ADMISSION_CONTRADICTION (Layer A eager-delegation only, delegation_backends.py) belongs here
# too: the census admitted it, but the live helper proved it never actually ran -- a real defect
# in the census/dispatch contract, not a mere decline.
DEFECT_STATUSES = ("EXECUTED_FAIL", "EXECUTED_TEST_FAILED", "EXECUTED_UNADMITTED", "UNLISTED",
                   "ADMISSION_CONTRADICTION", oc.NATIVE_SUPPLY_FAIL)

# Layer A statuses folded into the existing DECLINED/DEVICE_UNVERIFIED buckets rather than given
# their own columns (delegation_backends.py): UNMAPPED ("no vendor evidence names this row at
# all") reads to a report the same way DECLINED does ("this backend does not cover this op");
# NOT_RUNNABLE ("the vendor library was never compiled into this artifact") is exactly the
# existing deviceUnverified bucket's own definition -- "not fixable on this host" -- just for a
# different reason than a missing device.
_DECLINED_STATUSES = ("DECLINED", "UNMAPPED")
_DEVICE_UNVERIFIED_STATUSES = ("DEVICE_UNVERIFIED", "NOT_RUNNABLE")
UNTESTED_STATUSES = ("ADMITTED", "ADMITTED_UNTESTED", "REGISTERED", "REGISTERED_UNTESTED")
# Census verdicts of a compiled lane's own kernel (REGISTERED is native-lane-only and is native's own
# kernel by definition). SUPPLY is the lane serving the slot with the slot's own native op: never an
# admission and never the lane's own kernel (ADR-0184), so it is reported beside them.
EMITTED_VERDICTS = ("CENTRAL_TYPED_ADMISSION", "REGISTERED")
SUPPLIED_VERDICT = oc.SUPPLY_VERDICT


def is_own_kernel(cell):
    """True when an admitted cell is served by the lane's own kernel: a compiled lane's
    CENTRAL_TYPED_ADMISSION, the native lane's REGISTERED, or an eager vendor-delegation helper.
    An eager vendor cell (delegation_backends.py) carries its status as its verdict, so only its
    admission status says that the vendor's own helper serves it -- the delegation is the vendor
    operation list plus automatic translation. Reading its verdict against EMITTED_VERDICTS would
    find none, and a vendor lane that admits 118 ops would report 0 implemented."""
    if cell.get("layer") == delegation_backends.LAYER:
        return cell["status"] in oc.ADMITTED_STATUSES
    return cell["status"] in oc.ADMITTED_STATUSES and cell.get("verdict") in EMITTED_VERDICTS

PRIMITIVE_STATE_BUCKET = {
    "LANE_VERIFIED": "verified",
    "LANE_DEFECT": "defect",
    "DECLARED_UNEXECUTED": "declaredUnexecuted",
    "REJECTED": "rejected",
}


def backend_key(artifact, lane):
    return f"{artifact}__{lane}"


def list_backends(model):
    """Every (artifact, lane) pair registered by the model, including each artifact's native lane."""
    pairs = set()
    for artifact, info in model.get("artifacts", {}).items():
        pairs.add((artifact, oc.NATIVE_LANE))
        for lane in info.get("lanes", []):
            pairs.add((artifact, lane))
    return sorted(pairs)


def cells_for(model, artifact, lane):
    return [c for c in model.get("cells", []) if c["artifact"] == artifact and c["lane"] == lane]


def best_status_per_op(cells):
    """One status per distinct identity: the best (STATUS_ORDER-earliest) evidence across its dtypes."""
    order = {s: i for i, s in enumerate(oc.STATUS_ORDER)}
    worst = len(oc.STATUS_ORDER)
    best = {}
    for c in cells:
        idx = order.get(c["status"], worst)
        cur = best.get(c["identity"])
        if cur is None or idx < order.get(cur, worst):
            best[c["identity"]] = c["status"]
    return best


def op_category(identity_entry):
    """Category for the family/category matrix. Prefers an explicit category/family field on the
    identity if the model ever carries one; otherwise LEGACY identities get LEGACY:<TYPE> (the TYPE
    segment of their own identity key, e.g. "legacy/BROADCAST/0" -> "LEGACY:BROADCAST"), and
    everything else is bucketed by its own `kind` (DECLARABLE, or LOGIC for a LogicOp subclass). This tool does not
    invent finer declarable-op sub-categories the model does not expose.
    """
    cat = identity_entry.get("category") or identity_entry.get("family")
    if cat:
        return str(cat)
    kind = identity_entry.get("kind") or "UNKNOWN"
    if kind == "LEGACY":
        parts = str(identity_entry.get("identity", "")).split("/")
        if len(parts) > 1 and parts[1]:
            return f"LEGACY:{parts[1]}"
        return "LEGACY"
    return str(kind)


def _status_breakdown(statuses):
    """Buckets a list of cell/op statuses into the columns every matrix in this report shares.
    `admitted` is a convenience overlap (same membership test as oc.ADMITTED_STATUSES elsewhere in
    op_coverage.py), not a seventh partition -- it double-counts verified/untested/some of failed.
    `other` catches any status STATUS_ORDER does not know (should always be 0; a nonzero value
    means op_coverage.py added a status this module has not been taught about).
    """
    statuses = list(statuses)
    counts = Counter(statuses)
    verified = counts.get("EXECUTED_PASS", 0)
    untested = sum(counts.get(s, 0) for s in UNTESTED_STATUSES)
    failed = sum(counts.get(s, 0) for s in DEFECT_STATUSES)
    declined = sum(counts.get(s, 0) for s in _DECLINED_STATUSES)
    device_unverified = sum(counts.get(s, 0) for s in _DEVICE_UNVERIFIED_STATUSES)
    no_row = counts.get("NO_ROW", 0)
    # SCOPE_EXCLUDED: admitted by the lane but outside its default compile scope (Triton compiles only
    # elementwise/identity-like categories unless asked, ADR-0136 C.7). Policy, not remaining work: it is
    # deliberately outside "untested"/"declined", so it never inflates `remaining`.
    scope_excluded = counts.get("SCOPE_EXCLUDED", 0)
    # NATIVE_DEFERRED (ADR-0169): a CONTROL/LIST/HOST_EFFECT row or an opaque-native op; the plan runs it natively
    # and this lane never lowers it. FIXTURE_NOT_PRODUCT_OP: a test fixture exempt from the coverage contract.
    # Both are declared, named statuses -- neither remaining work (not untested, not a decline) nor admitted.
    native_deferred = counts.get(oc.NATIVE_DEFERRED, 0)
    fixture = counts.get(oc.FIXTURE_NOT_PRODUCT_OP, 0)
    # NATIVE_SUPPLY (ADR-0184): the lane serves the slot with the slot's own native op. A supply is reported beside
    # admission, never as it: not admitted, not a decline, not remaining work. A supply whose execution failed is a
    # NATIVE_SUPPLY_FAIL defect and counts under `failed`.
    native_supply = counts.get(oc.NATIVE_SUPPLY, 0)
    admitted = sum(1 for s in statuses if s in oc.ADMITTED_STATUSES)
    accounted = (verified + untested + failed + declined + device_unverified + no_row + scope_excluded
                 + native_deferred + fixture + native_supply)
    return {
        "catalog": len(statuses), "verified": verified, "untested": untested, "failed": failed,
        "declined": declined, "deviceUnverified": device_unverified, "noRow": no_row,
        "scopeExcluded": scope_excluded, "nativeDeferred": native_deferred, "fixtureNotProductOp": fixture,
        "nativeSupply": native_supply, "admitted": admitted, "other": len(statuses) - accounted,
    }


def _fmt_pct(value):
    return "UNAVAILABLE" if value is None else f"{value:.1f}%"


def _fmt_trend_delta(value):
    return "n/a" if value is None else (f"+{value}" if value >= 0 else str(value))


def _pct(numerator, denominator):
    return round(100.0 * numerator / denominator, 1) if denominator else None


def _headline(cells, cell_breakdown, op_breakdown):
    """`verdictCellCounts` tallies the verdicts of admitted cells only. The own-kernel counts
    (`emittedByLane*`) are admitted cells served by the lane's own kernel (is_own_kernel); the
    supplied counts (`suppliedNative*`) are the cells the census reports as SUPPLY, which are never
    admitted and so are counted apart from every admitted figure (ADR-0184)."""
    verdict_cells = Counter()
    emitted_cells, emitted_ops = 0, set()
    supplied_cells, supplied_ops = 0, set()
    device_examples = []
    for c in cells:
        if c["status"] in oc.ADMITTED_STATUSES:
            verdict_cells[c["verdict"]] += 1
            if is_own_kernel(c):
                emitted_cells += 1
                emitted_ops.add(c["identity"])
        if c.get("verdict") == SUPPLIED_VERDICT:
            supplied_cells += 1
            supplied_ops.add(c["identity"])
        if c["status"] == "DEVICE_UNVERIFIED" and len(device_examples) < 5:
            device_examples.append({"identity": c["identity"], "dtype": c["dtype"],
                                    "reason": c.get("reason") or c.get("cause") or ""})
    return {
        "cells": cell_breakdown, "ops": op_breakdown,
        "pctVerifiedOfAdmittedCells": _pct(cell_breakdown["verified"], cell_breakdown["admitted"]),
        "pctVerifiedOfAdmittedOps": _pct(op_breakdown["verified"], op_breakdown["admitted"]),
        "pctAdmittedOfCatalogCells": _pct(cell_breakdown["admitted"], cell_breakdown["catalog"]),
        "pctAdmittedOfCatalogOps": _pct(op_breakdown["admitted"], op_breakdown["catalog"]),
        "emittedByLaneCells": emitted_cells,
        "suppliedNativeCells": supplied_cells,
        "emittedByLaneOps": len(emitted_ops),
        "suppliedNativeOps": len(supplied_ops),
        "verdictCellCounts": dict(sorted(verdict_cells.items())),
        "deviceUnverifiedExamples": device_examples,
    }


def _op_route_counts(cells):
    """Per-op route counts, deduplicated by identity: {route: op-count}. A real op's cells
    normally agree on one route; if a census ever disagrees across an op's own dtypes, that op is
    counted under "MIXED" rather than picking one route arbitrarily. Cells with no route at all
    (older censuses, or any lane this field does not apply to) are excluded, never guessed into a
    bucket -- so this returns None (UNAVAILABLE) when not a single cell carries a route.
    """
    per_op = defaultdict(set)
    for c in cells:
        route = c.get("route")
        if route is not None:
            per_op[c["identity"]].add(route)
    if not per_op:
        return None
    counts = Counter()
    for routes in per_op.values():
        counts["MIXED" if len(routes) > 1 else next(iter(routes))] += 1
    return dict(sorted(counts.items()))


def _route_mix(model, artifact, lane, cells):
    lane_kind = None
    for lk in model.get("coverageLayers", {}).get("laneKinds", []):
        if lk["artifact"] == artifact and lk["lane"] == lane:
            lane_kind = lk["kind"]
            break
    if lane_kind is None:
        lane_kind = ("NATIVE" if lane == oc.NATIVE_LANE else
                     next((c.get("layer") for c in cells if c.get("layer")), None))
    for entry in model.get("coverageLayers", {}).get("delegation", []):
        if entry["artifact"] == artifact and entry["lane"] == lane:
            pir = entry.get("perIdentityRoutes", {})
            available = pir.get("status") == "AVAILABLE"
            op_counts = _op_route_counts(cells) if available else None
            return {
                "laneKind": lane_kind, "available": available,
                "cellCounts": pir.get("counts") if available else None,
                # TRANSLATED + MAPPED_TRANSLATE + DELEGATED, with NATIVE_SUPPLY counted apart (ADR-0184): cells from the
                # census aggregate, ops = identities with at least one translated cell.
                "translatedCells": pir.get("translatedCells") if available else None,
                "nativeSupplyCells": pir.get("nativeSupplyCells") if available else None,
                "translatedOps": (len({c["identity"] for c in cells if c.get("route") in oc.TRANSLATED_ROUTES})
                                  if op_counts is not None else None),
                "opCounts": op_counts,
                "note": (("cell-level route counts from the native census; op-level counts are "
                          "deduplicated per identity below" if op_counts is not None else
                          "cell-level route counts from the native census; the model does not carry "
                          "per-cell route data for op-level dedup") if available else
                         "lane is DELEGATION-kind but the loaded census carried no route field"),
            }
    return {
        "laneKind": lane_kind, "available": False, "cellCounts": None, "translatedCells": None,
        "nativeSupplyCells": None, "translatedOps": None, "opCounts": None,
        "note": ("route classification is reported only for DELEGATION-kind lanes"
                 if lane_kind != "DELEGATION" else
                 "no delegation entry for this (artifact, lane) in coverageLayers"),
    }


def _vendor_info(cells):
    """None for a non-vendor lane; otherwise the EAGER_CELL_EXTRA_FIELDS every cell in this
    (artifact, lane) carries, read straight off the cells (never re-derived from raw census
    evidence -- that is delegation_backends.py's job), per the documented layer/extra-fields
    contract any renderer built generically from model["cells"] should follow.
    """
    sample = next((c for c in cells if c.get("layer")), None)
    if sample is None:
        return None
    # Helpers are counted per op, not per dtype cell: delegation_backends.hand_written_helper_counts deduplicates the
    # per-dtype cell fan-out, so a helper that admits three dtypes is one helper.
    helpers = delegation_backends.hand_written_helper_counts(cells).get(sample.get("vendorLibrary"), {})
    return {
        "library": sample.get("vendorLibrary"),
        "version": sample.get("vendorVersion"),
        "derivedHelpers": helpers.get("derived", 0),
        "handWrittenHelpers": helpers.get("handWritten", 0),
    }


def _category_matrix(model, op_best):
    identities = model.get("identities", {})
    by_cat = defaultdict(list)
    for identity_key, status in op_best.items():
        entry = identities.get(identity_key, {"identity": identity_key, "kind": None})
        by_cat[op_category(entry)].append(status)
    return {cat: _status_breakdown(statuses) for cat, statuses in sorted(by_cat.items())}


def _dtype_matrix(cells):
    by_dtype = defaultdict(list)
    for c in cells:
        by_dtype[c["dtype"]].append(c["status"])
    return {dtype: _status_breakdown(statuses) for dtype, statuses in sorted(by_dtype.items())}


def _primitive_coverage(model, artifact, lane):
    cells = [c for c in model.get("primitives", {}).get("cells", [])
             if c["artifact"] == artifact and c["lane"] == lane]
    by_family = defaultdict(Counter)
    for c in cells:
        bucket = PRIMITIVE_STATE_BUCKET.get(c["state"], "unprobed")
        by_family[c["family"]][bucket] += 1
    return {"available": bool(cells), "families": {f: dict(counts) for f, counts in sorted(by_family.items())}}


def _row_coverage(cells):
    """Coverage by row (ADR-0168 section 8): a backend covers an op when it compiles some call of it.

    The native op descriptor is the only dtype list, and a call the backend does not take runs on the
    native op, so a declined dtype cell inside a covered op is not missing coverage. One bucket per op:
      implemented   some cell is admitted and served by the lane's own kernel (is_own_kernel: a compiled
                    lane's emitted kernel or an eager vendor helper)
      nativeRegion  no such cell, but the census reports the op as a native supply (`SUPPLY`): the lane
                    runs the slot's own native op. A supply is reported, never admitted (ADR-0184)
      native        no cell is admitted and the lane declines it: the native op runs every call
      other         none of the above (no row, native-deferred, fixture, not runnable on this host)
    `nativeCallsInImplementedOps` counts the declined cells of implemented ops (calls native runs).
    """
    per_op = defaultdict(list)
    for c in cells:
        per_op[c["identity"]].append(c)
    buckets = {"implemented": [], "nativeRegion": [], "native": [], "other": []}
    native_calls = 0
    for identity_key, op_cells in per_op.items():
        if any(is_own_kernel(c) for c in op_cells):
            buckets["implemented"].append(identity_key)
            native_calls += sum(1 for c in op_cells if c["status"] in _DECLINED_STATUSES)
        elif any(c.get("verdict") == SUPPLIED_VERDICT for c in op_cells):
            buckets["nativeRegion"].append(identity_key)
        elif any(c["status"] in _DECLINED_STATUSES for c in op_cells):
            buckets["native"].append(identity_key)
        else:
            buckets["other"].append(identity_key)
    return {
        "ops": len(per_op),
        "implemented": len(buckets["implemented"]), "nativeRegion": len(buckets["nativeRegion"]),
        "native": len(buckets["native"]), "other": len(buckets["other"]),
        "nativeCallsInImplementedOps": native_calls,
        "nativeOps": sorted(buckets["native"]),
    }


def _decline_causes(cells, top):
    """Declined cells grouped by cause. `byCause`/`byHead` cover every declined cell (the calls the
    native op runs); `opsWithoutImplementation` covers only ops no cell of which the lane admits --
    the ops the lane does not cover at all (ADR-0168 section 8)."""
    covered_ops = {c["identity"] for c in cells if c["status"] in oc.ADMITTED_STATUSES}
    by_full = defaultdict(lambda: {"cells": 0, "ops": set()})
    by_head = defaultdict(lambda: {"cells": 0, "ops": set()})
    uncovered = defaultdict(lambda: {"cells": 0, "ops": set()})
    for c in cells:
        if c["status"] != "DECLINED":
            continue
        cause = c["cause"] or "UNSPECIFIED"
        head = cause.split(":", 1)[0]
        by_full[cause]["cells"] += 1
        by_full[cause]["ops"].add(c["identity"])
        by_head[head]["cells"] += 1
        by_head[head]["ops"].add(c["identity"])
        if c["identity"] not in covered_ops:
            uncovered[head]["cells"] += 1
            uncovered[head]["ops"].add(c["identity"])

    def finalize(groups):
        rows = [{"cause": cause, "cells": info["cells"], "opCount": len(info["ops"]),
                 "ops": sorted(info["ops"])} for cause, info in groups.items()]
        rows.sort(key=lambda r: (-r["cells"], -r["opCount"], r["cause"]))
        return rows

    return {"byCause": finalize(by_full), "byHead": finalize(by_head),
            "opsWithoutImplementation": sorted(finalize(uncovered), key=lambda r: (-r["opCount"], r["cause"]))}


def _untested_worklist(model, op_best):
    identities = model.get("identities", {})
    groups = defaultdict(list)
    for identity_key, status in op_best.items():
        if status in UNTESTED_STATUSES:
            entry = identities.get(identity_key, {"identity": identity_key, "kind": None})
            groups[op_category(entry)].append(identity_key)
    return {cat: sorted(ops) for cat, ops in groups.items()}


def _defects(cells, ledger_files):
    out = []
    for c in cells:
        if c["status"] not in DEFECT_STATUSES:
            continue
        ex = c.get("execution") or {}
        tests = sorted(set(ex.get("failTests", [])) | set(ex.get("passTests", [])))
        out.append({
            "identity": c["identity"], "dtype": c["dtype"], "status": c["status"],
            "cause": c.get("cause") or "", "reason": c.get("reason") or "",
            "failures": ex.get("failures", []), "tests": tests, "ledgerPointers": list(ledger_files),
        })
    out.sort(key=lambda d: (d["identity"], d["dtype"]))
    return out


def _remaining(cells, cell_breakdown, op_breakdown):
    """What is left. An op is left when its best evidence is untested, failed or declined (no call of
    it is admitted). A cell is left when it is untested or failed, or declined in an op the lane does
    not cover; a declined dtype cell of a covered op runs on the native op and is not remaining work
    (ADR-0168 section 8)."""
    covered_ops = {c["identity"] for c in cells if c["status"] in oc.ADMITTED_STATUSES}
    uncovered_declines = sum(1 for c in cells
                             if c["status"] in _DECLINED_STATUSES and c["identity"] not in covered_ops)
    return {
        "cells": {"remaining": cell_breakdown["untested"] + cell_breakdown["failed"] + uncovered_declines,
                  "deviceLimited": cell_breakdown["deviceUnverified"]},
        "ops": {"remaining": op_breakdown["untested"] + op_breakdown["failed"] + op_breakdown["declined"],
                "deviceLimited": op_breakdown["deviceUnverified"]},
    }


def build_backend_report(model, artifact, lane, top=15, history=None):
    cells = cells_for(model, artifact, lane)
    op_best = best_status_per_op(cells)
    cell_breakdown = _status_breakdown(c["status"] for c in cells)
    op_breakdown = _status_breakdown(op_best.values())
    vendor_layer = next((c.get("layer") for c in cells if c.get("layer")), None)
    lane_kind = next((lk["kind"] for lk in model.get("coverageLayers", {}).get("laneKinds", [])
                      if lk["artifact"] == artifact and lk["lane"] == lane),
                     vendor_layer or ("NATIVE" if lane == oc.NATIVE_LANE else "UNKNOWN"))
    ledger_files = model.get("artifacts", {}).get(artifact, {}).get("ledgerFiles", [])
    # Opt-in, same as op_coverage.py's own --history hook: `history` is None unless the
    # caller (write_backend_reports) was given an already-loaded trend history, so a backend
    # report never shows a trend section (or depends on coverage_trend.DEFAULT_HISTORY_PATH)
    # unless the run explicitly asked for one.
    trend = coverage_trend.deltas_for(artifact, lane, history=history) if history is not None else None
    return {
        "schema": BACKEND_SCHEMA, "schemaVersion": BACKEND_SCHEMA_VERSION,
        "artifact": artifact, "lane": lane, "laneKind": lane_kind,
        "vendorInfo": _vendor_info(cells),
        "headline": _headline(cells, cell_breakdown, op_breakdown),
        "rowCoverage": _row_coverage(cells),
        "trend": trend,
        "routeMix": _route_mix(model, artifact, lane, cells),
        "categoryMatrix": _category_matrix(model, op_best),
        "dtypeMatrix": _dtype_matrix(cells),
        "primitives": _primitive_coverage(model, artifact, lane),
        "declineCauses": _decline_causes(cells, top),
        "untestedWorklist": _untested_worklist(model, op_best),
        "defects": _defects(cells, ledger_files),
        "remaining": _remaining(cells, cell_breakdown, op_breakdown),
        # The native lane's dtype sweep worklist (failing cells grouped by leading class token). Only
        # the native lane of the artifact the sweep ran on carries it; [] elsewhere, never a zero.
        "nativeSweep": oc.native_sweep_for_artifact(model, artifact) if lane == oc.NATIVE_LANE else [],
    }


# --------------------------------------------------------------------------- rendering

def render_backend_markdown(report, top=15):
    out = io.StringIO()
    w = out.write
    a, l = report["artifact"], report["lane"]
    w(f"# Backend report: {a} / {l}\n\n")
    w(f"Lane kind: **{report['laneKind']}**. Admission is never execution evidence: only `EXECUTED_PASS` "
      "cells carry a test receipt.\n")
    vi = report.get("vendorInfo")
    if vi:
        w(f"\nVendor library: **{oc.md_escape(vi['library'] or l)}** (version: "
          f"{oc.md_escape(vi['version']) if vi['version'] else 'UNAVAILABLE'}). Mapping helpers: "
          f"{vi['derivedHelpers']} derived, {vi['handWrittenHelpers']} hand-written.\n")

    h = report["headline"]
    w("\n## 1. Headline\n\n")
    rc = report["rowCoverage"]
    w(f"Coverage by op (ADR-0168 section 8): **{rc['implemented']} of {rc['ops']}** ops have a call this lane "
      f"serves with its own kernel; {rc['nativeRegion']} more are reported only as a native supply (never admitted); "
      f"{rc['native']} run entirely on the native op; {rc['other']} carry no row or are not runnable here. Inside the "
      f"implemented ops the native op runs {rc['nativeCallsInImplementedOps']} dtype calls the lane does not take -- "
      "that is the contract, not missing coverage.\n\n")
    w("| granularity | catalog | verified | admitted-untested | failed/unadmitted | declined | "
      "not-runnable-on-host | no-row | scope-excluded | native-deferred | fixture | native-supply | "
      "admitted (total, overlaps) |\n"
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for label, b in (("ops", h["ops"]), ("cells", h["cells"])):
        w(f"| {label} | {b['catalog']} | {b['verified']} | {b['untested']} | {b['failed']} | "
          f"{b['declined']} | {b['deviceUnverified']} | {b['noRow']} | {b['scopeExcluded']} | "
          f"{b['nativeDeferred']} | {b['fixtureNotProductOp']} | {b['nativeSupply']} | {b['admitted']} |\n")
    w("\n`scope-excluded`: the lane admits the cell, but its default compile scope does not run it unless asked "
      "(Triton compiles only elementwise/identity-like categories by default, ADR-0136 C.7). Policy, not remaining work.\n")
    w("\n`native-deferred` (ADR-0169): the op is a DSP plan mechanism (CONTROL/LIST/HOST_EFFECT row) or an opaque-native "
      "op with a named reason; the plan runs it natively and this lane never lowers it. `fixture`: a test fixture "
      "(`FIXTURE_NOT_PRODUCT_OP`) exempt from the coverage contract. Neither is remaining work nor a decline.\n")
    w("\n`native-supply` (ADR-0184): the census reports `SUPPLY` -- the lane serves the slot with the slot's own native op. "
      "It is reported beside admission and is never admitted, never a decline and never this lane's own kernel; a supply "
      "whose execution failed is counted under failed/unadmitted.\n")
    w(f"\n% verified of admitted: ops {_fmt_pct(h['pctVerifiedOfAdmittedOps'])}, "
      f"cells {_fmt_pct(h['pctVerifiedOfAdmittedCells'])}.\n\n"
      f"% admitted of catalog: ops {_fmt_pct(h['pctAdmittedOfCatalogOps'])}, "
      f"cells {_fmt_pct(h['pctAdmittedOfCatalogCells'])}.\n\n"
      "Served by this lane's own kernel (admitted) vs. supplied by native (`SUPPLY`, reported, never admitted): "
      f"own-kernel ops={h['emittedByLaneOps']}, cells={h['emittedByLaneCells']}; "
      f"supplied-native ops={h['suppliedNativeOps']}, cells={h['suppliedNativeCells']}.\n")
    if h["deviceUnverifiedExamples"]:
        w("\nNot runnable on this host (device-limited), examples -- the reason text names the "
          "artifact/host that can verify it when the census reported one:\n\n")
        for ex in h["deviceUnverifiedExamples"]:
            w(f"- `{ex['identity']}`/{ex['dtype']}: {oc.md_escape(ex['reason']) or 'UNAVAILABLE'}\n")

    trend = report.get("trend")
    if trend is not None:
        w("\n### Trend\n\n")
        if trend["current"] is None:
            w("No trend history recorded yet for this (artifact, lane) pair.\n")
        else:
            w("Cell-level headline counts vs the previous run and the first recorded run "
              "(`n/a` means no earlier run exists yet for this pair):\n\n")
            w("| metric | current | Δ previous | Δ first |\n|---|---:|---:|---:|\n")
            for field in coverage_trend.HEADLINE_FIELDS:
                vs_previous = trend["vsPrevious"][field] if trend["vsPrevious"] else None
                vs_first = trend["vsFirst"][field] if trend["vsFirst"] else None
                w(f"| {field} | {trend['current'][field]} | {_fmt_trend_delta(vs_previous)} | "
                  f"{_fmt_trend_delta(vs_first)} |\n")

    w("\n## 2. Route mix\n\n")
    rm = report["routeMix"]
    if rm["available"]:
        w("| route | cells |\n|---|---:|\n")
        for route, n in sorted(rm["cellCounts"].items()):
            w(f"| {route} | {n} |\n")
        translated_ops = f", {rm['translatedOps']} ops" if rm["translatedOps"] is not None else ""
        w(f"\nTranslated (TRANSLATED + MAPPED_TRANSLATE + DELEGATED): {rm['translatedCells']} cells{translated_ops}. "
          f"Native supply (`NATIVE_SUPPLY`; reported beside admission, never translated work): "
          f"{rm['nativeSupplyCells']} cells.\n")
        if rm["opCounts"] is not None:
            w("\n| route | ops |\n|---|---:|\n")
            for route, n in sorted(rm["opCounts"].items()):
                w(f"| {route} | {n} |\n")
        else:
            w(f"\nOp-level route counts: UNAVAILABLE ({rm['note']}).\n")
    else:
        w(f"UNAVAILABLE ({rm['note']}; lane kind: {rm['laneKind']}).\n")

    w("\n## 3. Family/category matrix (unique ops)\n\n")
    w("| category | catalog | admitted | verified | failed/unadmitted | declined | untested |\n"
      "|---|---:|---:|---:|---:|---:|---:|\n")
    for cat, b in sorted(report["categoryMatrix"].items()):
        w(f"| {oc.md_escape(cat)} | {b['catalog']} | {b['admitted']} | {b['verified']} | "
          f"{b['failed']} | {b['declined']} | {b['untested']} |\n")

    w("\n## 4. Dtype matrix (cells)\n\n")
    w("| dtype | admitted | verified | failed/unadmitted | declined |\n|---|---:|---:|---:|---:|\n")
    for dtype, b in sorted(report["dtypeMatrix"].items()):
        w(f"| {dtype} | {b['admitted']} | {b['verified']} | {b['failed']} | {b['declined']} |\n")

    w("\n## 5. Primitive coverage (EXPR/TENSOR)\n\n")
    prim = report["primitives"]
    if prim["available"]:
        w("| family | verified | declared-unexecuted | rejected | defect | unprobed |\n"
          "|---|---:|---:|---:|---:|---:|\n")
        for fam, counts in sorted(prim["families"].items()):
            w(f"| {fam} | {counts.get('verified', 0)} | {counts.get('declaredUnexecuted', 0)} | "
              f"{counts.get('rejected', 0)} | {counts.get('defect', 0)} | {counts.get('unprobed', 0)} |\n")
    else:
        w("UNAVAILABLE: no primitive cells for this (artifact, lane) in the model's `primitives` view.\n")

    w("\n## 6. Decline causes\n\n")
    dc = report["declineCauses"]
    w("Ops this lane does not cover (no call of the op is admitted; the worklist), by cause head:\n\n"
      "| cause head | ops | cells | example ops |\n|---|---:|---:|---|\n")
    for row in dc["opsWithoutImplementation"][:top]:
        examples = ", ".join(f"`{op}`" for op in row["ops"][:5])
        w(f"| `{oc.md_escape(row['cause'])}` | {row['opCount']} | {row['cells']} | {examples} |\n")
    if not dc["opsWithoutImplementation"]:
        w("| (none) | 0 | 0 | |\n")
    w("\nEvery declined call, by full cause. A declined call of a covered op runs on the native op; these "
      "counts are where native runs, not a dtype worklist:\n\n"
      "| cause | calls native runs | ops | example ops |\n|---|---:|---:|---|\n")
    for row in dc["byCause"][:top]:
        examples = ", ".join(f"`{op}`" for op in row["ops"][:5])
        w(f"| `{oc.md_escape(row['cause'])}` | {row['cells']} | {row['opCount']} | {examples} |\n")
    if len(dc["byCause"]) > top:
        w(f"\n... {len(dc['byCause']) - top} more causes (see `backends.json`)\n")
    w("\nBy cause head (parametric causes like `TOKEN_MISSING:<op>` merged):\n\n"
      "| cause head | calls native runs | ops |\n|---|---:|---:|\n")
    for row in dc["byHead"][:top]:
        w(f"| `{oc.md_escape(row['cause'])}` | {row['cells']} | {row['opCount']} |\n")

    w("\n## 7. Admitted-but-untested worklist\n\n")
    worklist = report["untestedWorklist"]
    if worklist:
        for cat, ops in sorted(worklist.items()):
            shown = ", ".join(f"`{op}`" for op in ops[:top])
            more = f" ... {len(ops) - top} more" if len(ops) > top else ""
            w(f"- **{oc.md_escape(cat)}** ({len(ops)}): {shown}{more}\n")
    else:
        w("(none)\n")

    w("\n## 8. Defects\n\n")
    defects = report["defects"]
    if defects:
        for d in defects[:top]:
            tests = ", ".join(d["tests"][:5]) or "(no test name recorded)"
            ledger = ", ".join(d["ledgerPointers"]) or "UNAVAILABLE"
            w(f"- `{d['identity']}`/{d['dtype']} **{d['status']}**: "
              f"{oc.md_escape(d['reason'] or d['cause'] or '(no reason recorded)')}; "
              f"tests: {oc.md_escape(tests)}; ledger: {oc.md_escape(ledger)}\n")
        if len(defects) > top:
            w(f"- ... {len(defects) - top} more (see `backends.json`)\n")
    else:
        w("(none)\n")

    w("\n## 9. How much is left\n\n")
    rem = report["remaining"]
    w(f"- ops: remaining = {rem['ops']['remaining']} (admitted-untested + failed/unadmitted + declined); "
      f"device-limited (separate, not fixable on this host) = {rem['ops']['deviceLimited']}\n")
    w(f"- cells: remaining = {rem['cells']['remaining']} (admitted-untested + failed/unadmitted + declined cells "
      "of ops the lane does not cover; a declined call of a covered op runs on the native op); "
      f"device-limited (separate, not fixable on this host) = {rem['cells']['deviceLimited']}\n")
    for entry in report.get("nativeSweep") or []:
        oc.render_native_sweep_lines(w, entry, top)
    return out.getvalue()


def render_index_section(reports):
    out = io.StringIO()
    w = out.write
    w("\n## Backends (per artifact x lane)\n\n")
    w("One row per registered (artifact, lane) pair, including native. Full detail: `backends.json`; "
      "per-backend markdown: `backends/<artifact>__<lane>.md`.\n\n")
    w("| artifact | lane | lane kind | catalog ops | verified ops | admitted-untested ops | "
      "failed/unadmitted ops | declined ops | device-limited ops | % verified of admitted | report |\n"
      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for report in sorted(reports, key=lambda r: (r["artifact"], r["lane"])):
        ob = report["headline"]["ops"]
        key = backend_key(report["artifact"], report["lane"])
        w(f"| {report['artifact']} | {report['lane']} | {report['laneKind']} | {ob['catalog']} | "
          f"{ob['verified']} | {ob['untested']} | {ob['failed']} | {ob['declined']} | "
          f"{ob['deviceUnverified']} | {_fmt_pct(report['headline']['pctVerifiedOfAdmittedOps'])} | "
          f"[{key}](backends/{key}.md) |\n")
    return out.getvalue()


# --------------------------------------------------------------------------- entry points

def write_backend_reports(model, out_dir, top=15, history=None):
    out_dir = Path(out_dir)
    backends_dir = out_dir / "backends"
    backends_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for artifact, lane in list_backends(model):
        report = build_backend_report(model, artifact, lane, top, history=history)
        reports.append(report)
        (backends_dir / f"{backend_key(artifact, lane)}.md").write_text(
            render_backend_markdown(report, top), encoding="utf-8")
    (out_dir / "backends.json").write_text(
        json.dumps({"schema": BACKEND_SCHEMA, "schemaVersion": BACKEND_SCHEMA_VERSION, "backends": reports},
                   indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return reports


def cmd_backend(args):
    model = oc.load_model(args.model)
    pairs = [(a, l) for a, l in list_backends(model)
             if l == args.lane and (not args.artifact or a in args.artifact)]
    if not pairs:
        print(f"no backend matches lane={args.lane!r} artifact={args.artifact}", file=sys.stderr)
        return 2
    for artifact, lane in pairs:
        report = build_backend_report(model, artifact, lane, args.top)
        if args.format == "json":
            print(json.dumps(report, indent=1, sort_keys=True))
        else:
            print(render_backend_markdown(report, args.top))
    return 0

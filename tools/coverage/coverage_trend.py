#!/usr/bin/env python3
"""Op/backend coverage trend tracking (ADR-0151 addendum).

Keeps an append-only history of headline per-(artifact, lane) coverage counts across
`op_coverage.py report` runs, so "how much is left" can be read as a trend rather than
re-derived by diffing whole coverage.json snapshots by hand.

One history record is appended per report run to a `dl4j.op-coverage.trend` JSONL file
(default: `.kompile/coverage/history.jsonl` under the repository root). Each record carries
the six headline counts this module tracks per (artifact, lane):

  verified             cells with status EXECUTED_PASS (a ledger receipt, test passed)
  admittedUntested     cells admitted/registered by the census but never executed
                        (ADMITTED_UNTESTED or REGISTERED_UNTESTED)
  failed               cells with a ledger receipt that failed (EXECUTED_FAIL,
                        EXECUTED_TEST_FAILED, or NATIVE_SUPPLY_FAIL -- a native supply that
                        failed; a NATIVE_SUPPLY cell is never admitted and joins no count)
  declined             cells the lane declined outright (DECLINED)
  notRunnable          cells the lane admits but can only build/verify on its own device
                        (DEVICE_UNVERIFIED) -- nothing proven, but not a decline either
  primitivesVerified   per-(artifact, lane) ExprOp/TensorOp primitive cells in state
                        LANE_VERIFIED (model["primitives"]["cells"]; a distinct view from
                        the op-identity cells above, see op_coverage.py's module docstring)

These six are deliberately a strict subset of op_coverage.py's full cell-status vocabulary
(STATUS_ORDER/PRIMITIVE_CELL_STATES): trend tracking does not need every status, only the
ones that answer "how much is left" over time. The literal status strings are mirrored here
rather than imported from op_coverage.py, so this module has no runtime dependency on
op_coverage.py's internals -- only on the stable `dl4j.op-coverage.model`/`primitives` JSON
shape (schemaVersion 1) it already writes to coverage.json.

Public API meant for other tools (e.g. a per-backend report renderer):
  headline_counts(model) -> {"<artifact>:<lane>": {six counts}}
  append_history(model, history_path) -> the record just appended
  load_history(history_path) -> validated list of past records, oldest first
  deltas_for(artifact, lane, history_path=..., history=None) -> dict with
      current/previous/first headline dicts and vsPrevious/vsFirst delta dicts (None where
      no prior data exists yet). This is the hook a per-backend report renderer calls once it
      has `artifact`/`lane`.
  record_and_delta(model, history_path) -> appends, then renders the markdown delta section
      (vs previous run and vs first run, per artifact/lane) that op_coverage.py's `report`
      command appends to summary.md.
"""
import io
import json
from datetime import datetime, timezone
from pathlib import Path

HISTORY_SCHEMA = "dl4j.op-coverage.trend"
HISTORY_SCHEMA_VERSION = 1

# tools/coverage/coverage_trend.py -> tools/coverage -> tools -> repo root.
DEFAULT_HISTORY_PATH = Path(__file__).resolve().parents[2] / ".kompile" / "coverage" / "history.jsonl"

HEADLINE_FIELDS = ("verified", "admittedUntested", "failed", "declined", "notRunnable", "primitivesVerified")


class TrendError(Exception):
    pass


def _bucket(counts, artifact, lane):
    key = f"{artifact}:{lane}"
    return counts.setdefault(key, {field: 0 for field in HEADLINE_FIELDS})


def headline_counts(model):
    """{"<artifact>:<lane>": {verified, admittedUntested, failed, declined, notRunnable,
    primitivesVerified}} for every (artifact, lane) pair the model's cells or primitive
    cells mention. A pair with zero matching cells of every kind still gets an all-zero
    bucket if it appears in `model["cells"]`, so a lane that regresses to zero verified
    cells is still visible in the history rather than silently disappearing."""
    counts = {}
    for cell in model.get("cells", []):
        bucket = _bucket(counts, cell["artifact"], cell["lane"])
        status = cell.get("status")
        if status == "EXECUTED_PASS":
            bucket["verified"] += 1
        elif status in ("ADMITTED_UNTESTED", "REGISTERED_UNTESTED"):
            bucket["admittedUntested"] += 1
        elif status in ("EXECUTED_FAIL", "EXECUTED_TEST_FAILED", "NATIVE_SUPPLY_FAIL"):
            bucket["failed"] += 1
        elif status == "DECLINED":
            bucket["declined"] += 1
        elif status == "DEVICE_UNVERIFIED":
            bucket["notRunnable"] += 1
    for pcell in model.get("primitives", {}).get("cells", []):
        if pcell.get("state") == "LANE_VERIFIED":
            _bucket(counts, pcell["artifact"], pcell["lane"])["primitivesVerified"] += 1
    return counts


def _history_record(model, counts):
    run = next(iter(model.get("runs", [])), {})
    return {
        "schema": HISTORY_SCHEMA,
        "schemaVersion": HISTORY_SCHEMA_VERSION,
        "recordedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modelGeneratedAt": model.get("generatedAt"),
        "gitCommit": run.get("gitCommit"),
        "gitDirty": run.get("gitDirty"),
        "headline": counts,
    }


def append_history(model, history_path=DEFAULT_HISTORY_PATH):
    """Appends one history record for `model` to `history_path` (creating parent directories
    as needed) and returns the record. Never rewrites or truncates: this file is append-only
    by design, the same way op_coverage.py's ledgers are -- a trend is worthless if an old
    run's row can quietly vanish."""
    counts = headline_counts(model)
    record = _history_record(model, counts)
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True))
        fh.write("\n")
    return record


def load_history(history_path=DEFAULT_HISTORY_PATH):
    """Validated history records, oldest first. Missing file -> []. A malformed or
    foreign-schema line is a hard error (TrendError): this file is the one trend authority,
    so silently skipping a bad line would silently lose a run from the trend."""
    path = Path(history_path)
    if not path.exists():
        return []
    records = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrendError(f"{path}:{lineno}: malformed history line: {exc}")
        if not (isinstance(rec, dict) and rec.get("schema") == HISTORY_SCHEMA):
            raise TrendError(f"{path}:{lineno}: not a {HISTORY_SCHEMA} record")
        if rec.get("schemaVersion") != HISTORY_SCHEMA_VERSION:
            raise TrendError(f"{path}:{lineno}: unsupported schemaVersion {rec.get('schemaVersion')!r}")
        if not isinstance(rec.get("headline"), dict):
            raise TrendError(f"{path}:{lineno}: missing headline counts")
        records.append(rec)
    return records


def _diff(current, previous):
    if current is None or previous is None:
        return None
    return {field: current[field] - previous[field] for field in HEADLINE_FIELDS}


def deltas_for(artifact, lane, history_path=DEFAULT_HISTORY_PATH, history=None):
    """Hook for a per-backend report renderer: everything it needs to show one
    (artifact, lane)'s trend. `history` may be passed in (already loaded) to avoid
    re-reading the file once per (artifact, lane); otherwise it is loaded from
    `history_path`.

    Returns {"current", "previous", "first", "vsPrevious", "vsFirst"}: the three headline
    dicts (None where no data exists for this pair) and the two delta dicts (None when there
    is nothing to diff against yet -- e.g. "vsPrevious" is None on this pair's first-ever
    recorded run).
    """
    key = f"{artifact}:{lane}"
    records = history if history is not None else load_history(history_path)
    matching = [r for r in records if key in r.get("headline", {})]
    if not matching:
        return {"current": None, "previous": None, "first": None, "vsPrevious": None, "vsFirst": None}
    current = matching[-1]["headline"][key]
    previous = matching[-2]["headline"][key] if len(matching) >= 2 else None
    first = matching[0]["headline"][key]
    return {
        "current": current,
        "previous": previous,
        "first": first,
        "vsPrevious": _diff(current, previous),
        "vsFirst": _diff(current, first),
    }


def _format_delta(value):
    return "n/a" if value is None else (f"+{value}" if value >= 0 else str(value))


def render_delta_section(model, history_path=DEFAULT_HISTORY_PATH, history=None):
    """Markdown '## Trend' section: current headline counts plus the delta vs the previous
    run and vs the first recorded run, per (artifact, lane). Assumes the current run has
    already been appended to `history_path` (see record_and_delta); otherwise "current" here
    would be the previous run's own numbers, not this run's."""
    records = history if history is not None else load_history(history_path)
    keys = sorted({f"{c['artifact']}:{c['lane']}" for c in model.get("cells", [])} |
                  {f"{c['artifact']}:{c['lane']}" for c in model.get("primitives", {}).get("cells", [])})
    out = io.StringIO()
    w = out.write
    w("\n## Trend\n\n")
    w(f"History: `{history_path}` ({len(records)} run(s) recorded). Each cell shows this "
      "run's count, then the delta vs the previous run and vs the first recorded run for "
      "that (artifact, lane); `n/a` means there is no earlier run yet for that pair.\n\n")
    if not keys:
        w("No (artifact, lane) pairs in this run's model.\n")
        return out.getvalue()
    header = " | ".join(HEADLINE_FIELDS)
    w(f"| artifact:lane | {header} |\n|---|" + "---:|" * len(HEADLINE_FIELDS) + "\n")
    for key in keys:
        artifact, _, lane = key.partition(":")
        d = deltas_for(artifact, lane, history=records)
        current = d["current"] or {field: 0 for field in HEADLINE_FIELDS}
        vs_previous = d["vsPrevious"] or {field: None for field in HEADLINE_FIELDS}
        vs_first = d["vsFirst"] or {field: None for field in HEADLINE_FIELDS}
        cells = (f"{current[field]} (Δprev {_format_delta(vs_previous[field])}, "
                 f"Δfirst {_format_delta(vs_first[field])})" for field in HEADLINE_FIELDS)
        w(f"| {key} | " + " | ".join(cells) + " |\n")
    return out.getvalue()


def record_and_delta(model, history_path=DEFAULT_HISTORY_PATH):
    """Appends this run's headline counts to `history_path`, then renders and returns the
    markdown '## Trend' section (current run included, so it is comparing this run against
    its own newly-written history). This is the single call op_coverage.py's `report`
    command makes."""
    append_history(model, history_path)
    history = load_history(history_path)
    return render_delta_section(model, history_path, history=history)


if __name__ == "__main__":
    import sys
    print(__doc__, file=sys.stderr)
    sys.exit(2)

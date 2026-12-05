#!/usr/bin/env python3
"""Row-level delta for KernelSpecLaneRowParityTest: which (lane, row) pairs need a run.

A full sweep of the class takes hours per lane and re-runs pairs whose recorded results are
current. This tool reads three inputs and names the pairs worth running:

  * the catalog report the KernelSpec gate wrote (COVERAGE and COVERAGE_CALL_FORM lines),
  * optionally the report an earlier complete run was judged against (the baseline),
  * the per-case results stores, one JSON line per case written by TestResultRecorderExtension
    to results-<date>.jsonl: ~/.dl4j/test-results, and every batch's own store
    <log root>/dl4j-*/test-results (workflow_common.sh gives each batch's test JVMs a store
    below its log directory, so a batch's results never reach ~/.dl4j/test-results).

A pair is the lane and the row of a case display name, LANE/row/DTYPE/VERDICT; a row name may
itself contain a slash (scalar/SomeOp). A pair needs a run when the current report has the lane
serve the row and one of these holds. The class runs a case for every cell the lane admits
(coverage_tables.ADMIT: CENTRAL_TYPED_ADMISSION, or EMIT as older reports spell it) and for every
SUPPLY cell, the slot's native op run as a native region; SUPPLY is never admitted, so the counts
below keep a pair served only that way apart from an admitted one:

  failing   a case of the pair has FAIL or ERROR as its newest recorded result. Only records
            within the run window of the pair's newest record count: a case display name
            changes when its dtype or verdict token changes, and the old name's last FAIL
            would otherwise outlive the fix.
  untested  no result was recorded for the pair on this backend.
  changed   the pair's cells (dtype, verdict, the cause of a decline, call forms) differ
            between the baseline and the current report, and the pair's newest result is older
            than the current report. A run after the report already describes the current
            census. Without a baseline the reason is not evaluated.

Every other served pair is skipped. A SKIP record (a case the case filter disabled) carries
no result and is ignored; ABORT counts as tested.

Output: per-lane counts (admitted pairs, supplied pairs, then the reasons; admitted + supplied
= skipped + run), then the values to pass to the row-parity run.

  DELTA_ROWS: r1,r2          -Dkernelspec.rowParity.rows value (the rows, comma-joined)
  DELTA_MATCH: ^(L1/r1|L2/r2)/   -Dtest.cases.match value (exactly the pairs, not lanes x rows)
  DELTA_EMPTY=true|false

When nothing needs running, DELTA_ROWS is empty, DELTA_MATCH is not printed (an empty
test.cases.match selects every case) and DELTA_EMPTY=true. --json writes the same result as
JSON for scripts; nothing needs to parse the text.

usage: rowparity_delta.py --backend ARTIFACT --current REPORT [--previous REPORT]
         [--results-dir DIR] [--since-days N] [--run-window-hours H] [--lanes L1,L2]
         [--json OUT] [RESULTS.jsonl ...]
exit:  0 the delta was computed (empty or not), 2 unusable input
"""
import argparse
import collections
import datetime
import json
import math
import os
import re
import sys

# run_test_batch.sh starts this file as `python3 -I`, and isolated mode leaves the script's own directory
# off sys.path, so the directory holding the shared verdict definitions is named here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coverage_tables import ADMIT

# The catalog verdicts KernelSpecLaneRowParityTest serves with a case (its CoverageCell.served()): a cell the
# lane admits, and a SUPPLY cell, the slot's native op run as a native region, which is reported and never
# admitted. Every other verdict runs the native op and has no case.
SERVED = ADMIT | frozenset(("SUPPLY",))

# coverageEngineName of every LaneUnderTest constant (platform-tests/src/test/java/org/eclipse/
# deeplearning4j/nd4j/autodiff/samediff/LaneUnderTest.java). The catalog names a lane by this
# engine string; case display names carry the constant's name.
ENGINE_TO_LANE = {
    "acl": "ARM_ACL",
    "nnapi": "ANDROID_NNAPI",
    "nvrtc": "NVRTC",
    "ptx": "PTX",
    "triton": "TRITON",
    "mlx": "MLX",
    "onednn_graph": "ONEDNN_GRAPH",
    "cpu_mlir": "CPU_MLIR",
    "openvino": "OPENVINO",
    "vulkan": "VULKAN",
    "stablehlo": "TPU",
    "levelzero": "LEVEL_ZERO",
    "hexagon": "HEXAGON",
}

# Engines whose cells KernelSpecLaneRowParityTest only reads (its CENSUS_ONLY_ENGINES keys). A case is
# labelled as CoverageCell.label() does: the LaneUnderTest constant when one carries the engine
# (levelzero, hexagon), the engine name itself otherwise (metal).
CENSUS_ONLY_ENGINES = ("hexagon", "levelzero", "metal")

CASE_CLASS = "KernelSpecLaneRowParityTest"
CASE_METHOD = "laneRowParity"
# FAIL and ERROR are failures; ABORT (an assumption that did not hold) is a recorded outcome.
# SKIP is a case the case filter disabled and says nothing about the case.
FAILING_STATUSES = ("FAIL", "ERROR")
RESULT_STATUSES = frozenset(("PASS", "ABORT") + FAILING_STATUSES)

REASONS = ("failing", "changed", "untested")
SKIPPED_LABEL = "skip (known green/abort, census unchanged)"
# One command-line argument may not exceed 131072 bytes on Linux; the match regex is passed as
# one -D argument.
MATCH_BYTE_BUDGET = 100000

DEFAULT_RESULTS_DIR = os.path.join(os.path.expanduser("~"), ".dl4j", "test-results")
# workflow_common.sh's workflow_test_results passes -Ddl4j.test.results.dir=$WORKFLOW_LOG_DIR/test-results
# to every batch's test JVMs, and WORKFLOW_LOG_DIR is a mktemp directory dl4j-<purpose>-<tag>.XXXXXX below
# ${WORKFLOW_LOG_ROOT-${TMPDIR:-/tmp}} (workflow_logs). With no results named, those stores are the record
# of every batch run since; ~/.dl4j/test-results only holds JVMs started outside the wrappers.
BATCH_STORE_PREFIX = "dl4j-"
BATCH_STORE_SUBDIR = "test-results"
RESULTS_FILE = re.compile(r"^results-(\d{4})-(\d{2})-(\d{2})\.jsonl$")
TIMESTAMP = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?Z?$")

Report = collections.namedtuple("Report", "cells served admitted engines")
PairResult = collections.namedtuple("PairResult", "latest counts")


class InputError(Exception):
    """The inputs cannot be used; main reports the message and exits 2."""


def lane_of(engine):
    return ENGINE_TO_LANE.get(engine, engine)


def read_report(path):
    """The cells of every (lane, row) pair, the served pairs, the admitted pairs and the engines a report names.

    A cell is (dtype, verdict, cause) for a COVERAGE line, with the cause kept only for a
    verdict the class does not serve, and (dtype, "CALL_FORM", assignments) for a COVERAGE_CALL_FORM
    line. A pair is served when one of its cells is in SERVED and admitted when one is in ADMIT.
    """
    cells = collections.defaultdict(set)
    served = set()
    admitted = set()
    engines = set()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("COVERAGE "):
                fields = line.split(None, 6)
                if len(fields) < 5:
                    continue
                engine, row, dtype, verdict = fields[1:5]
                cause = fields[5] if len(fields) > 5 and verdict not in SERVED else ""
                key = (lane_of(engine), row)
                cells[key].add((dtype, verdict, cause))
                engines.add(engine)
                if verdict in SERVED:
                    served.add(key)
                if verdict in ADMIT:
                    admitted.add(key)
            elif line.startswith("COVERAGE_CALL_FORM "):
                fields = line.split()
                if len(fields) >= 5:
                    cells[(lane_of(fields[1]), fields[2])].add((fields[3], "CALL_FORM", " ".join(fields[4:])))
    if not cells:
        raise InputError("%s has no COVERAGE lines: not a catalog report" % path)
    return Report({key: frozenset(value) for key, value in cells.items()}, served, admitted, engines)


def parse_timestamp(text):
    """Naive UTC datetime of an ISO-8601 instant as TestResultStore writes it, or None."""
    match = TIMESTAMP.match(text) if isinstance(text, str) else None
    if match is None:
        return None
    whole = [int(group) for group in match.group(1, 2, 3, 4, 5, 6)]
    microseconds = int((match.group(7) or "").ljust(6, "0")[:6])
    try:
        return datetime.datetime(*whole, microsecond=microseconds)
    except ValueError:
        return None


def case_pair(display_name):
    """(lane, row) of a LANE/row/DTYPE/VERDICT display name, or None. The row may contain slashes."""
    parts = display_name.split("/")
    if len(parts) < 4:
        return None
    return parts[0], "/".join(parts[1:-2])


def result_files(results_dir, explicit, since_days, today):
    """The results files to read: those of results_dir (optionally the last since_days days), then explicit."""
    files = []
    if results_dir is not None:
        cutoff = None if since_days is None else today - datetime.timedelta(days=since_days)
        for name in sorted(os.listdir(results_dir)):
            path = os.path.join(results_dir, name)
            if not (name.startswith("results-") and name.endswith(".jsonl") and os.path.isfile(path)):
                continue
            if cutoff is not None:
                dated = RESULTS_FILE.match(name)
                if dated:
                    day = datetime.date(*(int(group) for group in dated.groups()))
                else:
                    day = datetime.date.fromtimestamp(os.path.getmtime(path))
                if day < cutoff:
                    continue
            files.append(path)
    files.extend(explicit)
    return unique_paths(files)


def default_batch_store_root():
    """The log root the batch wrappers create their log directories in: ${WORKFLOW_LOG_ROOT-${TMPDIR:-/tmp}}."""
    root = os.environ.get("WORKFLOW_LOG_ROOT")
    return root if root is not None else (os.environ.get("TMPDIR") or "/tmp")


def batch_store_dirs(root):
    """Every batch's own results directory, <root>/dl4j-*/test-results, in name order.

    A directory this user cannot list (another user's batch) holds nothing this run can read; it is
    left out instead of failing the whole delta.
    """
    if not root or not os.path.isdir(root):
        return []
    stores = []
    for name in sorted(os.listdir(root)):
        if not name.startswith(BATCH_STORE_PREFIX):
            continue
        store = os.path.join(root, name, BATCH_STORE_SUBDIR)
        if os.path.isdir(store) and os.access(store, os.R_OK | os.X_OK):
            stores.append(store)
    return stores


def unique_paths(paths):
    """paths without a second name for the same file, first occurrence kept."""
    seen = set()
    unique = []
    for path in paths:
        real = os.path.realpath(path)
        if real not in seen:
            seen.add(real)
            unique.append(path)
    return unique


def iter_case_records(path):
    """Decoded row-parity records of one results file; None stands for a line that is not JSON."""
    with open(path, "rb") as handle:
        for raw in handle:
            if b"KernelSpecLaneRowParityTest" not in raw or b'"laneRowParity"' not in raw:
                continue
            try:
                yield json.loads(raw.decode("utf-8", "replace"), strict=False)
            except ValueError:
                yield None


def read_results(paths, backend, run_window):
    """(pairs, stats): per (lane, row) the newest result of each case within the run window.

    The newest record of every case display name on `backend` wins. A pair is judged by the
    cases whose newest record lies within `run_window` of the pair's newest record.
    """
    newest = {}
    stats = {"files": len(paths), "case_records": 0, "malformed": 0, "unparsed_names": 0,
             "ignored": collections.Counter()}
    for path in paths:
        for record in iter_case_records(path):
            if not isinstance(record, dict):
                stats["malformed"] += 1
                continue
            if (record.get("backend") != backend or record.get("testMethod") != CASE_METHOD
                    or str(record.get("testClass", "")).rsplit(".", 1)[-1] != CASE_CLASS):
                continue
            status = record.get("status")
            if status not in RESULT_STATUSES:
                stats["ignored"][str(status)] += 1
                continue
            stamp = parse_timestamp(record.get("ts"))
            name = record.get("displayName")
            if stamp is None or not isinstance(name, str):
                stats["malformed"] += 1
                continue
            stats["case_records"] += 1
            previous = newest.get(name)
            if previous is None or stamp >= previous[0]:
                newest[name] = (stamp, status)
    grouped = collections.defaultdict(list)
    for name, entry in newest.items():
        pair = case_pair(name)
        if pair is None:
            stats["unparsed_names"] += 1
        else:
            grouped[pair].append(entry)
    pairs = {}
    for pair, entries in grouped.items():
        latest = max(stamp for stamp, _ in entries)
        counts = collections.Counter(status for stamp, status in entries if latest - stamp <= run_window)
        pairs[pair] = PairResult(latest, counts)
    stats["cases"] = len(newest)
    stats["pairs"] = len(pairs)
    return pairs, stats


def case_match(pairs):
    """Regex for the display names of exactly these (lane, row) pairs: ^(LANE/row|LANE/row)/."""
    return "^(" + "|".join("%s/%s" % (re.escape(lane), re.escape(row)) for lane, row in sorted(pairs)) + ")/"


def compute_delta(report, baseline, results, report_time, lanes=()):
    """The pairs that need a run, as the JSON-ready structure main prints and writes."""
    lane_counts = {}
    reasons = {reason: collections.defaultdict(set) for reason in REASONS}
    to_run = {}
    for pair in sorted(report.served):
        lane, row = pair
        if lanes and lane not in lanes:
            continue
        result = results.get(pair)
        found = []
        if result is None:
            found.append("untested")
        elif any(result.counts[status] for status in FAILING_STATUSES):
            found.append("failing")
        if (baseline is not None and baseline.cells.get(pair) != report.cells.get(pair)
                and (result is None or result.latest < report_time)):
            found.append("changed")
        counts = lane_counts.setdefault(lane, collections.Counter())
        counts["admitted" if pair in report.admitted else "supplied"] += 1
        if not found:
            counts["skipped"] += 1
            continue
        counts["run"] += 1
        to_run[pair] = found
        for reason in found:
            counts[reason] += 1
            reasons[reason][lane].add(row)
    rows = sorted({row for _, row in to_run})
    for row in rows:
        if "," in row:
            raise InputError("row name %r contains a comma and cannot be passed in "
                             "-Dkernelspec.rowParity.rows" % row)
    match = case_match(to_run) if to_run else ""
    match_bytes = len(match.encode("utf-8"))
    totals = collections.Counter()
    for counts in lane_counts.values():
        totals.update(counts)
    keys = ("admitted", "supplied", "failing", "changed", "untested", "skipped", "run")
    return {
        "lanes": {lane: {key: counts[key] for key in keys} for lane, counts in sorted(lane_counts.items())},
        "counts": {key: totals[key] for key in keys},
        "reasons": {reason: {lane: sorted(found) for lane, found in sorted(by_lane.items())}
                    for reason, by_lane in reasons.items()},
        "pairs": [{"lane": lane, "row": row, "reasons": found} for (lane, row), found in sorted(to_run.items())],
        "rows": rows,
        "rows_csv": ",".join(rows),
        "match": match,
        "match_bytes": match_bytes,
        "match_oversize": match_bytes > MATCH_BYTE_BUDGET,
        "empty": not to_run,
    }


def render_text(result, out):
    """The human report; the DELTA_ lines at its end are the values a run takes."""
    results = result["results"]
    ignored = ", ".join("%s=%d" % item for item in sorted(results["ignored"].items())) or "none"
    print("backend=%s" % result["backend"], file=out)
    print("current=%s" % result["current"], file=out)
    print("previous=%s" % (result["previous"] or 'none (no baseline: "changed" is not evaluated)'), file=out)
    source = results["dir"] or ("named files" if results["files"] else "no results directory")
    if results.get("batch_store_root") is not None:
        source += " and %d batch store(s) under %s" % (results["batch_stores"], results["batch_store_root"])
    print("results=%d file(s) from %s, %d record(s) of %d case(s) in %d pair(s), malformed=%d, "
          "unparsed names=%d, ignored statuses: %s" % (
              results["files"], source, results["case_records"], results["cases"],
              results["pairs"], results["malformed"], results["unparsed_names"], ignored), file=out)
    print("report time %sZ, run window %gh" % (result["report_time"], result["run_window_hours"]), file=out)
    if result["unknown_engines"]:
        print("engines the catalog names that LaneUnderTest and the census-only list do not know: %s"
              % ", ".join(result["unknown_engines"]), file=out)
    for lane, counts in result["lanes"].items():
        shown = {"admitted": counts["admitted"], "supplied": counts["supplied"], "changed": counts["changed"],
                 "failing": counts["failing"], SKIPPED_LABEL: counts["skipped"], "untested": counts["untested"]}
        print("\n## %s: %s  -> run %d rows" % (
            lane, ", ".join("%s=%d" % item for item in sorted(shown.items()) if item[1]), counts["run"]), file=out)
        for reason in REASONS:
            rows = result["reasons"][reason].get(lane, [])
            if rows:
                more = " ... (+%d)" % (len(rows) - 40) if len(rows) > 40 else ""
                print("  %s (%d): %s%s" % (reason, len(rows), ", ".join(rows[:40]), more), file=out)
    print("", file=out)
    print("DELTA_ROWS:" + (" " + result["rows_csv"] if result["rows"] else ""), file=out)
    if not result["empty"]:
        print("DELTA_MATCH: " + result["match"], file=out)
    if result["match_oversize"]:
        print("DELTA_MATCH_OVERSIZE=true (%d bytes; one argument may carry %d)" % (
            result["match_bytes"], MATCH_BYTE_BUDGET), file=out)
    print("DELTA_EMPTY=" + ("true" if result["empty"] else "false"), file=out)


def write_json(path, result):
    temporary = "%s.tmp.%d" % (path, os.getpid())
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def positive_float(text):
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive number: %s" % text)
    return value


def non_negative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or more: %s" % text)
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", required=True,
                        help="backend artifactId of the results to judge, e.g. nd4j-native or nd4j-cuda-12.9")
    parser.add_argument("--current", required=True, help="catalog report of the current gate run")
    parser.add_argument("--previous", help="baseline catalog report: the census the recorded results were judged against")
    parser.add_argument("--results-dir",
                        help="directory whose results-*.jsonl files are read (default %s when no results file "
                             "is named)" % DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-store-root",
                        help="log root whose dl4j-*/test-results batch stores are read when no results are named "
                             "(default ${WORKFLOW_LOG_ROOT-${TMPDIR:-/tmp}}, where the batch wrappers create them)")
    parser.add_argument("--since-days", type=non_negative_int,
                        help="read only the results-<date>.jsonl files of the last N days (0 = today only)")
    parser.add_argument("--run-window-hours", type=positive_float, default=3.0,
                        help="records within this many hours of a pair's newest record belong to its latest run "
                             "(default 3)")
    parser.add_argument("--lanes", default="", help="comma-separated lane names to consider (default all)")
    parser.add_argument("--json", metavar="OUT", help="also write the result as JSON to OUT")
    parser.add_argument("results", nargs="*", help="results JSONL files read in addition to --results-dir")
    return parser


def run(args, today=None, out=None):
    out = out or sys.stdout
    for label, path in (("--current", args.current), ("--previous", args.previous)):
        if path is not None and not os.path.isfile(path):
            raise InputError("%s is not a file: %s" % (label, path))
    for path in args.results:
        if not os.path.isfile(path):
            raise InputError("results file is not a file: %s" % path)
    results_dir = args.results_dir
    # Named results (--results-dir or files) are exactly what is read. Otherwise the default store
    # and every batch store are: a batch's own results live only in its store.
    batch_root = None
    batch_stores = []
    if results_dir is None and not args.results:
        results_dir = DEFAULT_RESULTS_DIR
        if not os.path.isdir(results_dir):
            results_dir = None
        batch_root = args.batch_store_root if args.batch_store_root is not None else default_batch_store_root()
        batch_stores = batch_store_dirs(batch_root)
    elif results_dir is not None and not os.path.isdir(results_dir):
        raise InputError("--results-dir is not a directory: %s" % results_dir)
    # Results carry UTC timestamps; the report's modification time is compared as naive UTC.
    report_time = datetime.datetime.fromtimestamp(os.path.getmtime(args.current), tz=datetime.timezone.utc)
    report_time = report_time.replace(tzinfo=None)
    report = read_report(args.current)
    baseline = read_report(args.previous) if args.previous else None
    day = today or datetime.date.today()
    files = result_files(results_dir, args.results, args.since_days, day)
    for store in batch_stores:
        files.extend(result_files(store, [], args.since_days, day))
    files = unique_paths(files)
    results, stats = read_results(files, args.backend, datetime.timedelta(hours=args.run_window_hours))
    lanes = {name.strip() for name in args.lanes.split(",") if name.strip()}
    result = compute_delta(report, baseline, results, report_time, lanes)
    stats["ignored"] = dict(stats["ignored"])
    stats["dir"] = results_dir
    stats["batch_store_root"] = batch_root
    stats["batch_stores"] = len(batch_stores)
    result.update({
        "backend": args.backend,
        "current": args.current,
        "previous": args.previous,
        "report_time": report_time.isoformat(),
        "run_window_hours": args.run_window_hours,
        "results": stats,
        "unknown_engines": sorted(report.engines - set(ENGINE_TO_LANE) - set(CENSUS_ONLY_ENGINES)),
    })
    render_text(result, out)
    if args.json:
        write_json(args.json, result)
    return result


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (InputError, OSError) as error:
        print("rowparity_delta: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

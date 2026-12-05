#!/usr/bin/env python3
"""Row-level KernelSpec coverage matrix, rendered from the recorded censuses.

ADR-0168 section 8: coverage is a ROW question (does a lane compile some call of the row, or
does a delegation mapping translate it), not a dtype-cell question. The census report carries
both the per-dtype COVERAGE cells and, from this week, per-row COVERAGE_ROW lines. This module
turns the latest catalog entry of every backend artifact in .kompile/coverage/ledger.jsonl into
one deterministic Markdown file (libnd4j/KERNELSPEC_COVERAGE.md for the production ledger) so
per-backend coverage is visible without running a ~10 minute census.

    coverage_matrix.py write [--ledger-dir DIR] [--out FILE]
    coverage_matrix.py check [--ledger-dir DIR] [--file FILE]

`coverage_ledger.py record` calls write() after every catalog it appends. The ledger is only
ever read here; a last line still being appended is skipped.

The file starts with the "Declared coverage (join)" section: ADR-0151 section 7 makes reported
coverage the declared join of the per-chip row facts (libnd4j/KERNELSPEC_ROW_FACTS.<chip>.txt), the
lane tables read from source (coverage_source.py) and the delegation mappings read from source
(coverage_delegation.py). It is computed live by coverage_join.py's own functions on every write
and every check; nothing of the join is re-implemented here. The census sections after it stay what
they were: the admission evidence recorded per artifact.
"""
import argparse
import collections
import datetime
import difflib
import glob
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import coverage_tables as ct

REPO = Path(__file__).resolve().parents[2]
PRODUCTION_LEDGER_DIR = REPO / ".kompile" / "coverage"
PRODUCTION_OUT = REPO / "libnd4j" / "KERNELSPEC_COVERAGE.md"
COVERAGE_EXEMPTIONS_CPP = REPO / "libnd4j" / "include" / "graph" / "dispatch" / "impl" / "CoverageExemptions.cpp"
EXEMPTION_RE = re.compile(r'\{"([^"]+)",\s*CoverageExemptionKind::')
SCRATCH_OUT_NAME = "coverage-matrix.md"
STALE_SECONDS = 3 * 24 * 3600

IMPLEMENTED = "IMPLEMENTED"
NATIVE_REGION = "NATIVE_REGION"
NATIVE = "NATIVE"
NATIVE_DEFERRED = "NATIVE_DEFERRED"
DEVICE_UNVERIFIED = "DEVICE_UNVERIFIED"
# Column order of the "Coverage by backend" table.
STATES = (IMPLEMENTED, NATIVE_REGION, NATIVE, NATIVE_DEFERRED, DEVICE_UNVERIFIED)
STATE_LETTER = {IMPLEMENTED: "I", NATIVE_REGION: "R", NATIVE: "N", NATIVE_DEFERRED: "D", DEVICE_UNVERIFIED: "U"}
EAGER_ADMITTED, EAGER_DECLINED = "T", "d"
NO_ROW = "NO_ROW"
# Only these ledger kinds are needed; everything else in the (very large) ledger is skipped
# without being parsed.
KINDS = ("catalog", "delegation-src")
KIND_RE = re.compile(r'"kind"\s*:\s*"(?:' + "|".join(KINDS) + r')"')


def _ledger():
    # coverage_ledger imports this module, so it is resolved lazily.
    import coverage_ledger
    return coverage_ledger


# ---- the one row-state rule (KernelLaneCoverage.cpp appendRowCoverageLine, ADR-0168 section 8) ----

def derive_state(verdicts):
    """Row state over one lane's swept dtype-cell verdicts. The only implementation of the rule."""
    verdicts = list(verdicts)
    if any(verdict in ct.ADMIT for verdict in verdicts):
        return IMPLEMENTED
    if "SUPPLY" in verdicts:
        return NATIVE_REGION
    if "DEVICE_BUILD_UNVERIFIED" in verdicts:
        return DEVICE_UNVERIFIED
    if verdicts and all(v == "NATIVE_DEFERRED" for v in verdicts):
        return NATIVE_DEFERRED
    return NATIVE


def has_row_records(entry):
    return bool(ct.records(entry, "ROW"))


def mapped_cells(entry):
    """{lane: {(row, dtype) the lane maps}}, from the CELL_MAPPING records. A cell is mapped when admission
    reached a lane program for it (admitted, or declined for a device, library, dtype or profitability limit);
    a cell with no lane program, or one the lane hands back to native code, is not. A lane with no CELL_MAPPING
    record is absent: its census predates the record and does not say which cells the lane maps."""
    mapped = collections.defaultdict(set)
    for lane, row, dtype, mapping in ct.records(entry, "CELL_MAPPING"):
        mapped[lane]
        if mapping == "MAPPED":
            mapped[lane].add((row, dtype))
    return dict(mapped)


def row_states(entry, discrepancies=None):
    """{lane: {row: state}} for one catalog entry.

    Derived from the CELL records with derive_state(). When the entry also carries ROW records
    their state is the answer; every (lane, row) where it differs from the cell-derived state is
    appended to `discrepancies` as (lane, row, row_record_state, cell_state), with "ABSENT" for
    a missing ROW record and "NO_CELLS" for a row that swept no cell. A ROW state this module
    does not know is also a discrepancy and falls back to the cell-derived state. A lane named by a
    CHECKABLE_LANE record (an SDK-free table projection) has ROW records and no cells by design:
    its known ROW states are the answer and are not NO_CELLS discrepancies.
    """
    checkable = {r[0] for r in ct.records(entry, "CHECKABLE_LANE")}
    verdicts = collections.defaultdict(list)
    for lane, row, _dtype, verdict, _cause, _reason in ct.records(entry, "CELL"):
        verdicts[(lane, row)].append(verdict)
    chosen = {key: derive_state(values) for key, values in verdicts.items()}
    derived = dict(chosen)
    recorded = {(r[0], r[1]): r[2] for r in ct.records(entry, "ROW")}
    found = []
    if recorded:
        for key, state in recorded.items():
            if state in STATES:
                chosen[key] = state
            if key[0] in checkable and key not in derived and state in STATES:
                continue
            if derived.get(key) != state:
                found.append((key[0], key[1], state, derived.get(key, "NO_CELLS")))
        for key, state in derived.items():
            if key not in recorded:
                found.append((key[0], key[1], "ABSENT", state))
    if discrepancies is not None:
        discrepancies.extend(sorted(found))
    result = collections.defaultdict(dict)
    for (lane, row), state in chosen.items():
        result[lane][row] = state
    return {lane: dict(rows) for lane, rows in result.items()}


# ---- ledger access ----

def read_relevant_entries(ledger_path):
    """Catalog and delegation-src entries only, keeping just the newest of each (catalog: per
    backend; delegation-src: overall). The ledger is hundreds of MB; read_entries would parse and
    hold every entry of every kind. The filter is a superset test on the raw line, the kind is
    then checked on the parsed top-level entry, and what is kept is exactly what
    previous_entry() would return over the full list."""
    kept = []
    if not Path(ledger_path).exists():
        return kept
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.endswith("\n"):
                break  # an append still in progress (coverage_ledger.read_entries)
            if not KIND_RE.search(line):
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError(f"invalid ledger entry at {ledger_path}:{number}")
            if entry.get("kind") not in KINDS:
                continue
            kept = [e for e in kept if not (e.get("kind") == entry["kind"] and
                                           (entry["kind"] == "delegation-src" or
                                            e.get("backend") == entry.get("backend")))]
            kept.append(entry)
    return kept


def latest_catalogs(entries):
    """{backend: newest catalog entry}, backends discovered from the entries themselves."""
    previous_entry = _ledger().previous_entry
    backends = sorted({str(e.get("backend")) for e in entries if e.get("kind") == "catalog"})
    latest = {}
    for backend in backends:
        match = [e for e in entries if e.get("kind") == "catalog" and str(e.get("backend")) == backend]
        latest[backend] = previous_entry(match, "catalog")
    return latest


def latest_source(entries):
    return _ledger().previous_entry(entries, "delegation-src")


def _when(entry):
    value = entry["timestamp"]
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float(value)


# ---- per-census analysis ----

def analyse(entry):
    discrepancies = []
    states = row_states(entry, discrepancies)
    eager = collections.defaultdict(set)
    for device, engine, row, _state in ct.records(entry, "DELEGATION_EAGER"):
        eager[(device, engine)].add(row)
    admitted = collections.defaultdict(set)
    eager_admitted_cells = collections.defaultdict(set)
    for device, engine, row, dtype in ct.records(entry, "DELEGATION_EAGER_DTYPE"):
        admitted[(device, engine)].add(row)
        eager_admitted_cells[(device, engine)].add((row, dtype))
    declined = collections.defaultdict(set)
    for device, engine, row, *_rest in ct.records(entry, "DELEGATION_EAGER_DTYPE_DECLINE"):
        declined[(device, engine)].add(row)
    # (row, dtype) cells each lane compiles: a registered lane's COVERAGE cells and a projection's
    # CHECKABLE_CELL lines, which are spelled the same.
    admitted_cells = collections.defaultdict(set)
    for kind in ("CELL", "CHECKABLE_CELL"):
        for lane, row, dtype, verdict, *_rest in ct.records(entry, kind):
            if verdict in ct.ADMIT:
                admitted_cells[lane].add((row, dtype))
    return {"entry": entry, "states": states, "discrepancies": discrepancies,
            "from_rows": has_row_records(entry), "mapped": mapped_cells(entry),
            "admitted_cells": admitted_cells, "eager_admitted_cells": eager_admitted_cells,
            "kinds": {lane: kind for lane, kind in ct.records(entry, "LANE_KIND")},
            "checkable": {engine: kind for engine, kind, _profiles in ct.records(entry, "CHECKABLE_LANE")},
            "checkable_errors": sorted((engine, text) for engine, text in ct.records(entry, "CHECKABLE_LANE_ERROR")),
            "eager": eager, "admitted": admitted, "declined": declined,
            "native": ct.records(entry, "NATIVE"),
            "categories": {r[0]: r[3] for r in ct.records(entry, "BUILD")}}


def _short_names(backends):
    short = {b: b[len("nd4j-"):] if b.startswith("nd4j-") else b for b in backends}
    return short if len(set(short.values())) == len(short) else {b: b for b in backends}


def _git_cell(entry):
    git = entry.get("git") or {}
    dirty = {True: "dirty", False: "clean"}.get(git.get("dirty"), "unknown")
    return f"{(git.get('sha') or 'not captured')[:12]} {dirty}"


# ---- rendering ----

HEADER = [
    "# KernelSpec row coverage",
    "",
    "GENERATED by `tools/agent-workflow/coverage_matrix.py` from the KernelSpec censuses recorded in",
    "`.kompile/coverage/ledger.jsonl`. Do not edit by hand: `coverage_ledger.py record` regenerates it",
    "after every catalog, and `coverage_matrix.py check` fails when it is out of date.",
    "",
    "The coverage answer is the section \"Declared coverage (join)\" below: the join of the per-chip row facts, the",
    "lane tables read from source and the delegation mappings, recomputed on every write. Every other section is",
    "the census, the admission evidence recorded per artifact in the ledger: evidence for that answer, never the answer.",
    "",
    "Coverage is a ROW question (ADR-0168 section 8): a lane covers a row when it compiles some call of",
    "it. The per-dtype cells are evidence for that one answer, not a list of gaps. Every count below, except",
    "those of \"Op coverage by backend\" (which counts (op, dtype) pairs over the dtypes each native op",
    "admits) and of \"Lowering lanes: N cells by reason\" (which counts the (row, dtype) cells a kernel-expression",
    "lane did not admit), is a count of ROWS. The state of a row on a lane, over the",
    "dtype cells that lane swept for it:",
    "",
    "- `I` IMPLEMENTED: some dtype cell is a CENTRAL_TYPED_ADMISSION",
    "- `R` NATIVE_REGION: none is, and the lane admits the row as a native region (SUPPLY)",
    "- `U` DEVICE_UNVERIFIED: none of the above, and a cell needs the lane's device to build",
    "- `D` NATIVE_DEFERRED: every cell is NATIVE_DEFERRED (a plan mechanism or an opaque-native op)",
    "- `N` NATIVE: the native op runs every call",
    "- blank: the lane swept no dtype cell for the row (or the row is not in that artifact)",
    "- eager vendor columns: `T` the vendor maps the row and admits at least one dtype; `d` it maps the",
    "  row but every dtype declines; blank otherwise",
    "",
    "When a census carries COVERAGE_ROW records they are the answer; the same state derived from the",
    "dtype cells is checked against them and every difference is listed under Discrepancies.",
    "",
    "A `projection:<engine>` column comes from the SDK-free projection of that lane's token tables, which",
    "every artifact compiles; it carries the lane's tables and not its vendor API mapping regions, so a row",
    "the real lane takes only through a vendor mapping reads N there; it says what the lane's tables admit,",
    "not that this host can run the lane.",
    "",
    "The section \"Lanes declared in source with no census\" is read from the current source tree",
    "(`libnd4j/include/graph/kernelspec/KernelExprEmitter.h` and `libnd4j/include/graph/kernelspec/impl/LaneKind.cpp`),",
    "so this file depends on the ledger and on those two source files. The join section additionally depends on",
    "`libnd4j/KERNELSPEC_ROW_FACTS.<chip>.txt` and on the lane and delegation sources `coverage_join.py` reads.",
]

ENGINE_CONSTANTS_FILE = Path("libnd4j") / "include" / "graph" / "kernelspec" / "KernelExprEmitter.h"
LANE_KINDS_FILE = Path("libnd4j") / "include" / "graph" / "kernelspec" / "impl" / "LaneKind.cpp"
ENGINE_CONSTANT_RE = re.compile(r'kEngine(\w+)\s*=\s*"([^"]+)"')
LANE_KIND_ENTRY_RE = re.compile(r'\{\s*kEngine(\w+)\s*,\s*LaneKind::(\w+)\s*\}')
UNDECLARED = "UNDECLARED"


def source_lanes(repo=REPO):
    """(mapping, reason): the engines declared in source, {engine_name: lane kind}.

    Reads two source files as text, read-only: the `kEngine<Suffix> = "name"` constants of
    KernelExprEmitter.h and the `{kEngine<Suffix>, LaneKind::KIND}` entries of expectedEngineLaneKind
    in LaneKind.cpp, joined on the suffix. An engine constant with no table entry is UNDECLARED.
    When either file is missing or unreadable, or either pattern matches nothing, the result is
    (None, one-line reason); this never raises.
    """
    repo = Path(repo)
    texts = {}
    for relative in (ENGINE_CONSTANTS_FILE, LANE_KINDS_FILE):
        try:
            texts[relative] = (repo / relative).read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            return None, f"cannot read {relative.as_posix()}: {exc.__class__.__name__}"
    engines = {suffix: name for suffix, name in ENGINE_CONSTANT_RE.findall(texts[ENGINE_CONSTANTS_FILE])}
    if not engines:
        return None, f"no kEngine<Name> = \"...\" constant found in {ENGINE_CONSTANTS_FILE.as_posix()}"
    kinds = dict(LANE_KIND_ENTRY_RE.findall(texts[LANE_KINDS_FILE]))
    if not kinds:
        return None, f"no {{kEngine<Name>, LaneKind::<KIND>}} entry found in {LANE_KINDS_FILE.as_posix()}"
    return {name: kinds.get(suffix, UNDECLARED) for suffix, name in engines.items()}, None


def _source_lane_result(lanes):
    """Normalise render()'s `lanes` argument to (mapping, reason)."""
    if lanes is None:
        return None, "no source-lane mapping was supplied"
    if isinstance(lanes, tuple):
        return lanes
    return lanes, None


# ---- declared coverage join (ADR-0151 section 7): computed live by coverage_join's own functions ----

JOIN_TITLE = "## Declared coverage (join)"
JOIN_NOT_SUPPLIED = [JOIN_TITLE, "", "UNAVAILABLE: no join section was supplied to render()."]
# The artifact name of a census -> the native-artifact chip of its row-facts file. The chips themselves are
# coverage_join.CHIPS; a backend that maps to none of them is listed as such, never dropped.
BACKEND_CHIPS = (("nd4j-native", "cpu"), ("nd4j-cuda", "cuda"), ("nd4j-vulkan", "vulkan"), ("nd4j-tpu", "tpu"),
                 ("nd4j-hexagon", "hexagon"), ("nd4j-levelzero", "levelzero"))


def _join():
    # coverage_join imports coverage_source and is large: resolved only when a join section is computed.
    import coverage_join
    return coverage_join


def backend_chip(backend):
    for prefix, chip in BACKEND_CHIPS:
        if backend == prefix or backend.startswith(prefix + "-"):
            return chip
    return None


def live_delegation():
    """The delegation half, from source. coverage_delegation.read_inventory().result() is the structure
    `coverage_delegation.py read` writes as JSON and coverage_join.load_delegation reads back; it goes through
    the same JSON round trip and the same check_delegation here, so run_join sees exactly what `join
    --delegation` would. Reads the repository this tool lives in (coverage_delegation.ROOT)."""
    import coverage_delegation
    result = coverage_delegation.read_inventory().result()
    return _join().check_delegation(json.loads(json.dumps(result)))


def _delegation_line(delegation_reader):
    """(delegation structure | None, the one line that states where the delegation half came from)."""
    if delegation_reader is None:
        return None, "Delegation half not wired: no delegation reader was supplied; every backend column is absent."
    delegation = delegation_reader()
    backends = delegation["backends"]
    mappings = sum(len(b["mappings"]) for b in backends.values())
    return delegation, (f"Delegation half: read from source by `coverage_delegation.py` ({len(backends)} backends, "
                        f"{mappings} mappings, {len(delegation.get('unresolved', []))} unresolved).")


def _prepared_delegation(join, repo, delegation_reader, with_profiles):
    """(delegation structure | None, the line that states where the delegation half came from): the delegation half read by
    `delegation_reader` and passed through coverage_join.prepare_delegation the way `coverage_join.py join --delegation` does
    (coverage_join._context) -- with the central describers of `repo` (each mapping's attributeResolution: the attribute names
    its region's describer states against the ones the mapping constrains or projects) and, when `with_profiles`, the declared
    device profiles of `repo` (the capability reading of a mapping per profile of its engine).  A delegation that was not
    prepared is read on its types alone and states no NEVER_RESOLVES / UNDECIDABLE inventory at all."""
    delegation, line = _delegation_line(delegation_reader)
    if delegation is not None:
        delegation = join.prepare_delegation(
            delegation, join.read_region_describers(join.load_describer_sources(repo)),
            join.read_declared_profiles(repo) if with_profiles else None)
    return delegation, line


def _census_chip_line(census_backends, facts_chips):
    """The stated list of censuses whose chip has no facts file (and of censuses mapping to no chip)."""
    chips = collections.defaultdict(list)
    unmapped = []
    for backend in sorted(census_backends):
        chip = backend_chip(backend)
        if chip is None:
            unmapped.append(backend)
        elif chip not in facts_chips:
            chips[chip].append(backend)
    lines = []
    if chips:
        lines.append("Chips with a census and no facts file: " + ", ".join(
            f"`{chip}` ({', '.join(backends)})" for chip, backends in sorted(chips.items())) + ".")
    else:
        lines.append("Chips with a census and no facts file: none.")
    if unmapped:
        lines.append("Censuses whose artifact maps to no native-artifact chip: " + ", ".join(unmapped) + ".")
    return lines


def join_section(census_backends, repo=REPO, lanes_payload=None, delegation_reader=live_delegation):
    """The lines of the "Declared coverage (join)" section.

    The facts files are discovered the way coverage_join's own CLI does (facts_specs with no --row-facts). No file
    is a stated fact: the section names the searched pattern and says the join has no rows yet. Otherwise every
    chip with a facts file is joined with coverage_join.run_join and rendered by coverage_join.render_matrix.
    `lanes_payload` is load_lane_data's optional lane payload (None: read from source); `delegation_reader` returns
    the coverage-delegation/1 structure (None: the delegation half is stated as not wired).  The structure is passed
    through coverage_join.prepare_delegation with the central describers and the declared device profiles of `repo`
    before the join, as `coverage_join.py join --delegation` does (coverage_join._context), so the section states the
    delegation mappings' NEVER_RESOLVES / UNDECIDABLE inventory once, after the chip sections.  That inventory is read
    from source, not from a chip, so it is stated when no facts file exists too (the describers only: no row is joined,
    no device profile is read), after the census chip line.  A malformed facts file raises ValueError: it is an
    error, not an absence."""
    join = _join()
    repo = str(repo)
    pattern = Path(join.ROW_FACTS_GLOB).as_posix()
    lines = [JOIN_TITLE, ""]
    if not glob.glob(os.path.join(repo, join.ROW_FACTS_GLOB)):
        lines += [f"Searched `{pattern}` (one row-facts file per native artifact chip): no file matches, so the join "
                  "has no rows yet. That is a stated fact, not an error; the census sections below are the only "
                  "coverage evidence until the first facts file is rendered.", ""]
        lines += _census_chip_line(census_backends, ())
        # The delegation mappings are read from source, not from a chip: what never resolves its region needs no facts file.
        # No row is joined here, so the declared device profiles (a per-row capability reading) are not read.
        try:
            delegation, _line = _prepared_delegation(join, repo, delegation_reader, with_profiles=False)
        except join.JoinError as exc:
            raise ValueError(f"declared coverage join: {exc}")
        resolution = join.render_delegation_resolution(delegation)
        while resolution and not resolution[-1]:
            resolution.pop()
        if resolution:
            lines += [""] + resolution
        return lines
    try:
        specs = join.facts_specs(argparse.Namespace(row_facts=None), repo)
        try:
            facts = join.load_facts(specs, join.LiveExprNames(repo))
        except join.RowFactsFileError as exc:
            exc.report(sys.stderr)
            raise ValueError("malformed row-facts file (the lines are on stderr): " + ", ".join(
                os.path.relpath(path, repo) for path, _chip, _discovered in specs))
        data, errors, universe = join.load_lane_data(repo, lanes_payload)
        engine_map = join.read_engine_map(repo)
        delegation, delegation_line = _prepared_delegation(join, repo, delegation_reader, with_profiles=True)
        results = {}
        for chip in sorted(facts):
            rf, path = facts[chip]
            models, errs = join.models_for_chip(data, errors, chip)
            # v15 R2: the status of coverage_source's mapped calls is part of the chip section ("Mapped calls source: ..."),
            # so it is handed over with the lane facts status; without it the production matrix stated "None".
            results[chip] = join.run_join(rf, models, errs, delegation, None, engine_map,
                                          os.path.relpath(path, repo), universe.get("laneFactsSource"),
                                          universe.get("mappedCallsSource"))
    except join.JoinError as exc:
        raise ValueError(f"declared coverage join: {exc}")
    lines += [f"Row-facts files read (pattern `{pattern}`): " + ", ".join(
        f"`{os.path.relpath(path, repo)}` (chip {chip})" for chip, (_rf, path) in sorted(facts.items())) + ".", "",
        delegation_line, ""]
    lines += _census_chip_line(census_backends, set(facts))
    lines.append("")
    lines += join.render_matrix(results).rstrip("\n").split("\n")
    return lines


def live_join_section(entries):
    """The join section of write()/check(): computed from the repository, for the censuses in `entries`."""
    return join_section(sorted(latest_catalogs(entries)))


# ---- op coverage by backend: one row per backend, counted in ops ----

OP_SUMMARY_TITLE = "## Op coverage by backend"
EAGER_KIND = "EAGER DELEGATION"
NOT_RECORDED = "not recorded"
NO_CENSUS = "no census"
# Row order of the summary: kernel-expression lanes, graph delegation lanes, eager vendors, undeclared kinds.
_KIND_ORDER = {"LOWERING": 0, "DELEGATION": 1, EAGER_KIND: 2}


def _native_pairs(a):
    """[(op identity, KernelSpec row or None, dtype)] of one census: every dtype every registered op admits
    natively (its NATIVE record's dtype list). The unit every count of the op summary is made of."""
    pairs = []
    for record in a["native"]:
        row = None if record[6] in ct.MISSING else record[6]
        dtypes = [] if record[5] in ct.MISSING else [d for d in record[5].split(",") if d]
        pairs.extend((record[0], row, dtype) for dtype in dtypes)
    return pairs


def _possible_cells(a, lane, kind):
    """(possible (row, dtype) cells or None = every native pair, recorded) of one lane in one census: a
    vendor-graph DELEGATION lane can cover only the cells it maps (CELL_MAPPING); any other lane kind can lower
    every pair."""
    if kind != "DELEGATION":
        return None, True
    mapped = a["mapped"].get(lane)
    return mapped, mapped is not None


def op_summary_section(analyses, lanes=None):
    """The "Op coverage by backend" section: per backend, the (op, dtype) pairs it covers, the pairs it could
    cover and the pairs the artifact registers. The unit is one dtype the native op admits (its NATIVE record),
    never a KernelSpec row and never a dtype the native op does not admit.

    covered: the pairs whose (row, dtype) cell the lane compiles (CENTRAL_TYPED_ADMISSION), or an eager vendor
    admits (DELEGATION_EAGER_DTYPE). A cell handed back to native code (SUPPLY, NATIVE_DEFERRED) is not covered,
    nor is a natively admitted dtype the census did not sweep.
    possible: a LOWERING lane can lower every pair; a DELEGATION lane only the cells it maps (NOT_RECORDED,
    never a guess, for a census without CELL_MAPPING records); an eager vendor the pairs of the rows it maps."""
    newest = max((_when(a["entry"]) for a in analyses.values()), default=0)
    short = _short_names(sorted(analyses))
    pairs = {backend: _native_pairs(a) for backend, a in analyses.items()}

    def census_cell(backend):
        entry = analyses[backend]["entry"]
        stale = " STALE" if newest - _when(entry) > STALE_SECONDS else ""
        return f"{short[backend]} {entry['timestamp'][:10]}{stale}"

    def count(backend, cells):
        return sum(1 for _op, row, dtype in pairs[backend] if row is not None and (row, dtype) in cells)

    def count_rows(backend, rows):
        return sum(1 for _op, row, _dtype in pairs[backend] if row is not None and row in rows)

    # (name, kind, artifact, covered count fn, possible count fn or None = every pair, possible recorded)
    entries = []
    for backend, a in sorted(analyses.items()):
        for lane in sorted(a["states"]):
            if lane in a["checkable"]:
                continue
            kind = a["kinds"].get(lane, UNDECLARED)
            possible, recorded = _possible_cells(a, lane, kind)
            covered = a["admitted_cells"].get(lane, set())
            entries.append((lane, kind, backend, count(backend, covered),
                            None if possible is None else count(backend, possible), recorded))
        for vendor in sorted(a["eager"]):
            entries.append((vendor[0], EAGER_KIND, backend,
                            count(backend, a["eager_admitted_cells"].get(vendor, set())),
                            count_rows(backend, a["eager"][vendor]), True))
    # A checkable (SDK-free table projection) lane is the same in every artifact: one row, from the newest census.
    for engine in sorted({e for a in analyses.values() for e in a["checkable"]}):
        backend = max((b for b, a in analyses.items() if engine in a["checkable"]),
                      key=lambda b: (_when(analyses[b]["entry"]), b))
        a = analyses[backend]
        kind = a["checkable"][engine]
        possible, recorded = _possible_cells(a, engine, kind)
        entries.append((f"{engine} (table projection)", kind, backend,
                        count(backend, a["admitted_cells"].get(engine, set())),
                        None if possible is None else count(backend, possible), recorded))

    carriers = collections.Counter(name for name, *_rest in entries)
    body = []
    for name, kind, backend, covered, possible, recorded in entries:
        total = len(pairs[backend])
        label = f"{name} ({short[backend]})" if carriers[name] > 1 else name
        possible_cell = (possible if possible is not None else total) if recorded else NOT_RECORDED
        body.append((_KIND_ORDER.get(kind, 3), label, kind, covered, possible_cell, total, census_cell(backend)))
    engines, _reason = _source_lane_result(lanes)
    in_census = {lane for a in analyses.values() for lane in set(a["states"]) | set(a["checkable"])}
    for engine, kind in sorted((engines or {}).items()):
        if engine not in in_census:
            body.append((_KIND_ORDER.get(kind, 3), engine, kind, "-", "-", "-", NO_CENSUS))
    body.sort(key=lambda r: (r[0], r[1]))

    with_row = {backend: sum(1 for _op, row, _dtype in ps if row is not None) for backend, ps in pairs.items()}
    lines = [OP_SUMMARY_TITLE, "",
             "One row per backend. Every count is of (op, dtype) pairs: each dtype each registered op (declarable",
             "and legacy) admits natively, from its COVERAGE_NATIVE record; never KernelSpec rows. Read from the",
             "latest census of each artifact; a lane in several artifacts gets one row per artifact, and a table",
             "projection one row from the newest census that carries it.", "",
             "- covered: the pairs whose (row, dtype) cell the lane compiles (CENTRAL_TYPED_ADMISSION), or an eager",
             "  vendor admits. A cell the backend hands back to native code (SUPPLY, NATIVE_DEFERRED) is not covered,",
             "  and neither is a natively admitted dtype the census did not sweep.",
             "- possible: LOWERING (kernel expression): every pair. DELEGATION (vendor graph): the cells the vendor",
             "  maps (COVERAGE_CELL_MAPPING MAPPED): admission reaches a vendor program for the cell, whether it then",
             "  admits or declines for a device, library, dtype or profitability limit; a cell with no vendor program,",
             "  a program template only, or one handed back to native code is not mapped. EAGER DELEGATION: the pairs",
             f"  of the rows the vendor maps. `{NOT_RECORDED}`: the census predates COVERAGE_CELL_MAPPING.",
             "- total native: the pairs the artifact registers. Only pairs of an op with a KernelSpec row can be",
             "  covered by any lane: " +
             (", ".join(f"{with_row[b]} of {len(pairs[b])} in {short[b]}" for b in sorted(pairs)) or "none") + ".",
             ""]
    lines += ct.table(["backend", "kind", "op-dtypes covered", "op-dtypes possible", "total native op-dtypes",
                       "census"], [row[1:] for row in body])
    return lines


# ---- lowering lanes: every cell a kernel-expression lane did not admit, by cause and reason ----

LOWERING_REASONS_PREFIX = "## Lowering lanes: "
LOWERING_REASONS_SUFFIX = " cells by reason"
BY_CAUSE_TITLE = "### By cause"
BY_REASON_TITLE = "### By reason within each cause"
SUPPLY_NO_DETAIL = "not recorded: the census writes no detail for a SUPPLY cell"
NO_DETAIL = "none recorded"
UNSPECIFIED_CAUSE = "UNSPECIFIED"
REASON_SAMPLE = 3
PROVISIONAL_SUFFIX = " (provisional)"
CHECKPOINT_NOT_RECORDED = "not recorded"


def _typed_field(record, index, key):
    """The value of the `key=<value>` field `index` of one COVERAGE_CELL_REASON record; any other spelling raises."""
    name, separator, value = record[index].partition("=")
    if not separator or name != key:
        raise ValueError(f"malformed COVERAGE_CELL_REASON {' '.join(record[:3])}: field {index} is {record[index]!r}, "
                         f"not {key}=<value>")
    return value


def cell_reasons(entry):
    """{(lane, row, dtype): (checkpoint, family, reason)} from one census's COVERAGE_CELL_REASON records (KernelLaneCoverage
    appendCellReasonLine): the typed admission checkpoint that decided the cell, the program family that declined it
    ("" when the record names none) and the cell's whole reason. Empty for a census recorded before the record existed."""
    reasons = {}
    for record in ct.records(entry, "CELL_REASON"):
        _typed_field(record, 4, "routeCause")
        family = _typed_field(record, 5, "family")
        reasons[tuple(record[:3])] = (_typed_field(record, 3, "checkpoint"), "" if family in ct.MISSING else family,
                                      record[6])
    return reasons


def _sample(cells):
    ordered = sorted(cells)
    text = ", ".join(f"{row} {dtype}" for row, dtype in ordered[:REASON_SAMPLE])
    return text + (f", ... {len(ordered) - REASON_SAMPLE} more" if len(ordered) > REASON_SAMPLE else "")


def lowering_reasons_section(analyses, lanes=None):
    """The "Lowering lanes: N cells by reason" section: every (row, dtype) cell a LOWERING (kernel expression) lane of
    the latest census of each artifact did not admit -- every verdict outside ct.ADMIT, SUPPLY included -- grouped by
    its cause token (ct.cause_group), its admission checkpoint and then its recorded reason, with counts of cells and
    rows. The checkpoint is the census's typed COVERAGE_CELL_REASON record (cell_reasons); a census recorded before that
    record existed states ct.provisional_checkpoint (the verdict and the cause family, never the reason text) marked
    PROVISIONAL_SUFFIX, per cell, so a stale census beside a typed one is still told apart.

    The lane kind is the census's own COVERAGE_LANE_KIND record, else the source table's. A census lane with no
    kEngine constant in source is a retired lane: it is listed with its cell count and counted as no live lane's. A
    lane whose kind neither the census nor the source states is listed, never dropped. A DELEGATION lane is not
    here: what it could cover is the cells its vendor maps (COVERAGE_CELL_MAPPING), read by the op summary."""
    engines, engines_reason = _source_lane_result(lanes)
    groups = collections.defaultdict(set)  # (artifact, lane, cause, verdict, checkpoint, reason) -> {(row, dtype)}
    retired = collections.defaultdict(list)  # lane -> [(artifact, census date, cells)]
    no_kind = {}  # (artifact, lane) -> cells the lane did not admit
    for backend, a in sorted(analyses.items()):
        typed = cell_reasons(a["entry"])
        per_lane = collections.defaultdict(list)
        for lane, row, dtype, verdict, cause, detail in ct.records(a["entry"], "CELL"):
            if lane not in a["checkable"]:
                per_lane[lane].append((row, dtype, verdict, cause, detail))
        for lane, cells in sorted(per_lane.items()):
            if engines is not None and lane not in engines:
                retired[lane].append((backend, a["entry"]["timestamp"][:10], len(cells)))
                continue
            declined = [cell for cell in cells if cell[2] not in ct.ADMIT]
            kind = a["kinds"].get(lane) or (engines or {}).get(lane)
            if kind in (None, UNDECLARED):
                if declined:
                    no_kind[(backend, lane)] = len(declined)
                continue
            if kind != "LOWERING":
                continue
            for row, dtype, verdict, cause, detail in declined:
                cause = UNSPECIFIED_CAUSE if cause in ct.MISSING else ct.cause_group(row, cause)
                reason = ""
                if not typed:
                    checkpoint = ct.provisional_checkpoint(verdict, cause) + PROVISIONAL_SUFFIX
                elif (lane, row, dtype) not in typed:
                    checkpoint = CHECKPOINT_NOT_RECORDED
                else:
                    checkpoint, family, reason = typed[(lane, row, dtype)]
                    if family:
                        checkpoint += f" ({family})"
                if detail in ct.MISSING:
                    detail = (reason if reason not in ct.MISSING
                              else SUPPLY_NO_DETAIL if verdict == "SUPPLY" else NO_DETAIL)
                groups[(backend, lane, cause, verdict, checkpoint, detail)].add((row, dtype))

    by_cause = collections.defaultdict(set)
    for (backend, lane, cause, verdict, checkpoint, _detail), cells in groups.items():
        by_cause[(backend, lane, cause, verdict, checkpoint)] |= cells
    total = sum(len(cells) for cells in by_cause.values())
    lines = [f"{LOWERING_REASONS_PREFIX}{total}{LOWERING_REASONS_SUFFIX}", "",
             "Every (row, dtype) cell a LOWERING (kernel expression) lane did not admit, from the latest census of each",
             "artifact: every verdict except CENTRAL_TYPED_ADMISSION, SUPPLY included. Every count here is of cells,",
             "not rows.", "",
             "- cause: the census cause token. A suffix that is the cell's own row name reads `<row>`, so one cause is",
             "  one group across rows. A SUPPLY cell (the lane runs the row's native op as a native region) is its own",
             "  group under its NATIVE_SLOT cause.",
             "- checkpoint: the admission checkpoint that decided the cell, from the census's typed COVERAGE_CELL_REASON",
             "  record, with the program family that declined the call in parentheses; `not recorded` for a cell such a",
             "  census gives no record. A census recorded before that record existed reads `<checkpoint> (provisional)`:",
             "  read from the verdict and the cause family alone, never from the reason text, and a family that several",
             "  admission checkpoints can produce names each of them.",
             "- reason: the census detail, verbatim; a SUPPLY cell's from its COVERAGE_CELL_REASON record, else",
             f"  `{SUPPLY_NO_DETAIL}`.",
             "- DELEGATION (vendor graph) lanes are not in this section: what they could cover is the cells their",
             "  vendor maps (COVERAGE_CELL_MAPPING MAPPED), counted under \"Op coverage by backend\".", "",
             BY_CAUSE_TITLE, ""]
    body = sorted(((backend, lane, cause, verdict, checkpoint, len(cells), len({row for row, _dtype in cells}))
                   for (backend, lane, cause, verdict, checkpoint), cells in by_cause.items()),
                  key=lambda r: (r[0], r[1], -r[5], r[2], r[3], r[4]))
    lines += (ct.table(["artifact", "lane", "cause", "verdict", "checkpoint", "cells", "rows"], body)
              if body else ["none"])
    lines += ["", BY_REASON_TITLE, ""]
    body = sorted(((backend, lane, cause, verdict, checkpoint, detail, len(cells), len({row for row, _dtype in cells}),
                    _sample(cells))
                   for (backend, lane, cause, verdict, checkpoint, detail), cells in groups.items()),
                  key=lambda r: (r[0], r[1], r[2], r[3], r[4], -r[6], r[5]))
    lines += (ct.table(["artifact", "lane", "cause", "verdict", "checkpoint", "reason", "cells", "rows", "first cells"],
                       body) if body else ["none"])

    lines += ["", "### Lanes outside this section", ""]
    if engines is None:
        lines.append(f"- Retired lanes: UNAVAILABLE ({engines_reason}); no census lane is read as retired.")
    elif retired:
        lines.append("- Retired lanes (a census lane with no `kEngine` constant in source; its cells are in no table above):")
        lines += [f"  - `{lane}`: " + "; ".join(f"{backend} census {date}, cells: {cells}"
                                               for backend, date, cells in sorted(seen))
                  for lane, seen in sorted(retired.items())]
    else:
        lines.append("- Retired lanes: none.")
    if no_kind:
        lines.append("- Lanes with cells they did not admit and no lane kind in the census or in source:")
        lines += [f"  - `{lane}` ({backend}): non-admitted cells: {cells}"
                  for (backend, lane), cells in sorted(no_kind.items())]
    else:
        lines.append("- Lanes with no lane kind: none.")
    return lines


SPEC_COVERAGE_TITLE = "## Headline KernelSpec row coverage"


def source_exemptions(path=COVERAGE_EXEMPTIONS_CPP):
    """Declared non-product/opaque native identity exemptions from CoverageExemptions.cpp."""
    p = Path(path)
    if not p.is_file():
        return set()
    return {f"declarable/{m.group(1)}" for m in EXEMPTION_RE.finditer(p.read_text(encoding="utf-8"))}


def spec_coverage_section(analyses, exemptions=None):
    """Top-level KernelSpec row coverage vs total native identities per artifact (excluding CoverageExemptions.cpp)."""
    exempt = set() if exemptions is None else set(exemptions)
    body = []
    for backend, a in sorted(analyses.items()):
        total = len(a["native"])
        exempt_seen = 0
        with_row = 0
        no_row = 0
        for record in a["native"]:
            key = record[0]
            has_row = record[6] not in ct.MISSING
            if key in exempt:
                exempt_seen += 1
            elif has_row:
                with_row += 1
            else:
                no_row += 1
        target = total - exempt_seen
        pct = f"{(100.0 * with_row / target):.1f}%" if target else "100.0%"
        body.append((backend, total, exempt_seen, target, with_row, pct, no_row))
    lines = [SPEC_COVERAGE_TITLE, "",
             "Native op identities registered by each artifact (`COVERAGE_NATIVE`) that carry a KernelSpec row, "
             "excluding declared exemptions in `libnd4j/include/graph/dispatch/impl/CoverageExemptions.cpp`.", ""]
    lines += ct.table(["artifact", "native identities", "exempt", "target (non-exempt)",
                       "with KernelSpec row", "spec coverage", "non-exempt NO_ROW"], body) if body else ["none"]
    return lines


def render(entries, lanes=None, join=None, exemptions=None):
    """`lanes` is the source-lane mapping {engine: kind} (or source_lanes()'s (mapping, reason));
    `join` is the lines of the "Declared coverage (join)" section (join_section()); write()/check() pass the
    real ones, tests inject them."""
    catalogs = latest_catalogs(entries)
    source = latest_source(entries)
    analyses = {backend: analyse(entry) for backend, entry in catalogs.items()}
    short = _short_names(sorted(analyses))
    lines = list(HEADER)
    lines += [""] + spec_coverage_section(analyses, exemptions)
    lines += [""] + op_summary_section(analyses, lanes)
    lines += [""] + list(JOIN_NOT_SUPPLIED if join is None else join)

    # Census provenance
    lines += ["", "## Census provenance", ""]
    if not analyses:
        lines.append("No catalog census is recorded in the ledger.")
    newest = max((_when(a["entry"]) for a in analyses.values()), default=0)
    for backend, a in sorted(analyses.items()):
        entry = a["entry"]
        distinct = len({row for rows in a["states"].values() for row in rows})
        age = newest - _when(entry)
        stale = f" STALE ({age / 86400:.1f} days older than the newest census)" if age > STALE_SECONDS else ""
        lines.append(f"- `{backend}`: census {entry['timestamp']} tag `{entry.get('tag')}` "
                     f"git {_git_cell(entry)} rows={distinct} row states from "
                     f"{'ROW records' if a['from_rows'] else 'cells (derived; no ROW records)'}{stale}")

    # Coverage by backend
    lines += ["", "## Coverage by backend", ""]
    body = []
    for backend, a in sorted(analyses.items()):
        for lane, rows in sorted(a["states"].items()):
            counts = collections.Counter(rows.values())
            kind = (f"{a['checkable'][lane]} (SDK-free table projection)" if lane in a["checkable"]
                    else a["kinds"].get(lane, "UNKNOWN"))
            body.append((backend, lane, kind, len(rows),
                         *[counts.get(state, 0) for state in STATES]))
    lines += ct.table(["artifact", "lane", "kind", "rows", *STATES], body)

    # Lowering lanes: N cells by reason
    lines += [""] + lowering_reasons_section(analyses, lanes)

    # Lanes declared in source with no census
    lines += ["", "## Lanes declared in source with no census", ""]
    engines, reason = _source_lane_result(lanes)
    if engines is None:
        lines.append(f"UNAVAILABLE: {reason}")
    else:
        in_census = collections.defaultdict(dict)  # engine -> {artifact: age in seconds behind the newest census}
        for backend, a in analyses.items():
            for lane in set(a["states"]) | set(a["kinds"]) | set(a["checkable"]):
                in_census[lane][backend] = newest - _when(a["entry"])
        missing = []
        for engine, kind in sorted(engines.items()):
            seen = in_census.get(engine)
            if not seen:
                missing.append(f"- {engine} ({kind}): no recorded census contains this lane")
            elif all(age > STALE_SECONDS for age in seen.values()):
                where = "; ".join(f"{backend}, {age / 86400:.1f} days" for backend, age in sorted(seen.items()))
                missing.append(f"- {engine} ({kind}): only in a stale census ({where})")
        lines += missing or ["none"]

    # Eager vendor delegation
    lines += ["", "## Eager vendor delegation", ""]
    vendor_cols = []
    body = []
    for backend, a in sorted(analyses.items()):
        for vendor in sorted(a["eager"]):
            mapped = a["eager"][vendor]
            admits = mapped & a["admitted"].get(vendor, set())
            declines = (mapped & a["declined"].get(vendor, set())) - admits
            vendor_cols.append((backend, vendor))
            body.append((backend, vendor[0], vendor[1], len(mapped), len(admits), len(declines),
                         len(mapped) - len(admits) - len(declines)))
    lines += ct.table(["artifact", "vendor", "engine id", "rows mapped", "rows with an admitted dtype",
                       "rows mapped, every dtype declines", "rows mapped, no dtype record"], body)
    lines.append("")
    built = {vendor[0].lower() for a in analyses.values() for vendor in a["eager"]}
    if source is None:
        lines.append("No delegation-src census is recorded; NOT_BUILT platforms cannot be determined.")
    else:
        lines.append(f"Source census `{source.get('tag')}` {source['timestamp']}: platform directories that declare "
                     f"providers or mapping expressions but have no DELEGATION_EAGER record in the latest catalog of "
                     f"any artifact:")
        not_built = []
        for directory, data in sorted(source.get("platforms", {}).items()):
            providers, mappings = data.get("providers", []), data.get("mappings", [])
            if directory.startswith("graph/") or not (providers or mappings):
                continue
            devices = {p["args"][0].strip('"').lower() for p in providers
                       if p.get("call") == "registerDelegationBackendProvider" and p.get("args")}
            # The provider names the vendor ("cuSOLVER"); the catalog's eager device may extend that
            # name ("cusolver_delegation_eager"), so a recorded device matches by name prefix.
            if not any(device.startswith(name) for name in devices | {directory.lower()} for device in built):
                not_built.append(f"- NOT_BUILT `{directory}`: providers={len(providers)} "
                                 f"mapping expressions={len(mappings)}")
        lines += not_built or ["- none"]

    # Ops without a KernelSpec row
    exempt_set = set() if exemptions is None else set(exemptions)
    identities = {}
    for backend, a in sorted(analyses.items()):
        for record in a["native"]:
            item = identities.setdefault(record[0], {"kind": record[1], "rows": {}})
            if record[6] not in ct.MISSING:
                item["rows"][backend] = record[6]
    no_row = {name: item for name, item in identities.items() if not item["rows"]}
    exempt_no_row = sorted(n for n in no_row if n in exempt_set)
    non_exempt_no_row = {n: item for n, item in no_row.items() if n not in exempt_set}
    lines += ["", "## Ops without a KernelSpec row", ""]
    if exempt_no_row:
        lines.append(f"- EXEMPT ({len(exempt_no_row)}): {', '.join(exempt_no_row)}")
    for kind in ("DECLARABLE", "LEGACY", "LOGIC"):
        names = sorted(n for n, item in non_exempt_no_row.items() if item["kind"] == kind)
        lines.append(f"- {kind} ({len(names)}): {', '.join(names) or 'none'}")
    other = sorted(n for n, item in non_exempt_no_row.items() if item["kind"] not in ("DECLARABLE", "LEGACY", "LOGIC"))
    if other:
        lines.append(f"- other kind ({len(other)}): {', '.join(other)}")

    # Matrix
    lane_cols = [(b, lane) for b, a in sorted(analyses.items())
                 for lane in sorted(a["states"]) if lane not in a["checkable"]]
    # Every artifact carries the same SDK-free projection: one column per checkable lane, taken
    # from the newest census that carries it (ties broken by artifact name).
    projection_cols = []
    for engine in sorted({e for a in analyses.values() for e in a["checkable"]}):
        carriers = [b for b, a in analyses.items() if engine in a["checkable"]]
        projection_cols.append((engine, max(carriers, key=lambda b: (_when(analyses[b]["entry"]), b))))
    headers = ["identity", "kind", "row", "category"]
    headers += [f"{short[b]}:{lane}" for b, lane in lane_cols]
    headers += [f"projection:{engine}" for engine, _source in projection_cols]
    headers += [f"eager {short[b]}:{vendor} (engine {engine_id})" for b, (vendor, engine_id) in vendor_cols]
    body = []
    for name in sorted(identities):
        item = identities[name]
        row_name = next((item["rows"][b] for b in sorted(item["rows"])), NO_ROW)
        category = next((analyses[b]["categories"].get(item["rows"][b], "") for b in sorted(item["rows"])
                         if analyses[b]["categories"].get(item["rows"][b], "")), "")
        cells = []
        for backend, lane in lane_cols:
            row = item["rows"].get(backend)
            cells.append(STATE_LETTER.get(analyses[backend]["states"][lane].get(row), "") if row else "")
        for engine, backend in projection_cols:
            row = item["rows"].get(backend)
            cells.append(STATE_LETTER.get(analyses[backend]["states"].get(engine, {}).get(row), "") if row else "")
        for backend, vendor in vendor_cols:
            row = item["rows"].get(backend)
            a = analyses[backend]
            if not row or row not in a["eager"][vendor]:
                cells.append("")
            else:
                cells.append(EAGER_ADMITTED if row in a["admitted"].get(vendor, set()) else EAGER_DECLINED)
        body.append((name, item["kind"], row_name, category, *cells))
    lines += ["", "## Matrix", ""]
    lines += ct.table(headers, body)

    # Discrepancies
    lines += ["", "## Discrepancies", ""]
    found = [(backend, *d) for backend, a in sorted(analyses.items()) for d in a["discrepancies"]]
    # The projection is the same in every artifact: any row whose state differs between two
    # censuses that carry it (a row missing from one reads ABSENT) is a discrepancy.
    disagreements = []
    for engine in sorted({e for a in analyses.values() for e in a["checkable"]}):
        carriers = sorted(b for b, a in analyses.items() if engine in a["checkable"])
        if len(carriers) < 2:
            continue
        per_artifact = {b: analyses[b]["states"].get(engine, {}) for b in carriers}
        for row in sorted({row for rows in per_artifact.values() for row in rows}):
            seen = {b: per_artifact[b].get(row, "ABSENT") for b in carriers}
            if len(set(seen.values())) > 1:
                disagreements.append(f"- projection {engine} row {row}: "
                                     + " ".join(f"{b}={state}" for b, state in seen.items()))
    failures = [f"- {backend} {engine}: checkable-lane walk failed: {text}"
                for backend, a in sorted(analyses.items()) for engine, text in a["checkable_errors"]]
    if not (found or disagreements or failures):
        lines.append("none")
    for backend, lane, row, row_state, cell_state in found:
        lines.append(f"- `{backend}` lane `{lane}` row `{row}`: ROW record {row_state}, cells derive {cell_state}")
    lines += disagreements + failures
    return "\n".join(lines) + "\n"


# ---- write / check ----

def default_out_path(ledger_dir):
    if Path(ledger_dir).resolve() == PRODUCTION_LEDGER_DIR.resolve():
        return PRODUCTION_OUT
    return Path(ledger_dir) / SCRATCH_OUT_NAME


def render_ledger(ledger_dir):
    entries = read_relevant_entries(Path(ledger_dir) / "ledger.jsonl")
    return render(entries, source_lanes(), live_join_section(entries), source_exemptions())


def write(ledger_dir, out_path=None):
    """Regenerate the matrix."""
    out_path = Path(out_path) if out_path else default_out_path(ledger_dir)
    text = render_ledger(ledger_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file() and out_path.read_text(encoding="utf-8") == text:
        return out_path
    handle, temp = tempfile.mkstemp(dir=str(out_path.parent), prefix=".coverage-matrix-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(temp, 0o644)
        os.replace(temp, out_path)
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise
    return out_path


def check(ledger_dir, file_path=None, out=None):
    out = out or sys.stdout
    file_path = Path(file_path) if file_path else default_out_path(ledger_dir)
    expected = render_ledger(ledger_dir)
    if not file_path.is_file():
        print(f"DIFFERS: {file_path} does not exist; run coverage_matrix.py write", file=out)
        return 1
    actual = file_path.read_text(encoding="utf-8")
    if actual == expected:
        print(f"OK: {file_path} matches the ledger and the declared coverage join", file=out)
        return 0
    diff = list(difflib.unified_diff(actual.splitlines(), expected.splitlines(), fromfile=str(file_path),
                                     tofile="rendered from ledger and join", lineterm="", n=0))
    changed = sum(1 for d in diff if d[:1] in "+-" and d[:3] not in ("+++", "---"))
    print(f"DIFFERS: {file_path} is out of date ({changed} changed lines); run coverage_matrix.py write", file=out)
    for line in diff[:60]:
        print(line, file=out)
    if len(diff) > 60:
        print(f"... {len(diff) - 60} more diff lines", file=out)
    return 1


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    writer = sub.add_parser("write", help="regenerate the matrix file from the ledger")
    writer.add_argument("--ledger-dir", default=str(PRODUCTION_LEDGER_DIR))
    writer.add_argument("--out")
    checker = sub.add_parser("check", help="exit 1 when the file differs from what the ledger renders")
    checker.add_argument("--ledger-dir", default=str(PRODUCTION_LEDGER_DIR))
    checker.add_argument("--file")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "write":
            print(f"WROTE {write(args.ledger_dir, args.out)}")
            return 0
        return check(args.ledger_dir, args.file)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

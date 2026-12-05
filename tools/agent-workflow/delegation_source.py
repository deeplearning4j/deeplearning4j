"""Lexical C++ registration census; declarations are distinct from runtime admission.

Function-like macros are parsed with balanced argument lists, including wrappers.
Semantic mapping providers enumerate rows at runtime: their exact expressions and
catalog row candidates are retained rather than guessing op names from API strings.

A census either examined a KernelSpec catalog or it did not. When no catalog entry
exists for the backend (catalog is None, or a legacy entry without a tag), per-helper
row membership and catalog cross-reference counts are UNKNOWN: rendered as an em dash,
never as "NO_ROW" and never as a zero. NO_ROW is reserved for a provided catalog that
was searched and has no row for the op.
"""
import collections
import json
import re
from pathlib import Path

import coverage_tables as ct

TOKEN = re.compile(r'(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"|'
                   r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|##|::|\S', re.S)
IMPL = re.compile(r"PLATFORM(?:_[A-Z_]+)?_IMPL(?:_F)?$")
CHECK = re.compile(r"PLATFORM(?:_[A-Z_]+)?_CHECK(?:_F)?$")
SUFFIXES = {".cpp", ".cu", ".h", ".hpp", ".mm", ".cc"}

UNKNOWN = "unknown"  # census-level catalog state: no catalog entry was examined
NO_ROW = "NO_ROW"    # per-op state: a provided catalog was searched, no row found
UNAVAILABLE_COLUMNS = "—"  # table cell for catalog-derived counts when UNKNOWN


# An empty or legacy catalog entry still carries a tag ("adhoc" is the record
# default), so an absent tag means no catalog entry at all: row cross-references
# are UNKNOWN, not zero. This distinguishes CATALOG_UNAVAILABLE from NO_ROW.
def catalog_available(catalog):
    return bool(catalog) and catalog.get("tag") is not None


def entry_catalog_available(entry):
    """Availability for a rendered delegation-src entry (not the catalog itself).

    Fresh entries carry the explicit catalog_state. Legacy entries infer unknown
    from a missing/None catalog_tag; a recorded catalog always has a tag, so this
    never mistakes a provided empty catalog for an unavailable one.
    """
    state = entry.get("catalog_state")
    if state is not None:
        return state != UNKNOWN
    return entry.get("catalog_tag") is not None


def tokens(text):
    return [m.group() for m in TOKEN.finditer(text) if not m.group().startswith(("//", "/*"))]


def arguments(words, start):
    """Return top-level arguments and end offset, preserving nested expressions."""
    if words[start] != "(":
        raise ValueError("argument list must start at a parenthesis")
    stack, result, current = [], [], []
    pairs = {")": "(", "]": "[", "}": "{"}
    for i in range(start + 1, len(words)):
        word = words[i]
        if word == ")" and not stack:
            return result + ([current] if current or result else []), i + 1
        if word == "," and not stack:
            result.append(current)
            current = []
            continue
        if word in {"(", "[", "{"}:
            stack.append(word)
        elif word in pairs:
            if not stack or stack.pop() != pairs[word]:
                raise ValueError("unbalanced C++ registration arguments")
        current.append(word)
    raise ValueError("unterminated C++ registration arguments")


def calls(words):
    for i, word in enumerate(words[:-1]):
        opening = i + 1
        if word.startswith("register") and words[opening] == "<":
            depth = 1
            opening += 1
            while opening < len(words) and depth:
                depth += (words[opening] == "<") - (words[opening] == ">")
                opening += 1
        if opening < len(words) and re.fullmatch(r"[A-Za-z_]\w*", word) and words[opening] == "(":
            args, end = arguments(words, opening)
            yield word, args, i, end


def expression(words):
    return " ".join(words).replace(" :: ", "::")


def cpp_source(text):
    # C++ splices physical lines before tokenizing comments and quoted strings.
    text = text.replace("\\\n", "")
    clean = TOKEN.sub(lambda m: "\n" * m.group().count("\n") if m.group().startswith(("//", "/*")) else m.group(), text)
    definitions, body = {}, []
    for line in clean.splitlines():
        match = re.match(r"\s*#\s*define\s+(\w+)\(([^)]*)\)(.*)", line)
        if match:
            definitions[match[1]] = ([x.strip() for x in match[2].split(",")], tokens(match[3]))
        elif not line.lstrip().startswith("#"):
            body.append(line)
    return tokens("\n".join(body)), definitions


def expanded_registrations(words, definitions, trail=()):
    for name, args, _, _ in calls(words):
        if IMPL.fullmatch(name) or CHECK.fullmatch(name):
            yield name, [expression(a) for a in args]
        elif name in definitions and name not in trail:
            params, body = definitions[name]
            if len(args) != len(params):
                continue
            substitutions = dict(zip(params, args))
            expanded = [v for word in body for v in substitutions.get(word, [word])]
            while "##" in expanded:
                i = expanded.index("##")
                expanded[i - 1:i + 2] = [expanded[i - 1] + expanded[i + 1]]
            yield from expanded_registrations(expanded, definitions, trail + (name,))


def scan_source(repo, catalog=None):
    repo = Path(repo)
    platform = repo / "libnd4j/include/ops/declarable/platform"
    graph = repo / "libnd4j/include/graph"
    paths = sorted(p for base in (platform, graph) for p in base.rglob("*") if p.suffix in SUFFIXES)
    parsed, definitions = {}, {}
    for path in paths:
        body, macros = cpp_source(path.read_text(encoding="utf-8", errors="replace"))
        parsed[path] = body
        definitions.update(macros)
    platforms = {p.name: {"helpers": {}, "providers": [], "mappings": []} for p in platform.iterdir() if p.is_dir()}
    available = catalog_available(catalog)
    rows = ct.row_view(catalog if available else {})
    op_rows = collections.defaultdict(set)
    for name, row in rows.items():
        op_rows[row["op"]].add(name)
        op_rows[name].add(name)
    runtime = ct.records(catalog or {}, "DELEGATION_EAGER")
    for path, body in parsed.items():
        rel = str(path.relative_to(repo))
        in_platform = path.is_relative_to(platform)
        if in_platform and path.parent == platform:
            continue
        directory = path.relative_to(platform).parts[0] if in_platform else "graph/" + str(path.relative_to(graph))
        facts, mappings = [], []
        for name, args in expanded_registrations(body, definitions):
            if len(args) < 2:
                raise ValueError(f"registration {name} in {rel} has fewer than two arguments")
            if in_platform:
                data = platforms[directory]
                key = args[0] + "@" + args[1]
                helper = data["helpers"].setdefault(key, {"op": args[0], "engine": args[1], "macros": [],
                                                        "files": [], "rows": sorted(op_rows[args[0]])})
                helper["macros"] = sorted(set(helper["macros"]) | {name})
                helper["files"] = sorted(set(helper["files"]) | {rel})
        for name, args, start, end in calls(body):
            # Calls, not function declarations/definitions. Definitions have typed parameters.
            values = [expression(a) for a in args]
            if name in {"registerDelegationBackendProvider", "registerDerivedDelegationHelpers",
                        "registerDeferredHelperProvider", "eagerRowsAdmittedOnLane",
                        "registerLaneTables", "registerArtifactExportLane"}:
                if values and (values[0].startswith('"') or "kEngine" in values[0] or
                               "ENGINE_" in values[0]):
                    facts.append({"call": name, "args": values, "file": rel})
            if name == "delegate" or name.endswith(("Mapping", "Mappings")):
                if values and not any(re.search(r"\b(?:const|char|ProgramApiMapping)\b", a) for a in values[:1]):
                    mappings.append({"call": name, "args": values, "file": rel})
        if facts or in_platform:
            data = platforms.setdefault(directory, {"helpers": {}, "providers": [], "mappings": []})
            data["providers"].extend(facts)
            data["mappings"].extend(mappings)
    for directory, data in platforms.items():
        device_names = {p["args"][0].strip('"') for p in data["providers"]
                        if p["call"] == "registerDelegationBackendProvider"}
        # Without a catalog, derived bindings and candidate sets are evidence of nothing:
        # retain the scan (providers/mappings/helpers) but mark cross-references UNKNOWN.
        data["derived_rows"] = [r for r in runtime if r[0] in device_names] if available else []
        # An exact source selector, not a claim every candidate is admitted: the shared
        # registerDerivedDelegationHelpers walker visits the complete central registry.
        data["candidate_rows"] = sorted(rows) if data["providers"] and available else []
        data["catalog_available"] = available
        data["helpers"] = dict(sorted(data["helpers"].items()))
    return {"platforms": platforms, "catalog_tag": (catalog or {}).get("tag"),
            "catalog_backend": (catalog or {}).get("backend"),
            "catalog_state": "AVAILABLE" if available else UNKNOWN,
            "catalog_rows": len(rows) if available else None,
            "row_ops": {name: row["op"] for name, row in rows.items()}}


def _canonical_expression(value):
    """Order-independent text for a provider/mapping dict ({"call", "args", "file"}).

    dict literal construction order is a Python source-code artifact, not a semantic fact; an
    older ledger entry recorded before this module's own literal order changed would otherwise
    report the identical expression as both gained and lost against a newer one. json.dumps's
    sort_keys reorders dict keys at every nesting level while leaving list order (args, which IS
    semantically positional) untouched.
    """
    return json.dumps(value, sort_keys=True)


def source_delta(entry, previous):
    if previous is None:
        return ["## Delta", "", "No previous source census; this entry establishes the baseline."]
    lines = [f"## Delta vs {previous['tag']}", ""]
    # Catalog-derived sets are only comparable between two AVAILABLE censuses; when either
    # side has no catalog, any change in helpers/providers is still reported, but no
    # row-membership delta is claimed (an unknown-vs-unknown "0 -> 0" is not evidence).
    old_ok = entry_catalog_available(previous)
    new_ok = entry_catalog_available(entry)
    for directory in sorted(set(entry["platforms"]) | set(previous["platforms"])):
        old = previous["platforms"].get(directory, {})
        new = entry["platforms"].get(directory, {})
        if old.get("helpers", {}) != new.get("helpers", {}):
            lines += ct.changes(f"{directory} helpers", set(old.get("helpers", {})), set(new.get("helpers", {})))
            if old_ok and new_ok:
                before_rows = {f"{key}/{r}" for key, h in old.get("helpers", {}).items() for r in h["rows"]}
                after_rows = {f"{key}/{r}" for key, h in new.get("helpers", {}).items() for r in h["rows"]}
                lines += ct.changes(f"{directory} row-covered helpers", before_rows, after_rows)
        before = {_canonical_expression(p) for p in old.get("providers", []) + old.get("mappings", [])}
        after = {_canonical_expression(p) for p in new.get("providers", []) + new.get("mappings", [])}
        if before != after:
            lines += ct.changes(f"{directory} provider/mapping expressions", before, after)
        if old_ok and new_ok:
            old_rows = {"/".join(r) for r in old.get("derived_rows", [])}
            new_rows = {"/".join(r) for r in new.get("derived_rows", [])}
            if old_rows != new_rows:
                lines += ct.changes(f"{directory} derived rows", old_rows, new_rows)
            if old.get("candidate_rows", []) != new.get("candidate_rows", []):
                lines += ct.changes(f"{directory} provider row candidates", set(old.get("candidate_rows", [])),
                                    set(new.get("candidate_rows", [])))
    if len(lines) == 2:
        lines.append("No change.")
    return lines


def catalog_summary(entry):
    """Header line: the examined catalog identity with row count, or explicit UNKNOWN."""
    if not entry_catalog_available(entry):
        backend = entry.get("backend") or entry.get("catalog_backend")
        return (f"Catalog: UNKNOWN (no catalog entry for `{backend}`); "
                f"row cross-references unknown, not zero.")
    return f"Catalog: `{entry['catalog_tag']}` ({entry['catalog_backend']}), {entry['catalog_rows']} rows."


def row_cell(helper, available):
    """KernelSpec row membership: known NO_ROW, or an em dash when UNKNOWN."""
    if not available:
        return UNAVAILABLE_COLUMNS
    return ", ".join(helper["rows"]) if helper["rows"] else NO_ROW


def platform_available(data, entry):
    """Per-platform availability: fresh entries carry the explicit flag; legacy
    entries infer from the entry-level catalog identity (tag present = examined)."""
    flag = data.get("catalog_available")
    return entry_catalog_available(entry) if flag is None else flag


def summary_counts(data, available):
    """Per-directory counts; catalog-derived counts are em dashes when UNKNOWN."""
    helpers = data["helpers"]
    if available:
        with_row, bindings = sum(bool(h["rows"]) for h in helpers.values()), len(data["derived_rows"])
    else:
        with_row = bindings = UNAVAILABLE_COLUMNS
    return (len(helpers), sum(any(IMPL.fullmatch(m) for m in h["macros"]) for h in helpers.values()),
            with_row, len(data["providers"]), len(data["mappings"]), bindings)


def source_markdown(entry, previous=None):
    lines = ct.lineage_header(entry) + ["# Source-side delegation census", "", f"Tag `{entry['tag']}`; {entry['timestamp']}.",
             catalog_summary(entry), "",
             "Source declarations include all conditional-compilation branches, not device execution evidence.",
             "HAND_WRITTEN means a concrete PLATFORM implementation. DERIVED means a catalog census binding.",
             "Semantic providers select rows at runtime; their exact mapping expressions and complete row candidate",
             "set are recorded separately. API entry names are never guessed to be canonical op identities.", ""]
    summary = []
    for directory, data in sorted(entry["platforms"].items()):
        summary.append((directory, *summary_counts(data, platform_available(data, entry))))
    lines += ct.table(["platform dir", "op/engine pairs", "implementations", "pairs with row", "providers",
                       "mapping expressions", "catalog delegation bindings"], summary)
    lines += ["", *source_delta(entry, previous)]
    for directory, data in sorted(entry["platforms"].items()):
        lines += ["", f"## {directory}", ""]
        # Fresh entries carry the per-platform flag; legacy entries infer from the
        # entry-level catalog identity, so old examined catalogs keep rendering truth.
        available = platform_available(data, entry)
        lines += ct.table(["op", "engine", "state", "KernelSpec rows", "macros", "source"],
                          [(h["op"], h["engine"], "HAND_WRITTEN" if any(IMPL.fullmatch(m) for m in h["macros"]) else "CHECK_ONLY",
                            row_cell(h, available), ", ".join(h["macros"]), ", ".join(h["files"]))
                           for h in data["helpers"].values()])
        lines += ["", "### Catalog delegation op bindings", ""]
        lines += ct.table(["device", "engine", "row", "state"], data["derived_rows"])
        lines += ["", "### Source providers and mapping entries", ""]
        lines += ct.table(["call", "exact arguments", "source"],
                          [(p["call"], "; ".join(p["args"]), p["file"]) for p in data["providers"] + data["mappings"]])
        if data["candidate_rows"]:
            concrete = {r[2]: r[3] for r in data["derived_rows"]}
            hand_rows = {r for h in data["helpers"].values() if any(IMPL.fullmatch(m) for m in h["macros"])
                         for r in h["rows"]}
            derived_provider = any(p["call"] in {"registerDelegationBackendProvider", "eagerRowsAdmittedOnLane"}
                                   for p in data["providers"])
            candidate = "DERIVED_PROVIDER_CANDIDATE" if derived_provider else "LANE_REGISTRY_CANDIDATE"
            lines += ["", "### Source op/row selection (candidates are not admissions)", ""]
            lines += ct.table(["op", "KernelSpec row", "registration evidence"],
                              [(entry.get("row_ops", {}).get(r, ""), r,
                                "HAND_WRITTEN" if r in hand_rows else concrete.get(r, candidate))
                               for r in data["candidate_rows"]])
    return lines

#!/usr/bin/env python3
"""Replay a real catalog report and a controlled mutation into a scratch ledger."""
import argparse
import collections
import json
from pathlib import Path

import coverage_ledger as ledger
import coverage_tables as ct


def mutate(text):
    parsed = ledger.parse_catalog_report(text)
    rows = ct.row_view(parsed)
    removed = sorted(rows)[-1]
    gain = next(r for r in ct.records(parsed, "CELL") if r[3] not in ct.ADMIT and r[1] != removed)
    loss = next(r for r in ct.records(parsed, "CELL") if r[3] in ct.ADMIT and r[1] not in {removed, gain[1]})
    identity = next(r[0] for r in ct.records(parsed, "NATIVE") if r[6] in ct.MISSING)
    lines = []
    for line in text.splitlines():
        fields = line.split()
        if removed in fields:
            continue
        if line.startswith("COVERAGE ") and fields[1:4] == gain[:3]:
            line = " ".join(fields[:4] + ["CENTRAL_TYPED_ADMISSION"])
        elif line.startswith("COVERAGE ") and fields[1:4] == loss[:3]:
            line = " ".join(fields[:4] + ["DECLINE", "FIXTURE:DECLINE", "controlled geometry decline"])
        elif line.startswith("COVERAGE_NATIVE ") and fields[1] == identity:
            fields[-1] = "fixture_added"
            line = " ".join(fields)
        lines.append(line)
    lines += ["COVERAGE_BUILD fixture_added fixture_added CANONICAL BINARY_ELEMENTWISE 2 0 READY",
              "COVERAGE_EXPECTED fixture_added F32",
              "COVERAGE fixture_lane fixture_added F32 CENTRAL_TYPED_ADMISSION",
              "COVERAGE_DELEGATION_EAGER fixture_device 99 fixture_added DERIVED",
              "COVERAGE_DELEGATION_DECLINE fixture_device 99 fixture_added count=3 fixture decline reason"]
    return "\n".join(lines) + "\n", removed, gain, loss, identity


def lineage_proof(args, directory):
    assert args.tsv and args.tests_log, "lineage proof requires --tsv and --tests-log"
    command = ["backfill", "--tsv", str(args.tsv), "--ledger-dir", str(directory)]
    assert ledger.main(command) == 0
    entries = ledger.read_entries(directory / "ledger.jsonl")
    catalogs = [e for e in entries if e["kind"] == "catalog"]
    assert len(catalogs) >= 2, "proof needs two distinct real coverage logs"
    assert all(e["backfilled"] for e in catalogs)
    for entry in catalogs:
        assert any(line.startswith("COVERAGE ") for line in Path(entry["report"]).read_text().splitlines())
        assert entry["report_sha256"] == ledger.sha256_file(entry["report"])
    assert [e["timestamp"] for e in catalogs] == sorted(e["timestamp"] for e in catalogs)
    assert ledger.main(command) == 0
    assert len(ledger.read_entries(directory / "ledger.jsonl")) == len(entries)
    assert ledger.main(["tests", "--log", str(args.tests_log), "--backend", "nd4j-native",
                        "--tag", "historical-log-replay", "--ledger-dir", str(directory)]) == 0
    assert ledger.main(["grad", "--tag", "source-census", "--ledger-dir", str(directory)]) == 0
    assert ledger.main(["delegation-src", "--backend", "nd4j-native", "--tag", "source-census",
                        "--ledger-dir", str(directory)]) == 0
    entries = ledger.read_entries(directory / "ledger.jsonl")
    tests = next(e for e in reversed(entries) if e["kind"] == "tests")
    statuses = dict(collections.Counter(c["status"] for c in tests["classes"].values()))
    assert statuses == {"PASSED": 1, "FAILED": 4, "CRASHED": 1}, statuses
    crash = next(c for c in tests["classes"].values() if c["status"] == "CRASHED")
    assert (crash["exit_code"], crash["signal"]) == (134, "SIGABRT")
    assert crash["last_test_case"] == "ImageResizeGradientOpValidationTest.testResizeImagesForwardAndFirstOrder"
    for entry in entries:
        assert entry["id"] and entry["recorder_version"] and entry["git"]["sha"]
        assert entry["report_sha256"] == ledger.sha256_file(entry["report"])
        if not entry.get("backfilled"):
            assert len(entry["git"]["source_diff_hash"]) == 12
    for path in sorted(directory.glob("latest-*.md")):
        assert path.read_text().startswith("## Lineage\n"), path
    print("LINEAGE HEADER SAMPLE:\n" + "\n".join(ct.lineage_header(tests)))
    print(f"PROC-11468 REPLAY: classes={len(tests['classes'])} statuses={statuses} totals={tests['totals']}")
    print(f"CRASH EVIDENCE: exit={crash['exit_code']} signal={crash['signal']} last={crash['last_test_case']}")
    proof = {"catalogs_backfilled": len(catalogs), "test_statuses": statuses,
             "totals": tests["totals"], "entry_ids": [e['id'] for e in entries]}
    (directory / "proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print("LINEAGE/BACKFILL/CRASH FIXTURE PROOF: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tsv", type=Path)
    parser.add_argument("--tests-log", type=Path)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.ledger_dir.resolve()
    if not directory.is_relative_to(Path("/tmp")):
        parser.error("fixture ledger must be under /tmp")
    if (directory / "ledger.jsonl").exists():
        parser.error("use a fresh scratch directory so fixture indexes remain deterministic")
    if args.tsv or args.tests_log:
        if args.report or not (args.tsv and args.tests_log):
            parser.error("use --tsv with --tests-log, or --report alone")
        lineage_proof(args, directory)
        return
    if not args.report:
        parser.error("provide --report or --tsv with --tests-log")
    text = args.report.read_text(encoding="utf-8", errors="replace")
    changed, removed, gain, loss, identity = mutate(text)
    directory.mkdir(parents=True, exist_ok=True)
    mutated = directory / "mutated-report.txt"
    mutated.write_text(changed, encoding="utf-8")
    for report, tag in ((args.report, "census-stale-0032-jar"), (mutated, "fixture-mutated")):
        assert ledger.main(["record", "--backend", "nd4j-native", "--report", str(report),
                            "--tag", tag, "--ledger-dir", str(directory)]) == 0
        assert ledger.main(["delegation-src", "--backend", "nd4j-native", "--tag", tag,
                            "--ledger-dir", str(directory)]) == 0
        for kind in ("rows", "delegation", "delegation-src"):
            filename = f"latest-{kind}" + ("" if kind == "delegation-src" else "-nd4j-native") + ".md"
            (directory / (tag + "-" + filename)).write_text((directory / filename).read_text(), encoding="utf-8")
    entries = ledger.read_entries(directory / "ledger.jsonl")
    before, after = entries[0], entries[2]
    row_delta = "\n".join(ct.row_delta(after, before))
    assert "rows gained (1): fixture_added" in row_delta
    assert f"rows lost (1): {removed}" in row_delta
    assert f"{gain[1]} dtype cells gained (1): {gain[0]}/{gain[2]}" in row_delta
    assert f"{loss[1]} dtype cells lost (1): {loss[0]}/{loss[2]}" in row_delta
    assert f"native identities row-covered gained (1): {identity}" in row_delta
    delegation_delta = "\n".join(ct.delegation_delta(after, before))
    assert "fixture_device/99/fixture_added" in delegation_delta
    assert "fixture decline reason" in delegation_delta
    for kind in ("rows", "delegation", "delegation-src"):
        command = ["diff", "--kind", kind, "--from", "1", "--to", "2", "--ledger-dir", str(directory)]
        if kind != "delegation-src":
            command += ["--backend", "nd4j-native"]
        assert ledger.main(command) == 0
    assert len(ct.records(before, "CELL")) == 25755
    for platform_dir, expected in (("accelerate", 20), ("armcompute", 15), ("mps", 3)):
        assert len(entries[1]["platforms"][platform_dir]["helpers"]) == expected
    sizes = [len(json.dumps(e, sort_keys=True, separators=(",", ":")).encode("utf-8")) + 1 for e in entries]
    metrics = {"input_bytes": args.report.stat().st_size, "entry_bytes": sizes,
               "rows": len(ct.row_view(before)), "native_identities": len(ct.records(before, "NATIVE")),
               "removed_row": removed, "gained_cell": gain[:3], "lost_cell": loss[:3], "newly_covered": identity}
    (directory / "proof.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("FIXTURE PROOF: PASS")


if __name__ == "__main__":
    main()

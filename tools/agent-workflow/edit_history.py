#!/usr/bin/env python3
"""List the file edits recorded in Claude Code agent transcripts (read-only).

Usage: python3 tools/agent-workflow/edit_history.py FILE_SUBSTRING
           [--session ID ... | --all-sessions | --transcript PATH ...]
           [--since T] [--until T] [--show N [--full]]

Every Edit/Write and kompile edit/write/edit_batch tool call is listed with its local
time, the worker's agent_name and whether the call returned an error. This is
the per-edit history for files git cannot diff (untracked, or changed several
times between builds); the kompile diff_index does not record most subagent
edits. A failed call (ERR) changed nothing on disk.

Transcripts are discovered from this repository's Claude Code project: the
coordinator's <session>.jsonl under ~/.claude/projects/<slug>/ and each worker's
tasks/*.output under /tmp/claude-<uid>/<slug>/<session>/ (and the same under $TMPDIR). The default
is the most recently modified session. T is HH:MM (time of day, for a session
within one day) or "YYYY-MM-DD HH:MM" (absolute), both in local time.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile

EDIT_TOOLS = {"edit", "write", "edit_batch", "patch", "multiedit"}
REPO = Path(__file__).resolve().parents[2]
SLUG = str(REPO).replace("/", "-")
PROJECT_DIR = Path.home() / ".claude" / "projects" / SLUG
TASK_ROOTS = list(dict.fromkeys(
    base / f"claude-{os.getuid()}" / SLUG for base in (Path(tempfile.gettempdir()), Path("/tmp"))))


def parse_bound(text):
    try:
        if "-" in text:
            return datetime.strptime(text, "%Y-%m-%d %H:%M").astimezone()
        hours, minutes = (int(part) for part in text.split(":"))
        if not (0 <= hours < 24 and 0 <= minutes < 60):
            raise ValueError(text)
        return (hours, minutes)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected HH:MM or 'YYYY-MM-DD HH:MM', got: {text}")


def in_window(when, since, until):
    if when is None:
        return since is None and until is None
    for bound, keep in ((since, lambda a, b: a >= b), (until, lambda a, b: a <= b)):
        if bound is None:
            continue
        value = (when.hour, when.minute) if isinstance(bound, tuple) else when
        if not keep(value, bound):
            return False
    return True


def session_transcripts(session):
    paths = [PROJECT_DIR / f"{session}.jsonl"]
    for root in TASK_ROOTS:
        paths += sorted((root / session / "tasks").glob("*.output"))
    return [path for path in dict.fromkeys(paths) if path.is_file()]


def discover(args):
    if args.transcript:
        found = []
        for raw in args.transcript:
            path = Path(raw)
            if path.is_dir():
                found += sorted(path.glob("*.jsonl")) + sorted(path.glob("*.output"))
            elif path.is_file():
                found.append(path)
            else:
                raise ValueError(f"transcript path does not exist: {raw}")
        return found
    mains = sorted(PROJECT_DIR.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
    if not mains:
        raise ValueError(f"no Claude Code transcripts under {PROJECT_DIR}")
    if args.all_sessions:
        sessions = [path.stem for path in mains]
    elif args.session:
        sessions = args.session
    else:
        sessions = [mains[-1].stem]
    found = []
    for session in sessions:
        paths = session_transcripts(session)
        if not paths:
            raise ValueError(f"no transcripts for session {session}")
        found += paths
    return found


def local_time(stamp):
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone()
    except (AttributeError, ValueError):
        return None


def read_records(path):
    with open(path, errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            message = record.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), list):
                yield record, message["content"]


def edits_in(path):
    """Yield one entry per edited file; edit_batch expands to one entry per edit."""
    failed = set()
    calls = []
    for record, content in read_records(path):
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result" and block.get("is_error"):
                failed.add(block.get("tool_use_id"))
            if block.get("type") != "tool_use":
                continue
            tool = block.get("name", "").rsplit("__", 1)[-1].lower()
            if tool in EDIT_TOOLS:
                calls.append((local_time(record.get("timestamp", "")), block))
    for when, block in calls:
        args = block.get("input") or {}
        agent = args.get("agent_name") or path.name.split(".")[0]
        tool = block.get("name", "").rsplit("__", 1)[-1]
        status = "ERR" if block.get("id") in failed else "ok"
        bodies = args["edits"] if isinstance(args.get("edits"), list) else [args]
        for body in bodies:
            if isinstance(body, dict):
                yield when, agent, tool, status, body


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="substring of the edited file's path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--session", action="append", default=[], help="session id (repeatable)")
    source.add_argument("--all-sessions", action="store_true")
    source.add_argument("--transcript", action="append", default=[], help="transcript file or directory (repeatable)")
    parser.add_argument("--since", type=parse_bound)
    parser.add_argument("--until", type=parse_bound)
    parser.add_argument("--show", type=int, help="print entry N's old/new text")
    parser.add_argument("--full", action="store_true", help="with --show, do not truncate")
    args = parser.parse_args(argv)
    try:
        transcripts = discover(args)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    rows = []
    for path in transcripts:
        for when, agent, tool, status, body in edits_in(path):
            target = body.get("file_path") or body.get("path") or ""
            if args.file in target and in_window(when, args.since, args.until):
                rows.append((when, agent, tool, status, target, body))
    rows.sort(key=lambda row: row[0].timestamp() if row[0] else 0.0)
    if args.show is None:
        for index, (when, agent, tool, status, target, body) in enumerate(rows):
            stamp = when.strftime("%m-%d %H:%M:%S") if when else "?"
            old = len(body.get("old_string") or "")
            new = len(body.get("new_string") or body.get("content") or "")
            print(f"{index:3d} {stamp} {status:3} {agent} {tool} {target.replace(str(REPO) + '/', '')} old={old} new={new}")
        print(f"TOTAL {len(rows)} (from {len(transcripts)} transcripts)")
        return 0
    if not 0 <= args.show < len(rows):
        print(f"FAIL: --show {args.show} is outside 0..{len(rows) - 1}", file=sys.stderr)
        return 2
    when, agent, tool, status, target, body = rows[args.show]
    limit = None if args.full else 4000
    print(f"#{args.show} {when} {status} {agent} {tool} {target}")
    if body.get("old_string") is not None:
        print("--- old ---")
        print(body["old_string"][:limit])
    print("+++ new +++")
    print((body.get("new_string") or body.get("content") or "")[:limit])
    return 0


if __name__ == "__main__":
    sys.exit(main())

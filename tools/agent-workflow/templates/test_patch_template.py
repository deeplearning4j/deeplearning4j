#!/usr/bin/env python3
"""Idempotent test-only patch — TEMPLATE. Copy to /tmp/fix<TASKID>_test.py
and fill in PATCHES.

Contract (enforced by coordinator review):
  - Touches ONLY files under platform-tests/src/test/java. No production code.
  - Running the script twice is a no-op the second time (idempotent):
    if the target content is already present, skip with a message, exit 0.
  - Refuses to run (exit 1) if the anchor text is missing or the file changed
    in ways the patch did not anticipate. NEVER best-effort a partial edit.
  - `--apply` performs the edit; NO FLAGS or --help must only print usage.
    (A patch that applied itself on --help wasted a coordinator cycle.)
  - Java style: imports only (never fully qualified class names), no
    DynamicCustomOp.builder("raw-string").

Usage:
  python3 /tmp/fix<TASKID>_test.py --apply     # perform the edits
  python3 /tmp/fix<TASKID>_test.py --dry-run   # verify anchors, change nothing
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile


def test_root(repo_root=None):
    if repo_root is not None:
        repo = Path(repo_root).resolve()
    else:
        candidates = [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
        repo = next((p for p in candidates if (p / "tools/agent-workflow").is_dir()
                     and (p / "platform-tests").is_dir()), None)
        if repo is None:
            raise ValueError("cannot locate repository; pass --repo-root")
    root = repo / "platform-tests/src/test/java"
    if not root.is_dir():
        raise ValueError(f"test root does not exist: {root}")
    return root.resolve()

# Each entry: (file path relative to PT, anchor, replacement, description)
PATCHES = [
    (
        "org/nd4j/linalg/.../SomeLaneParityTest.java",
        "ANCHOR_EXACT_TEXT_TO_FIND",
        "REPLACEMENT_TEXT",
        "one-line description of why",
    ),
]


def apply_patches(dry_run=False, repo_root=None):
    """Preflight the entire batch before writes; simulate same-file edits in order.

    Files are replaced atomically individually, not as a cross-file transaction.
    The coordinator must still hold ownership of every target during application.
    """
    originals, planned = {}, {}
    temporary = []
    try:
        root = test_root(repo_root)
        for rel, anchor, replacement, why in PATCHES:
            path = (root / rel).resolve()
            if Path(rel).is_absolute() or not path.is_relative_to(root):
                raise ValueError(f"patch path escapes test root: {rel}")
            if not anchor or not replacement or anchor == replacement:
                raise ValueError(f"patch must have distinct nonempty anchor/replacement: {rel}")
            if path not in planned:
                originals[path] = path.read_text()
                planned[path] = originals[path]
            content = planned[path]
            if content.count(replacement) == 1 and (anchor not in content or
                    (anchor in replacement and anchor not in content.replace(replacement, "", 1))):
                print(f"SKIP {rel}: already applied ({why})")
                continue
            if content.count(anchor) != 1:
                raise ValueError(f"expected one anchor in {rel}, found {content.count(anchor)} ({why})")
            if anchor not in originals[path]:
                raise ValueError(f"dependent patch anchor in {rel}; combine cascading edits into one idempotent patch")
            planned[path] = content.replace(anchor, replacement, 1)
            print(f"{'DRY' if dry_run else 'PLAN'} {rel}: {why}")
        if dry_run:
            return 0
        # Verify unchanged inputs and stage every output before publishing any.
        for path, content in planned.items():
            if path.read_text() != originals[path]:
                raise ValueError(f"file changed during preflight: {path}")
            if content == originals[path]:
                continue
            fd, name = tempfile.mkstemp(prefix=".test-patch-", dir=path.parent)
            temporary.append((Path(name), path))
            with os.fdopen(fd, "w") as output:
                output.write(content)
            os.chmod(name, path.stat().st_mode)
        for temp, path in temporary:
            if path.read_text() != originals[path]:
                raise ValueError(f"file changed before publication: {path}")
        for temp, path in temporary:
            os.replace(temp, path)
            print(f"OK {path}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        for temp, _ in temporary:
            if temp.exists():
                temp.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.apply and not args.dry_run:
        parser.print_help()
        return 0
    return apply_patches(dry_run=args.dry_run, repo_root=args.repo_root)


if __name__ == "__main__":
    sys.exit(main())

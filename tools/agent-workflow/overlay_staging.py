#!/usr/bin/env python3
"""Overlay staging for libnd4j native edits while a build freezes saves.

A full native rebuild freezes saves under libnd4j/ for 45+ minutes. Workers stage
their edits in an overlay directory instead of the tree, check them with the
kompile `lsp` tool, and the coordinator applies the batch in one save window with
a drift check first. The repo tree is never edited while the build's inputs must
stay byte-stable, and ccache is never touched.

usage:
  overlay_staging.py seed    <overlay> [--new] <rel-under-libnd4j/include>...
  overlay_staging.py apply   <overlay> [--check] [--adopt rel,...]
  overlay_staging.py diff    <overlay>...
  overlay_staging.py which-backends <rel-under-libnd4j/include>...

Checking is the `lsp` tool's job, not this script's. It sends every file under
<overlay> to the language server as an unsaved buffer for libnd4j/include/<rel>,
so staged edits are checked without touching the tree:

  lsp action=check overlay=<overlay> overlay_root=libnd4j/include
      file_paths=[libnd4j/include/<rel>, ...] [backend=[...]]

`which-backends` lists the compile databases under libnd4j/blasbuild that compile
each file, to help choose `backend=[...]`. After `apply`, run
`lsp action=check file_paths=[...]` on the tree files (no overlay) and post SAVED
only on `OVERALL PASS`: an overlay verdict proves the overlay bytes check clean,
not the tree bytes. The check is syntax/semantic analysis only: no build
inclusion, link or runtime proof.

State names (apply --check, one per overlay file):
  READY        tree file unchanged since seeding
  NEW_READY    new file (no tree counterpart); tree path still absent
  NEW_CONFLICT a NEW file's tree path now exists; merge by hand
  DRIFT        tree file changed after seeding; merge by hand
  UNSEEDED     no hash recorded; adopt it (diff is printed) or remove the file
"""
import argparse
import difflib
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = ".seed.json"


class OverlayError(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(overlay):
    """The seed manifest; legacy flat rel->hash manifests are read as-is."""
    path = Path(overlay) / MANIFEST
    if not path.exists():
        return {"files": {}, "new": []}
    raw = json.loads(path.read_text())
    if raw and all(isinstance(v, str) for v in raw.values()):
        return {"files": raw, "new": []}
    return {"files": raw.get("files", {}), "new": raw.get("new", [])}


def save_manifest(overlay, manifest):
    (Path(overlay) / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True))


def overlay_files(overlay):
    root = Path(overlay)
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and p.name != MANIFEST)


def find_compile_db(build_dir):
    """A build directory's compile_commands.json: the directory's own, else its one
    nested `*/compile_commands.json`; a file path is returned as is."""
    root = Path(build_dir).resolve()
    if root.is_file():
        return root
    direct = root / "compile_commands.json"
    if direct.is_file():
        return direct
    nested = sorted(root.glob("*/compile_commands.json")) if root.is_dir() else []
    if len(nested) != 1:
        raise OverlayError(f"expected exactly one compile_commands.json under {root}, found {nested}")
    return nested[0]


def compiled_sources(db):
    """The resolved source path of every entry of a compile database, read as
    directory/file so a relative `file` is taken against its own entry's directory."""
    db = Path(db)
    entries = json.loads(db.read_bytes())
    if not isinstance(entries, list) or not entries:
        raise OverlayError(f"empty or invalid compilation database: {db}")
    sources = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("file") or not entry.get("directory"):
            raise OverlayError(f"invalid compile entry in {db}")
        directory = Path(entry["directory"])
        if not directory.is_absolute():
            directory = db.parent / directory
        sources.append((directory / entry["file"]).resolve())
    return sources


def resolve_backend(libnd4j, backend):
    """Backend id -> compile_commands.json path.

    An id naming a blasbuild directory resolves to that directory's own database, or
    to its single nested one, so `vulkan` reaches vulkan/linux-x86_64. Any other id
    must name exactly one database directory by its trailing path.
    """
    db_root = Path(libnd4j) / "blasbuild"
    if (db_root / backend).is_dir():
        return find_compile_db(db_root / backend)
    candidates = sorted(db_root.glob("**/compile_commands.json"))
    matches = [c for c in candidates
               if c.parent.relative_to(db_root).as_posix() == backend
               or c.parent.relative_to(db_root).as_posix().endswith("/" + backend)]
    if len(matches) != 1:
        raise OverlayError(f"backend '{backend}' matches {len(matches)} databases under "
                           f"{db_root}: {[str(m) for m in matches]}")
    return matches[0]


def cmd_seed(args):
    libnd4j = args.repo_root / "libnd4j"
    overlay = Path(args.overlay).resolve()
    manifest = load_manifest(overlay)
    for rel in args.rels:
        if os.path.isabs(rel):
            print("FAIL     %s (relative path required)" % rel, flush=True)
            return 1
        tree_file = Path(libnd4j, "include", rel)
        staged = overlay / rel
        if tree_file.exists():
            if staged.exists():
                print("EXISTS   %s (refusing to overwrite; remove the staged copy first)" % rel)
                continue
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(tree_file.read_bytes())
            manifest["files"][rel] = sha(tree_file)
            print("SEEDED   %s %s" % (rel, manifest["files"][rel][:12]))
        elif args.new:
            manifest["files"].pop(rel, None)
            if rel not in manifest["new"]:
                manifest["new"].append(rel)
            print("NEW      %s (recorded; write the overlay copy yourself)" % rel)
        else:
            print("FAIL     %s (not in tree; pass --new for a new file)" % rel)
            return 1
    save_manifest(overlay, manifest)
    return 0


def cmd_diff(args):
    libnd4j = args.repo_root / "libnd4j"
    for overlay in args.overlays:
        root = Path(overlay).resolve()
        for rel in overlay_files(root):
            tree = Path(libnd4j, "include", rel)
            if not tree.exists():
                print("### NEW_FILE %s (no tree counterpart)" % rel)
                continue
            before = tree.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            after = (root / rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            diff = list(difflib.unified_diff(before, after, "a/" + rel, "b/" + rel, n=3))
            print("### %s  (+%d -%d) tree_newer_than_overlay=%s" % (
                rel,
                sum(1 for line in diff if line.startswith("+") and not line.startswith("+++")),
                sum(1 for line in diff if line.startswith("-") and not line.startswith("---")),
                tree.stat().st_mtime > (root / rel).stat().st_mtime))
            sys.stdout.writelines(diff)
    return 0


def cmd_apply(args):
    libnd4j = args.repo_root / "libnd4j"
    include = libnd4j / "include"
    overlay = Path(args.overlay).resolve()
    manifest = load_manifest(overlay)
    files = overlay_files(overlay)
    if args.adopt:
        for rel in args.adopt.split(","):
            tree_file = include / rel
            if not (overlay / rel).exists():
                print("FAIL     adopt %s (no staged file)" % rel)
                return 1
            if tree_file.exists():
                manifest["files"][rel] = sha(tree_file)
                manifest["new"] = [n for n in manifest["new"] if n != rel]
                print("ADOPTED  %s (tree hash recorded after explicit adoption)" % rel)
            else:
                if rel not in manifest["new"]:
                    manifest["new"].append(rel)
                print("ADOPTED  %s (recorded as NEW)" % rel)
        save_manifest(overlay, manifest)
        if not args.check:
            return 0
    states = {}
    for rel in files:
        tree_file = include / rel
        if rel in manifest["new"]:
            states[rel] = "NEW_CONFLICT" if tree_file.exists() else "NEW_READY"
        elif rel not in manifest["files"]:
            states[rel] = "UNSEEDED"
        elif not tree_file.exists() or sha(tree_file) != manifest["files"][rel]:
            states[rel] = "DRIFT"
        else:
            states[rel] = "READY"
    for rel in sorted(states):
        print("%-12s %s" % (states[rel], rel))
    if args.check:
        return 0
    blockers = {rel: state for rel, state in states.items() if state not in ("READY", "NEW_READY")}
    if blockers:
        print("REFUSED: resolve DRIFT/UNSEEDED/NEW_CONFLICT first "
              "(diff <overlay> shows the staged change; --adopt records it)")
        return 1
    applied = sorted(rel for rel, state in states.items() if state == "READY")
    fresh = sorted(rel for rel, state in states.items() if state == "NEW_READY")
    for rel in applied:
        (include / rel).write_bytes((overlay / rel).read_bytes())
        print("APPLIED  ", rel)
    for rel in fresh:
        (include / rel).parent.mkdir(parents=True, exist_ok=True)
        (include / rel).write_bytes((overlay / rel).read_bytes())
        print("APPLIED  ", rel, "(new file)")
    print("NEXT     lsp action=check file_paths=[%s] -- post SAVED only on OVERALL PASS" % ",".join(
        "libnd4j/include/" + rel for rel in applied + fresh))
    print("SAVED")
    return 0


def cmd_which_backends(args):
    libnd4j = args.repo_root / "libnd4j"
    db_root = libnd4j / "blasbuild"
    for db in sorted(db_root.glob("**/compile_commands.json")):
        backend = db.parent.relative_to(db_root).as_posix()
        try:
            sources = compiled_sources(db)
        except (ValueError, OSError) as error:
            print("UNREADABLE %-28s %s" % (backend, str(error)[:120]))
            continue
        compiled = {str(source) for source in sources}
        hits = [rel for rel in args.rels
                if str(Path(libnd4j, "include", rel).resolve()) in compiled]
        print("BACKEND %-28s entries=%-6d compiles=%s" % (
            backend, len(sources), ",".join(hits) if hits else "-"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed")
    seed.add_argument("overlay")
    seed.add_argument("--new", action="store_true")
    seed.add_argument("rels", nargs="+")

    apply = sub.add_parser("apply")
    apply.add_argument("overlay")
    apply.add_argument("--check", action="store_true")
    apply.add_argument("--adopt", help="comma-separated rels to adopt (diff is printed first)")

    diff = sub.add_parser("diff")
    diff.add_argument("overlays", nargs="+")

    backends = sub.add_parser("which-backends")
    backends.add_argument("rels", nargs="+")

    args = parser.parse_args(argv)
    args.repo_root = args.repo_root.resolve()
    handlers = {"seed": cmd_seed, "apply": cmd_apply, "diff": cmd_diff,
                "which-backends": cmd_which_backends}
    try:
        return handlers[args.command](args)
    except OverlayError as error:
        print("FAIL %s" % error)
        return 1


if __name__ == "__main__":
    sys.exit(main())

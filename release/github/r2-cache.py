#!/usr/bin/env python3
"""Standard Cloudflare R2 directory cache helper for GitHub Actions workflows.

Replaces GitHub Actions `actions/cache` (which is capped at 10 GiB per repo and
evicts pre-built LLVM/MLIR/Triton toolchains whenever Maven caches accumulate)
with content-addressed, SHA-256 verified archives in Cloudflare R2 backed by
`release/github/dependency-cache.py` and `release/aws/cloud-io.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEPENDENCY_CACHE_HELPER = ROOT / "release/github/dependency-cache.py"
CLOUD_IO_HELPER = ROOT / "release/aws/cloud-io.py"
R2_ENDPOINT = "https://318204901782458555a243ad96f80e3f.r2.cloudflarestorage.com"
R2_BUCKET = "dl4j-cache"
R2_TOOLCHAIN_PREFIX = "deeplearning4j/releases/toolchain-cache/v1"
MISS_EXIT_CODE = 3


def canonical_identity(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_files(globs: list[str], root: Path) -> list[dict[str, str]]:
    matched: set[Path] = set()
    for pattern in globs:
        candidate = Path(pattern)
        if candidate.is_absolute() and candidate.is_file():
            matched.add(candidate.resolve())
            continue
        for item in root.glob(pattern):
            if item.is_file():
                matched.add(item.resolve())
    entries: list[dict[str, str]] = []
    for path in sorted(matched):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        try:
            rel = path.relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = path.as_posix()
        entries.append({"path": rel, "sha256": digest.hexdigest()})
    return entries


def directory_fingerprint(path: Path) -> str:
    if not path.is_dir():
        return ""
    digest = hashlib.sha256()
    count = 0
    for root_dir, dirnames, filenames in os.walk(path):
        dirnames.sort()
        filenames.sort()
        rel_root = Path(root_dir).relative_to(path).as_posix()
        for name in filenames:
            if name == ".dl4j-dependency-cache.json":
                continue
            full = Path(root_dir) / name
            try:
                stat = full.lstat()
            except OSError:
                continue
            count += 1
            digest.update(f"{rel_root}/{name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
    if count == 0:
        return ""
    return digest.hexdigest()


def r2_env(base_env: dict[str, str], *, optional_credentials: bool) -> dict[str, str] | None:
    access_key = (base_env.get("R2_ACCESS_KEY_ID") or "").strip()
    secret_key = (base_env.get("R2_SECRET_ACCESS_KEY") or "").strip()
    if not access_key or not secret_key:
        if optional_credentials:
            return None
        raise ValueError("R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are required for R2 cache operations")
    if any(ch in access_key for ch in ("\r", "\n")) or any(ch in secret_key for ch in ("\r", "\n")):
        raise ValueError("R2 credentials must not contain embedded newlines")
    env = dict(base_env)
    env["R2_ACCESS_KEY_ID"] = access_key
    env["R2_SECRET_ACCESS_KEY"] = secret_key
    env["DL4J_CACHE_BACKEND"] = "r2"
    env["DL4J_S3_ENDPOINT"] = base_env.get("DL4J_S3_ENDPOINT") or R2_ENDPOINT
    env["DL4J_S3_REGION"] = base_env.get("DL4J_S3_REGION") or "auto"
    env["PYTHON"] = sys.executable
    return env


def ensure_boto3() -> None:
    try:
        import boto3  # noqa: F401
        return
    except ImportError:
        pass
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet", "boto3==1.40.76"],
        check=True,
    )


def write_github_outputs(output_path: str | None, values: dict[str, str]) -> None:
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")


def compute_identity(args: argparse.Namespace) -> str:
    if getattr(args, "identity", None):
        return str(args.identity).strip()
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "name": args.name,
        "key": args.key,
    }
    if args.key_file:
        root = Path(args.workspace or ROOT).resolve()
        payload["files"] = hash_files(args.key_file, root)
    return canonical_identity(payload)


def cmd_restore(args: argparse.Namespace) -> int:
    identity = compute_identity(args)
    destination = Path(os.path.expanduser(args.destination))
    env = r2_env(os.environ, optional_credentials=args.optional_credentials)
    if env is None:
        print(f"[dl4j-r2-cache] skip-restore name={args.name} reason=missing-r2-credentials", flush=True)
        write_github_outputs(
            args.github_output or os.environ.get("GITHUB_OUTPUT"),
            {
                "cache-hit": "false",
                "cache-identity": identity,
                "before-fingerprint": directory_fingerprint(destination),
            },
        )
        return 0

    ensure_boto3()
    command = [
        sys.executable,
        str(DEPENDENCY_CACHE_HELPER),
        "restore",
        "--cloud-io",
        str(CLOUD_IO_HELPER),
        "--bucket",
        args.bucket,
        "--prefix",
        args.prefix,
        "--name",
        args.name,
        "--identity",
        identity,
        "--destination",
        str(destination),
    ]
    result = subprocess.run(command, env=env, check=False)
    if result.returncode == 0:
        hit = True
    elif result.returncode == MISS_EXIT_CODE:
        hit = False
    else:
        return result.returncode

    fingerprint = directory_fingerprint(destination)
    write_github_outputs(
        args.github_output or os.environ.get("GITHUB_OUTPUT"),
        {
            "cache-hit": "true" if hit else "false",
            "cache-identity": identity,
            "before-fingerprint": fingerprint,
        },
    )
    print(
        f"[dl4j-r2-cache] restore name={args.name} identity={identity} hit={'true' if hit else 'false'}",
        flush=True,
    )
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    identity = compute_identity(args)
    source = Path(os.path.expanduser(args.source))
    env = r2_env(os.environ, optional_credentials=args.optional_credentials)
    if env is None:
        print(f"[dl4j-r2-cache] skip-publish name={args.name} reason=missing-r2-credentials", flush=True)
        return 0

    after_fingerprint = directory_fingerprint(source)
    if not after_fingerprint:
        print(f"[dl4j-r2-cache] skip-publish name={args.name} identity={identity} reason=empty-source", flush=True)
        return 0

    if args.skip_if_hit == "true" and args.cache_hit == "true":
        if not args.if_changed_from or args.if_changed_from == after_fingerprint:
            print(
                f"[dl4j-r2-cache] skip-publish name={args.name} identity={identity} reason=unchanged-hit",
                flush=True,
            )
            return 0

    ensure_boto3()
    command = [
        sys.executable,
        str(DEPENDENCY_CACHE_HELPER),
        "publish",
        "--cloud-io",
        str(CLOUD_IO_HELPER),
        "--bucket",
        args.bucket,
        "--prefix",
        args.prefix,
        "--name",
        args.name,
        "--identity",
        identity,
        "--source",
        str(source),
    ]
    subprocess.run(command, env=env, check=True)
    print(f"[dl4j-r2-cache] published name={args.name} identity={identity}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cloudflare R2 directory cache helper for GitHub Actions.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for sub_name in ("restore", "publish"):
        sub = subparsers.add_parser(sub_name)
        sub.add_argument("--name", required=True)
        sub.add_argument("--key", default="")
        sub.add_argument("--identity", default="")
        sub.add_argument("--key-file", action="append", default=[])
        sub.add_argument("--workspace", default=os.environ.get("GITHUB_WORKSPACE", str(ROOT)))
        sub.add_argument("--bucket", default=R2_BUCKET)
        sub.add_argument("--prefix", default=R2_TOOLCHAIN_PREFIX)
        sub.add_argument("--optional-credentials", action="store_true")
        if sub_name == "restore":
            sub.add_argument("--destination", required=True)
            sub.add_argument("--github-output", default="")
            sub.set_defaults(func=cmd_restore)
        else:
            sub.add_argument("--source", required=True)
            sub.add_argument("--cache-hit", default="false")
            sub.add_argument("--skip-if-hit", default="true")
            sub.add_argument("--if-changed-from", default="")
            sub.set_defaults(func=cmd_publish)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

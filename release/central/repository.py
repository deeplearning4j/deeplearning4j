#!/usr/bin/env python3
"""Merge, validate, sign, bundle, and upload prebuilt Maven repository shards."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import html
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Iterable

PRIMARY_SUFFIXES = (".pom", ".jar", ".aar", ".war", ".zip", ".module")
CHECKSUMS = {"md5": hashlib.md5, "sha1": hashlib.sha1, "sha256": hashlib.sha256, "sha512": hashlib.sha512}  # nosec: Central requires MD5/SHA1 metadata
MAX_BUNDLE_BYTES = 1_000_000_000
MAX_CENTRAL_ARTIFACT_BYTES = 995_000_000
SPLIT_PART_TARGET_BYTES = 850_000_000
SPLIT_MANIFEST = (
    "Manifest-Version: 1.0\r\n"
    "Created-By: Apache Maven\r\n"
    "Built-By: deeplearning4j-release\r\n"
    "\r\n"
).encode("ascii")
SPLIT_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
SPLIT_BINARY_MANIFEST_NAME = "split-binary-manifest.txt"
SPLIT_BINARY_MANIFEST_FORMAT = "# nd4j-split-binary-manifest-v1"
MAVEN_METADATA_NAMESPACE = "http://maven.apache.org/METADATA/1.1.0"
MAVEN_METADATA_SCHEMA = "https://maven.apache.org/xsd/repository-metadata-1.1.0.xsd"
XML_SCHEMA_INSTANCE_NAMESPACE = "http://www.w3.org/2001/XMLSchema-instance"
SNAPSHOT_ARTIFACT_SUFFIXES = (".aar", ".jar", ".war", ".zip")
# Components that several platform lanes publish one classifier at a time. Central rebuilds a
# snapshot index from the newest timestamped build only, so each of their deployments re-attaches
# the classifiers the other lanes published. Every entry costs a download and an upload of those
# files on each publication.
SNAPSHOT_CARRY_FORWARD = (
    "libtokenizers",
    "tokenizers-native-preset",
    "tokenizers-native",
    "nd4j-native",
    "nd4j-native-preset",
    "nd4j-sdx",
    "nd4j-vulkan",
    "nd4j-cuda-12.6",
    "nd4j-cuda-12.6-preset",
    "nd4j-cuda-12.9",
    "nd4j-cuda-12.9-preset",
    "nd4j-cuda-13.1",
    "nd4j-cuda-13.1-preset",
    "nd4j-zluda-12.9",
    "sdx-aot",
)


def digest(path: Path, algorithm: str = "sha256") -> str:
    result = CHECKSUMS[algorithm]()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def safe_relative(path: str) -> Path:
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe archive member: {path}")
    return relative


def extract_input(source: Path, destination: Path) -> Path:
    if source.is_dir():
        return source
    target = destination / source.name.replace(".", "-")
    target.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                relative = safe_relative(member.filename)
                if member.is_dir():
                    continue
                output = target / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as incoming, output.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
    elif tarfile.is_tarfile(source):
        with tarfile.open(source) as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                relative = safe_relative(member.name)
                output = target / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                incoming = archive.extractfile(member)
                if incoming is None:
                    raise ValueError(f"unable to read archive member: {member.name}")
                with incoming, output.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
    else:
        raise ValueError(f"unsupported shard input: {source}")
    return target


def repository_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if relative.name == "index.html":
            continue
        if relative.name in {"shard-manifest.json", "release-build-manifest.json"}:
            continue
        is_eclipse_dl4j = relative.parts[:3] == ("org", "eclipse", "deeplearning4j")
        is_legacy_nd4j = relative.parts[:2] == ("org", "nd4j")
        if not is_eclipse_dl4j and not is_legacy_nd4j:
            continue
        yield path


def restore_embedded_component_poms(root: Path) -> list[Path]:
    """Restore a missing repository POM from Maven metadata embedded in its JAR.

    Maven Archiver places the producing project's POM below
    META-INF/maven/<groupId>/<artifactId>/pom.xml. Older classifier staging
    omitted external POM files, so accepting that attested JAR without restoring
    its own embedded descriptor would leave an invalid Maven repository.
    """
    version_dirs: dict[Path, list[Path]] = {}
    for path in repository_files(root):
        version_dirs.setdefault(path.parent, []).append(path)

    restored: list[Path] = []
    for directory, files in sorted(version_dirs.items()):
        if any(path.suffix == ".pom" for path in files):
            continue
        artifact_id = directory.parent.name
        version = directory.name
        embedded_poms: dict[str, bytes] = {}
        for jar in sorted(path for path in files if path.suffix == ".jar"):
            try:
                with zipfile.ZipFile(jar) as archive:
                    for member in archive.namelist():
                        parts = Path(member).parts
                        if (
                            len(parts) < 5
                            or parts[:2] != ("META-INF", "maven")
                            or parts[-2:] != (artifact_id, "pom.xml")
                        ):
                            continue
                        content = archive.read(member)
                        try:
                            project = ET.fromstring(content)
                        except ET.ParseError:
                            continue
                        embedded_artifact_id = next(
                            (
                                child.text
                                for child in project
                                if child.tag.rsplit("}", 1)[-1] == "artifactId"
                            ),
                            None,
                        )
                        if embedded_artifact_id != artifact_id:
                            continue
                        embedded_poms[hashlib.sha256(content).hexdigest()] = content
            except zipfile.BadZipFile:
                continue
        if not embedded_poms:
            continue
        if len(embedded_poms) != 1:
            raise ValueError(
                "component JARs contain conflicting embedded POMs: "
                f"{directory.relative_to(root)}"
            )
        destination = directory / f"{artifact_id}-{version}.pom"
        destination.write_bytes(next(iter(embedded_poms.values())))
        restored.append(destination)
    return restored


def is_unclassified_coordinate(path: Path) -> bool:
    """Return whether a repository file is the main artifact without a classifier."""
    version = path.parent.name
    artifact_id = path.parent.parent.name
    return path.name == f"{artifact_id}-{version}{path.suffix}"


def _equivalent_duplicate(existing: Path, incoming: Path) -> bool:
    """Whether two JARs differ only by ZIP entry timestamps."""
    if existing.suffix != '.jar' or incoming.suffix != '.jar':
        return False
    try:
        from .worker_merge import _jar_content_digest
    except ImportError:
        from worker_merge import _jar_content_digest
    return _jar_content_digest(existing) == _jar_content_digest(incoming)


def _is_splittable_classifier_jar(relative: Path) -> bool:
    """Return whether a repository file is a native classifier JAR eligible for splitting."""
    if relative.suffix != ".jar" or is_unclassified_coordinate(relative):
        return False
    return not relative.name.endswith(("-sources.jar", "-javadoc.jar", "-tests.jar"))


def _is_primary_jar_entry(name: str) -> bool:
    """Return whether a ZIP entry must remain in the primary classifier JAR."""
    if name.startswith("META-INF/") or name.endswith(".class"):
        return True
    basename = name.rsplit("/", 1)[-1]
    if basename in {"shared-runtime-manifest.txt", SPLIT_BINARY_MANIFEST_NAME}:
        return True
    if basename.startswith(("libjnind4j", "jnind4j", "libnd4j")):
        return True
    if basename.startswith("nd4j") and basename.endswith((".dll", ".dylib", ".so")):
        return True
    return False


def _is_chunkable_primary_binary(name: str) -> bool:
    """Return whether an oversized primary native binary can be chunked across -depsN JARs."""
    basename = name.rsplit("/", 1)[-1]
    if basename.startswith(("libjnind4j", "jnind4j")):
        return False
    if not (basename.startswith("libnd4j") or basename.startswith("nd4j")):
        return False
    return bool(re.search(r"\.(so(\.[0-9]+)*|dll|dylib)$", basename))


def _write_split_jar(
    source_archive: zipfile.ZipFile,
    entries: list[zipfile.ZipInfo],
    destination: Path,
    *,
    include_split_manifest: bool,
    compresslevel: int,
    extra_entries: dict[str, bytes] | None = None,
) -> int:
    """Stream selected ZIP entries into destination and return final file size."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
    ) as target:
        if include_split_manifest:
            manifest_info = zipfile.ZipInfo("META-INF/MANIFEST.MF", date_time=SPLIT_ZIP_DATE)
            manifest_info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(manifest_info, SPLIT_MANIFEST)
        for info in entries:
            out_info = zipfile.ZipInfo(info.filename, date_time=SPLIT_ZIP_DATE)
            out_info.compress_type = zipfile.ZIP_DEFLATED
            out_info.external_attr = info.external_attr
            force_zip64 = (
                info.file_size >= zipfile.ZIP64_LIMIT
                or info.compress_size >= zipfile.ZIP64_LIMIT
            )
            with source_archive.open(info, "r") as reader, target.open(
                out_info, "w", force_zip64=force_zip64
            ) as writer:
                shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
        for extra_name, payload in sorted((extra_entries or {}).items()):
            extra_info = zipfile.ZipInfo(extra_name, date_time=SPLIT_ZIP_DATE)
            extra_info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(extra_info, payload)
    return destination.stat().st_size


def _chunk_oversized_primary_binary(
    source_archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    scratch_dir: Path,
    *,
    max_artifact_bytes: int,
    part_target_bytes: int,
) -> tuple[str, list[tuple[Path, str]], int, int, str]:
    """Split one oversized primary native binary into <= max_artifact_bytes chunk JARs.

    Returns (manifest_line, [(jar_path, chunk_entry_name), ...], total_size, crc32, sha256).
    """
    prefix, _, basename = info.filename.rpartition("/")
    raw_file = scratch_dir / f"raw-{basename}"
    hasher = hashlib.sha256()
    crc = 0
    total_size = 0
    with source_archive.open(info, "r") as reader, raw_file.open("wb") as writer:
        while True:
            buf = reader.read(4 * 1024 * 1024)
            if not buf:
                break
            hasher.update(buf)
            crc = zlib.crc32(buf, crc)
            total_size += len(buf)
            writer.write(buf)
    crc &= 0xFFFFFFFF
    sha256_hex = hasher.hexdigest()
    if total_size != info.file_size or crc != info.CRC:
        raise ValueError(
            f"Source archive integrity mismatch while reading {info.filename}"
        )

    target_compressed = max(1, int(part_target_bytes * 0.85))
    chunk_count = max(
        2,
        (max(info.compress_size, 1) + target_compressed - 1) // target_compressed,
    )
    while True:
        chunk_raw_size = (total_size + chunk_count - 1) // chunk_count
        if chunk_raw_size <= 0:
            raise ValueError(f"Cannot chunk empty binary {info.filename}")
        produced: list[tuple[Path, str]] = []
        chunk_basenames: list[str] = []
        oversized = False
        with raw_file.open("rb") as reader:
            for idx in range(chunk_count):
                chunk_basename = f"{basename}.part{idx}"
                chunk_entry = f"{prefix}/{chunk_basename}" if prefix else chunk_basename
                jar_path = scratch_dir / f"chunk-{basename}-p{idx}-of-{chunk_count}.jar"
                remaining = min(chunk_raw_size, total_size - idx * chunk_raw_size)
                if remaining <= 0:
                    break
                with zipfile.ZipFile(
                    jar_path,
                    "w",
                    compression=zipfile.ZIP_DEFLATED,
                    compresslevel=6,
                ) as target:
                    manifest_info = zipfile.ZipInfo(
                        "META-INF/MANIFEST.MF", date_time=SPLIT_ZIP_DATE
                    )
                    manifest_info.compress_type = zipfile.ZIP_DEFLATED
                    target.writestr(manifest_info, SPLIT_MANIFEST)
                    out_info = zipfile.ZipInfo(chunk_entry, date_time=SPLIT_ZIP_DATE)
                    out_info.compress_type = zipfile.ZIP_DEFLATED
                    with target.open(
                        out_info, "w", force_zip64=remaining >= zipfile.ZIP64_LIMIT
                    ) as writer:
                        left = remaining
                        while left > 0:
                            buf = reader.read(min(4 * 1024 * 1024, left))
                            if not buf:
                                break
                            writer.write(buf)
                            left -= len(buf)
                if jar_path.stat().st_size > max_artifact_bytes:
                    oversized = True
                    for old_jar, _ in produced:
                        old_jar.unlink(missing_ok=True)
                    jar_path.unlink(missing_ok=True)
                    break
                produced.append((jar_path, chunk_entry))
                chunk_basenames.append(chunk_basename)
        if not oversized:
            raw_file.unlink(missing_ok=True)
            manifest_line = (
                f"{basename}|sha256={sha256_hex}|size={total_size}"
                f"|chunks={','.join(chunk_basenames)}"
            )
            return manifest_line, produced, total_size, crc, sha256_hex
        if chunk_count >= 64:
            raw_file.unlink(missing_ok=True)
            raise ValueError(
                f"Oversized primary binary {info.filename} could not fit under "
                f"{max_artifact_bytes} bytes even after {chunk_count} chunks"
            )
        chunk_count += 1


def _pack_overflow_buckets(
    source_archive: zipfile.ZipFile,
    entries: list[zipfile.ZipInfo],
    scratch_dir: Path,
    prefix: str,
    *,
    max_artifact_bytes: int,
    part_target_bytes: int,
) -> list[tuple[Path, list[zipfile.ZipInfo]]]:
    """Partition overflow entries into deterministic JARs each <= max_artifact_bytes."""
    buckets: list[list[zipfile.ZipInfo]] = []
    current: list[zipfile.ZipInfo] = []
    current_est = 0
    for info in entries:
        est = max(info.compress_size, 1)
        if current and current_est + est > part_target_bytes:
            buckets.append(current)
            current = []
            current_est = 0
        current.append(info)
        current_est += est
    if current:
        buckets.append(current)

    produced: list[tuple[Path, list[zipfile.ZipInfo]]] = []
    queue: list[list[zipfile.ZipInfo]] = list(buckets)
    index = 0
    while queue:
        bucket = queue.pop(0)
        index += 1
        candidate = scratch_dir / f"{prefix}-part-{index}.jar"
        size = _write_split_jar(
            source_archive,
            bucket,
            candidate,
            include_split_manifest=True,
            compresslevel=6,
        )
        if size > max_artifact_bytes:
            size = _write_split_jar(
                source_archive,
                bucket,
                candidate,
                include_split_manifest=True,
                compresslevel=9,
            )
        if size > max_artifact_bytes:
            candidate.unlink(missing_ok=True)
            if len(bucket) <= 1:
                raise ValueError(
                    f"Single entry {bucket[0].filename} compresses to {size} bytes, "
                    f"exceeding Central single-artifact limit {max_artifact_bytes}"
                )
            mid = len(bucket) // 2
            queue.insert(0, bucket[mid:])
            queue.insert(0, bucket[:mid])
            index -= 1
            continue
        produced.append((candidate, bucket))
    return produced


def split_oversized_classifier_jars(
    output: Path,
    ownership: dict[str, list[str]],
    *,
    max_artifact_bytes: int = MAX_CENTRAL_ARTIFACT_BYTES,
    part_target_bytes: int = SPLIT_PART_TARGET_BYTES,
) -> list[dict]:
    """Split any classified native JAR exceeding max_artifact_bytes into primary + -depsN JARs.

    All secondary JARs preserve the exact classpath resource prefix of the primary JAR so
    SharedCompilerRuntime co-locates split runtimes, aliases, and resources into the primary
    JavaCPP cache directory at runtime. JARs <= max_artifact_bytes are left untouched.
    """
    records: list[dict] = []
    candidates = [
        path
        for path in repository_files(output)
        if _is_splittable_classifier_jar(path.relative_to(output))
        and path.stat().st_size > max_artifact_bytes
    ]
    for primary_path in candidates:
        primary_rel = primary_path.relative_to(output)
        primary_key = primary_rel.as_posix()
        original_size = primary_path.stat().st_size
        primary_shards = list(ownership.get(primary_key, []))

        with tempfile.TemporaryDirectory(prefix="dl4j-jar-split-") as temporary:
            scratch = Path(temporary)
            with zipfile.ZipFile(primary_path, "r") as source_archive:
                all_files = [
                    info for info in source_archive.infolist() if not info.is_dir()
                ]
                primary_entries = [
                    info for info in all_files if _is_primary_jar_entry(info.filename)
                ]
                overflow_entries = sorted(
                    (info for info in all_files if not _is_primary_jar_entry(info.filename)),
                    key=lambda item: item.filename,
                )
                chunkable_candidates = sorted(
                    (info for info in primary_entries if _is_chunkable_primary_binary(info.filename)),
                    key=lambda item: (-item.compress_size, item.filename),
                )
                if not overflow_entries and not chunkable_candidates:
                    raise ValueError(
                        f"Oversized classifier JAR {primary_key} ({original_size} bytes) "
                        f"has no splittable secondary runtime/resource entries"
                    )

                primary_est = sum(max(info.compress_size, 1) for info in primary_entries)
                kept_in_primary: list[zipfile.ZipInfo] = []
                remaining_overflow: list[zipfile.ZipInfo] = []
                for info in overflow_entries:
                    est = max(info.compress_size, 1)
                    if primary_est + est <= part_target_bytes:
                        kept_in_primary.append(info)
                        primary_est += est
                    else:
                        remaining_overflow.append(info)
                if overflow_entries and not remaining_overflow:
                    # Uncompressed or re-deflated size pushed the archive over limit; move
                    # the largest overflow entries out to a secondary -deps1 JAR.
                    by_size = sorted(
                        kept_in_primary,
                        key=lambda item: (item.compress_size, item.filename),
                    )
                    remaining_overflow = [by_size.pop()]
                    kept_in_primary = sorted(by_size, key=lambda item: item.filename)

                rebuilt_primary = scratch / "primary.jar"
                primary_written = primary_entries + kept_in_primary
                extra_primary_entries: dict[str, bytes] = {}
                chunked_parts: list[tuple[Path, str]] = []
                chunked_metadata: dict[str, tuple[list[str], int, int, str]] = {}

                if overflow_entries:
                    primary_size = _write_split_jar(
                        source_archive,
                        primary_written,
                        rebuilt_primary,
                        include_split_manifest=False,
                        compresslevel=6,
                    )
                else:
                    primary_size = original_size

                if primary_size > max_artifact_bytes and kept_in_primary:
                    remaining_overflow = sorted(
                        kept_in_primary + remaining_overflow,
                        key=lambda item: item.filename,
                    )
                    kept_in_primary = []
                    primary_written = list(primary_entries)
                    primary_size = _write_split_jar(
                        source_archive,
                        primary_written,
                        rebuilt_primary,
                        include_split_manifest=False,
                        compresslevel=6,
                    )
                if primary_size > max_artifact_bytes:
                    primary_size = _write_split_jar(
                        source_archive,
                        primary_written,
                        rebuilt_primary,
                        include_split_manifest=False,
                        compresslevel=9,
                    )
                if primary_size > max_artifact_bytes and chunkable_candidates:
                    # A single primary native library (e.g. multi-arch CUDA 12.6 libnd4jcuda.so)
                    # exceeds max_artifact_bytes on its own. Chunk it into deterministic .partN
                    # entries across -depsN JARs and emit split-binary-manifest.txt so
                    # SharedCompilerRuntime reassembles it atomically into the JavaCPP cache dir.
                    remaining_primary = list(primary_written)
                    manifest_lines_by_prefix: dict[str, list[str]] = {}
                    for candidate_info in chunkable_candidates:
                        if primary_size <= max_artifact_bytes:
                            break
                        manifest_line, binary_parts, total_size, full_crc, full_sha = (
                            _chunk_oversized_primary_binary(
                                source_archive,
                                candidate_info,
                                scratch,
                                max_artifact_bytes=max_artifact_bytes,
                                part_target_bytes=part_target_bytes,
                            )
                        )
                        remaining_primary = [
                            item
                            for item in remaining_primary
                            if item.filename != candidate_info.filename
                        ]
                        chunked_parts.extend(binary_parts)
                        chunked_metadata[candidate_info.filename] = (
                            [entry_name for _, entry_name in binary_parts],
                            total_size,
                            full_crc,
                            full_sha,
                        )
                        prefix = candidate_info.filename.rpartition("/")[0]
                        manifest_lines_by_prefix.setdefault(prefix, []).append(manifest_line)
                        extra_primary_entries = {}
                        for m_prefix, lines in sorted(manifest_lines_by_prefix.items()):
                            manifest_key = (
                                f"{m_prefix}/{SPLIT_BINARY_MANIFEST_NAME}"
                                if m_prefix
                                else SPLIT_BINARY_MANIFEST_NAME
                            )
                            payload = "\n".join(
                                [
                                    SPLIT_BINARY_MANIFEST_FORMAT,
                                    f"# binary-count={len(lines)}",
                                    *lines,
                                    "",
                                ]
                            ).encode("utf-8")
                            extra_primary_entries[manifest_key] = payload
                        primary_written = remaining_primary
                        primary_size = _write_split_jar(
                            source_archive,
                            primary_written,
                            rebuilt_primary,
                            include_split_manifest=False,
                            compresslevel=6,
                            extra_entries=extra_primary_entries,
                        )
                if primary_size > max_artifact_bytes:
                    raise ValueError(
                        f"Primary classifier JAR {primary_key} still exceeds "
                        f"{max_artifact_bytes} bytes after splitting ({primary_size} bytes)"
                    )

                overflow_parts = (
                    _pack_overflow_buckets(
                        source_archive,
                        remaining_overflow,
                        scratch,
                        primary_path.stem,
                        max_artifact_bytes=max_artifact_bytes,
                        part_target_bytes=part_target_bytes,
                    )
                    if remaining_overflow
                    else []
                )
                parts: list[tuple[Path, object]] = [
                    *[(part_jar, [entry_name]) for part_jar, entry_name in chunked_parts],
                    *overflow_parts,
                ]

                # Fail-closed integrity check: exact union of non-META-INF entries and CRCs,
                # plus exact byte/CRC/SHA-256 reassembly for any chunked primary binary.
                expected_entries = {
                    info.filename: (info.file_size, info.CRC)
                    for info in all_files
                    if not info.filename.startswith("META-INF/")
                    and info.filename not in chunked_metadata
                }
                expected_extra_names = set(extra_primary_entries.keys())
                expected_chunk_names = {
                    chunk_entry
                    for chunk_entries, _, _, _ in chunked_metadata.values()
                    for chunk_entry in chunk_entries
                }
                actual_entries: dict[str, tuple[int, int]] = {}
                chunk_archive_map: dict[str, Path] = {}
                for archive_path in [rebuilt_primary, *(item[0] for item in parts)]:
                    if archive_path.stat().st_size > max_artifact_bytes:
                        raise ValueError(
                            f"Split JAR {archive_path.name} exceeds {max_artifact_bytes} bytes"
                        )
                    with zipfile.ZipFile(archive_path, "r") as check_archive:
                        for info in check_archive.infolist():
                            if info.is_dir() or info.filename.startswith("META-INF/"):
                                continue
                            if info.filename in expected_extra_names:
                                continue
                            if info.filename in expected_chunk_names:
                                if info.filename in chunk_archive_map:
                                    raise ValueError(
                                        f"Duplicate chunk entry across split JARs: {info.filename}"
                                    )
                                chunk_archive_map[info.filename] = archive_path
                                continue
                            if info.filename in actual_entries:
                                raise ValueError(
                                    f"Duplicate entry across split JARs: {info.filename}"
                                )
                            actual_entries[info.filename] = (info.file_size, info.CRC)
                if actual_entries != expected_entries:
                    raise ValueError(
                        f"Split integrity mismatch for {primary_key}: "
                        f"expected {len(expected_entries)} entries, got {len(actual_entries)}"
                    )
                for orig_name, (chunk_entries, exp_size, exp_crc, exp_sha) in chunked_metadata.items():
                    reassembled_hash = hashlib.sha256()
                    reassembled_crc = 0
                    reassembled_size = 0
                    for chunk_entry in chunk_entries:
                        jar_for_chunk = chunk_archive_map.get(chunk_entry)
                        if jar_for_chunk is None:
                            raise ValueError(
                                f"Missing chunk {chunk_entry} for split binary {orig_name}"
                            )
                        with zipfile.ZipFile(jar_for_chunk, "r") as check_archive:
                            with check_archive.open(chunk_entry, "r") as reader:
                                while True:
                                    buf = reader.read(4 * 1024 * 1024)
                                    if not buf:
                                        break
                                    reassembled_hash.update(buf)
                                    reassembled_crc = zlib.crc32(buf, reassembled_crc)
                                    reassembled_size += len(buf)
                    reassembled_crc &= 0xFFFFFFFF
                    if (
                        reassembled_size != exp_size
                        or reassembled_crc != exp_crc
                        or reassembled_hash.hexdigest() != exp_sha
                    ):
                        raise ValueError(
                            f"Chunked binary integrity mismatch for {orig_name}: "
                            f"size={reassembled_size}/{exp_size}, crc={reassembled_crc:#x}/{exp_crc:#x}"
                        )

            # Remove any stale checksum/signature sidecars for the replaced primary JAR.
            for sidecar_suffix in (".asc", ".md5", ".sha1", ".sha256", ".sha512"):
                sidecar = Path(str(primary_path) + sidecar_suffix)
                if sidecar.exists():
                    sidecar.unlink()
                    ownership.pop(sidecar.relative_to(output).as_posix(), None)

            shutil.move(str(rebuilt_primary), primary_path)
            part_records = []
            for idx, (part_tmp, _) in enumerate(parts, start=1):
                part_dest = primary_path.with_name(f"{primary_path.stem}-deps{idx}.jar")
                part_rel = part_dest.relative_to(output).as_posix()
                shutil.move(str(part_tmp), part_dest)
                ownership[part_rel] = list(primary_shards)
                part_records.append(
                    {
                        "path": part_rel,
                        "size": part_dest.stat().st_size,
                        "sha256": digest(part_dest),
                    }
                )
            records.append(
                {
                    "primary": primary_key,
                    "originalSize": original_size,
                    "primarySize": primary_path.stat().st_size,
                    "primarySha256": digest(primary_path),
                    "parts": part_records,
                }
            )
            print(
                f"[dl4j-maven] split oversized classifier {primary_key} "
                f"({original_size} B -> primary {primary_path.stat().st_size} B + "
                f"{len(part_records)} deps JAR(s): "
                + ", ".join(f"{Path(p['path']).name}={p['size']}B" for p in part_records)
                + ")",
                flush=True,
            )
    return records


def merge(
    inputs: list[Path],
    output: Path,
    manifest_path: Path,
    release_version: str,
    commit: str,
    *,
    allow_unclassified_duplicates: bool = False,
    canonical_worker_owners: bool = False,
    allow_absent_owners: bool = False,
) -> dict:
    include = None
    if allow_absent_owners and not canonical_worker_owners:
        raise ValueError("--allow-absent-owners requires --canonical-worker-owners")
    if canonical_worker_owners:
        if allow_unclassified_duplicates:
            raise ValueError("Canonical ownership cannot use first-writer duplicate handling")
        try:
            from .worker_merge import select
        except ImportError:
            from worker_merge import select
        include = select(inputs, release_version, commit, allow_absent_owners=allow_absent_owners)
    output.mkdir(parents=True, exist_ok=True)
    ownership: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="dl4j-central-merge-") as temporary:
        scratch = Path(temporary)
        for source in inputs:
            root = extract_input(source, scratch)
            for restored in restore_embedded_component_poms(root):
                print(
                    "[dl4j-maven] restored embedded component POM "
                    + restored.relative_to(root).as_posix(),
                    flush=True,
                )
            candidates = list(repository_files(root))
            if not candidates:
                raise ValueError(f"Maven shard has no DL4J repository files: {source}")
            source_label = source.name if source.is_file() else source.parent.name
            for path in candidates:
                relative = path.relative_to(root)
                if include is not None and not include(source, relative):
                    continue
                destination = output / relative
                key = relative.as_posix()
                ownership.setdefault(key, []).append(source_label)
                if destination.exists():
                    if digest(destination) != digest(path):
                        reproducible = (include is not None
                                        and _equivalent_duplicate(destination, path))
                        if not (reproducible or (
                            allow_unclassified_duplicates
                            and is_unclassified_coordinate(relative)
                        )):
                            raise ValueError(
                                f"conflicting duplicate Maven path {key} from {source}"
                            )
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    split_records = split_oversized_classifier_jars(output, ownership)
    files = [{"path": path.relative_to(output).as_posix(), "sha256": digest(path), "size": path.stat().st_size, "shards": ownership[path.relative_to(output).as_posix()]} for path in repository_files(output)]
    manifest = {"schemaVersion": 1, "releaseVersion": release_version, "commit": commit, "workloads": ["maven", "sdk"], "files": files}
    if split_records:
        manifest["splitArtifacts"] = split_records
    if canonical_worker_owners:
        manifest['workerSources'] = [
            {'worker': source.parent.name,
             'commit': json.loads((source.parent / 'worker-config.json').read_text())['commit']}
            for source in inputs]
        if allow_absent_owners:
            manifest['classifierOnlyAppend'] = True
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(str(manifest_path) + ".sha256").write_text(f"{digest(manifest_path)}  {manifest_path.name}\n", encoding="ascii")
    return manifest


def verify_release_assets(directory: Path, manifest_path: Path, version: str, commit: str) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("releaseVersion") != version:
        raise ValueError(f"release version mismatch: {manifest.get('releaseVersion')} != {version}")
    if manifest.get("commit") != commit:
        raise ValueError(f"commit mismatch: {manifest.get('commit')} != {commit}")
    if set(manifest.get("workloads", [])) != {"maven", "sdk"}:
        raise ValueError("release manifest must attest both maven and sdk workloads")
    assets = manifest.get("assets", [])
    expected: dict[str, dict] = {}
    for item in assets:
        name = item.get("fileName", "")
        if not name or Path(name).name != name or name in expected:
            raise ValueError(f"invalid or duplicate release asset name: {name!r}")
        expected[name] = item
    maven_assets = [name for name in expected if name.startswith("maven-repository-") and name.endswith(".tar.gz")]
    sdk_assets = [name for name in expected if name.startswith("sdk-assets-") and name.endswith(".tar.gz")]
    if not maven_assets or not sdk_assets:
        raise ValueError("release manifest must contain both Maven repository and SDK asset archives")
    for name, item in expected.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"release asset is missing: {name}")
        if digest(path) != item.get("sha256"):
            raise ValueError(f"release asset checksum mismatch: {name}")
        if path.stat().st_size != item.get("size"):
            raise ValueError(f"release asset size mismatch: {name}")


def _is_classifier_only_component(directory: Path, files: list[Path]) -> bool:
    """Whether a component directory contains only classified release attachments."""
    artifact, artifact_version = directory.parent.name, directory.name
    prefix = f"{artifact}-{artifact_version}-"
    return bool(files) and all(
        path.suffix in {".jar", ".aar", ".war", ".zip"}
        and path.name.startswith(prefix)
        and not path.name.endswith(("-sources.jar", "-javadoc.jar"))
        for path in files
    )


def verify(
    repository: Path,
    manifest_path: Path | None,
    version: str | None,
    commit: str | None,
    *,
    allow_classifier_only: bool = False,
) -> None:
    manifest_allows_classifier_only = False
    if manifest_path:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_allows_classifier_only = bool(manifest.get("classifierOnlyAppend"))
        if version and manifest.get("releaseVersion") != version:
            raise ValueError(f"release version mismatch: {manifest.get('releaseVersion')} != {version}")
        if commit and manifest.get("commit") != commit:
            raise ValueError(f"commit mismatch: {manifest.get('commit')} != {commit}")
        expected = {
            item["path"]: (item["sha256"], item["size"])
            for item in manifest.get("files", [])
        }
        actual = {
            path.relative_to(repository).as_posix(): (
                digest(path),
                path.stat().st_size,
            )
            for path in repository_files(repository)
        }
        if expected != actual:
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            changed = sorted(
                path
                for path in expected.keys() & actual.keys()
                if expected[path] != actual[path]
            )
            raise ValueError(
                f"manifest mismatch; missing={missing}, extra={extra}, changed={changed}"
            )
    version_dirs: dict[Path, list[Path]] = {}
    for path in repository_files(repository):
        if path.name.endswith((".asc", ".md5", ".sha1", ".sha256", ".sha512")):
            continue
        if path.name == "maven-metadata.xml":
            continue
        if version and (path.parent.name != version or version not in path.parts):
            raise ValueError(f"unexpected version path in repository: {path.relative_to(repository)}")
        version_dirs.setdefault(path.parent, []).append(path)
    if not version_dirs:
        raise ValueError("repository contains no publishable components")
    for directory, files in version_dirs.items():
        suffixes = {path.suffix for path in files}
        if ".pom" not in suffixes:
            if (allow_classifier_only or manifest_allows_classifier_only) and _is_classifier_only_component(directory, files):
                continue
            raise ValueError(f"component is missing its POM: {directory.relative_to(repository)}")
        jars = [path for path in files if path.suffix == ".jar"]
        non_metadata_jars = [path for path in jars if not path.name.endswith(("-sources.jar", "-javadoc.jar"))]
        if jars and not non_metadata_jars and not suffixes.intersection({".aar", ".war", ".zip"}):
            raise ValueError(f"component has no main/classifier archive: {directory.relative_to(repository)}")


def verify_release_metadata(repository: Path, *, allow_classifier_only: bool = False) -> None:
    """Check local Central release prerequisites, not full matrix coverage or remote validation.

    Generic shard verification intentionally accepts snapshots and classifier-only
    slices. Those are not evidence that a standalone Central release is complete.
    Metadata may be inherited from parents present in this repository. This is a
    local presence check, not Maven model interpolation or external-parent resolution.
    """
    verify(repository, None, None, None, allow_classifier_only=allow_classifier_only)
    errors: list[str] = []
    projects: dict[Path, ET.Element] = {}
    for path in sorted(repository.rglob("*")):
        if not path.is_file() or path.suffix not in PRIMARY_SUFFIXES:
            continue
        relative = path.relative_to(repository)
        if relative.parts[:3] != ("org", "eclipse", "deeplearning4j"):
            errors.append(f"release artifact outside org.eclipse.deeplearning4j: {relative}")
            continue
        if path.parent.name.endswith("-SNAPSHOT"):
            errors.append(f"SNAPSHOT artifact in release repository: {relative}")
        if path.suffix != ".pom":
            continue
        try:
            project = ET.parse(path).getroot()
        except ET.ParseError as error:
            errors.append(f"invalid POM {relative}: {error}")
            continue
        group = (project.findtext("{*}groupId") or project.findtext("{*}parent/{*}groupId") or "").strip()
        artifact = (project.findtext("{*}artifactId") or "").strip()
        version = (project.findtext("{*}version") or project.findtext("{*}parent/{*}version") or "").strip()
        expected = Path(*group.split(".")) / artifact / version / f"{artifact}-{version}.pom"
        if not group or not artifact or not version or relative != expected:
            errors.append(f"POM coordinates do not match repository path: {relative}")
            continue
        projects[path] = project
        packaging = (project.findtext("{*}packaging") or "jar").strip()
        base = path.parent / f"{artifact}-{version}"
        if packaging in {"jar", "aar", "war"}:
            main = Path(str(base) + f".{packaging}")
            if not main.is_file():
                errors.append(f"missing main artifact: {main.relative_to(repository)}")
        if packaging != "pom":
            for classifier in ("sources", "javadoc"):
                attachment = Path(str(base) + f"-{classifier}.jar")
                if not attachment.is_file():
                    errors.append(f"missing Central {classifier} attachment: {attachment.relative_to(repository)}")
        parent = project.find("{*}parent")
        if parent is not None:
            parent_group = (parent.findtext("{*}groupId") or "").strip()
            parent_artifact = (parent.findtext("{*}artifactId") or "").strip()
            parent_version = (parent.findtext("{*}version") or "").strip()
            if parent_version.endswith("-SNAPSHOT"):
                errors.append(f"SNAPSHOT parent in release POM: {relative}")
            if parent_version == version and (parent_group == "org.eclipse.deeplearning4j" or
                                             parent_group.startswith("org.eclipse.deeplearning4j.")):
                parent_pom = repository / Path(*parent_group.split(".")) / parent_artifact / parent_version / f"{parent_artifact}-{parent_version}.pom"
                if not parent_pom.is_file():
                    errors.append(f"missing same-release parent POM: {parent_pom.relative_to(repository)}")

    for path, project in projects.items():
        relative = path.relative_to(repository)
        ancestry = [project]
        seen = {path}
        parent = project.find("{*}parent")
        while parent is not None:
            group = (parent.findtext("{*}groupId") or "").strip()
            artifact = (parent.findtext("{*}artifactId") or "").strip()
            version = (parent.findtext("{*}version") or "").strip()
            parent_path = repository / Path(*group.split(".")) / artifact / version / f"{artifact}-{version}.pom"
            if parent_path in seen:
                errors.append(f"cyclic parent POM ancestry: {relative}")
                break
            inherited = projects.get(parent_path)
            if inherited is None:
                break
            seen.add(parent_path)
            ancestry.append(inherited)
            parent = inherited.find("{*}parent")

        for field in ("name", "description", "url", "scm/connection", "scm/developerConnection", "scm/url"):
            xpath = "/".join("{*}" + part for part in field.split("/"))
            if not any((ancestor.findtext(xpath) or "").strip() for ancestor in ancestry):
                errors.append(f"missing Central POM {field} in staged ancestry: {relative}")
        for collection, item, fields in (
            ("licenses", "license", ("name", "url")),
            ("developers", "developer", ("name", "id")),
        ):
            entries = next((elements for ancestor in ancestry
                            if (elements := ancestor.findall(f"{{*}}{collection}/{{*}}{item}"))), [])
            valid = bool(entries) and all(
                (all if collection == "licenses" else any)(
                    (entry.findtext("{*}" + field) or "").strip() for field in fields
                ) for entry in entries
            )
            if not valid:
                errors.append(f"missing Central POM {collection} in staged ancestry: {relative}")
    if errors:
        raise ValueError("Central release metadata validation failed:\n" + "\n".join(errors))


def primary_files(repository: Path) -> list[Path]:
    return [
        path
        for path in repository_files(repository)
        if path.suffix in PRIMARY_SUFFIXES and not path.name.endswith(".asc")
    ]


def write_checksums(paths: Iterable[Path]) -> None:
    for path in paths:
        for algorithm in CHECKSUMS:
            Path(str(path) + f".{algorithm}").write_text(
                digest(path, algorithm) + "\n", encoding="ascii"
            )


def render_browse_index(directory: str, children: dict[str, bool]) -> str:
    """Render a small static directory index for object-store browsing."""
    title = "DL4J Maven Repository"
    if directory:
        title += f" / {directory}"
    rows = []
    if directory:
        rows.append('<li><a href="../">../</a></li>')
    for name, is_directory in sorted(children.items(), key=lambda item: (not item[1], item[0].lower())):
        label = name + ("/" if is_directory else "")
        href = urllib.parse.quote(label, safe="/-_.~")
        rows.append(
            f'<li><a href="{html.escape(href, quote=True)}">'
            f"{html.escape(label)}</a></li>"
        )
    listing = "\n".join(rows) or "<li><em>(empty)</em></li>"
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title></head><body>\n"
        f"<h1>{html.escape(title)}</h1>\n<ul>\n{listing}\n</ul>\n"
        "</body></html>\n"
    )


def write_browse_indexes(repository: Path) -> list[Path]:
    """Write index.html in the root and every directory of a Maven tree."""
    files = [
        path
        for path in repository.rglob("*")
        if path.is_file() and path.name != "index.html"
    ]
    directories: set[Path] = {Path(".")}
    children: dict[Path, dict[str, bool]] = {}
    for path in files:
        relative = path.relative_to(repository)
        parent = relative.parent
        directories.add(parent)
        for ancestor in parent.parents:
            directories.add(ancestor)
        children.setdefault(parent, {})[relative.name] = False
        current = parent
        while current != Path("."):
            child = current.name
            parent_of_current = current.parent
            children.setdefault(parent_of_current, {})[child] = True
            current = parent_of_current

    written: list[Path] = []
    for directory in sorted(directories, key=lambda value: value.as_posix()):
        target_directory = repository / directory
        target_directory.mkdir(parents=True, exist_ok=True)
        target = target_directory / "index.html"
        target.write_text(
            render_browse_index(
                "" if directory == Path(".") else directory.as_posix(),
                children.get(directory, {}),
            ),
            encoding="utf-8",
        )
        written.append(target)
    return written


def metadata_element() -> ET.Element:
    ET.register_namespace("", MAVEN_METADATA_NAMESPACE)
    ET.register_namespace("xsi", XML_SCHEMA_INSTANCE_NAMESPACE)
    return ET.Element(
        f"{{{MAVEN_METADATA_NAMESPACE}}}metadata",
        {
            "modelVersion": "1.1.0",
            f"{{{XML_SCHEMA_INSTANCE_NAMESPACE}}}schemaLocation": (
                f"{MAVEN_METADATA_NAMESPACE} {MAVEN_METADATA_SCHEMA}"
            ),
        },
    )


def metadata_child(parent: ET.Element, name: str, value: str | None = None) -> ET.Element:
    child = ET.SubElement(parent, f"{{{MAVEN_METADATA_NAMESPACE}}}{name}")
    child.text = value
    return child


def write_metadata_xml(path: Path, root: ET.Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(
        path, encoding="utf-8", xml_declaration=True, short_empty_elements=True
    )


def snapshot_file_identity(
    path: Path, artifact_id: str, release_version: str
) -> tuple[str, str | None]:
    extension = path.suffix.removeprefix(".")
    stem = path.name[: -(len(extension) + 1)]
    base_name = f"{artifact_id}-{release_version}"
    if stem == base_name:
        return extension, None
    classifier_prefix = base_name + "-"
    if not stem.startswith(classifier_prefix):
        raise ValueError(
            f"Maven artifact name does not match its coordinates: {path.name}"
        )
    classifier = stem[len(classifier_prefix) :]
    if not classifier:
        raise ValueError(f"Maven artifact has an empty classifier: {path.name}")
    return extension, classifier


def write_maven_metadata(
    repository: Path, release_version: str, updated: str | None = None
) -> list[Path]:
    """Write Maven A-level and snapshot V-level metadata with stable filenames."""
    updated = updated or time.strftime("%Y%m%d%H%M%S", time.gmtime())
    try:
        if len(updated) != 14 or not updated.isdigit():
            raise ValueError
        datetime.strptime(updated, "%Y%m%d%H%M%S")
    except ValueError as exc:
        raise ValueError(
            "Maven metadata timestamp must use UTC yyyyMMddHHmmss"
        ) from exc

    components: dict[tuple[str, str, Path], list[Path]] = {}
    for path in primary_files(repository):
        version_dir = path.parent
        if version_dir.name != release_version:
            raise ValueError(
                f"unexpected Maven version directory: {version_dir.relative_to(repository)}"
            )
        artifact_dir = version_dir.parent
        relative_artifact = artifact_dir.relative_to(repository)
        if len(relative_artifact.parts) < 2:
            raise ValueError(
                f"invalid Maven coordinate path: {relative_artifact.as_posix()}"
            )
        group_id = ".".join(relative_artifact.parts[:-1])
        artifact_id = relative_artifact.parts[-1]
        components.setdefault((group_id, artifact_id, version_dir), []).append(path)
    if not components:
        raise ValueError("repository contains no components for Maven metadata")

    metadata_paths: list[Path] = []
    for (group_id, artifact_id, version_dir), artifacts in sorted(
        components.items(), key=lambda item: (item[0][0], item[0][1])
    ):
        artifact_metadata = metadata_element()
        metadata_child(artifact_metadata, "groupId", group_id)
        metadata_child(artifact_metadata, "artifactId", artifact_id)
        artifact_versioning = metadata_child(artifact_metadata, "versioning")
        metadata_child(artifact_versioning, "latest", release_version)
        if not release_version.endswith("-SNAPSHOT"):
            metadata_child(artifact_versioning, "release", release_version)
        versions = metadata_child(artifact_versioning, "versions")
        metadata_child(versions, "version", release_version)
        metadata_child(artifact_versioning, "lastUpdated", updated)
        artifact_metadata_path = version_dir.parent / "maven-metadata.xml"
        write_metadata_xml(artifact_metadata_path, artifact_metadata)
        metadata_paths.append(artifact_metadata_path)

        if release_version.endswith("-SNAPSHOT"):
            version_metadata = metadata_element()
            metadata_child(version_metadata, "groupId", group_id)
            metadata_child(version_metadata, "artifactId", artifact_id)
            metadata_child(version_metadata, "version", release_version)
            versioning = metadata_child(version_metadata, "versioning")
            snapshot = metadata_child(versioning, "snapshot")
            metadata_child(snapshot, "localCopy", "true")
            metadata_child(versioning, "lastUpdated", updated)
            snapshot_versions = metadata_child(versioning, "snapshotVersions")
            identities: set[tuple[str, str | None]] = set()
            for path in sorted(artifacts):
                extension, classifier = snapshot_file_identity(
                    path, artifact_id, release_version
                )
                identity = (extension, classifier)
                if identity in identities:
                    raise ValueError(
                        "duplicate Maven snapshot extension/classifier for "
                        f"{group_id}:{artifact_id}:{release_version}: {identity}"
                    )
                identities.add(identity)
                snapshot_version = metadata_child(
                    snapshot_versions, "snapshotVersion"
                )
                if classifier is not None:
                    metadata_child(snapshot_version, "classifier", classifier)
                metadata_child(snapshot_version, "extension", extension)
                metadata_child(snapshot_version, "value", release_version)
                metadata_child(snapshot_version, "updated", updated)
            version_metadata_path = version_dir / "maven-metadata.xml"
            write_metadata_xml(version_metadata_path, version_metadata)
            metadata_paths.append(version_metadata_path)
    return metadata_paths


def materialize_test_repository(
    inputs: list[Path],
    output: Path,
    manifest_path: Path,
    release_version: str,
    commit: str,
    *,
    metadata_updated: str | None = None,
) -> dict:
    """Merge shards into a checksum-complete, remote-consumable Maven 2 layout."""
    scratch_manifest = manifest_path.with_name(manifest_path.name + ".merge")
    merge(inputs, output, scratch_manifest, release_version, commit)
    verify(output, scratch_manifest, release_version, commit)
    metadata_paths = write_maven_metadata(
        output, release_version, updated=metadata_updated
    )
    write_checksums([*primary_files(output), *metadata_paths])
    files = [
        {
            "path": path.relative_to(output).as_posix(),
            "sha256": digest(path),
            "size": path.stat().st_size,
        }
        for path in repository_files(output)
    ]
    manifest = {
        "schemaVersion": 1,
        "layout": "maven2",
        "releaseVersion": release_version,
        "commit": commit,
        "files": files,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    Path(str(manifest_path) + ".sha256").write_text(
        f"{digest(manifest_path)}  {manifest_path.name}\n", encoding="ascii"
    )
    verify(output, manifest_path, release_version, commit)
    # The Maven tree is also served from object storage, where directory
    # listings are not generated automatically.  Keep a browsable index at
    # the root and at every coordinate directory alongside the normal Maven
    # metadata/checksum files.
    write_browse_indexes(output)
    scratch_manifest.unlink(missing_ok=True)
    Path(str(scratch_manifest) + ".sha256").unlink(missing_ok=True)
    return manifest


def sign_repository(
    repository: Path,
    gpg_executable: str = "gpg",
    *,
    allow_classifier_only: bool = False,
) -> None:
    """Sign a Maven image without imposing Portal bundle size/lifecycle semantics."""
    verify_release_metadata(repository, allow_classifier_only=allow_classifier_only)
    for path in primary_files(repository):
        signature = Path(str(path) + ".asc")
        command = [gpg_executable, "--batch", "--yes", "--armor", "--detach-sign", "--output", str(signature)]
        passphrase = os.environ.get("MAVEN_GPG_PASSPHRASE")
        input_bytes = None
        if passphrase:
            command.extend(["--pinentry-mode", "loopback", "--passphrase-fd", "0"])
            input_bytes = (passphrase + "\n").encode()
        subprocess.run([*command, str(path)], input=input_bytes, check=True)
        write_checksums([path, signature])
    sidecar_suffixes = (".asc", ".md5", ".sha1", ".sha256", ".sha512")
    unsigned: list[str] = []
    for path in repository_files(repository):
        if path.name == "maven-metadata.xml" or path.name.startswith("maven-metadata.xml."):
            continue
        if path.name.endswith(sidecar_suffixes):
            continue
        missing = [
            ext for ext in (".asc", ".md5", ".sha1")
            if not Path(str(path) + ext).is_file()
        ]
        if missing:
            unsigned.append(f"{path.relative_to(repository)} (missing {', '.join(missing)})")
    if unsigned:
        raise ValueError(
            "Unsigned or unchecksummed release artifacts found after signing:\n"
            + "\n".join(unsigned)
        )


def sign_bundle(repository: Path, output: Path, gpg_executable: str = "gpg") -> None:
    sign_repository(repository, gpg_executable)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for path in sorted(repository.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(repository).as_posix())
    if output.stat().st_size >= MAX_BUNDLE_BYTES:
        output.unlink()
        raise ValueError("Central bundle is 1 GB or larger; it cannot be uploaded as one deployment")


def read_remote(url: str) -> bytes | None:
    """Return a remote file's content, or None when the repository does not have it."""
    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # nosec: repository URL from the caller
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def download_remote(url: str, destination: Path) -> str:
    """Stream a remote file to disk and return its SHA-1."""
    result = hashlib.sha1()  # nosec: the checksum Maven repositories publish beside each file
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as stream:  # nosec: repository URL from the caller
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            result.update(chunk)
            stream.write(chunk)
    return result.hexdigest()


def advertised_snapshot_files(metadata: bytes, version: str) -> list[tuple[str, str, str]]:
    """List (classifier, extension, timestamped version) for every file a snapshot index names."""
    release = version[: -len("-SNAPSHOT")]
    timestamped = re.compile(re.escape(release) + r"-[0-9]{8}\.[0-9]{6}-[1-9][0-9]*")
    entries: list[tuple[str, str, str]] = []
    for element in ET.fromstring(metadata).iter():
        if element.tag.rsplit("}", 1)[-1] != "snapshotVersion":
            continue
        fields = {child.tag.rsplit("}", 1)[-1]: (child.text or "").strip() for child in element}
        classifier = fields.get("classifier", "")
        extension = fields.get("extension", "")
        value = fields.get("value", "")
        if classifier and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", classifier):
            raise ValueError(f"snapshot index names an invalid classifier: {classifier!r}")
        if not re.fullmatch(r"[a-z][a-z0-9]*", extension) or not timestamped.fullmatch(value):
            raise ValueError(f"snapshot index entry is malformed: {fields}")
        entries.append((classifier, extension, value))
    return entries


def carry_forward_snapshot_attachments(
    repository: Path,
    version: str,
    url: str,
    artifact_ids: Iterable[str],
    destination: Path,
    *,
    attempts: int = 3,
    retry_delay: float = 2.0,
) -> dict[str, list[tuple[Path, str, str]]]:
    """Fetch the published files of each named component that this repository does not hold.

    A deployment that attaches them puts every classifier of the component into the build it
    creates, so the component's index stays complete when it is rebuilt from that build alone.
    A component this repository does not deploy is left alone.
    """
    carried: dict[str, list[tuple[Path, str, str]]] = {}
    for artifact_id in sorted(set(artifact_ids)):
        poms = [
            pom for pom in repository.rglob(f"{artifact_id}-{version}.pom")
            if pom.parent.name == version and pom.parent.parent.name == artifact_id
        ]
        if not poms:
            continue
        if len(poms) > 1:
            raise ValueError(f"snapshot component {artifact_id} is staged under more than one group")
        version_dir = poms[0].parent
        remote_dir = url.rstrip("/") + "/" + version_dir.relative_to(repository).as_posix()
        metadata = read_remote(f"{remote_dir}/maven-metadata.xml")
        if metadata is None:
            continue
        base = f"{artifact_id}-{version}"
        holds_main = any((version_dir / f"{base}{suffix}").is_file() for suffix in SNAPSHOT_ARTIFACT_SUFFIXES)
        staged_classifiers: set[str] = set()
        for local_path in version_dir.iterdir():
            if not local_path.is_file() or local_path.suffix not in SNAPSHOT_ARTIFACT_SUFFIXES:
                continue
            if local_path.name.startswith(base + "-"):
                staged_classifier = local_path.name[len(base) + 1:-len(local_path.suffix)]
                if staged_classifier:
                    staged_classifiers.add(staged_classifier)
        files: list[tuple[Path, str, str]] = []
        for classifier, extension, value in advertised_snapshot_files(metadata, version):
            if f".{extension}" not in SNAPSHOT_ARTIFACT_SUFFIXES:
                continue
            local_name = f"{base}-{classifier}.{extension}" if classifier else f"{base}.{extension}"
            if (holds_main and not classifier) or (version_dir / local_name).is_file():
                continue
            if classifier:
                # Split overflow parts (-deps1, -deps2, ...) belong strictly to their primary
                # classifier build; never carry forward stale overflow parts when this build
                # replaces that primary classifier (e.g. with fewer split parts or unsplit).
                primary_classifier = re.sub(r"-deps[0-9]+$", "", classifier)
                if primary_classifier != classifier and primary_classifier in staged_classifiers:
                    continue
            remote_name = f"{artifact_id}-{value}" + (f"-{classifier}" if classifier else "") + f".{extension}"
            expected = read_remote(f"{remote_dir}/{remote_name}.sha1")
            if expected is None:
                raise ValueError(f"the snapshot index lists {remote_name} but the repository has no checksum for it")
            expected_sha1 = expected.decode("ascii").split()[0].lower()
            target = destination / artifact_id / local_name
            target.parent.mkdir(parents=True, exist_ok=True)
            actual = ""
            for attempt in range(1, max(1, attempts) + 1):
                try:
                    actual = download_remote(f"{remote_dir}/{remote_name}", target)
                except (urllib.error.URLError, TimeoutError, OSError):
                    if attempt >= attempts:
                        raise
                    if retry_delay > 0:
                        time.sleep(retry_delay * attempt)
                    continue
                if actual == expected_sha1:
                    break
                if attempt < attempts and retry_delay > 0:
                    time.sleep(retry_delay * attempt)
            if actual != expected_sha1:
                raise ValueError(f"carried snapshot file {remote_name} does not match its published SHA-1")
            files.append((target, classifier, extension))
        if files:
            carried[artifact_id] = files
    return carried


def snapshot_deploy_commands(
    repository: Path,
    version: str,
    repository_id: str,
    url: str,
    maven_executable: str = "mvn",
    carried: dict[str, list[tuple[Path, str, str]]] | None = None,
) -> list[list[str]]:
    """Create deploy-file commands for a prebuilt snapshot repository without rebuilding it.

    carried holds, per component, files from carry_forward_snapshot_attachments to attach as well.
    """
    if not version.endswith("-SNAPSHOT"):
        raise ValueError(f"snapshot publication requires a -SNAPSHOT version: {version}")
    commands: list[list[str]] = []
    supported = set(SNAPSHOT_ARTIFACT_SUFFIXES)
    for pom in sorted(repository.rglob(f"*-{version}.pom")):
        if pom.parent.name != version:
            continue
        artifact_id = pom.parent.parent.name
        base = f"{artifact_id}-{version}"
        carried_files = (carried or {}).get(artifact_id, [])
        carried_main = next((path for path, classifier, _ in carried_files if not classifier), None)
        main_files = [pom.parent / f"{base}{suffix}" for suffix in sorted(supported)]
        main = next((path for path in main_files if path.is_file()), carried_main or pom)
        packaging = main.suffix.lstrip(".") if main != pom else "pom"
        attachments: list[tuple[Path, str, str]] = []
        unsupported = []
        for path in sorted(pom.parent.iterdir()):
            if not path.is_file() or path in {pom, main}:
                continue
            if path.name.endswith((".asc", ".md5", ".sha1", ".sha256", ".sha512")):
                continue
            suffix = path.suffix
            if suffix not in supported or not path.name.startswith(base + "-"):
                if suffix in PRIMARY_SUFFIXES:
                    unsupported.append(path.name)
                continue
            classifier = path.name[len(base) + 1:-len(suffix)]
            if not classifier:
                unsupported.append(path.name)
                continue
            attachments.append((path, classifier, suffix.lstrip(".")))
        if unsupported:
            raise ValueError(f"snapshot component {artifact_id} has unsupported prebuilt files: {unsupported}")
        staged = {(classifier, extension) for _, classifier, extension in attachments}
        attachments.extend(sorted(
            (item for item in carried_files if item[1] and (item[1], item[2]) not in staged),
            key=lambda item: (item[1], item[2]),
        ))
        command = [
            maven_executable, "--batch-mode",
            "org.apache.maven.plugins:maven-deploy-plugin:3.1.4:deploy-file",
            f"-DrepositoryId={repository_id}", f"-Durl={url}",
            f"-Dfile={main}", f"-DpomFile={pom}", f"-Dpackaging={packaging}",
            "-DgeneratePom=false", "-DretryFailedDeploymentCount=3",
        ]
        if attachments:
            command.extend((
                "-Dfiles=" + ",".join(str(item[0]) for item in attachments),
                "-Dclassifiers=" + ",".join(item[1] for item in attachments),
                "-Dtypes=" + ",".join(item[2] for item in attachments),
            ))
        commands.append(command)
    if not commands:
        raise ValueError(f"repository contains no deployable {version} snapshot components")
    return commands


def resolve_maven_command(maven_executable: str, os_name: str | None = None) -> list[str]:
    """Resolve Maven's platform launcher into a subprocess-safe command prefix."""
    resolved = shutil.which(maven_executable)
    if not resolved:
        raise FileNotFoundError(f"Maven executable {maven_executable!r} was not found on PATH")
    if (os_name or os.name) == "nt" and Path(resolved).suffix.lower() in {".bat", ".cmd"}:
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", resolved]
    return [resolved]


def deploy_snapshot(
    repository: Path,
    version: str,
    repository_id: str,
    url: str,
    maven_executable: str = "mvn",
    carry_forward: Iterable[str] = (),
) -> None:
    """Deploy a prebuilt snapshot repository; carry_forward names the components whose other
    published classifiers are re-attached (see carry_forward_snapshot_attachments)."""
    with tempfile.TemporaryDirectory(prefix="snapshot-carry-forward-") as temporary:
        carried = carry_forward_snapshot_attachments(repository, version, url, carry_forward, Path(temporary))
        for artifact_id, files in sorted(carried.items()):
            print(json.dumps({
                "snapshotCarriedForward": artifact_id,
                "files": [path.name for path, _, _ in files],
            }), flush=True)
        commands = snapshot_deploy_commands(repository, version, repository_id, url, maven_executable, carried)
        maven_command = resolve_maven_command(maven_executable)
        for index, command in enumerate(commands, start=1):
            command = [*maven_command, *command[1:]]
            print(json.dumps({"snapshotComponent": index, "command": command}), flush=True)
            subprocess.run(command, check=True)


def authorization(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode()
    return f"Bearer {token}"


def request(url: str, auth: str, data: bytes | None = None, method: str = "POST", content_type: str | None = None) -> bytes:
    headers = {"Authorization": auth, "Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=120) as response:
        return response.read()


def upload(bundle: Path, username: str, password: str, automatic: bool, wait_seconds: int) -> str:
    boundary = f"----dl4j-{uuid.uuid4().hex}"
    payload = b"".join((
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"bundle\"; filename=\"{bundle.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
        bundle.read_bytes(),
        f"\r\n--{boundary}--\r\n".encode(),
    ))
    publishing_type = "AUTOMATIC" if automatic else "USER_MANAGED"
    url = "https://central.sonatype.com/api/v1/publisher/upload?" + urllib.parse.urlencode({"name": bundle.stem, "publishingType": publishing_type})
    auth = authorization(username, password)
    deployment_id = request(url, auth, payload, content_type=f"multipart/form-data; boundary={boundary}").decode().strip()
    deadline = time.time() + wait_seconds
    while True:
        status_raw = request("https://central.sonatype.com/api/v1/publisher/status?" + urllib.parse.urlencode({"id": deployment_id}), auth)
        status = json.loads(status_raw)
        state = status.get("deploymentState")
        print(json.dumps(status, sort_keys=True))
        if state in {"PUBLISHED", "VALIDATED"}:
            return deployment_id
        if state == "FAILED":
            raise RuntimeError(f"Central deployment failed: {status}")
        if time.time() >= deadline:
            raise TimeoutError(f"Central deployment {deployment_id} remained in {state}")
        time.sleep(10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    merge_cmd = sub.add_parser("merge")
    merge_cmd.add_argument("--input", type=Path, action="append", required=True)
    merge_cmd.add_argument("--output", type=Path, required=True)
    merge_cmd.add_argument("--manifest", type=Path, required=True)
    merge_cmd.add_argument("--release-version", required=True)
    merge_cmd.add_argument("--commit", required=True)
    merge_cmd.add_argument("--canonical-worker-owners", action="store_true")
    merge_cmd.add_argument(
        "--allow-absent-owners",
        action="store_true",
        help="Omit POM and unclassified/metadata archives for owned components whose canonical owner is uploaded separately",
    )
    merge_cmd.add_argument(
        "--allow-unclassified-duplicates",
        action="store_true",
        help="Prefer the first independently-built copy of duplicate main artifacts",
    )
    materialize_cmd = sub.add_parser("materialize-test-repository")
    materialize_cmd.add_argument("--input", type=Path, action="append", required=True)
    materialize_cmd.add_argument("--output", type=Path, required=True)
    materialize_cmd.add_argument("--manifest", type=Path, required=True)
    materialize_cmd.add_argument("--release-version", required=True)
    materialize_cmd.add_argument("--commit", required=True)
    assets_cmd = sub.add_parser("verify-release-assets")
    assets_cmd.add_argument("--directory", type=Path, required=True)
    assets_cmd.add_argument("--manifest", type=Path, required=True)
    assets_cmd.add_argument("--release-version", required=True)
    assets_cmd.add_argument("--commit", required=True)
    verify_cmd = sub.add_parser("verify")
    verify_cmd.add_argument("--repository", type=Path, required=True)
    verify_cmd.add_argument("--manifest", type=Path)
    verify_cmd.add_argument("--release-version")
    verify_cmd.add_argument("--commit")
    verify_cmd.add_argument("--release-metadata", action="store_true",
                            help="Also require local Central release metadata and same-release parent POMs")
    verify_cmd.add_argument("--allow-classifier-only", action="store_true",
                            help="Allow component directories that contain only classified release attachments (OPEN staging append)")
    sign_cmd = sub.add_parser("sign-bundle")
    sign_cmd.add_argument("--repository", type=Path, required=True)
    sign_cmd.add_argument("--output", type=Path, required=True)
    sign_cmd.add_argument("--gpg-executable", default="gpg")
    upload_cmd = sub.add_parser("upload")
    upload_cmd.add_argument("--bundle", type=Path, required=True)
    upload_cmd.add_argument("--automatic", action="store_true")
    upload_cmd.add_argument("--wait-seconds", type=int, default=3600)
    snapshot_cmd = sub.add_parser("deploy-snapshot")
    snapshot_cmd.add_argument("--repository", type=Path, required=True)
    snapshot_cmd.add_argument("--release-version", required=True)
    snapshot_cmd.add_argument("--repository-id", default="central-portal-snapshots")
    snapshot_cmd.add_argument("--url", default="https://central.sonatype.com/repository/maven-snapshots/")
    snapshot_cmd.add_argument("--maven-executable", default="mvn")
    snapshot_cmd.add_argument(
        "--carry-forward",
        action="append",
        metavar="ARTIFACT_ID",
        help="Component whose other published classifiers are re-attached to this deployment; "
             f"repeatable, default {', '.join(SNAPSHOT_CARRY_FORWARD)}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "merge":
        merge(
            args.input,
            args.output,
            args.manifest,
            args.release_version,
            args.commit,
            allow_unclassified_duplicates=args.allow_unclassified_duplicates,
            canonical_worker_owners=args.canonical_worker_owners,
            allow_absent_owners=args.allow_absent_owners,
        )
    elif args.command == "materialize-test-repository":
        materialize_test_repository(args.input, args.output, args.manifest, args.release_version, args.commit)
    elif args.command == "verify-release-assets":
        verify_release_assets(args.directory, args.manifest, args.release_version, args.commit)
    elif args.command == "verify":
        verify(
            args.repository,
            args.manifest,
            args.release_version,
            args.commit,
            allow_classifier_only=args.allow_classifier_only,
        )
        if args.release_metadata:
            verify_release_metadata(args.repository, allow_classifier_only=args.allow_classifier_only)
    elif args.command == "sign-bundle":
        sign_bundle(args.repository, args.output, args.gpg_executable)
    elif args.command == "upload":
        username = os.environ.get("CENTRAL_SONATYPE_TOKEN_USERNAME")
        password = os.environ.get("CENTRAL_SONATYPE_TOKEN_PASSWORD")
        if not username or not password:
            raise SystemExit("CENTRAL_SONATYPE_TOKEN_USERNAME and CENTRAL_SONATYPE_TOKEN_PASSWORD are required")
        deployment_id = upload(args.bundle, username, password, args.automatic, args.wait_seconds)
        print(deployment_id)
    elif args.command == "deploy-snapshot":
        if not os.environ.get("CENTRAL_SONATYPE_TOKEN_USERNAME") or not os.environ.get("CENTRAL_SONATYPE_TOKEN_PASSWORD"):
            raise SystemExit("CENTRAL_SONATYPE_TOKEN_USERNAME and CENTRAL_SONATYPE_TOKEN_PASSWORD are required")
        deploy_snapshot(
            args.repository,
            args.release_version,
            args.repository_id,
            args.url,
            args.maven_executable,
            SNAPSHOT_CARRY_FORWARD if args.carry_forward is None else args.carry_forward,
        )


if __name__ == "__main__":
    main()

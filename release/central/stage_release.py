#!/usr/bin/env python3
"""Modular, resumable CLI orchestrator for Sonatype Central OPEN staging releases.

Drives ``.github/workflows/build-deploy-cross-platform.yml`` across independent
per-backend staging lanes using a persisted JSON release plan so operators can:

- Open fresh OSSRH compatibility staging repositories per lane (or bind an
  existing OPEN repository via ``set-repo`` to top up / update it).
- Upload already-built native/mobile worker artifacts or Java modules cleanly
  with ``excludeArtifacts``, ``onlyArtifacts``, and ``skipPublished=true``
  while strictly obeying GitHub Actions' per-repository concurrency group.
- Resume from any failure or selectively rerun individual lanes/steps without
  rebuilding any native binaries.
- Guard against Sonatype Central Portal's ~2 GiB single-deployment bundle cap
  before transferring a lane with ``stage-portal`` (always ``user_managed`` or
  ``portal_api`` — NEVER ``automatic``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


SCHEMA_VERSION = 1
DEFAULT_WORKFLOW = "build-deploy-cross-platform.yml"
DEFAULT_PROFILE = "org.eclipse.deeplearning4j"
DEFAULT_PORTAL_MAX_SIZE_MB = 1800.0
PORTAL_URL = "https://central.sonatype.com/publishing/deployments"
ALLOWED_PUBLISHING_TYPES = ("user_managed", "portal_api")

_UPLOADED_MB_RE = re.compile(
    r"\[ossrh:upload\]\s+\[3/3\]\s+Completed upload into '[^']+' in \d+s "
    r"\(\d+ files,\s*([0-9]+(?:\.[0-9]+)?)\s*MB;"
)
_SKIPPED_EMPTY_RE = re.compile(
    r"\[ossrh:upload\]\s+\[3/3\]\s+No artifacts remain after filtering"
)

_DISPATCH_LOCK = threading.Lock()
_PLAN_LOCK = threading.Lock()


def _log(tag: str, message: str) -> None:
    print(f"[stage-release:{tag}] {message}", flush=True)


def load_plan(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "lanes" not in data:
        raise ValueError(f"Invalid release plan JSON: {path}")
    return data


def save_plan(path: Path, plan: dict[str, Any]) -> None:
    with _PLAN_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def build_default_plan(
    release_version: str,
    ref: str,
    *,
    profile: str = DEFAULT_PROFILE,
    workflow: str = DEFAULT_WORKFLOW,
    portal_max_size_mb: float = DEFAULT_PORTAL_MAX_SIZE_MB,
    runs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create a modular split-lane release plan for a DL4J release version."""
    r = runs or {}

    def _step(
        step_id: str,
        kind: str,
        source_run_id: str = "",
        artifact_pattern: str = "release-worker-*",
        **extra: Any,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": step_id,
            "kind": kind,
            "sourceRunId": source_run_id,
            "artifactPattern": artifact_pattern,
            "status": "pending",
            "lastRunId": None,
            "uploadedMb": None,
        }
        entry.update(extra)
        return entry

    def _join(*keys: str) -> str:
        vals = [r.get(k, "").strip() for k in keys if r.get(k, "").strip()]
        return ",".join(vals)

    lanes: dict[str, dict[str, Any]] = {
        "java": {
            "description": "Pure-Java modules and all reactor parent POMs (javaOnly=1)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "libtokenizers,tokenizers-native-preset,tokenizers-native",
            "onlyArtifacts": "",
            "skipPublished": True,
            "steps": [
                _step("java-only", "java-only", artifact_pattern=""),
            ],
        },
        "tokenizers": {
            "description": "Native tokenizers (libtokenizers, tokenizers-native-preset, tokenizers-native for Linux x86_64/arm64, Windows, macOS, ~35 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "",
            "onlyArtifacts": "libtokenizers,tokenizers-native-preset,tokenizers-native",
            "skipPublished": True,
            "steps": [
                _step("linux-x86_64", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64"),
                _step("linux-arm64", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64"),
                _step("win-x86_64", "publish-staged", r.get("windows-x86_64-cpu", ""), "release-worker-windows-x86_64"),
                _step("mac-arm64", "publish-staged", r.get("mac-arm64-cpu", ""), "release-worker-macos-14-arm64"),
            ],
        },
        "vulkan-tpu-hexagon": {
            "description": "Vulkan (all 6 platforms incl. android-arm64-vulkan) + TPU + Hexagon (~550 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "",
            "skipPublished": True,
            "steps": [
                _step("vulkan-desktop-5x", "publish-staged", _join("vulkan", "vulkan-mlir")),
                _step("vulkan-android", "publish-staged", r.get("android-arm64", ""), "release-worker-android-arm64-vulkan"),
                _step("tpu", "publish-staged", r.get("tpu", "")),
                _step("hexagon", "publish-staged", r.get("hexagon", "")),
            ],
        },
        "cuda-13.5": {
            "description": "CUDA 13.5 windows-arm64 (~1.17 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "",
            "skipPublished": True,
            "steps": [
                _step("win-arm64-base", "publish-staged", r.get("windows-arm64-cuda-13.5", ""), "release-worker-windows-arm64-cuda-13-5"),
                _step("win-arm64-compile", "publish-staged", r.get("windows-arm64-cuda-13.5", ""), "release-worker-windows-arm64-cuda-13-5-compile"),
            ],
        },
        "sdx-aot": {
            "description": "sdx-aot Android + iOS XCFramework archives (~1.19 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "",
            "onlyArtifacts": "sdx-aot",
            "skipPublished": True,
            "steps": [
                _step("mobile-android-sdx", "mobile-android-sdx", r.get("mobile-android-sdx", ""), ""),
                _step("mobile-ios-sdx", "mobile-ios-sdx", r.get("mobile-ios-sdx", ""), "mobile-ios-sdx-arm64", onlyArtifacts="sdx-aot"),
            ],
        },
        "nd4j-sdx": {
            "description": "nd4j-sdx (all desktop CPU/Vulkan/CUDA/ZLUDA + Android AARs, ~50 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "",
            "onlyArtifacts": "nd4j-sdx",
            "skipPublished": True,
            "steps": [
                _step("cpu-linux-x86_64-canonical", "publish-staged", _join("linux-x86_64-cpu", "linux-x86_64-compat")),
                _step("mobile-android-sdx", "mobile-android-sdx", r.get("mobile-android-sdx", ""), ""),
                _step("cpu-arm64-win-mac", "publish-staged", _join("linux-arm64-cpu", "windows-x86_64-cpu", "mac-arm64-cpu")),
                _step("android-and-vulkan", "publish-staged", _join("android-arm64", "android-x86_64", "vulkan", "vulkan-mlir")),
                _step("cuda-12.9-linux", "publish-staged", r.get("linux-x86_64-cuda-12.9", "")),
                _step("cuda-12.9-win", "publish-staged", r.get("windows-x86_64-cuda-12.9", "")),
                _step("cuda-13.1-linux", "publish-staged", r.get("linux-x86_64-cuda-13.1", "")),
                _step("cuda-13.1-win", "publish-staged", r.get("windows-x86_64-cuda-13.1", "")),
                _step("cuda-12.6-linux-base", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6"),
                _step("cuda-12.6-linux-c", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6-c*"),
                _step("cuda-12.6-win-base", "publish-staged", r.get("windows-x86_64-cuda-12.6", ""), "release-worker-windows-x86_64-cuda-12-6"),
                _step("cuda-12.6-win-c", "publish-staged", r.get("windows-x86_64-cuda-12.6", ""), "release-worker-windows-x86_64-cuda-12-6-c*"),
                _step("zluda-win-3x", "publish-staged", r.get("zluda", ""), "release-worker-windows-x86_64-cuda-12.9-zluda-*"),
                _step("zluda-linux-10", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-10.0.0*"),
                _step("zluda-linux-624-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4"),
                _step("zluda-linux-624-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4-compile"),
                _step("zluda-linux-724-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4"),
                _step("zluda-linux-724-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4-compile"),
            ],
        },
        "cuda-12.9-base": {
            "description": "CUDA 12.9 base (Linux + Windows + preset/common/platform, ~1.23 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.9,nd4j-cuda-12.9-preset,nd4j-cuda-12.9-backend-common,nd4j-cuda-12.9-platform",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-base", "publish-staged", r.get("linux-x86_64-cuda-12.9", ""), "release-worker-linux-x86_64-cuda-12-9"),
                _step("win-base", "publish-staged", r.get("windows-x86_64-cuda-12.9", ""), "release-worker-windows-x86_64-cuda-12-9"),
            ],
        },
        "cuda-12.9-cudnn": {
            "description": "CUDA 12.9 cuDNN helper (nd4j-cuda-12.9-cudnn Linux + Windows, ~1.23 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.9-cudnn*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-cudnn", "publish-staged", r.get("linux-x86_64-cuda-12.9", ""), "release-worker-linux-x86_64-cuda-12-9-cudnn"),
                _step("win-cudnn", "publish-staged", r.get("windows-x86_64-cuda-12.9", ""), "release-worker-windows-x86_64-cuda-12-9-cudnn"),
            ],
        },
        "cuda-12.9-compile": {
            "description": "CUDA 12.9 compile helper (nd4j-cuda-12.9-compile Linux + Windows, ~1.24 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.9-compile*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-compile", "publish-staged", r.get("linux-x86_64-cuda-12.9", ""), "release-worker-linux-x86_64-cuda-12-9-compile"),
                _step("win-compile", "publish-staged", r.get("windows-x86_64-cuda-12.9", ""), "release-worker-windows-x86_64-cuda-12-9-compile"),
            ],
        },
        "cuda-13.1-base": {
            "description": "CUDA 13.1 base (Linux x86_64/arm64 + Windows + preset/common/platform, ~1.35 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-13.1,nd4j-cuda-13.1-preset,nd4j-cuda-13.1-backend-common,nd4j-cuda-13.1-platform",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-arm64-base", "publish-staged", r.get("linux-arm64-cuda-13.1", ""), "release-worker-linux-arm64-cuda-13-1"),
                _step("linux-x86_64-base", "publish-staged", r.get("linux-x86_64-cuda-13.1", ""), "release-worker-linux-x86_64-cuda-13-1"),
                _step("win-base", "publish-staged", r.get("windows-x86_64-cuda-13.1", ""), "release-worker-windows-x86_64-cuda-13-1"),
            ],
        },
        "cuda-13.1-cudnn": {
            "description": "CUDA 13.1 cuDNN helper (nd4j-cuda-13.1-cudnn Linux x86_64/arm64 + Windows, ~1.35 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-13.1-cudnn*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-arm64-cudnn", "publish-staged", r.get("linux-arm64-cuda-13.1", ""), "release-worker-linux-arm64-cuda-13-1-cudnn"),
                _step("linux-x86_64-cudnn", "publish-staged", r.get("linux-x86_64-cuda-13.1", ""), "release-worker-linux-x86_64-cuda-13-1-cudnn"),
                _step("win-cudnn", "publish-staged", r.get("windows-x86_64-cuda-13.1", ""), "release-worker-windows-x86_64-cuda-13-1-cudnn"),
            ],
        },
        "cuda-13.1-compile": {
            "description": "CUDA 13.1 compile helper (nd4j-cuda-13.1-compile Linux x86_64/arm64 + Windows, ~1.40 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-13.1-compile*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-arm64-compile", "publish-staged", r.get("linux-arm64-cuda-13.1", ""), "release-worker-linux-arm64-cuda-13-1-compile"),
                _step("linux-x86_64-compile", "publish-staged", r.get("linux-x86_64-cuda-13.1", ""), "release-worker-linux-x86_64-cuda-13-1-compile"),
                _step("win-compile", "publish-staged", r.get("windows-x86_64-cuda-13.1", ""), "release-worker-windows-x86_64-cuda-13-1-compile"),
            ],
        },
        "cpu-base": {
            "description": "CPU nd4j-native base (all 8 OSes/arches + preset/common/platform, ~1.15 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,sdx-aot,nd4j-vulkan*",
            "onlyArtifacts": "nd4j-native,nd4j-native-preset,nd4j-cpu-backend-common,nd4j-native-platform,nd4j-presets-common",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-x86_64-base", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64"),
                _step("linux-x86_64-compat", "publish-staged", r.get("linux-x86_64-compat", ""), "release-worker-*"),
                _step("linux-arm64-base", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64"),
                _step("win-base", "publish-staged", r.get("windows-x86_64-cpu", ""), "release-worker-windows-x86_64"),
                _step("mac-base", "publish-staged", r.get("mac-arm64-cpu", ""), "release-worker-macos-14-arm64"),
                _step("android-base", "publish-staged", _join("android-arm64", "android-x86_64"), "release-worker-android-*"),
                _step("ios-arm64", "mobile-ios-sdx", r.get("mobile-ios-sdx", ""), "mobile-ios-sdx-arm64", onlyArtifacts="nd4j-native", excludeArtifacts=""),
            ],
        },
        "cpu-avx2-avx512": {
            "description": "CPU AVX2 + AVX512 helpers (nd4j-native-avx2, nd4j-native-avx512, ~620 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-native-avx2,nd4j-native-avx512",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-x86_64-avx", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64-avx*"),
                _step("win-x86_64-avx", "publish-staged", r.get("windows-x86_64-cpu", ""), "release-worker-windows-x86_64-avx*"),
            ],
        },
        "cpu-onednn": {
            "description": "CPU oneDNN helper (nd4j-native-onednn Linux x86_64/arm64 + Windows, ~1.10 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-native-onednn",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-x86_64-onednn", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64-onednn*"),
                _step("win-x86_64-onednn", "publish-staged", r.get("windows-x86_64-cpu", ""), "release-worker-windows-x86_64-onednn*"),
                _step("linux-arm64-onednn", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64-onednn"),
            ],
        },
        "cpu-armcompute-mps": {
            "description": "CPU ARM Compute + Apple MPS helpers (nd4j-native-armcompute, nd4j-native-mps, ~800 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-native-armcompute,nd4j-native-mps",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-arm64-armcompute", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64-armcompute*"),
                _step("mac-arm64-mps", "publish-staged", r.get("mac-arm64-cpu", ""), "release-worker-macos-14-arm64-mps*"),
            ],
        },
        "cpu-compile": {
            "description": "CPU compile helper (nd4j-native-compile Linux/Win/arm64/macOS, ~1.05 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-native-compile",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-x86_64-compile", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64-compile"),
                _step("win-x86_64-compile", "publish-staged", r.get("windows-x86_64-cpu", ""), "release-worker-windows-x86_64-compile"),
                _step("linux-arm64-compile", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64-compile"),
                _step("mac-arm64-compile", "publish-staged", r.get("mac-arm64-cpu", ""), "release-worker-macos-14-arm64-compile"),
            ],
        },
        "cpu-compile-ext": {
            "description": "CPU extended compile helpers (compile-avx2, compile-avx512, onednn-compile, ~1.00 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-native-compile-avx2,nd4j-native-compile-avx512,nd4j-native-onednn-compile",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-x86_64-compile-avx", "publish-staged", r.get("linux-x86_64-cpu", ""), "release-worker-linux-x86_64-compile-avx*"),
                _step("linux-arm64-onednn-compile", "publish-staged", r.get("linux-arm64-cpu", ""), "release-worker-linux-arm64-onednn-compile"),
            ],
        },
        "cuda-12.6-win-and-base": {
            "description": "CUDA 12.6 Java/preset/platform + Windows base (nd4j-cuda-12.6-windows-x86_64, ~1.00 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6,nd4j-cuda-12.6-preset,nd4j-cuda-12.6-backend-common,nd4j-cuda-12.6-platform,nd4j-cuda-12.6-windows-x86_64,nd4j-cuda-12.6-windows-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-base-meta", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6", onlyArtifacts="nd4j-cuda-12.6,nd4j-cuda-12.6-preset,nd4j-cuda-12.6-backend-common,nd4j-cuda-12.6-platform"),
                _step("win-base", "publish-staged", r.get("windows-x86_64-cuda-12.6", ""), "release-worker-windows-x86_64-cuda-12-6", onlyArtifacts="nd4j-cuda-12.6-windows-x86_64,nd4j-cuda-12.6-windows-x86_64-deps*"),
            ],
        },
        "cuda-12.6-linux": {
            "description": "CUDA 12.6 Linux base (nd4j-cuda-12.6-linux-x86_64 + deps, ~1.24 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6-linux-x86_64,nd4j-cuda-12.6-linux-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-base", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6"),
            ],
        },
        "cuda-12.6-cudnn-linux": {
            "description": "CUDA 12.6 Linux cuDNN (nd4j-cuda-12.6-cudnn-linux-x86_64 + deps, ~1.24 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6-cudnn-linux-x86_64,nd4j-cuda-12.6-cudnn-linux-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-cudnn", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6-cudnn"),
            ],
        },
        "cuda-12.6-cudnn-win": {
            "description": "CUDA 12.6 Windows cuDNN (nd4j-cuda-12.6-cudnn-windows-x86_64 + deps, ~0.99 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6-cudnn-windows-x86_64,nd4j-cuda-12.6-cudnn-windows-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("win-cudnn", "publish-staged", r.get("windows-x86_64-cuda-12.6", ""), "release-worker-windows-x86_64-cuda-12-6-cudnn"),
            ],
        },
        "cuda-12.6-compile-linux": {
            "description": "CUDA 12.6 Linux compile (nd4j-cuda-12.6-compile-linux-x86_64 + deps, ~1.32 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6-compile-linux-x86_64,nd4j-cuda-12.6-compile-linux-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-compile", "publish-staged", r.get("linux-x86_64-cuda-12.6", ""), "release-worker-linux-x86_64-cuda-12-6-compile"),
            ],
        },
        "cuda-12.6-compile-win": {
            "description": "CUDA 12.6 Windows compile (nd4j-cuda-12.6-compile-windows-x86_64 + deps, ~0.99 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx",
            "onlyArtifacts": "nd4j-cuda-12.6-compile-windows-x86_64,nd4j-cuda-12.6-compile-windows-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("win-compile", "publish-staged", r.get("windows-x86_64-cuda-12.6", ""), "release-worker-windows-x86_64-cuda-12-6-compile"),
            ],
        },
        "zluda-base": {
            "description": "ZLUDA 12.9 base Java & platform metadata (nd4j-zluda-12.9 + nd4j-zluda-12.9-platform, ~1 MB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9,nd4j-zluda-12.9-platform",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-724-base-meta", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4"),
            ],
        },
        "zluda-win-and-base": {
            "description": "ZLUDA 12.9 Windows ROCm 6.2.4/7.2.4/10.0.0 (~1.70 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-*-windows-x86_64*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("win-3x", "publish-staged", r.get("zluda", ""), "release-worker-windows-x86_64-cuda-12.9-zluda-*"),
            ],
        },
        "zluda-linux-10-base": {
            "description": "ZLUDA 12.9 Linux ROCm 10.0.0 base (~1.05 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-10.0.0-linux-x86_64,nd4j-zluda-12.9-rocm-10.0.0-linux-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-10-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-10.0.0"),
            ],
        },
        "zluda-linux-10-compile": {
            "description": "ZLUDA 12.9 Linux ROCm 10.0.0 compile (~1.15 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-10.0.0-compile-linux-x86_64,nd4j-zluda-12.9-rocm-10.0.0-compile-linux-x86_64-deps*",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-10-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-10.0.0-compile"),
            ],
        },
        "zluda-linux-624-base-p1": {
            "description": "ZLUDA 12.9 Linux ROCm 6.2.4 base part 1 (primary + deps1, ~1.20 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-6.2.4-linux-x86_64,nd4j-zluda-12.9-rocm-6.2.4-linux-x86_64-deps1",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-624-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4"),
            ],
        },
        "zluda-linux-624-base-p2": {
            "description": "ZLUDA 12.9 Linux ROCm 6.2.4 base part 2 (deps2..deps4, ~1.60 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-6.2.4-linux-x86_64-deps2,nd4j-zluda-12.9-rocm-6.2.4-linux-x86_64-deps3,nd4j-zluda-12.9-rocm-6.2.4-linux-x86_64-deps4",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-624-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4"),
            ],
        },
        "zluda-linux-624-compile-p1": {
            "description": "ZLUDA 12.9 Linux ROCm 6.2.4 compile part 1 (primary + deps1, ~1.20 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-6.2.4-compile-linux-x86_64,nd4j-zluda-12.9-rocm-6.2.4-compile-linux-x86_64-deps1",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-624-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4-compile"),
            ],
        },
        "zluda-linux-624-compile-p2": {
            "description": "ZLUDA 12.9 Linux ROCm 6.2.4 compile part 2 (deps2..deps4, ~1.60 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-6.2.4-compile-linux-x86_64-deps2,nd4j-zluda-12.9-rocm-6.2.4-compile-linux-x86_64-deps3,nd4j-zluda-12.9-rocm-6.2.4-compile-linux-x86_64-deps4",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-624-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-6.2.4-compile"),
            ],
        },
        "zluda-linux-724-base-p1": {
            "description": "ZLUDA 12.9 Linux ROCm 7.2.4 base part 1 (primary + deps1, ~1.20 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64,nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64-deps1",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-724-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4"),
            ],
        },
        "zluda-linux-724-base-p2": {
            "description": "ZLUDA 12.9 Linux ROCm 7.2.4 base part 2 (deps2..deps4, ~1.60 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64-deps2,nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64-deps3,nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64-deps4",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-724-base", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4"),
            ],
        },
        "zluda-linux-724-compile-p1": {
            "description": "ZLUDA 12.9 Linux ROCm 7.2.4 compile part 1 (primary + deps1, ~1.20 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64,nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64-deps1",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-724-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4-compile"),
            ],
        },
        "zluda-linux-724-compile-p2": {
            "description": "ZLUDA 12.9 Linux ROCm 7.2.4 compile part 2 (deps2..deps4, ~1.60 GB)",
            "stagingRepositoryId": None,
            "portalDeploymentId": None,
            "portalState": None,
            "excludeArtifacts": "nd4j-sdx,nd4j-cuda-12.9*",
            "onlyArtifacts": "nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64-deps2,nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64-deps3,nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64-deps4",
            "skipPublished": True,
            "splitHelpers": True,
            "steps": [
                _step("linux-724-compile", "publish-staged", r.get("zluda", ""), "release-worker-linux-x86_64-cuda-12.9-zluda-rocm-7.2.4-compile"),
            ],
        },
    }

    return {
        "schemaVersion": SCHEMA_VERSION,
        "releaseVersion": release_version,
        "ref": ref,
        "workflow": workflow,
        "stagingProfileId": profile,
        "portalMaxSizeMb": portal_max_size_mb,
        "lanes": lanes,
    }


def _select_lanes(plan: dict[str, Any], requested: list[str] | None) -> list[str]:
    lanes = plan["lanes"]
    if not requested:
        return list(lanes.keys())
    unknown = [name for name in requested if name not in lanes]
    if unknown:
        raise ValueError(f"Unknown lane(s): {', '.join(unknown)}. Available: {', '.join(lanes.keys())}")
    return requested


def _effective_filter(lane: dict[str, Any], step: dict[str, Any]) -> tuple[str, str, bool, bool]:
    exclude = step.get("excludeArtifacts")
    if exclude is None:
        exclude = lane.get("excludeArtifacts", "")
    only = step.get("onlyArtifacts")
    if only is None:
        only = lane.get("onlyArtifacts", "")
    skip_pub = step.get("skipPublished")
    if skip_pub is None:
        skip_pub = lane.get("skipPublished", True)
    split_helpers = step.get("splitHelpers")
    if split_helpers is None:
        split_helpers = lane.get("splitHelpers", False)
    return str(exclude or ""), str(only or ""), bool(skip_pub), bool(split_helpers)


def build_open_command(plan: dict[str, Any]) -> list[str]:
    staging = json.dumps(
        {"action": "open", "stagingProfileId": plan["stagingProfileId"]},
        separators=(",", ":"),
    )
    return [
        "gh", "workflow", "run", plan["workflow"],
        "--ref", plan["ref"],
        "-f", f"releaseVersion={plan['releaseVersion']}",
        "-f", "deployToReleaseStaging=1",
        "-f", "dryRun=false",
        "-f", f"staging={staging}",
    ]


def build_upload_command(plan: dict[str, Any], lane_name: str, step: dict[str, Any], *, dry_run: bool = False) -> list[str]:
    lane = plan["lanes"][lane_name]
    repo_id = lane.get("stagingRepositoryId")
    if not repo_id:
        if dry_run:
            repo_id = f"<open-repo-for-{lane_name}>"
        else:
            raise ValueError(f"Lane '{lane_name}' has no stagingRepositoryId; run 'open' or 'set-repo' first")
    exclude, only, skip_pub, split_helpers = _effective_filter(lane, step)
    staging_obj: dict[str, Any] = {
        "action": "none",
        "stagingProfileId": plan["stagingProfileId"],
        "stagingRepositoryId": repo_id,
        "skipPublished": "true" if skip_pub else "false",
    }
    if split_helpers:
        staging_obj["splitHelpers"] = "true"
    if exclude:
        staging_obj["excludeArtifacts"] = exclude
    if only:
        staging_obj["onlyArtifacts"] = only
    staging = json.dumps(staging_obj, separators=(",", ":"))

    cmd = [
        "gh", "workflow", "run", plan["workflow"],
        "--ref", plan["ref"],
        "-f", f"releaseVersion={plan['releaseVersion']}",
        "-f", "deployToReleaseStaging=1",
        "-f", "dryRun=false",
    ]
    kind = step["kind"]
    if kind == "java-only":
        cmd.extend(["-f", "javaOnly=1"])
    elif kind == "publish-staged":
        source_run_id = str(step.get("sourceRunId") or "").strip()
        if not source_run_id:
            raise ValueError(f"Step '{lane_name}/{step['id']}' requires a non-empty sourceRunId")
        cmd.extend(["-f", f"publishSourceRunId={source_run_id}"])
        pattern = str(step.get("artifactPattern") or "release-worker-*").strip()
        cmd.extend(["-f", f"publishArtifactPattern={pattern}"])
    elif kind == "mobile-android-sdx":
        source_run_id = str(step.get("sourceRunId") or "").strip()
        if not source_run_id:
            raise ValueError(f"Step '{lane_name}/{step['id']}' requires a non-empty sourceRunId")
        cmd.extend(["-f", "workflow=mobile-android-sdx", "-f", f"publishSourceRunId={source_run_id}"])
        if step.get("profiles"):
            cmd.extend(["-f", f"classifiers={step['profiles']}"])
    elif kind == "mobile-ios-sdx":
        source_run_id = str(step.get("sourceRunId") or "").strip()
        if not source_run_id:
            raise ValueError(f"Step '{lane_name}/{step['id']}' requires a non-empty sourceRunId")
        pattern = str(step.get("artifactPattern") or "mobile-ios-sdx-arm64").strip()
        cmd.extend([
            "-f", "workflow=mobile-ios-sdx",
            "-f", f"publishSourceRunId={source_run_id}",
            "-f", f"publishArtifactPattern={pattern}",
        ])
    else:
        raise ValueError(f"Unsupported step kind: {kind!r}")
    cmd.extend(["-f", f"staging={staging}"])
    return cmd


def build_stage_portal_command(
    plan: dict[str, Any],
    lane_name: str,
    *,
    publishing_type: str = "user_managed",
    wait_seconds: int = 300,
    dry_run: bool = False,
) -> list[str]:
    if publishing_type not in ALLOWED_PUBLISHING_TYPES:
        raise ValueError(
            f"Refusing publishingType={publishing_type!r}; only {ALLOWED_PUBLISHING_TYPES} allowed (never automatic)"
        )
    lane = plan["lanes"][lane_name]
    repo_id = lane.get("stagingRepositoryId")
    if not repo_id:
        if dry_run:
            repo_id = f"<open-repo-for-{lane_name}>"
        else:
            raise ValueError(f"Lane '{lane_name}' has no stagingRepositoryId")
    staging = json.dumps(
        {
            "action": "stage-portal",
            "stagingProfileId": plan["stagingProfileId"],
            "stagingRepositoryId": repo_id,
            "publishingType": publishing_type,
            "waitSeconds": int(wait_seconds),
        },
        separators=(",", ":"),
    )
    return [
        "gh", "workflow", "run", plan["workflow"],
        "--ref", plan["ref"],
        "-f", f"releaseVersion={plan['releaseVersion']}",
        "-f", "deployToReleaseStaging=1",
        "-f", "dryRun=false",
        "-f", f"staging={staging}",
    ]


def build_status_command(plan: dict[str, Any]) -> list[str]:
    staging = json.dumps(
        {"action": "status", "stagingProfileId": plan["stagingProfileId"]},
        separators=(",", ":"),
    )
    return [
        "gh", "workflow", "run", plan["workflow"],
        "--ref", plan["ref"],
        "-f", f"releaseVersion={plan['releaseVersion']}",
        "-f", "deployToReleaseStaging=1",
        "-f", "dryRun=true",
        "-f", f"staging={staging}",
    ]


def parse_uploaded_mb(log_text: str) -> float | None:
    """Extract uploaded MB from ossrh.py upload logs (returns 0.0 when skipped empty)."""
    matches = _UPLOADED_MB_RE.findall(log_text)
    if matches:
        return float(matches[-1])
    if _SKIPPED_EMPTY_RE.search(log_text):
        return 0.0
    return None


def lane_uploaded_mb(lane: dict[str, Any]) -> float:
    return round(
        sum(float(s["uploadedMb"]) for s in lane.get("steps", []) if s.get("uploadedMb") is not None),
        2,
    )


class GitHubRunner:
    """Thin subprocess wrapper around ``gh`` CLI for testability."""

    def run_json(self, cmd: list[str]) -> Any:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(proc.stdout)

    def run_text(self, cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, check=check, capture_output=True, text=True)

    def list_latest_run_ids(self, workflow: str, ref: str, limit: int = 10) -> list[int]:
        rows = self.run_json([
            "gh", "run", "list",
            "--workflow", workflow,
            "--branch", ref,
            "--limit", str(limit),
            "--json", "databaseId",
        ])
        return sorted(int(row["databaseId"]) for row in rows)

    def dispatch_and_locate(self, cmd: list[str], workflow: str, ref: str, timeout_s: int = 60) -> int:
        with _DISPATCH_LOCK:
            before = set(self.list_latest_run_ids(workflow, ref, limit=15))
            prev_max = max(before, default=0)
            self.run_text(cmd, check=True)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                current = self.list_latest_run_ids(workflow, ref, limit=15)
                newer = [rid for rid in current if rid > prev_max and rid not in before]
                if newer:
                    return newer[0]
                time.sleep(2.0)
        raise RuntimeError(f"Timed out locating newly dispatched workflow run for: {' '.join(cmd)}")

    def watch_run(self, run_id: int, interval: int = 20) -> str:
        proc = subprocess.run(
            ["gh", "run", "watch", str(run_id), "--interval", str(interval)],
            check=False,
        )
        view = self.run_json(["gh", "run", "view", str(run_id), "--json", "status,conclusion"])
        conclusion = str(view.get("conclusion") or "")
        if proc.returncode != 0 and not conclusion:
            return "failure"
        return conclusion or "unknown"

    def download_open_staging_receipt(self, run_id: int) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix=f"dl4j-receipt-{run_id}-") as tmpdir:
            self.run_text([
                "gh", "run", "download", str(run_id),
                "-n", f"open-staging-{run_id}",
                "-D", tmpdir,
            ], check=True)
            receipt = Path(tmpdir) / "open-staging.json"
            return json.loads(receipt.read_text(encoding="utf-8"))

    def view_run(self, run_id: int) -> dict[str, Any]:
        return self.run_json(["gh", "run", "view", str(run_id), "--json", "status,conclusion"])

    def fetch_deploy_upload_mb(self, run_id: int) -> float | None:
        view = self.run_json(["gh", "run", "view", str(run_id), "--json", "jobs"])
        for job in view.get("jobs", []):
            name = str(job.get("name") or "").lower()
            if "deploy" in name or "upload" in name or "java-only" in name:
                job_id = job.get("databaseId")
                if not job_id:
                    continue
                repo_info = self.run_json(["gh", "repo", "view", "--json", "nameWithOwner"])
                slug = repo_info["nameWithOwner"]
                res = self.run_text(
                    ["gh", "api", f"repos/{slug}/actions/jobs/{job_id}/logs"],
                    check=False,
                )
                if res.returncode == 0:
                    parsed = parse_uploaded_mb(res.stdout)
                    if parsed is not None:
                        return parsed
        return None


def cmd_open(
    plan_path: Path,
    plan: dict[str, Any],
    lanes: list[str],
    runner: GitHubRunner,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    targets = [
        name for name in lanes
        if force or not plan["lanes"][name].get("stagingRepositoryId")
    ]
    if not targets:
        _log("open", "All selected lane(s) already have a stagingRepositoryId (use --force to replace).")
        return
    cmd = build_open_command(plan)
    if dry_run:
        for name in targets:
            _log("dry-run", f"open lane={name}: {' '.join(cmd)}")
        return
    dispatched: list[tuple[str, int]] = []
    for name in targets:
        run_id = runner.dispatch_and_locate(cmd, plan["workflow"], plan["ref"])
        _log("open", f"Dispatched open for lane '{name}' -> run {run_id}")
        dispatched.append((name, run_id))
    for name, run_id in dispatched:
        conclusion = runner.watch_run(run_id, interval=10)
        if conclusion != "success":
            raise RuntimeError(f"Open staging repo failed for lane '{name}' (run {run_id}, conclusion={conclusion})")
        receipt = runner.download_open_staging_receipt(run_id)
        repo_id = receipt["stagingRepositoryId"]
        plan["lanes"][name]["stagingRepositoryId"] = repo_id
        plan["lanes"][name]["portalDeploymentId"] = None
        plan["lanes"][name]["portalState"] = None
        save_plan(plan_path, plan)
        _log("open", f"Lane '{name}' -> OPEN stagingRepositoryId={repo_id}")


def _run_lane_uploads(
    plan_path: Path,
    plan: dict[str, Any],
    lane_name: str,
    runner: GitHubRunner,
    *,
    only_steps: set[str] | None = None,
    rerun: bool = False,
    no_wait: bool = False,
    max_steps: int | None = None,
    dry_run: bool = False,
) -> list[int]:
    lane = plan["lanes"][lane_name]
    steps = lane.get("steps", [])
    dispatched_ids: list[int] = []
    if no_wait:
        active = sum(1 for s in steps if s.get("status") == "in_progress")
        cap = min(max_steps if max_steps is not None else 2, max(0, 2 - active))
        if cap == 0:
            _log("upload", f"Lane '{lane_name}' already has {active} in_progress step(s) (max 2 per repo); run 'sync' first.")
            return dispatched_ids
    else:
        cap = max_steps
    for step in steps:
        if cap is not None and len(dispatched_ids) >= cap:
            break
        sid = step["id"]
        if only_steps and sid not in only_steps:
            continue
        if not rerun and step.get("status") == "completed":
            _log("upload", f"Skipping completed step {lane_name}/{sid} (run {step.get('lastRunId')}; use --rerun to re-upload)")
            continue
        if not rerun and step.get("status") == "in_progress":
            _log("upload", f"Skipping in_progress step {lane_name}/{sid} (run {step.get('lastRunId')}; run 'sync' to refresh)")
            continue
        cmd = build_upload_command(plan, lane_name, step, dry_run=dry_run)
        if dry_run:
            _log("dry-run", f"upload {lane_name}/{sid}: {' '.join(cmd)}")
            dispatched_ids.append(0)
            continue
        run_id = runner.dispatch_and_locate(cmd, plan["workflow"], plan["ref"])
        step["lastRunId"] = run_id
        step["status"] = "in_progress"
        save_plan(plan_path, plan)
        dispatched_ids.append(run_id)
        _log("upload", f"Dispatched {lane_name}/{sid} -> run {run_id} (repo {lane['stagingRepositoryId']})")
        if no_wait:
            continue
        conclusion = runner.watch_run(run_id, interval=20)
        if conclusion != "success":
            step["status"] = "failed"
            save_plan(plan_path, plan)
            raise RuntimeError(f"Upload step {lane_name}/{sid} failed (run {run_id}, conclusion={conclusion})")
        uploaded_mb = runner.fetch_deploy_upload_mb(run_id)
        step["status"] = "completed"
        if uploaded_mb is not None:
            step["uploadedMb"] = uploaded_mb
        save_plan(plan_path, plan)
        mb_str = f"{uploaded_mb:.2f} MB" if uploaded_mb is not None else "size n/a"
        _log("upload", f"Completed {lane_name}/{sid} (run {run_id}, {mb_str}; lane total {lane_uploaded_mb(lane):.2f} MB)")
    return dispatched_ids


def cmd_upload(
    plan_path: Path,
    plan: dict[str, Any],
    lanes: list[str],
    runner: GitHubRunner,
    *,
    only_steps: list[str] | None = None,
    rerun: bool = False,
    no_wait: bool = False,
    max_steps: int | None = None,
    max_parallel_lanes: int = 4,
    dry_run: bool = False,
) -> list[int]:
    step_filter = set(only_steps) if only_steps else None
    workers = 1 if (dry_run or no_wait) else max(1, min(max_parallel_lanes, len(lanes)))
    all_ids: list[int] = []
    if workers == 1:
        for lane_name in lanes:
            all_ids.extend(_run_lane_uploads(
                plan_path, plan, lane_name, runner,
                only_steps=step_filter, rerun=rerun, no_wait=no_wait, max_steps=max_steps, dry_run=dry_run,
            ))
        if no_wait and not dry_run and all_ids:
            watch_cmd = "; ".join(f"gh run watch {rid} --interval 20" for rid in all_ids)
            print(f"DISPATCHED_RUN_IDS={','.join(str(rid) for rid in all_ids)}", flush=True)
            print(f"WATCH_CMD={watch_cmd}", flush=True)
        return all_ids
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _run_lane_uploads,
                plan_path,
                plan,
                lane_name,
                runner,
                only_steps=step_filter,
                rerun=rerun,
                no_wait=no_wait,
                max_steps=max_steps,
                dry_run=dry_run,
            ): lane_name
            for lane_name in lanes
        }
        for fut in as_completed(futures):
            lane_name = futures[fut]
            try:
                all_ids.extend(fut.result())
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{lane_name}: {exc}")
    if errors:
        raise RuntimeError("Upload failed for lane(s):\n  - " + "\n  - ".join(errors))
    return all_ids


def cmd_sync(plan_path: Path, plan: dict[str, Any], lanes: list[str], runner: GitHubRunner) -> None:
    """Refresh all in_progress step statuses and uploadedMb from GitHub Actions."""
    changed = False
    for lane_name in lanes:
        lane = plan["lanes"][lane_name]
        for step in lane.get("steps", []):
            if step.get("status") != "in_progress" or not step.get("lastRunId"):
                continue
            run_id = int(step["lastRunId"])
            info = runner.view_run(run_id)
            status = str(info.get("status") or "")
            conclusion = str(info.get("conclusion") or "")
            if status != "completed":
                _log("sync", f"{lane_name}/{step['id']} (run {run_id}): still {status}")
                continue
            if conclusion == "success":
                uploaded_mb = runner.fetch_deploy_upload_mb(run_id)
                step["status"] = "completed"
                if uploaded_mb is not None:
                    step["uploadedMb"] = uploaded_mb
                changed = True
                mb_str = f"{uploaded_mb:.2f} MB" if uploaded_mb is not None else "size n/a"
                _log("sync", f"{lane_name}/{step['id']} (run {run_id}): completed ({mb_str})")
            else:
                step["status"] = "failed"
                changed = True
                _log("sync", f"{lane_name}/{step['id']} (run {run_id}): failed ({conclusion})")
    if changed:
        save_plan(plan_path, plan)


def cmd_stage_portal(
    plan_path: Path,
    plan: dict[str, Any],
    lanes: list[str],
    runner: GitHubRunner,
    *,
    publishing_type: str = "user_managed",
    wait_seconds: int = 300,
    allow_oversize: bool = False,
    allow_incomplete: bool = False,
    dry_run: bool = False,
) -> None:
    if publishing_type not in ALLOWED_PUBLISHING_TYPES:
        raise ValueError(f"Unsupported publishingType={publishing_type!r}; allowed: {ALLOWED_PUBLISHING_TYPES}")
    max_mb = float(plan.get("portalMaxSizeMb", DEFAULT_PORTAL_MAX_SIZE_MB))
    for lane_name in lanes:
        lane = plan["lanes"][lane_name]
        if lane.get("portalState") in ("VALIDATED", "PUBLISHED"):
            _log("stage-portal", f"Lane '{lane_name}' already {lane['portalState']} ({lane.get('portalDeploymentId')}); skipping.")
            continue
        incomplete = [s["id"] for s in lane.get("steps", []) if s.get("status") != "completed"]
        if incomplete and not allow_incomplete and not dry_run:
            raise RuntimeError(
                f"Refusing stage-portal for lane '{lane_name}': incomplete step(s): {', '.join(incomplete)} "
                f"(pass --allow-incomplete to override)"
            )
        total_mb = lane_uploaded_mb(lane)
        if total_mb > max_mb and not allow_oversize:
            raise RuntimeError(
                f"Refusing stage-portal for lane '{lane_name}': cumulative size {total_mb:.2f} MB exceeds "
                f"portalMaxSizeMb={max_mb:.0f} MB (Sonatype Central Portal rejects >~2 GiB bundles and orphans the repo). "
                f"Pass --allow-oversize after Sonatype raises the namespace quota."
            )
        cmd = build_stage_portal_command(
            plan,
            lane_name,
            publishing_type=publishing_type,
            wait_seconds=wait_seconds,
            dry_run=dry_run,
        )
        if dry_run:
            _log("dry-run", f"stage-portal lane={lane_name} ({total_mb:.2f} MB): {' '.join(cmd)}")
            continue
        run_id = runner.dispatch_and_locate(cmd, plan["workflow"], plan["ref"])
        _log("stage-portal", f"Dispatched stage-portal ({publishing_type}) for lane '{lane_name}' -> run {run_id}")
        conclusion = runner.watch_run(run_id, interval=15)
        if conclusion != "success":
            raise RuntimeError(
                f"stage-portal failed for lane '{lane_name}' (run {run_id}, conclusion={conclusion}). "
                f"Inspect job logs before retrying."
            )
        receipt = runner.download_open_staging_receipt(run_id)
        dep_id = receipt.get("portalDeploymentId")
        portal_state = (receipt.get("portalStatus") or {}).get("deploymentState") or receipt.get("postState")
        lane["portalDeploymentId"] = dep_id
        lane["portalState"] = portal_state
        save_plan(plan_path, plan)
        _log("stage-portal", f"Lane '{lane_name}' -> {portal_state} deploymentId={dep_id} ({PORTAL_URL})")


def cmd_publish_validated(
    plan_path: Path,
    plan: dict[str, Any],
    lanes: list[str],
    runner: GitHubRunner,
    *,
    batch_size: int = 2,
    wait_seconds: int = 900,
    dry_run: bool = False,
) -> None:
    """Trigger publishing on Central Portal for explicitly VALIDATED deployments in small batches.

    Defaults to batch_size=2 with wait_seconds=900 so multi-GB releases drain cleanly
    through Sonatype's per-namespace publish queue instead of bursting dozens of GB at once.
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0 (0 means all in one batch), got {batch_size}")
    targets: list[tuple[str, str]] = []
    for lane_name in lanes:
        lane = plan["lanes"][lane_name]
        dep_id = lane.get("portalDeploymentId")
        state = lane.get("portalState")
        if not dep_id:
            _log("publish-validated", f"Skipping lane '{lane_name}': no portalDeploymentId recorded")
            continue
        if state == "PUBLISHED":
            _log("publish-validated", f"Skipping lane '{lane_name}' ({dep_id}): already PUBLISHED")
            continue
        targets.append((lane_name, dep_id))

    if not targets:
        _log("publish-validated", "No unpublished VALIDATED deployments found in selected lane(s).")
        return

    step = len(targets) if batch_size == 0 else batch_size
    batches = [targets[i : i + step] for i in range(0, len(targets), step)]
    for batch_idx, batch in enumerate(batches, 1):
        dep_ids_csv = ",".join(dep_id for _, dep_id in batch)
        staging = {
            "action": "publish-validated",
            "stagingProfileId": plan["stagingProfileId"],
            "deploymentId": dep_ids_csv,
            "waitSeconds": wait_seconds,
        }
        cmd = [
            "gh", "workflow", "run", plan["workflow"],
            "--ref", plan["ref"],
            "-f", f"releaseVersion={plan['releaseVersion']}",
            "-f", "deployToReleaseStaging=1",
            "-f", f"dryRun={'true' if dry_run else 'false'}",
            "-f", f"staging={json.dumps(staging, separators=(',', ':'))}",
        ]
        if dry_run:
            _log("dry-run", f"publish-validated batch {batch_idx}/{len(batches)} ({len(batch)} lane(s)): {' '.join(cmd)}")
            continue

        run_id = runner.dispatch_and_locate(cmd, plan["workflow"], plan["ref"])
        _log(
            "publish-validated",
            f"Dispatched batch {batch_idx}/{len(batches)} ({len(batch)} deployment(s), waitSeconds={wait_seconds}) -> run {run_id}",
        )
        conclusion = runner.watch_run(run_id, interval=15)
        if conclusion != "success":
            raise RuntimeError(f"publish-validated batch {batch_idx}/{len(batches)} failed (run {run_id}, conclusion={conclusion})")
        receipt = runner.download_open_staging_receipt(run_id)
        by_dep = {
            item.get("deploymentId"): item
            for item in receipt.get("deployments", [])
            if isinstance(item, dict) and item.get("deploymentId")
        }
        for lane_name, dep_id in batch:
            item = by_dep.get(dep_id)
            if item and item.get("postState"):
                plan["lanes"][lane_name]["portalState"] = item["postState"]
                _log("publish-validated", f"Lane '{lane_name}' ({dep_id}) -> {item['postState']} (action={item.get('action')})")
        save_plan(plan_path, plan)


def render_plan_table(plan: dict[str, Any]) -> str:
    lines = [
        f"Release plan: {plan['releaseVersion']} (ref={plan['ref']}, profile={plan['stagingProfileId']}, maxPortalMB={plan.get('portalMaxSizeMb', DEFAULT_PORTAL_MAX_SIZE_MB)})",
        f"Portal UI: {PORTAL_URL}",
        "",
        "| Lane | Steps | Uploaded MB | Staging Repo | Portal Deployment ID | State |",
        "|---|---|---|---|---|---|",
    ]
    for name, lane in plan["lanes"].items():
        steps = lane.get("steps", [])
        done = sum(1 for s in steps if s.get("status") == "completed")
        repo_short = (lane.get("stagingRepositoryId") or "-").split("--")[-1][:8] if lane.get("stagingRepositoryId") else "-"
        dep = lane.get("portalDeploymentId") or "-"
        state = lane.get("portalState") or ("open" if lane.get("stagingRepositoryId") else "not-opened")
        lines.append(f"| `{name}` | {done}/{len(steps)} | {lane_uploaded_mb(lane):.2f} | `{repo_short}` | `{dep}` | `{state}` |")
    return "\n".join(lines)


def main(argv: list[str] | None = None, runner: GitHubRunner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-plan", help="Generate a modular split-lane JSON release plan")
    p_init.add_argument("--plan", type=Path, required=True)
    p_init.add_argument("--release-version", required=True)
    p_init.add_argument("--ref", default="ag_new_release_updates_2")
    p_init.add_argument("--profile", default=DEFAULT_PROFILE)
    p_init.add_argument("--portal-max-size-mb", type=float, default=DEFAULT_PORTAL_MAX_SIZE_MB)
    p_init.add_argument("--runs-file", type=Path, help="Optional JSON mapping lane/worker keys to completed source run IDs")
    p_init.add_argument("--overwrite", action="store_true")

    p_set = sub.add_parser("set-repo", help="Bind or update an existing OPEN stagingRepositoryId on a lane")
    p_set.add_argument("--plan", type=Path, required=True)
    p_set.add_argument("--lane", required=True)
    p_set.add_argument("--repository-id", required=True)
    p_set.add_argument("--reset-steps", action="store_true", help="Reset lane steps back to pending for re-upload")

    p_open = sub.add_parser("open", help="Open fresh OSSRH staging repos for lanes missing one")
    p_open.add_argument("--plan", type=Path, required=True)
    p_open.add_argument("--lane", action="append", dest="lanes")
    p_open.add_argument("--force", action="store_true")
    p_open.add_argument("--dry-run", action="store_true")

    p_up = sub.add_parser("upload", help="Run/resume upload steps into open staging repos (strictly serialized per repo)")
    p_up.add_argument("--plan", type=Path, required=True)
    p_up.add_argument("--lane", action="append", dest="lanes")
    p_up.add_argument("--step", action="append", dest="steps")
    p_up.add_argument("--rerun", action="store_true", help="Re-upload even already-completed steps into the open repo")
    p_up.add_argument("--no-wait", action="store_true", help="Dispatch up to 2 steps per repo without blocking and print watch command")
    p_up.add_argument("--max-steps", type=int, default=None, help="Limit number of steps dispatched per lane")
    p_up.add_argument("--max-parallel-lanes", type=int, default=4)
    p_up.add_argument("--dry-run", action="store_true")

    p_sync = sub.add_parser("sync", help="Refresh in_progress step statuses and uploadedMb from GitHub Actions")
    p_sync.add_argument("--plan", type=Path, required=True)
    p_sync.add_argument("--lane", action="append", dest="lanes")

    p_sp = sub.add_parser("stage-portal", help="Transfer completed lanes to Central Portal (user_managed / portal_api only)")
    p_sp.add_argument("--plan", type=Path, required=True)
    p_sp.add_argument("--lane", action="append", dest="lanes")
    p_sp.add_argument("--publishing-type", default="user_managed", choices=ALLOWED_PUBLISHING_TYPES)
    p_sp.add_argument("--wait-seconds", type=int, default=300)
    p_sp.add_argument("--allow-oversize", action="store_true")
    p_sp.add_argument("--allow-incomplete", action="store_true")
    p_sp.add_argument("--dry-run", action="store_true")

    p_pv = sub.add_parser("publish-validated", help="Explicitly publish VALIDATED Central Portal deployments in small batches")
    p_pv.add_argument("--plan", type=Path, required=True)
    p_pv.add_argument("--lane", action="append", dest="lanes")
    p_pv.add_argument("--batch-size", type=int, default=2, help="Max deployments published per batch (default 2; 0 = all at once)")
    p_pv.add_argument("--wait-seconds", type=int, default=900, help="Wait up to N seconds for each batch to reach PUBLISHED before starting next")
    p_pv.add_argument("--dry-run", action="store_true")

    p_run = sub.add_parser("run", help="End-to-end open -> upload -> stage-portal across selected lanes")
    p_run.add_argument("--plan", type=Path, required=True)
    p_run.add_argument("--lane", action="append", dest="lanes")
    p_run.add_argument("--step", action="append", dest="steps")
    p_run.add_argument("--rerun", action="store_true")
    p_run.add_argument("--no-stage-portal", action="store_true")
    p_run.add_argument("--publishing-type", default="user_managed", choices=ALLOWED_PUBLISHING_TYPES)
    p_run.add_argument("--wait-seconds", type=int, default=300)
    p_run.add_argument("--max-parallel-lanes", type=int, default=4)
    p_run.add_argument("--allow-oversize", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_st = sub.add_parser("status", help="Show local release plan progress (optionally run live Sonatype/repo1 status)")
    p_st.add_argument("--plan", type=Path, required=True)
    p_st.add_argument("--live", action="store_true")

    args = parser.parse_args(argv)
    gh = runner or GitHubRunner()

    if args.command == "init-plan":
        if args.plan.exists() and not args.overwrite:
            raise FileExistsError(f"Plan already exists: {args.plan} (pass --overwrite to replace)")
        runs = json.loads(args.runs_file.read_text(encoding="utf-8")) if args.runs_file else None
        plan = build_default_plan(
            args.release_version,
            args.ref,
            profile=args.profile,
            portal_max_size_mb=args.portal_max_size_mb,
            runs=runs,
        )
        save_plan(args.plan, plan)
        print(f"Wrote modular release plan to {args.plan}")
        print(render_plan_table(plan))
        return 0

    plan = load_plan(args.plan)

    if args.command == "set-repo":
        _select_lanes(plan, [args.lane])
        lane = plan["lanes"][args.lane]
        lane["stagingRepositoryId"] = args.repository_id
        lane["portalDeploymentId"] = None
        lane["portalState"] = None
        if args.reset_steps:
            for step in lane.get("steps", []):
                step["status"] = "pending"
                step["lastRunId"] = None
                step["uploadedMb"] = None
        save_plan(args.plan, plan)
        _log("set-repo", f"Bound lane '{args.lane}' -> {args.repository_id}")
        return 0

    if args.command == "status":
        print(render_plan_table(plan))
        if args.live:
            cmd = build_status_command(plan)
            run_id = gh.dispatch_and_locate(cmd, plan["workflow"], plan["ref"])
            _log("status", f"Dispatched live status dashboard -> run {run_id}")
            conclusion = gh.watch_run(run_id, interval=10)
            if conclusion != "success":
                raise RuntimeError(f"Live status run {run_id} failed (conclusion={conclusion})")
            receipt = gh.download_open_staging_receipt(run_id)
            print(json.dumps(receipt, indent=2))
        return 0

    selected = _select_lanes(plan, getattr(args, "lanes", None))

    if args.command == "open":
        cmd_open(args.plan, plan, selected, gh, force=args.force, dry_run=args.dry_run)
    elif args.command == "sync":
        cmd_sync(args.plan, plan, selected, gh)
        print(render_plan_table(plan))
    elif args.command == "upload":
        cmd_upload(
            args.plan,
            plan,
            selected,
            gh,
            only_steps=args.steps,
            rerun=args.rerun,
            no_wait=args.no_wait,
            max_steps=args.max_steps,
            max_parallel_lanes=args.max_parallel_lanes,
            dry_run=args.dry_run,
        )
    elif args.command == "stage-portal":
        cmd_stage_portal(
            args.plan,
            plan,
            selected,
            gh,
            publishing_type=args.publishing_type,
            wait_seconds=args.wait_seconds,
            allow_oversize=args.allow_oversize,
            allow_incomplete=args.allow_incomplete,
            dry_run=args.dry_run,
        )
    elif args.command == "publish-validated":
        cmd_publish_validated(
            args.plan,
            plan,
            selected,
            gh,
            batch_size=args.batch_size,
            wait_seconds=args.wait_seconds,
            dry_run=args.dry_run,
        )
        print(render_plan_table(plan))
    elif args.command == "run":
        cmd_open(args.plan, plan, selected, gh, dry_run=args.dry_run)
        cmd_upload(
            args.plan,
            plan,
            selected,
            gh,
            only_steps=args.steps,
            rerun=args.rerun,
            max_parallel_lanes=args.max_parallel_lanes,
            dry_run=args.dry_run,
        )
        if not args.no_stage_portal:
            cmd_stage_portal(
                args.plan,
                plan,
                selected,
                gh,
                publishing_type=args.publishing_type,
                wait_seconds=args.wait_seconds,
                allow_oversize=args.allow_oversize,
                dry_run=args.dry_run,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

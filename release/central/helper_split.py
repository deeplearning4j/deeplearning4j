#!/usr/bin/env python3
"""Deterministically split oversized native backend classifiers into helper artifactIds.

Sonatype Central Portal enforces a ~2 GiB single-deployment bundle cap and requires all
classifiers of a given (groupId, artifactId, version) to ship in one deployment. Because
JavaCPP Loader and SharedCompilerRuntime resolve native libraries strictly by classpath
resource path (never by Maven artifactId), heavy backend helpers and per-OS/split-runtime
variants can be published under independent Maven artifactIds (< 1.8 GB per deployment)
with transitive POM dependencies back to the base backend artifactId and any -depsN parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile


GROUP_ID_DEFAULT = "org.eclipse.deeplearning4j"
POM_NAMESPACE = "http://maven.apache.org/POM/4.0.0"
ZIP_FIXED_TIME = (1980, 1, 1, 0, 0, 0)

_DEPS_RE = re.compile(r"^(?P<base>.+)-deps(?P<index>[1-9][0-9]*)$")
_ZLUDA_CLASSIFIER_RE = re.compile(
    r"^(?P<os>(?:linux|windows|macosx|android|ios)-[a-z0-9_]+)"
    r"-(?:zluda-)?rocm-(?P<rocm>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<compile>-compile)?$"
)
_CUDA126_CLASSIFIER_RE = re.compile(
    r"^(?P<os>(?:linux|windows|macosx)-[a-z0-9_]+)"
    r"(?P<variant>-(?:cudnn|compile))?$"
)
_CPU_BASE_CLASSIFIERS = frozenset({
    "linux-x86_64",
    "linux-x86_64-compat",
    "windows-x86_64",
    "linux-arm64",
    "macosx-arm64",
    "android-arm64",
    "android-x86_64",
    "ios-arm64",
    "ios-x86_64",
})
_SIDECAR_SUFFIXES = (".asc", ".md5", ".sha1", ".sha256", ".sha512")


@dataclass(frozen=True)
class ArtifactPlacement:
    """Target Maven coordinates for a classified native JAR."""

    target_artifact_id: str
    target_classifier: str | None
    parent_dependency: str | None
    is_primary_main_jar: bool
    owner_artifact_id: str | None = None
    deps_index: int | None = None


def classify_helper_artifact(artifact_id: str, classifier: str) -> ArtifactPlacement:
    """Map an (artifactId, classifier) pair to its modular helper target coordinates.

    Returns an unchanged placement (target_artifact_id == artifact_id,
    target_classifier == classifier) for artifacts/classifiers that do not need splitting.
    """
    deps_match = _DEPS_RE.match(classifier)
    base_classifier = deps_match.group("base") if deps_match else classifier
    deps_index = int(deps_match.group("index")) if deps_match else None

    if artifact_id == "nd4j-native":
        if base_classifier in _CPU_BASE_CLASSIFIERS:
            target = "nd4j-native"
        elif "-armcompute" in base_classifier:
            target = "nd4j-native-armcompute"
        elif "-mps" in base_classifier:
            target = "nd4j-native-mps"
        elif "-onednn-compile" in base_classifier:
            target = "nd4j-native-onednn-compile"
        elif "-compile-avx512" in base_classifier:
            target = "nd4j-native-compile-avx512"
        elif "-compile-avx2" in base_classifier:
            target = "nd4j-native-compile-avx2"
        elif "-compile" in base_classifier:
            target = "nd4j-native-compile"
        elif "-onednn" in base_classifier:
            target = "nd4j-native-onednn"
        elif base_classifier.endswith("-avx512"):
            target = "nd4j-native-avx512"
        elif base_classifier.endswith("-avx2"):
            target = "nd4j-native-avx2"
        else:
            target = "nd4j-native"

        if deps_index is not None:
            deps_artifact = f"{target}-{base_classifier}-deps{deps_index}"
            return ArtifactPlacement(
                target_artifact_id=deps_artifact,
                target_classifier=None,
                parent_dependency=None,
                is_primary_main_jar=True,
                owner_artifact_id=target,
                deps_index=deps_index,
            )
        return ArtifactPlacement(
            target_artifact_id=target,
            target_classifier=classifier,
            parent_dependency=None if target == "nd4j-native" else "nd4j-native",
            is_primary_main_jar=False,
        )

    if artifact_id in {"nd4j-cuda-12.9", "nd4j-cuda-13.1"}:
        if base_classifier.endswith("-cudnn"):
            target = f"{artifact_id}-cudnn"
        elif base_classifier.endswith("-compile"):
            target = f"{artifact_id}-compile"
        else:
            target = artifact_id

        if deps_index is not None:
            deps_artifact = f"{target}-{base_classifier}-deps{deps_index}"
            return ArtifactPlacement(
                target_artifact_id=deps_artifact,
                target_classifier=None,
                parent_dependency=None,
                is_primary_main_jar=True,
                owner_artifact_id=target,
                deps_index=deps_index,
            )
        return ArtifactPlacement(
            target_artifact_id=target,
            target_classifier=classifier,
            parent_dependency=None if target == artifact_id else artifact_id,
            is_primary_main_jar=False,
        )

    if artifact_id == "nd4j-cuda-12.6":
        match = _CUDA126_CLASSIFIER_RE.match(base_classifier)
        if not match:
            raise ValueError(f"Unrecognized nd4j-cuda-12.6 classifier for helper split: {classifier}")
        os_part = match.group("os")
        variant = (match.group("variant") or "").lstrip("-")
        owner = f"nd4j-cuda-12.6-{variant}-{os_part}" if variant else f"nd4j-cuda-12.6-{os_part}"
        if deps_index is not None:
            return ArtifactPlacement(
                target_artifact_id=f"{owner}-deps{deps_index}",
                target_classifier=None,
                parent_dependency=None,
                is_primary_main_jar=True,
                owner_artifact_id=owner,
                deps_index=deps_index,
            )
        return ArtifactPlacement(
            target_artifact_id=owner,
            target_classifier=None,
            parent_dependency="nd4j-cuda-12.6",
            is_primary_main_jar=True,
        )

    if artifact_id == "nd4j-zluda-12.9":
        match = _ZLUDA_CLASSIFIER_RE.match(base_classifier)
        if not match:
            raise ValueError(f"Unrecognized nd4j-zluda-12.9 classifier for helper split: {classifier}")
        os_part = match.group("os")
        rocm = match.group("rocm")
        compile_suffix = "-compile" if match.group("compile") else ""
        owner = f"nd4j-zluda-12.9-rocm-{rocm}{compile_suffix}-{os_part}"
        if deps_index is not None:
            return ArtifactPlacement(
                target_artifact_id=f"{owner}-deps{deps_index}",
                target_classifier=None,
                parent_dependency=None,
                is_primary_main_jar=True,
                owner_artifact_id=owner,
                deps_index=deps_index,
            )
        return ArtifactPlacement(
            target_artifact_id=owner,
            target_classifier=None,
            parent_dependency="nd4j-zluda-12.9",
            is_primary_main_jar=True,
        )

    return ArtifactPlacement(
        target_artifact_id=artifact_id,
        target_classifier=classifier,
        parent_dependency=None,
        is_primary_main_jar=False,
    )


def _automatic_module_name(artifact_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", ".", artifact_id).strip(".")
    parts = [f"v{part}" if part and part[0].isdigit() else part for part in cleaned.split(".")]
    return ".".join(part for part in parts if part)


def _write_deterministic_jar(path: Path, entries: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=ZIP_FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name])


def _render_central_pom(
    group_id: str,
    artifact_id: str,
    version: str,
    *,
    description: str,
    dependencies: list[tuple[str, str, str]],
) -> str:
    dep_blocks = []
    for dep_group, dep_artifact, dep_version in dependencies:
        dep_blocks.append(
            "        <dependency>\n"
            f"            <groupId>{dep_group}</groupId>\n"
            f"            <artifactId>{dep_artifact}</artifactId>\n"
            f"            <version>{dep_version}</version>\n"
            "        </dependency>"
        )
    deps_xml = (
        "\n    <dependencies>\n" + "\n".join(dep_blocks) + "\n    </dependencies>\n"
        if dep_blocks
        else "\n"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<project xmlns="http://maven.apache.org/POM/4.0.0"\n'
        '         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
        '         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">\n'
        "    <modelVersion>4.0.0</modelVersion>\n"
        f"    <groupId>{group_id}</groupId>\n"
        f"    <artifactId>{artifact_id}</artifactId>\n"
        f"    <version>{version}</version>\n"
        "    <packaging>jar</packaging>\n"
        f"    <name>{artifact_id}</name>\n"
        f"    <description>{description}</description>\n"
        "    <url>https://deeplearning4j.konduit.ai/</url>\n"
        "    <licenses>\n"
        "        <license>\n"
        "            <name>Apache-2.0</name>\n"
        "            <url>http://www.apache.org/licenses/LICENSE-2.0.txt</url>\n"
        "        </license>\n"
        "    </licenses>\n"
        "    <developers>\n"
        "        <developer>\n"
        "            <id>agibsonccc</id>\n"
        "            <name>Adam Gibson</name>\n"
        "        </developer>\n"
        "    </developers>\n"
        "    <scm>\n"
        "        <connection>scm:git:git@github.com:deeplearning4j/deeplearning4j.git</connection>\n"
        "        <developerConnection>scm:git:git@github.com:deeplearning4j/deeplearning4j.git</developerConnection>\n"
        "        <url>https://github.com/deeplearning4j/deeplearning4j</url>\n"
        "    </scm>"
        f"{deps_xml}"
        "</project>\n"
    )


def _write_helper_metadata(
    target_dir: Path,
    group_id: str,
    artifact_id: str,
    version: str,
    *,
    description: str,
    dependencies: list[tuple[str, str, str]],
    create_main_jar: bool,
) -> None:
    base = target_dir / f"{artifact_id}-{version}"
    pom_path = Path(f"{base}.pom")
    pom_path.write_text(
        _render_central_pom(
            group_id,
            artifact_id,
            version,
            description=description,
            dependencies=dependencies,
        ),
        encoding="utf-8",
    )
    manifest = (
        "Manifest-Version: 1.0\n"
        "Created-By: Apache Maven\n"
        "Built-By: deeplearning4j-release\n"
        f"Automatic-Module-Name: {_automatic_module_name(artifact_id)}\n"
    ).encode("utf-8")
    if create_main_jar:
        main_jar = Path(f"{base}.jar")
        if not main_jar.is_file():
            _write_deterministic_jar(
                main_jar,
                {
                    "META-INF/MANIFEST.MF": manifest,
                    f"META-INF/{artifact_id}.txt": (
                        f"{group_id}:{artifact_id}:{version}\n{description}\n"
                    ).encode("utf-8"),
                },
            )
    sources_jar = Path(f"{base}-sources.jar")
    if not sources_jar.is_file():
        _write_deterministic_jar(
            sources_jar,
            {
                "META-INF/MANIFEST.MF": manifest,
                "README.txt": (
                    f"Native binary packaging artifact for {group_id}:{artifact_id}:{version}.\n"
                    "Source code lives in https://github.com/deeplearning4j/deeplearning4j.\n"
                ).encode("utf-8"),
            },
        )
    javadoc_jar = Path(f"{base}-javadoc.jar")
    if not javadoc_jar.is_file():
        _write_deterministic_jar(
            javadoc_jar,
            {
                "META-INF/MANIFEST.MF": manifest,
                "index.html": (
                    "<!doctype html>\n"
                    f"<html><head><meta charset=\"utf-8\"><title>{artifact_id} {version}</title></head>"
                    f"<body><h1>{artifact_id} ({version})</h1><p>{description}</p></body></html>\n"
                ).encode("utf-8"),
            },
        )


def _unlink_with_sidecars(path: Path) -> None:
    if path.exists():
        path.unlink()
    for suffix in _SIDECAR_SUFFIXES:
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            sidecar.unlink()


def _rewrite_platform_profile_poms(group_dir: Path, group_id: str) -> list[str]:
    """Rewrite profile helper dependencies in staged -platform POMs to the split artifactIds."""
    rewritten: list[str] = []
    if not group_dir.is_dir():
        return rewritten
    ET.register_namespace("", POM_NAMESPACE)
    for pom_path in sorted(group_dir.glob("*-platform/*/*.pom")):
        try:
            tree = ET.parse(pom_path)
        except ET.ParseError:
            continue
        root = tree.getroot()
        changed = False
        for dep in root.findall(".//{*}profiles/{*}profile/{*}dependencies/{*}dependency"):
            dep_group = (dep.findtext("{*}groupId") or "").strip()
            dep_aid_el = dep.find("{*}artifactId")
            dep_cls_el = dep.find("{*}classifier")
            if dep_aid_el is None or dep_cls_el is None:
                continue
            if dep_group not in {group_id, "${project.groupId}", ""}:
                continue
            dep_aid = (dep_aid_el.text or "").strip()
            dep_cls = (dep_cls_el.text or "").strip()
            if not dep_aid or not dep_cls or "${" in dep_aid or "${" in dep_cls:
                continue
            placement = classify_helper_artifact(dep_aid, dep_cls)
            if placement.target_artifact_id != dep_aid:
                dep_aid_el.text = placement.target_artifact_id
                if placement.target_classifier is None:
                    dep.remove(dep_cls_el)
                changed = True
        if changed:
            tree.write(pom_path, encoding="utf-8", xml_declaration=True)
            for suffix in _SIDECAR_SUFFIXES:
                sidecar = Path(str(pom_path) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            rewritten.append(pom_path.relative_to(group_dir).as_posix())
    return rewritten


def split_repository_by_helpers(
    repository: Path,
    *,
    group_id: str = GROUP_ID_DEFAULT,
) -> dict[str, list[str]]:
    """Re-coordinate heavy backend helper/OS classifiers into independent Maven artifactIds.

    Returns a mapping of newly populated target artifactId -> sorted list of moved filenames.
    """
    group_dir = Path(repository) / Path(*group_id.split("."))
    if not group_dir.is_dir():
        return {}

    moved_by_target: dict[str, list[str]] = {}
    # Track newly created targets so we emit deterministic POMs + deps wiring cleanly.
    # key: (target_artifact_id, version) -> {"parent": str|None, "deps": set[str], "primary_main": bool, "source_aid": str}
    target_meta: dict[tuple[str, str], dict] = {}
    owner_deps: dict[tuple[str, str], list[tuple[int, str]]] = {}

    for artifact_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
        source_aid = artifact_dir.name
        if source_aid not in {"nd4j-native", "nd4j-cuda-12.9", "nd4j-cuda-13.1", "nd4j-cuda-12.6", "nd4j-zluda-12.9"}:
            continue
        for version_dir in sorted(p for p in artifact_dir.iterdir() if p.is_dir()):
            version = version_dir.name
            prefix = f"{source_aid}-{version}-"
            for jar_path in sorted(version_dir.glob("*.jar")):
                name = jar_path.name
                if not name.startswith(prefix):
                    continue
                if name.endswith(("-sources.jar", "-javadoc.jar")):
                    continue
                classifier = name[len(prefix):-len(".jar")]
                if not classifier:
                    continue
                placement = classify_helper_artifact(source_aid, classifier)
                if placement.target_artifact_id == source_aid and placement.target_classifier == classifier:
                    continue

                target_dir = group_dir / placement.target_artifact_id / version
                target_dir.mkdir(parents=True, exist_ok=True)
                if placement.is_primary_main_jar:
                    dest_name = f"{placement.target_artifact_id}-{version}.jar"
                else:
                    dest_name = f"{placement.target_artifact_id}-{version}-{placement.target_classifier}.jar"
                dest_path = target_dir / dest_name
                shutil.move(str(jar_path), str(dest_path))
                # Strip stale signatures/checksums from original location (sign_repository re-signs everything).
                for suffix in _SIDECAR_SUFFIXES:
                    stale = Path(str(jar_path) + suffix)
                    if stale.exists():
                        stale.unlink()

                moved_by_target.setdefault(placement.target_artifact_id, []).append(dest_name)
                key = (placement.target_artifact_id, version)
                entry = target_meta.setdefault(
                    key,
                    {
                        "parent": placement.parent_dependency,
                        "primary_main": placement.is_primary_main_jar,
                        "source_aid": source_aid,
                        "is_deps_part": placement.deps_index is not None,
                    },
                )
                if placement.parent_dependency and not entry["parent"]:
                    entry["parent"] = placement.parent_dependency
                if placement.owner_artifact_id and placement.deps_index is not None:
                    owner_deps.setdefault((placement.owner_artifact_id, version), []).append(
                        (placement.deps_index, placement.target_artifact_id)
                    )

            # Remove stale maven-metadata.xml or empty version/artifact dirs left behind
            remaining_payload = [
                p for p in version_dir.iterdir()
                if p.is_file()
                and not p.name.endswith(_SIDECAR_SUFFIXES)
                and p.name != "maven-metadata.xml"
            ]
            if not remaining_payload:
                shutil.rmtree(version_dir)
        if artifact_dir.is_dir() and not any(artifact_dir.iterdir()):
            shutil.rmtree(artifact_dir)

    for (target_aid, version), meta in sorted(target_meta.items()):
        target_dir = group_dir / target_aid / version
        deps: list[tuple[str, str, str]] = []
        if meta["parent"]:
            deps.append((group_id, meta["parent"], version))
        for _, dep_aid in sorted(owner_deps.get((target_aid, version), [])):
            deps.append((group_id, dep_aid, version))
        if meta["is_deps_part"]:
            desc = f"ND4J split native runtime dependency part for {meta['source_aid']} ({target_aid})."
        else:
            desc = f"ND4J native backend helper/variant artifact for {meta['source_aid']} ({target_aid})."
        _write_helper_metadata(
            target_dir,
            group_id,
            target_aid,
            version,
            description=desc,
            dependencies=deps,
            create_main_jar=not meta["primary_main"],
        )

    _rewrite_platform_profile_poms(group_dir, group_id)
    return {aid: sorted(files) for aid, files in sorted(moved_by_target.items())}

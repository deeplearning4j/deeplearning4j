#!/usr/bin/env python3
"""Tests for shared Maven repository materialization."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


repository = load_module("dl4j_central_repository", HERE / "repository.py")
NS = {"m": repository.MAVEN_METADATA_NAMESPACE}


class MavenMetadataTests(unittest.TestCase):
    def write_component(
        self,
        root: Path,
        *,
        group_path: str,
        artifact_id: str,
        version: str,
        classifier: str | None,
    ) -> Path:
        version_dir = root / group_path / artifact_id / version
        version_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"{artifact_id}-{version}"
        (version_dir / f"{base_name}.pom").write_text(
            "<project><modelVersion>4.0.0</modelVersion></project>\n",
            encoding="utf-8",
        )
        jar_name = base_name + (f"-{classifier}" if classifier else "") + ".jar"
        (version_dir / jar_name).write_bytes(b"PK\x03\x04test-jar")
        return version_dir

    def test_snapshot_repository_has_a_and_v_metadata_with_stable_names(self):
        version = "1.0.0-SNAPSHOT"
        updated = "20260805010203"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "shard"
            version_dir = self.write_component(
                source,
                group_path="org/eclipse/deeplearning4j",
                artifact_id="nd4j-cuda-12.9",
                version=version,
                classifier="windows-x86_64-zluda",
            )
            output = root / "repository"
            manifest_path = root / "repository-manifest.json"

            manifest = repository.materialize_test_repository(
                [source],
                output,
                manifest_path,
                version,
                "deadbeef",
                metadata_updated=updated,
            )

            artifact_dir = output / version_dir.relative_to(source).parent
            published_version_dir = artifact_dir / version
            artifact_metadata_path = artifact_dir / "maven-metadata.xml"
            version_metadata_path = published_version_dir / "maven-metadata.xml"
            self.assertTrue(artifact_metadata_path.is_file())
            self.assertTrue(version_metadata_path.is_file())

            artifact_metadata = ET.parse(artifact_metadata_path).getroot()
            self.assertEqual("1.1.0", artifact_metadata.attrib["modelVersion"])
            self.assertEqual(
                "org.eclipse.deeplearning4j",
                artifact_metadata.findtext("m:groupId", namespaces=NS),
            )
            self.assertEqual(
                "nd4j-cuda-12.9",
                artifact_metadata.findtext("m:artifactId", namespaces=NS),
            )
            self.assertEqual(
                version,
                artifact_metadata.findtext("m:versioning/m:latest", namespaces=NS),
            )
            self.assertIsNone(
                artifact_metadata.find("m:versioning/m:release", namespaces=NS)
            )
            self.assertEqual(
                [version],
                [
                    node.text
                    for node in artifact_metadata.findall(
                        "m:versioning/m:versions/m:version", namespaces=NS
                    )
                ],
            )
            self.assertEqual(
                updated,
                artifact_metadata.findtext(
                    "m:versioning/m:lastUpdated", namespaces=NS
                ),
            )

            version_metadata = ET.parse(version_metadata_path).getroot()
            self.assertEqual(
                version, version_metadata.findtext("m:version", namespaces=NS)
            )
            self.assertEqual(
                "true",
                version_metadata.findtext(
                    "m:versioning/m:snapshot/m:localCopy", namespaces=NS
                ),
            )
            snapshot_versions = {
                (
                    node.findtext("m:extension", namespaces=NS),
                    node.findtext("m:classifier", namespaces=NS),
                    node.findtext("m:value", namespaces=NS),
                    node.findtext("m:updated", namespaces=NS),
                )
                for node in version_metadata.findall(
                    "m:versioning/m:snapshotVersions/m:snapshotVersion",
                    namespaces=NS,
                )
            }
            self.assertEqual(
                {
                    ("pom", None, version, updated),
                    ("jar", "windows-x86_64-zluda", version, updated),
                },
                snapshot_versions,
            )

            root_index = output / "index.html"
            coordinate_index = (
                output / "org/eclipse/deeplearning4j/nd4j-cuda-12.9/index.html"
            )
            self.assertTrue(root_index.is_file())
            self.assertTrue(coordinate_index.is_file())
            root_html = root_index.read_text(encoding="utf-8")
            coordinate_html = coordinate_index.read_text(encoding="utf-8")
            self.assertIn('href="org/"', root_html)
            self.assertIn('href="1.0.0-SNAPSHOT/"', coordinate_html)
            self.assertNotIn(r"\n", root_html)
            self.assertIn("\n", root_html)

            for metadata_path in (artifact_metadata_path, version_metadata_path):
                for algorithm in repository.CHECKSUMS:
                    checksum_path = Path(str(metadata_path) + f".{algorithm}")
                    self.assertEqual(
                        repository.digest(metadata_path, algorithm) + "\n",
                        checksum_path.read_text(encoding="ascii"),
                    )

            manifest_files = {item["path"] for item in manifest["files"]}
            self.assertIn(
                "org/eclipse/deeplearning4j/nd4j-cuda-12.9/maven-metadata.xml",
                manifest_files,
            )
            self.assertIn(
                "org/eclipse/deeplearning4j/nd4j-cuda-12.9/"
                f"{version}/maven-metadata.xml.sha512",
                manifest_files,
            )
            repository.verify(output, manifest_path, version, "deadbeef")
            manifest["files"][0]["size"] += 1
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                repository.verify(output, manifest_path, version, "deadbeef")

    def test_release_repository_has_a_metadata_and_no_v_metadata(self):
        version = "1.2.3"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "shard"
            version_dir = self.write_component(
                source,
                group_path="org/nd4j",
                artifact_id="nd4j-native",
                version=version,
                classifier=None,
            )
            output = root / "repository"
            manifest_path = root / "repository-manifest.json"

            repository.materialize_test_repository(
                [source],
                output,
                manifest_path,
                version,
                "cafebabe",
                metadata_updated="20260805030405",
            )

            artifact_dir = output / version_dir.relative_to(source).parent
            artifact_metadata = ET.parse(
                artifact_dir / "maven-metadata.xml"
            ).getroot()
            self.assertEqual(
                version,
                artifact_metadata.findtext("m:versioning/m:latest", namespaces=NS),
            )
            self.assertEqual(
                version,
                artifact_metadata.findtext("m:versioning/m:release", namespaces=NS),
            )
            self.assertFalse((artifact_dir / version / "maven-metadata.xml").exists())
            repository.verify(output, manifest_path, version, "cafebabe")

    def test_materializer_restores_the_component_pom_embedded_in_a_jar(self):
        version = "1.0.0"
        artifact_id = "libtokenizers"
        embedded_pom = (
            "<project xmlns=\"http://maven.apache.org/POM/4.0.0\">"
            "<modelVersion>4.0.0</modelVersion>"
            f"<groupId>org.eclipse.deeplearning4j</groupId>"
            f"<artifactId>{artifact_id}</artifactId>"
            f"<version>{version}</version>"
            "</project>\n"
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = (
                root
                / "shard/org/eclipse/deeplearning4j"
                / artifact_id
                / version
            )
            source.mkdir(parents=True)
            jar = source / f"{artifact_id}-{version}-linux-arm64.jar"
            with zipfile.ZipFile(jar, "w") as archive:
                archive.writestr(
                    "META-INF/maven/org.eclipse.deeplearning4j/"
                    f"{artifact_id}/pom.xml",
                    embedded_pom,
                )

            output = root / "repository"
            manifest_path = root / "repository-manifest.json"
            manifest = repository.materialize_test_repository(
                [root / "shard"],
                output,
                manifest_path,
                version,
                "feedface",
                metadata_updated="20260811000000",
            )

            restored = (
                output
                / "org/eclipse/deeplearning4j"
                / artifact_id
                / version
                / f"{artifact_id}-{version}.pom"
            )
            self.assertEqual(embedded_pom, restored.read_bytes())
            self.assertTrue(Path(str(restored) + ".sha256").is_file())
            self.assertIn(
                restored.relative_to(output).as_posix(),
                {item["path"] for item in manifest["files"]},
            )
            repository.verify(output, manifest_path, version, "feedface")

    def test_metadata_timestamp_must_be_maven_utc_format(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_component(
                root,
                group_path="org/nd4j",
                artifact_id="nd4j-native",
                version="1.0.0-SNAPSHOT",
                classifier=None,
            )
            for invalid_timestamp in ("2026-08-05", "20261399000000"):
                with self.subTest(updated=invalid_timestamp):
                    with self.assertRaisesRegex(ValueError, "yyyyMMddHHmmss"):
                        repository.write_maven_metadata(
                            root,
                            "1.0.0-SNAPSHOT",
                            updated=invalid_timestamp,
                        )


class MavenExecutableTests(unittest.TestCase):
    def test_windows_maven_cmd_uses_command_interpreter(self):
        with (
            mock.patch.object(
                repository.shutil,
                "which",
                return_value=r"C:\hostedtoolcache\windows\maven\bin\mvn.cmd",
            ),
            mock.patch.dict(
                repository.os.environ,
                {"COMSPEC": r"C:\Windows\System32\cmd.exe"},
            ),
        ):
            self.assertEqual(
                [
                    r"C:\Windows\System32\cmd.exe",
                    "/d",
                    "/c",
                    r"C:\hostedtoolcache\windows\maven\bin\mvn.cmd",
                ],
                repository.resolve_maven_command("mvn", os_name="nt"),
            )

    def test_native_maven_executable_is_used_directly(self):
        with mock.patch.object(
            repository.shutil,
            "which",
            return_value="/opt/apache-maven/bin/mvn",
        ):
            self.assertEqual(
                ["/opt/apache-maven/bin/mvn"],
                repository.resolve_maven_command("mvn", os_name="posix"),
            )

    def test_missing_maven_executable_has_actionable_error(self):
        with mock.patch.object(repository.shutil, "which", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "was not found on PATH"):
                repository.resolve_maven_command("mvn", os_name="nt")

    def test_snapshot_deploy_uses_resolved_windows_command_prefix(self):
        version = "1.0.0-SNAPSHOT"
        with tempfile.TemporaryDirectory() as temporary:
            version_dir = (
                Path(temporary)
                / "org/eclipse/deeplearning4j/nd4j-native"
                / version
            )
            version_dir.mkdir(parents=True)
            base = version_dir / f"nd4j-native-{version}"
            Path(str(base) + ".pom").write_text(
                "<project><modelVersion>4.0.0</modelVersion></project>\n",
                encoding="utf-8",
            )
            Path(str(base) + "-windows-x86_64-avx512.jar").write_bytes(
                b"PK\x03\x04test-jar"
            )
            prefix = ["cmd.exe", "/d", "/c", "mvn.cmd"]
            with (
                mock.patch.object(
                    repository,
                    "resolve_maven_command",
                    return_value=prefix,
                ),
                mock.patch.object(repository.subprocess, "run") as run,
            ):
                repository.deploy_snapshot(
                    Path(temporary),
                    version,
                    "central-portal-snapshots",
                    "https://example.invalid/snapshots/",
                )

            command = run.call_args.args[0]
            self.assertEqual(prefix, command[:len(prefix)])
            self.assertIn(
                "-Dclassifiers=windows-x86_64-avx512",
                command,
            )
            run.assert_called_once_with(command, check=True)

    def test_merged_shards_deploy_all_classifiers_for_one_gav(self):
        version = "1.0.0-SNAPSHOT"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "worker-linux-rocm-6"
            second = root / "worker-linux-rocm-7"
            third = root / "worker-linux-rocm-10"
            fourth = root / "worker-windows-rocm-10"
            relative = Path(
                "org/eclipse/deeplearning4j/nd4j-zluda-12.9"
            ) / version
            for source in (first, second, third, fourth):
                version_dir = source / relative
                version_dir.mkdir(parents=True)
                base = version_dir / f"nd4j-zluda-12.9-{version}"
                Path(str(base) + ".pom").write_text(
                    "<project><modelVersion>4.0.0</modelVersion></project>\n",
                    encoding="utf-8",
                )
            base_dir = first / relative
            base_name = "nd4j-zluda-12.9-" + version
            Path(str(base_dir / base_name) + ".jar").write_bytes(b"base")
            Path(str(base_dir / base_name) + "-linux-x86_64-zluda-rocm-6.2.4.jar").write_bytes(
                b"rocm6"
            )
            second_dir = second / relative
            Path(str(second_dir / base_name) + ".jar").write_bytes(b"base-rocm7")
            Path(
                str(second_dir / base_name)
                + "-linux-x86_64-zluda-rocm-7.2.4.jar"
            ).write_bytes(b"rocm7")
            third_dir = third / relative
            Path(str(third_dir / base_name) + ".jar").write_bytes(b"base-rocm10")
            Path(
                str(third_dir / base_name)
                + "-linux-x86_64-zluda-rocm-10.0.0.jar"
            ).write_bytes(b"rocm10")
            fourth_dir = fourth / relative
            Path(str(fourth_dir / base_name) + ".jar").write_bytes(
                b"base-windows-rocm10"
            )
            Path(
                str(fourth_dir / base_name)
                + "-windows-x86_64-zluda-rocm-10.0.0.jar"
            ).write_bytes(b"windows-rocm10")

            merged = root / "merged"
            manifest = root / "merged-manifest.json"
            repository.merge(
                [first, second, third, fourth],
                merged,
                manifest,
                version,
                "deadbeef",
                allow_unclassified_duplicates=True,
            )
            repository.verify(merged, manifest, version, "deadbeef")

            with (
                mock.patch.object(
                    repository,
                    "resolve_maven_command",
                    return_value=["mvn"],
                ),
                mock.patch.object(repository.subprocess, "run") as run,
            ):
                repository.deploy_snapshot(
                    merged,
                    version,
                    "central-portal-snapshots",
                    "https://example.invalid/snapshots/",
                )

            run.assert_called_once()
            command = run.call_args.args[0]
            self.assertIn(
                "-Dclassifiers=linux-x86_64-zluda-rocm-10.0.0,"
                "linux-x86_64-zluda-rocm-6.2.4,"
                "linux-x86_64-zluda-rocm-7.2.4,"
                "windows-x86_64-zluda-rocm-10.0.0",
                command,
            )


class SnapshotCarryForwardTests(unittest.TestCase):
    VERSION = "1.0.0-SNAPSHOT"
    URL = "https://example.invalid/snapshots/"
    GROUP = "org/eclipse/deeplearning4j"

    def stage(self, root: Path, artifact_id: str, classifiers, *, main: bool = True) -> Path:
        version_dir = root / self.GROUP / artifact_id / self.VERSION
        version_dir.mkdir(parents=True)
        base = f"{artifact_id}-{self.VERSION}"
        (version_dir / f"{base}.pom").write_text(
            "<project><modelVersion>4.0.0</modelVersion></project>\n", encoding="utf-8"
        )
        if main:
            (version_dir / f"{base}.jar").write_bytes(b"local-main")
        for classifier in classifiers:
            (version_dir / f"{base}-{classifier}.jar").write_bytes(b"local-" + classifier.encode())
        return version_dir

    def index(self, artifact_id: str, entries) -> bytes:
        rows = "".join(
            "<snapshotVersion>"
            + (f"<classifier>{classifier}</classifier>" if classifier else "")
            + f"<extension>{extension}</extension><value>{value}</value><updated>20261211131735</updated>"
            + "</snapshotVersion>"
            for classifier, extension, value in entries
        )
        return (
            '<metadata modelVersion="1.1.0"><groupId>org.eclipse.deeplearning4j</groupId>'
            f"<artifactId>{artifact_id}</artifactId><versioning><snapshotVersions>{rows}"
            f"</snapshotVersions></versioning><version>{self.VERSION}</version></metadata>"
        ).encode()

    def remote(self, artifact_id: str, entries, *, corrupt: str | None = None, missing: str | None = None):
        """Serve one component's index, files and checksums; record what is requested."""
        directory = f"{self.URL}{self.GROUP}/{artifact_id}/{self.VERSION}/"
        content = {}
        for classifier, extension, value in entries:
            name = f"{artifact_id}-{value}" + (f"-{classifier}" if classifier else "") + f".{extension}"
            content[directory + name] = b"remote-" + (classifier or "main").encode()
        requested: list[str] = []

        def read_remote(url: str):
            requested.append(url)
            if url == directory + "maven-metadata.xml":
                return self.index(artifact_id, entries)
            if url.endswith(".sha1") and url[:-5] in content:
                name = url[:-5].rsplit("/", 1)[-1]
                if missing and missing in name:
                    return None
                data = b"other" if corrupt and corrupt in name else content[url[:-5]]
                return repository.hashlib.sha1(data).hexdigest().encode()
            return None

        def download_remote(url: str, destination: Path) -> str:
            requested.append(url)
            destination.write_bytes(content[url])
            return repository.hashlib.sha1(content[url]).hexdigest()

        patches = (
            mock.patch.object(repository, "read_remote", side_effect=read_remote),
            mock.patch.object(repository, "download_remote", side_effect=download_remote),
        )
        return requested, patches

    def test_deployment_attaches_the_classifiers_other_lanes_published(self):
        published = [
            ("", "jar", "1.0.0-20261211.131735-194"),
            ("", "pom", "1.0.0-20261211.131735-194"),
            ("linux-arm64", "jar", "1.0.0-20261211.131735-194"),
            ("linux-x86_64", "jar", "1.0.0-20261211.131735-194"),
            ("macosx-arm64", "jar", "1.0.0-20261211.131735-194"),
            ("sources", "jar", "1.0.0-20261211.131735-194"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "tokenizers-native", ["linux-arm64"])
            requested, patches = self.remote("tokenizers-native", published)
            with (
                patches[0],
                patches[1],
                mock.patch.object(repository, "resolve_maven_command", return_value=["mvn"]),
                mock.patch.object(repository.subprocess, "run") as run,
            ):
                repository.deploy_snapshot(
                    root, self.VERSION, "central-portal-snapshots", self.URL,
                    carry_forward=repository.SNAPSHOT_CARRY_FORWARD,
                )

            run.assert_called_once()
            command = run.call_args.args[0]
            self.assertIn("-Dclassifiers=linux-arm64,linux-x86_64,macosx-arm64,sources", command)
            self.assertIn("-Dtypes=jar,jar,jar,jar", command)
            files = next(item for item in command if item.startswith("-Dfiles=")).split("=", 1)[1].split(",")
            self.assertEqual(
                [
                    "tokenizers-native-1.0.0-SNAPSHOT-linux-arm64.jar",
                    "tokenizers-native-1.0.0-SNAPSHOT-linux-x86_64.jar",
                    "tokenizers-native-1.0.0-SNAPSHOT-macosx-arm64.jar",
                    "tokenizers-native-1.0.0-SNAPSHOT-sources.jar",
                ],
                [Path(item).name for item in files],
            )
            # The staged classifier and the staged main JAR are deployed from this build.
            self.assertTrue(files[0].startswith(str(root)))
            self.assertIn(
                f"-Dfile={root / self.GROUP / 'tokenizers-native' / self.VERSION / 'tokenizers-native-1.0.0-SNAPSHOT.jar'}",
                command,
            )
            downloaded = [url.rsplit("/", 1)[-1] for url in requested if url.endswith(".jar")]
            self.assertEqual(
                [
                    "tokenizers-native-1.0.0-20261211.131735-194-linux-x86_64.jar",
                    "tokenizers-native-1.0.0-20261211.131735-194-macosx-arm64.jar",
                    "tokenizers-native-1.0.0-20261211.131735-194-sources.jar",
                ],
                downloaded,
            )

    def test_only_named_components_that_are_staged_are_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "nd4j-api", ["linux-arm64"])
            requested, patches = self.remote("nd4j-api", [("windows-x86_64", "jar", "1.0.0-20261211.082659-757")])
            with patches[0], patches[1]:
                carried = repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, repository.SNAPSHOT_CARRY_FORWARD, root / "carried"
                )
            self.assertEqual({}, carried)
            self.assertEqual([], requested)

    def test_component_without_a_published_index_carries_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "libtokenizers", ["linux-x86_64"])
            with (
                mock.patch.object(repository, "read_remote", return_value=None),
                mock.patch.object(repository, "download_remote") as download,
            ):
                carried = repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, ["libtokenizers"], root / "carried"
                )
            self.assertEqual({}, carried)
            download.assert_not_called()

    def test_stage_without_a_main_artifact_carries_the_published_one(self):
        published = [
            ("", "jar", "1.0.0-20261211.111242-758"),
            ("", "pom", "1.0.0-20261211.111242-758"),
            ("linux-x86_64", "jar", "1.0.0-20261211.111242-758"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "nd4j-native", ["linux-x86_64-compat"], main=False)
            _, patches = self.remote("nd4j-native", published)
            with patches[0], patches[1]:
                carried = repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, ["nd4j-native"], root / "carried"
                )
            commands = repository.snapshot_deploy_commands(
                root, self.VERSION, "central-portal-snapshots", self.URL, carried=carried
            )
            self.assertEqual(1, len(commands))
            command = commands[0]
            self.assertIn(f"-Dfile={root / 'carried' / 'nd4j-native' / 'nd4j-native-1.0.0-SNAPSHOT.jar'}", command)
            self.assertIn("-Dpackaging=jar", command)
            self.assertIn("-Dclassifiers=linux-x86_64-compat,linux-x86_64", command)

    def test_checksum_mismatch_stops_the_publication(self):
        published = [("macosx-arm64", "jar", "1.0.0-20261211.131735-194")]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "tokenizers-native", ["linux-arm64"])
            _, patches = self.remote("tokenizers-native", published, corrupt="macosx-arm64")
            with patches[0], patches[1], self.assertRaisesRegex(ValueError, "does not match its published SHA-1"):
                repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, ["tokenizers-native"], root / "carried", retry_delay=0.0
                )

    def test_transient_checksum_mismatch_recovers_on_retry(self):
        published = [("macosx-arm64", "jar", "1.0.0-20261211.131735-194")]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "tokenizers-native", ["linux-arm64"])
            _, patches = self.remote("tokenizers-native", published)
            real_download = patches[1].kwargs["side_effect"]
            calls = []

            def flaky_download(url: str, destination: Path) -> str:
                calls.append(url)
                if len(calls) == 1:
                    destination.write_bytes(b"truncated")
                    return "0" * 40
                return real_download(url, destination)

            with patches[0], mock.patch.object(repository, "download_remote", side_effect=flaky_download):
                carried = repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, ["tokenizers-native"], root / "carried", retry_delay=0.0
                )
            self.assertEqual(2, len(calls))
            self.assertEqual(["macosx-arm64"], [c for _, c, _ in carried["tokenizers-native"]])

    def test_listed_file_without_a_checksum_stops_the_publication(self):
        published = [("macosx-arm64", "jar", "1.0.0-20261211.131735-194")]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(root, "tokenizers-native", ["linux-arm64"])
            _, patches = self.remote("tokenizers-native", published, missing="macosx-arm64")
            with patches[0], patches[1], self.assertRaisesRegex(ValueError, "has no checksum for it"):
                repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, ["tokenizers-native"], root / "carried"
                )

    def test_malformed_index_entries_are_rejected(self):
        for classifier, extension, value in (
            ("../escape", "jar", "1.0.0-20261211.131735-194"),
            ("linux-arm64", "jar", "1.0.0-SNAPSHOT"),
            ("linux-arm64", "jar", "2.0.0-20261211.131735-194"),
            ("linux-arm64", "", "1.0.0-20261211.131735-194"),
        ):
            with self.subTest(classifier=classifier, extension=extension, value=value):
                with self.assertRaises(ValueError):
                    repository.advertised_snapshot_files(
                        self.index("tokenizers-native", [(classifier, extension, value)]), self.VERSION
                    )

    def test_carry_forward_skips_stale_split_deps_parts_when_primary_classifier_is_staged(self):
        published = [
            ("", "jar", "1.0.0-20261225.100000-10"),
            ("", "pom", "1.0.0-20261225.100000-10"),
            ("linux-x86_64-zluda-rocm-7.2.4", "jar", "1.0.0-20261225.100000-10"),
            ("linux-x86_64-zluda-rocm-7.2.4-deps1", "jar", "1.0.0-20261225.100000-10"),
            ("linux-x86_64-zluda-rocm-7.2.4-deps2", "jar", "1.0.0-20261225.100000-10"),
            ("linux-x86_64-zluda-rocm-6.2.4", "jar", "1.0.0-20261225.100000-10"),
            ("linux-x86_64-zluda-rocm-6.2.4-deps1", "jar", "1.0.0-20261225.100000-10"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.stage(
                root,
                "nd4j-zluda-12.9",
                ["linux-x86_64-zluda-rocm-7.2.4", "linux-x86_64-zluda-rocm-7.2.4-deps1"],
            )
            _, patches = self.remote("nd4j-zluda-12.9", published)
            with patches[0], patches[1]:
                carried = repository.carry_forward_snapshot_attachments(
                    root, self.VERSION, self.URL, repository.SNAPSHOT_CARRY_FORWARD, root / "carried"
                )
            carried_classifiers = [classifier for _, classifier, _ in carried.get("nd4j-zluda-12.9", [])]
            self.assertEqual(
                [
                    "linux-x86_64-zluda-rocm-6.2.4",
                    "linux-x86_64-zluda-rocm-6.2.4-deps1",
                ],
                carried_classifiers,
            )

    def test_command_line_default_names_the_tokenizer_components(self):
        self.assertEqual(
            (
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
            ),
            repository.SNAPSHOT_CARRY_FORWARD,
        )
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["repository.py", "deploy-snapshot", "--repository", temporary,
                         "--release-version", self.VERSION]
            environment = {"CENTRAL_SONATYPE_TOKEN_USERNAME": "user", "CENTRAL_SONATYPE_TOKEN_PASSWORD": "token"}
            with (
                mock.patch.object(sys, "argv", arguments),
                mock.patch.dict(repository.os.environ, environment),
                mock.patch.object(repository, "deploy_snapshot") as deploy,
            ):
                repository.main()
            self.assertEqual(repository.SNAPSHOT_CARRY_FORWARD, deploy.call_args.args[5])
            with (
                mock.patch.object(sys, "argv", [*arguments, "--carry-forward", "nd4j-native"]),
                mock.patch.dict(repository.os.environ, environment),
                mock.patch.object(repository, "deploy_snapshot") as deploy,
            ):
                repository.main()
            self.assertEqual(["nd4j-native"], deploy.call_args.args[5])


class OversizedClassifierSplitTests(unittest.TestCase):
    def _build_classifier_jar(self, path: Path, entries: dict[str, bytes]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\r\n\r\n")
            for name, payload in entries.items():
                archive.writestr(name, payload)

    def test_splits_oversized_classifier_jar_preserving_all_entries_and_crcs(self):
        version = "1.0.0-rewrite-alpha"
        prefix = "org/nd4j/linalg/jcublas/bindings/linux-x86_64-zluda-rocm-7.2.4/"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jar_dir = root / "org/eclipse/deeplearning4j/nd4j-zluda-12.9" / version
            primary_jar = jar_dir / f"nd4j-zluda-12.9-{version}-linux-x86_64-zluda-rocm-7.2.4.jar"
            # High-entropy incompressible payloads so compressed sizes deterministically exceed test limit.
            import os as _os
            entries = {
                prefix + "shared-runtime-manifest.txt": b"# nd4j-shared-runtime-manifest-v1\n# runtime-count=2\nlibLLVM.so\nlibMLIR.so\n",
                prefix + "libjnind4jcuda.so": _os.urandom(1200),
                prefix + "libnd4jcuda.so": _os.urandom(1800),
                prefix + "libLLVM.so": _os.urandom(2600),
                prefix + "libMLIR.so": _os.urandom(2600),
                prefix + "rocblas/library/TensileLibrary.dat": _os.urandom(2600),
            }
            self._build_classifier_jar(primary_jar, entries)
            original_size = primary_jar.stat().st_size
            self.assertGreater(original_size, 5000)

            rel = primary_jar.relative_to(root).as_posix()
            ownership = {rel: ["worker-zluda"]}
            records = repository.split_oversized_classifier_jars(
                root,
                ownership,
                max_artifact_bytes=5000,
                part_target_bytes=3500,
            )

            self.assertEqual(1, len(records))
            self.assertLessEqual(primary_jar.stat().st_size, 5000)
            parts = records[0]["parts"]
            self.assertGreaterEqual(len(parts), 2)
            for idx, part in enumerate(parts, start=1):
                part_path = root / part["path"]
                self.assertTrue(part_path.is_file())
                self.assertTrue(part_path.name.endswith(f"-deps{idx}.jar"))
                self.assertLessEqual(part_path.stat().st_size, 5000)
                self.assertEqual(["worker-zluda"], ownership[part["path"]])

            # Primary MUST keep manifest and core ND4J/JNI libs.
            with zipfile.ZipFile(primary_jar, "r") as zf:
                primary_names = {i.filename for i in zf.infolist() if not i.is_dir()}
            self.assertIn(prefix + "shared-runtime-manifest.txt", primary_names)
            self.assertIn(prefix + "libjnind4jcuda.so", primary_names)
            self.assertIn(prefix + "libnd4jcuda.so", primary_names)

            # Union across primary + all -depsN parts equals exact original payload map.
            recovered = {}
            for archive_path in [primary_jar, *(root / p["path"] for p in parts)]:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir() or info.filename.startswith("META-INF/"):
                            continue
                        self.assertNotIn(info.filename, recovered)
                        recovered[info.filename] = zf.read(info.filename)
            self.assertEqual(entries, recovered)

    def test_leaves_under_limit_classifier_jar_untouched(self):
        version = "1.0.0-rewrite-alpha"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jar_dir = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.9" / version
            jar_path = jar_dir / f"nd4j-cuda-12.9-{version}-linux-x86_64.jar"
            self._build_classifier_jar(
                jar_path,
                {"org/nd4j/linalg/jcublas/bindings/linux-x86_64/libnd4jcuda.so": b"small"},
            )
            before = jar_path.read_bytes()
            ownership = {jar_path.relative_to(root).as_posix(): ["worker-cuda"]}
            records = repository.split_oversized_classifier_jars(
                root, ownership, max_artifact_bytes=100_000, part_target_bytes=50_000
            )
            self.assertEqual([], records)
            self.assertEqual(before, jar_path.read_bytes())

    def test_chunks_single_oversized_primary_binary_with_manifest_and_crc_verification(self):
        version = "1.0.0-SNAPSHOT"
        prefix = "org/nd4j/linalg/jcublas/bindings/linux-x86_64-compile/"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jar_dir = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.6" / version
            primary_jar = jar_dir / f"nd4j-cuda-12.6-{version}-linux-x86_64-compile.jar"
            rng_payload = b"".join(hashlib.sha256(f"primary-{i}".encode()).digest() for i in range(400))
            overflow_payload = b"".join(hashlib.sha256(f"overflow-{i}".encode()).digest() for i in range(70))
            entries = {
                prefix + "shared-runtime-manifest.txt": b"# nd4j-shared-runtime-manifest-v1\n# runtime-count=1\nlibMLIR.so\n",
                prefix + "libjnind4jcuda.so": b"jni-bridge",
                prefix + "libnd4jcuda.so": rng_payload,
                prefix + "libMLIR.so": overflow_payload,
            }
            self._build_classifier_jar(primary_jar, entries)

            rel = primary_jar.relative_to(root).as_posix()
            ownership = {rel: ["worker-cuda-12-6"]}
            records = repository.split_oversized_classifier_jars(
                root,
                ownership,
                max_artifact_bytes=5500,
                part_target_bytes=4500,
            )

            self.assertEqual(1, len(records))
            self.assertLessEqual(primary_jar.stat().st_size, 5500)
            parts = records[0]["parts"]
            self.assertGreaterEqual(len(parts), 4)
            for idx, part in enumerate(parts, start=1):
                part_path = root / part["path"]
                self.assertTrue(part_path.is_file())
                self.assertTrue(part_path.name.endswith(f"-deps{idx}.jar"))
                self.assertLessEqual(part_path.stat().st_size, 5500)

            with zipfile.ZipFile(primary_jar, "r") as zf:
                primary_names = {i.filename for i in zf.infolist() if not i.is_dir()}
                manifest_text = zf.read(prefix + repository.SPLIT_BINARY_MANIFEST_NAME).decode("utf-8")
            self.assertIn(prefix + "shared-runtime-manifest.txt", primary_names)
            self.assertIn(prefix + "libjnind4jcuda.so", primary_names)
            self.assertNotIn(prefix + "libnd4jcuda.so", primary_names)
            self.assertIn("# nd4j-split-binary-manifest-v1", manifest_text)
            self.assertIn("# binary-count=1", manifest_text)
            expected_sha = hashlib.sha256(rng_payload).hexdigest()
            self.assertIn(f"libnd4jcuda.so|sha256={expected_sha}|size={len(rng_payload)}|chunks=", manifest_text)

            chunk_line = next(line for line in manifest_text.splitlines() if line.startswith("libnd4jcuda.so|"))
            chunk_names = chunk_line.split("|chunks=", 1)[1].split(",")
            all_entries = {}
            for archive_path in [primary_jar, *(root / p["path"] for p in parts)]:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir() or info.filename.startswith("META-INF/"):
                            continue
                        all_entries[info.filename] = zf.read(info.filename)
            reassembled = b"".join(all_entries[prefix + name] for name in chunk_names)
            self.assertEqual(rng_payload, reassembled)
            self.assertEqual(overflow_payload, all_entries[prefix + "libMLIR.so"])

    def test_split_jar_enables_zip64_when_entry_exceeds_zip64_limit(self):
        version = "1.0.0-SNAPSHOT"
        prefix = "org/nd4j/linalg/jcublas/bindings/linux-x86_64-compile/"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jar_dir = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.6" / version
            primary_jar = jar_dir / f"nd4j-cuda-12.6-{version}-linux-x86_64-compile.jar"
            large_primary = b"".join(hashlib.sha256(f"zip64-{i}".encode()).digest() for i in range(300))
            overflow_payload = b"".join(hashlib.sha256(f"overflow-{i}".encode()).digest() for i in range(40))
            with mock.patch.object(zipfile, "ZIP64_LIMIT", 4096):
                primary_jar.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(primary_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for name, payload in (
                        (prefix + "shared-runtime-manifest.txt", b"# nd4j-shared-runtime-manifest-v1\n# runtime-count=1\nlibMLIR.so\n"),
                        (prefix + "libjnind4jcuda.so", b"jni-bridge"),
                        (prefix + "libnd4jcuda.so", large_primary),
                        (prefix + "libMLIR.so", overflow_payload),
                    ):
                        info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                        info.compress_type = zipfile.ZIP_DEFLATED
                        with zf.open(info, "w", force_zip64=len(payload) >= zipfile.ZIP64_LIMIT) as writer:
                            writer.write(payload)

                rel = primary_jar.relative_to(root).as_posix()
                ownership = {rel: ["worker-cuda-12-6"]}
                records = repository.split_oversized_classifier_jars(
                    root,
                    ownership,
                    max_artifact_bytes=4000,
                    part_target_bytes=3000,
                )
            self.assertEqual(1, len(records))
            self.assertLessEqual(primary_jar.stat().st_size, 4000)
            with zipfile.ZipFile(primary_jar, "r") as zf:
                manifest_text = zf.read(prefix + repository.SPLIT_BINARY_MANIFEST_NAME).decode("utf-8")
            chunk_line = next(line for line in manifest_text.splitlines() if line.startswith("libnd4jcuda.so|"))
            chunk_names = chunk_line.split("|chunks=", 1)[1].split(",")
            all_entries = {}
            for archive_path in [primary_jar, *(root / p["path"] for p in records[0]["parts"])]:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir() or info.filename.startswith("META-INF/"):
                            continue
                        all_entries[info.filename] = zf.read(info.filename)
            self.assertEqual(large_primary, b"".join(all_entries[prefix + name] for name in chunk_names))
            self.assertEqual(overflow_payload, all_entries[prefix + "libMLIR.so"])


if __name__ == "__main__":
    unittest.main()

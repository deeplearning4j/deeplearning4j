#!/usr/bin/env python3
"""Tests for shared Maven repository materialization."""

from __future__ import annotations

import importlib.util
import io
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
                mock.patch.object(repository, "validate_snapshot_classifiers"),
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
                mock.patch.object(repository, "validate_snapshot_classifiers"),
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


class SnapshotClassifierTests(unittest.TestCase):
    VERSION = "1.0.0-SNAPSHOT"
    URL = "https://example.invalid/snapshots/"

    def component(self, root, artifact, classifiers=()):
        directory = root / "org/eclipse/deeplearning4j" / artifact / self.VERSION
        directory.mkdir(parents=True)
        base = f"{artifact}-{self.VERSION}"
        (directory / f"{base}.pom").write_text("<project/>")
        for classifier, extension in classifiers:
            (directory / f"{base}-{classifier}.{extension}").write_bytes(b"payload")
        return directory

    def metadata(self, classifiers, namespace="", artifact="example", group="org.eclipse.deeplearning4j"):
        ns = f' xmlns="{namespace}"' if namespace else ""
        entries = "".join(
            f"<snapshotVersion><classifier>{classifier}</classifier>"
            f"<extension>{extension}</extension><value>1.0.0-20260923.091021-166</value>"
            f"<updated>20260923091021</updated></snapshotVersion>"
            for classifier, extension in classifiers
        )
        return io.BytesIO(
            (f"<metadata{ns}><groupId>{group}</groupId><artifactId>{artifact}</artifactId>"
             f"<version>{self.VERSION}</version><versioning>"
             f"<snapshotVersions>{entries}</snapshotVersions></versioning></metadata>").encode()
        )

    def not_found(self):
        return repository.urllib.error.HTTPError(self.URL, 404, "Not found", {}, None)

    def test_tokenizers_require_all_jvm_hosts_even_after_partial_metadata(self):
        for artifact in ("tokenizers-native", "tokenizers-native-preset"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                present = {(host, "jar") for host in repository.TOKENIZER_JVM_CLASSIFIERS
                           if host != "windows-x86_64"}
                self.component(root, artifact, present)
                with mock.patch.object(repository.urllib.request, "urlopen", side_effect=self.not_found()):
                    with self.assertRaisesRegex(ValueError, "missing.*windows-x86_64"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_complete_tokenizer_jvm_set_can_publish_new_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for artifact in ("tokenizers-native", "tokenizers-native-preset"):
                self.component(root, artifact, {(host, "jar") for host in repository.TOKENIZER_JVM_CLASSIFIERS})
            with mock.patch.object(repository.urllib.request, "urlopen", side_effect=self.not_found()):
                repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_remote_classifier_and_extension_must_both_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("android-arm64", "jar")})
            with mock.patch.object(repository.urllib.request, "urlopen",
                                   return_value=self.metadata([("android-arm64", "aar")])):
                with self.assertRaisesRegex(ValueError, "android-arm64.*aar"):
                    repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_existing_optional_tokenizer_classifiers_cannot_be_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "tokenizers-native", {(host, "jar") for host in repository.TOKENIZER_JVM_CLASSIFIERS})
            with mock.patch.object(repository.urllib.request, "urlopen",
                                   return_value=self.metadata([("android-arm64", "jar")], artifact="tokenizers-native")):
                with self.assertRaisesRegex(ValueError, "missing.*android-arm64"):
                    repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_namespaced_remote_metadata_with_all_attachments_is_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classifiers = {("sources", "jar"), ("android-arm64", "aar")}
            self.component(root, "example", classifiers)
            with mock.patch.object(repository.urllib.request, "urlopen",
                                   return_value=self.metadata(classifiers, "http://maven.apache.org/METADATA/1.1.0")) as fetch:
                repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)
            fetch.assert_called_once_with(
                self.URL + "org/eclipse/deeplearning4j/example/1.0.0-SNAPSHOT/maven-metadata.xml", timeout=60)

    def test_forbidden_or_network_failure_is_not_a_new_snapshot(self):
        errors = [repository.urllib.error.HTTPError(self.URL, 403, "Forbidden", {}, None),
                  repository.urllib.error.HTTPError(self.URL, 500, "Server error", {}, None),
                  repository.urllib.error.URLError("offline"), TimeoutError()]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example")
            for error in errors:
                with self.subTest(error=type(error).__name__), mock.patch.object(
                        repository.urllib.request, "urlopen", side_effect=error):
                    with self.assertRaisesRegex(RuntimeError, "Cannot check snapshot metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_invalid_metadata_fails_closed(self):
        payloads = [b"not xml", b"<metadata/>",
                    b"<metadata><version>wrong-SNAPSHOT</version><versioning><snapshotVersions/></versioning></metadata>"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example")
            for payload in payloads:
                with self.subTest(payload=payload), mock.patch.object(
                        repository.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                    with self.assertRaises((ValueError, ET.ParseError)):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_wrong_coordinate_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("sources", "jar")})
            for kwargs in ({"artifact": "other"}, {"group": "wrong.group"}):
                with self.subTest(kwargs=kwargs), mock.patch.object(
                        repository.urllib.request, "urlopen",
                        return_value=self.metadata([("sources", "jar")], **kwargs)):
                    with self.assertRaisesRegex(ValueError, "Invalid snapshot metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_malformed_unclassified_entries_fail_closed(self):
        valid = self.metadata([("", "pom")]).getvalue()
        payloads = [valid.replace(b"<extension>pom</extension>", b""),
                    valid.replace(b"<value>1.0.0-20260923.091021-166</value>", b""),
                    valid.replace(b"<updated>20260923091021</updated>", b"<updated>invalid</updated>")]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example")
            for payload in payloads:
                with self.subTest(payload=payload), mock.patch.object(
                        repository.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                    with self.assertRaisesRegex(ValueError, "Invalid snapshot classifier metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_duplicate_entry_fields_fail_closed_even_with_empty_first_classifier(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("sources", "jar")})
            for field in ("classifier", "extension", "value", "updated"):
                metadata = ET.fromstring(self.metadata([("", "pom")]).getvalue())
                entry = metadata.find("versioning/snapshotVersions/snapshotVersion")
                ET.SubElement(entry, field).text = "linux-x86_64" if field == "classifier" else entry.findtext(field)
                with self.subTest(field=field), mock.patch.object(
                        repository.urllib.request, "urlopen", return_value=io.BytesIO(ET.tostring(metadata))):
                    with self.assertRaisesRegex(ValueError, "Invalid snapshot classifier metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_nested_entry_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("sources", "jar")})
            for field in ("classifier", "extension", "value", "updated"):
                metadata = ET.fromstring(self.metadata([("", "pom")]).getvalue())
                element = metadata.find(f"versioning/snapshotVersions/snapshotVersion/{field}")
                ET.SubElement(element, "hidden").text = "linux-x86_64"
                with self.subTest(field=field), mock.patch.object(
                        repository.urllib.request, "urlopen", return_value=io.BytesIO(ET.tostring(metadata))):
                    with self.assertRaisesRegex(ValueError, "Invalid snapshot classifier metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_ambiguous_coordinate_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("sources", "jar")})
            for field in ("groupId", "artifactId", "version"):
                for nested in (False, True):
                    metadata = ET.fromstring(self.metadata([("sources", "jar")]).getvalue())
                    parent = metadata.find(field) if nested else metadata
                    ET.SubElement(parent, "hidden" if nested else field).text = "other"
                    with self.subTest(field=field, nested=nested), mock.patch.object(
                            repository.urllib.request, "urlopen", return_value=io.BytesIO(ET.tostring(metadata))):
                        with self.assertRaisesRegex(ValueError, "Invalid snapshot metadata"):
                            repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_duplicate_version_containers_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("sources", "jar")})
            for field in ("versioning", "snapshotVersions"):
                metadata = ET.fromstring(self.metadata([("sources", "jar")]).getvalue())
                parent = metadata if field == "versioning" else metadata.find("versioning")
                ET.SubElement(parent, field)
                with self.subTest(field=field), mock.patch.object(
                        repository.urllib.request, "urlopen", return_value=io.BytesIO(ET.tostring(metadata))):
                    with self.assertRaisesRegex(ValueError, "Invalid snapshot metadata"):
                        repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_absent_classifier_field_remains_valid_for_unclassified_entry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example")
            payload = self.metadata([("", "pom")]).getvalue().replace(b"<classifier></classifier>", b"")
            with mock.patch.object(repository.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                repository.validate_snapshot_classifiers(root, self.VERSION, self.URL)

    def test_all_components_checked_before_first_maven_upload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.component(root, "example", {("linux-x86_64", "jar")})
            self.component(root, "tokenizers-native", {("macosx-arm64", "jar")})
            with (mock.patch.object(repository.urllib.request, "urlopen", side_effect=self.not_found()),
                  mock.patch.object(repository, "resolve_maven_command") as resolve,
                  mock.patch.object(repository.subprocess, "run") as run):
                with self.assertRaisesRegex(ValueError, "Incomplete snapshot classifiers"):
                    repository.deploy_snapshot(root, self.VERSION, "central-portal-snapshots", self.URL)
                resolve.assert_not_called()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()

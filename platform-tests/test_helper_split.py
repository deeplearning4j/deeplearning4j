"""Tests for release/central/helper_split.py and ossrh.py --split-helpers integration."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from release.central import helper_split, ossrh, repository as repo_mod  # noqa: E402

GROUP = "org.eclipse.deeplearning4j"
VERSION = "1.0.0-rewrite-alpha"
PROFILE = "org.eclipse.deeplearning4j"
REPO = "org.eclipse.deeplearning4j--test-open-repo"


def _write_fake_jar(path: Path, payload_name: str, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\n")
        zf.writestr(payload_name, data)


def _fake_gpg(command, **kwargs):
    out_index = command.index("--output") + 1
    Path(command[out_index]).write_text("fake-gpg-signature\n", encoding="ascii")


class HelperSplitTests(unittest.TestCase):
    def test_classify_cpu_helpers_and_base(self):
        base_cases = [
            "linux-x86_64",
            "linux-x86_64-compat",
            "windows-x86_64",
            "linux-arm64",
            "macosx-arm64",
            "android-arm64",
            "android-x86_64",
            "ios-arm64",
        ]
        for cls in base_cases:
            p = helper_split.classify_helper_artifact("nd4j-native", cls)
            self.assertEqual("nd4j-native", p.target_artifact_id, cls)
            self.assertEqual(cls, p.target_classifier)
            self.assertIsNone(p.parent_dependency)
            self.assertFalse(p.is_primary_main_jar)

        expected = {
            "linux-x86_64-avx2": "nd4j-native-avx2",
            "windows-x86_64-avx2": "nd4j-native-avx2",
            "linux-x86_64-avx512": "nd4j-native-avx512",
            "windows-x86_64-avx512": "nd4j-native-avx512",
            "linux-x86_64-onednn": "nd4j-native-onednn",
            "linux-x86_64-onednn-avx2": "nd4j-native-onednn",
            "linux-x86_64-onednn-avx512": "nd4j-native-onednn",
            "windows-x86_64-onednn": "nd4j-native-onednn",
            "windows-x86_64-onednn-avx2": "nd4j-native-onednn",
            "windows-x86_64-onednn-avx512": "nd4j-native-onednn",
            "linux-arm64-onednn": "nd4j-native-onednn",
            "linux-x86_64-compile": "nd4j-native-compile",
            "windows-x86_64-compile": "nd4j-native-compile",
            "linux-arm64-compile": "nd4j-native-compile",
            "macosx-arm64-compile": "nd4j-native-compile",
            "linux-x86_64-compile-avx2": "nd4j-native-compile-avx2",
            "linux-x86_64-compile-avx512": "nd4j-native-compile-avx512",
            "linux-arm64-onednn-compile": "nd4j-native-onednn-compile",
            "linux-arm64-armcompute": "nd4j-native-armcompute",
            "linux-arm64-armcompute-compile": "nd4j-native-armcompute",
            "macosx-arm64-mps": "nd4j-native-mps",
            "macosx-arm64-mps-compile": "nd4j-native-mps",
        }
        for cls, target in expected.items():
            p = helper_split.classify_helper_artifact("nd4j-native", cls)
            self.assertEqual(target, p.target_artifact_id, cls)
            self.assertEqual(cls, p.target_classifier)
            self.assertEqual("nd4j-native", p.parent_dependency)
            self.assertFalse(p.is_primary_main_jar)

    def test_classify_cuda_129_131_126_and_zluda(self):
        for aid in ("nd4j-cuda-12.9", "nd4j-cuda-13.1"):
            self.assertEqual(aid, helper_split.classify_helper_artifact(aid, "linux-x86_64").target_artifact_id)
            self.assertEqual(aid, helper_split.classify_helper_artifact(aid, "windows-x86_64").target_artifact_id)
            p_cudnn = helper_split.classify_helper_artifact(aid, "linux-x86_64-cudnn")
            self.assertEqual(f"{aid}-cudnn", p_cudnn.target_artifact_id)
            self.assertEqual("linux-x86_64-cudnn", p_cudnn.target_classifier)
            self.assertEqual(aid, p_cudnn.parent_dependency)
            p_comp = helper_split.classify_helper_artifact(aid, "windows-x86_64-compile")
            self.assertEqual(f"{aid}-compile", p_comp.target_artifact_id)
            self.assertEqual("windows-x86_64-compile", p_comp.target_classifier)

        # CUDA 12.6 splits by helper + OS with primary main JAR and -depsN companions
        p126 = helper_split.classify_helper_artifact("nd4j-cuda-12.6", "linux-x86_64-cudnn")
        self.assertEqual("nd4j-cuda-12.6-cudnn-linux-x86_64", p126.target_artifact_id)
        self.assertIsNone(p126.target_classifier)
        self.assertTrue(p126.is_primary_main_jar)
        self.assertEqual("nd4j-cuda-12.6", p126.parent_dependency)

        p126_d1 = helper_split.classify_helper_artifact("nd4j-cuda-12.6", "linux-x86_64-cudnn-deps1")
        self.assertEqual("nd4j-cuda-12.6-cudnn-linux-x86_64-deps1", p126_d1.target_artifact_id)
        self.assertEqual("nd4j-cuda-12.6-cudnn-linux-x86_64", p126_d1.owner_artifact_id)
        self.assertEqual(1, p126_d1.deps_index)
        self.assertTrue(p126_d1.is_primary_main_jar)

        # ZLUDA splits by ROCm version + compile + OS + -depsN companions
        pz = helper_split.classify_helper_artifact("nd4j-zluda-12.9", "linux-x86_64-zluda-rocm-7.2.4-compile")
        self.assertEqual("nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64", pz.target_artifact_id)
        self.assertEqual("nd4j-zluda-12.9", pz.parent_dependency)
        self.assertTrue(pz.is_primary_main_jar)

        pz_d2 = helper_split.classify_helper_artifact("nd4j-zluda-12.9", "linux-x86_64-zluda-rocm-7.2.4-compile-deps2")
        self.assertEqual("nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64-deps2", pz_d2.target_artifact_id)
        self.assertEqual("nd4j-zluda-12.9-rocm-7.2.4-compile-linux-x86_64", pz_d2.owner_artifact_id)
        self.assertEqual(2, pz_d2.deps_index)

        # Unrelated backend stays untouched
        pv = helper_split.classify_helper_artifact("nd4j-vulkan", "linux-x86_64-vulkan-mlir")
        self.assertEqual("nd4j-vulkan", pv.target_artifact_id)
        self.assertEqual("linux-x86_64-vulkan-mlir", pv.target_classifier)

    def test_split_zluda_with_deps_passes_sign_and_wires_pom_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src_dir = root / "org/eclipse/deeplearning4j/nd4j-zluda-12.9" / VERSION
            _write_fake_jar(
                src_dir / f"nd4j-zluda-12.9-{VERSION}-linux-x86_64-zluda-rocm-7.2.4.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64-zluda-rocm-7.2.4/libnd4jcuda.so",
                b"primary-elf",
            )
            _write_fake_jar(
                src_dir / f"nd4j-zluda-12.9-{VERSION}-linux-x86_64-zluda-rocm-7.2.4-deps1.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64-zluda-rocm-7.2.4/libamdhip64.so",
                b"deps1-elf",
            )
            _write_fake_jar(
                src_dir / f"nd4j-zluda-12.9-{VERSION}-linux-x86_64-zluda-rocm-7.2.4-deps2.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64-zluda-rocm-7.2.4/librocblas.so",
                b"deps2-elf",
            )

            moved = helper_split.split_repository_by_helpers(root)
            owner = "nd4j-zluda-12.9-rocm-7.2.4-linux-x86_64"
            self.assertIn(owner, moved)
            self.assertIn(f"{owner}-deps1", moved)
            self.assertIn(f"{owner}-deps2", moved)
            # Classifier-only source dir was cleaned up
            self.assertFalse((root / "org/eclipse/deeplearning4j/nd4j-zluda-12.9").exists())

            # POM declares transitive dependencies on nd4j-zluda-12.9 + deps1 + deps2
            pom = ET.parse(root / "org/eclipse/deeplearning4j" / owner / VERSION / f"{owner}-{VERSION}.pom").getroot()
            dep_aids = [el.text for el in pom.findall(".//{*}dependencies/{*}dependency/{*}artifactId")]
            self.assertEqual(["nd4j-zluda-12.9", f"{owner}-deps1", f"{owner}-deps2"], dep_aids)

            # Full offline Central metadata validation + GPG signing + completeness check passes!
            with mock.patch.object(repo_mod.subprocess, "run", side_effect=_fake_gpg):
                repo_mod.sign_repository(root, allow_classifier_only=True)

            for aid in (owner, f"{owner}-deps1", f"{owner}-deps2"):
                base = root / "org/eclipse/deeplearning4j" / aid / VERSION / f"{aid}-{VERSION}"
                for suffix in (".pom", ".jar", "-sources.jar", "-javadoc.jar"):
                    self.assertTrue(Path(str(base) + suffix + ".asc").is_file())
                    self.assertTrue(Path(str(base) + suffix + ".sha1").is_file())
                    self.assertTrue(Path(str(base) + suffix + ".md5").is_file())

    def test_multi_os_helper_metadata_is_byte_identical_across_steps(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            r1, r2 = Path(d1), Path(d2)
            _write_fake_jar(
                r1 / "org/eclipse/deeplearning4j/nd4j-cuda-12.9" / VERSION / f"nd4j-cuda-12.9-{VERSION}-linux-x86_64-cudnn.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64-cudnn/libnd4jcuda.so",
                b"linux-cudnn",
            )
            _write_fake_jar(
                r2 / "org/eclipse/deeplearning4j/nd4j-cuda-12.9" / VERSION / f"nd4j-cuda-12.9-{VERSION}-windows-x86_64-cudnn.jar",
                "org/nd4j/linalg/jcublas/bindings/windows-x86_64-cudnn/nd4jcuda.dll",
                b"win-cudnn",
            )
            helper_split.split_repository_by_helpers(r1)
            helper_split.split_repository_by_helpers(r2)

            for suffix in (".pom", ".jar", "-sources.jar", "-javadoc.jar"):
                p1 = r1 / "org/eclipse/deeplearning4j/nd4j-cuda-12.9-cudnn" / VERSION / f"nd4j-cuda-12.9-cudnn-{VERSION}{suffix}"
                p2 = r2 / "org/eclipse/deeplearning4j/nd4j-cuda-12.9-cudnn" / VERSION / f"nd4j-cuda-12.9-cudnn-{VERSION}{suffix}"
                self.assertEqual(p1.read_bytes(), p2.read_bytes(), f"non-deterministic {suffix}")

    def test_ossrh_upload_split_helpers_with_glob_only_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            src = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.6" / VERSION
            _write_fake_jar(
                src / f"nd4j-cuda-12.6-{VERSION}-linux-x86_64.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64/libnd4jcuda.so",
                b"linux-primary",
            )
            _write_fake_jar(
                src / f"nd4j-cuda-12.6-{VERSION}-linux-x86_64-deps1.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64/libnd4jcuda.so.part1",
                b"linux-part1",
            )
            _write_fake_jar(
                src / f"nd4j-cuda-12.6-{VERSION}-linux-x86_64-cudnn.jar",
                "org/nd4j/linalg/jcublas/bindings/linux-x86_64-cudnn/libnd4jcuda.so",
                b"linux-cudnn",
            )
            receipt = Path(directory) / "receipt.json"
            uploaded = []

            def fake_run(command, **kwargs):
                if command and command[0] == "gpg":
                    _fake_gpg(command, **kwargs)
                    return
                group = root / "org/eclipse/deeplearning4j"
                uploaded.extend(sorted(p.name for p in group.iterdir() if p.is_dir()))

            with mock.patch.object(ossrh, "check_open"), \
                 mock.patch.object(ossrh, "_head_url", return_value=(404, {})), \
                 mock.patch.object(ossrh, "resolve_maven_command", return_value=["mvn"]), \
                 mock.patch.object(ossrh.subprocess, "run", side_effect=fake_run):
                ossrh.upload(
                    root,
                    PROFILE,
                    REPO,
                    receipt,
                    allow_classifier_only=True,
                    split_helpers=True,
                    only_artifacts=["nd4j-cuda-12.6-linux-x86_64", "nd4j-cuda-12.6-linux-x86_64-deps*"],
                    skip_published=True,
                )

            self.assertEqual(
                ["nd4j-cuda-12.6-linux-x86_64", "nd4j-cuda-12.6-linux-x86_64-deps1"],
                uploaded,
            )

    def test_platform_pom_profiles_rewritten_to_helper_artifact_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plat_dir = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.9-platform" / VERSION
            plat_dir.mkdir(parents=True)
            pom_path = plat_dir / f"nd4j-cuda-12.9-platform-{VERSION}.pom"
            pom_path.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<project xmlns="http://maven.apache.org/POM/4.0.0">\n'
                "  <artifactId>nd4j-cuda-12.9-platform</artifactId>\n"
                "  <profiles>\n"
                "    <profile>\n"
                "      <id>cudnn</id>\n"
                "      <dependencies>\n"
                "        <dependency>\n"
                f"          <groupId>{GROUP}</groupId>\n"
                "          <artifactId>nd4j-cuda-12.9</artifactId>\n"
                f"          <version>{VERSION}</version>\n"
                "          <classifier>linux-x86_64-cudnn</classifier>\n"
                "        </dependency>\n"
                "      </dependencies>\n"
                "    </profile>\n"
                "  </profiles>\n"
                "</project>\n",
                encoding="utf-8",
            )
            helper_split.split_repository_by_helpers(root)
            parsed = ET.parse(pom_path).getroot()
            dep = parsed.find(".//{*}profiles/{*}profile/{*}dependencies/{*}dependency")
            self.assertEqual("nd4j-cuda-12.9-cudnn", dep.findtext("{*}artifactId"))
            self.assertEqual("linux-x86_64-cudnn", dep.findtext("{*}classifier"))


if __name__ == "__main__":
    unittest.main()

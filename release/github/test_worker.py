#!/usr/bin/env python3

import importlib.util
import hashlib
import os
import re
import subprocess
import shutil
import shlex
import tarfile
import textwrap
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "release/github/prepare-worker.py"
SPEC = importlib.util.spec_from_file_location("prepare_worker", MODULE_PATH)
prepare_worker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(prepare_worker)


class RetainedMavenPayloadTests(unittest.TestCase):
    def run_retention(self, root, *, corrupt=False, reject_manifest=False):
        """Execute the real action shell against a local fake R2 transport."""
        workspace = root / "workspace"
        merged = workspace / "merged"
        temp = root / "runner"
        for directory in (workspace / "release/central", workspace / "release/aws",
                          merged / "maven-repository", temp):
            directory.mkdir(parents=True, exist_ok=True)
        (merged / "maven-repository/example.jar").write_bytes(b"repository payload")
        manifest = merged / "repository-manifest.json"
        manifest.write_text('{"commit": "' + "a" * 40 + '"}\n')
        (merged / "repository-manifest.json.sha256").write_text(
            hashlib.sha256(manifest.read_bytes()).hexdigest() + "  repository-manifest.json\n")
        (workspace / "settings.xml").write_text("OUTSIDE_WORKSPACE_SECRET")
        (workspace / "release/central/repository.py").write_text(
            "import os,sys\nsys.exit(1 if os.getenv('REJECT_MANIFEST') == '1' else 0)\n")
        (workspace / "release/aws/cloud-io.py").write_text(textwrap.dedent('''\
            import argparse, os, shutil
            from pathlib import Path
            p = argparse.ArgumentParser()
            p.add_argument('action')
            p.add_argument('--bucket')
            p.add_argument('--object')
            p.add_argument('--file', type=Path)
            args = p.parse_args()
            assert args.bucket == 'dl4j-cache'
            assert os.environ['DL4J_CACHE_BACKEND'] == 'r2'
            target = Path(os.environ['FAKE_R2']) / args.object
            if args.action == 'upload':
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.file, target)
            else:
                assert not (args.file.parent / 'maven-payload.tar').exists()
                if os.getenv('CORRUPT_DOWNLOAD') == '1':
                    args.file.write_bytes(b'corrupted')
                else:
                    shutil.copyfile(target, args.file)
            '''))
        action = (ROOT / ".github/actions/retain-maven-payload/action.yml").read_text()
        script = textwrap.dedent(action.split("      run: |\n", 1)[1])
        env = dict(os.environ, MERGED_ROOT=str(merged), RUNNER_TEMP=str(temp),
                   RELEASE_VERSION="1.0.0-SNAPSHOT", SOURCE_COMMIT="a" * 40,
                   GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2", DL4J_CACHE_BACKEND="r2",
                   FAKE_R2=str(root / "r2"), CORRUPT_DOWNLOAD=str(int(corrupt)),
                   REJECT_MANIFEST=str(int(reject_manifest)))
        return subprocess.run(["bash", "-c", script], cwd=workspace, env=env,
                              text=True, capture_output=True)

    def test_verified_payload_and_completion_marker_are_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.run_retention(root)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual([], list((root / "runner").iterdir()))
            prefix = root / "r2/deeplearning4j/releases/maven-payloads/1.0.0-SNAPSHOT" / ("a" * 40) / "github-123-2"
            self.assertTrue((prefix / "repository-manifest.json").is_file())
            self.assertTrue((prefix / "repository-manifest.json.sha256").is_file())
            archive = prefix / "maven-payload.tar"
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                             (prefix / "maven-payload.tar.sha256").read_text().split()[0])
            with tarfile.open(archive) as payload:
                self.assertEqual({"maven-repository", "maven-repository/example.jar",
                                  "repository-manifest.json", "repository-manifest.json.sha256"},
                                 set(payload.getnames()))

    def test_corrupted_readback_never_uploads_completion_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.run_retention(root, corrupt=True)
            self.assertNotEqual(0, result.returncode)
            self.assertEqual([], list((root / "runner").iterdir()))
            objects = list((root / "r2").rglob("*"))
            self.assertEqual(["maven-payload.tar"], [path.name for path in objects if path.is_file()])

    def test_manifest_verification_failure_never_uploads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self.run_retention(root, reject_manifest=True)
            self.assertNotEqual(0, result.returncode)
            self.assertFalse((root / "r2").exists())

    def test_publication_handoff_rechecks_identity_and_checksum(self):
        for workflow_name, merged_name in (
            ("_release-worker.yml", ".release-worker-merged"),
            ("publish-release-worker-artifacts.yml", ".release-worker-recovery-merged"),
        ):
            workflow = (ROOT / ".github/workflows" / workflow_name).read_text()
            step = workflow.split("      - name: Verify publication handoff\n", 1)[1].split("\n      - ", 1)[0]
            script = textwrap.dedent(step.split("        run: |\n", 1)[1])
            for failure in ("none", "identity", "checksum"):
                with self.subTest(workflow=workflow_name, failure=failure), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    retained = self.run_retention(root)
                    self.assertEqual(0, retained.returncode, retained.stderr)
                    workspace = root / "workspace"
                    (workspace / "merged").rename(workspace / merged_name)
                    if failure == "checksum":
                        (workspace / merged_name / "repository-manifest.json").write_text("tampered")
                    output = root / "outputs"
                    env = dict(os.environ, GITHUB_WORKSPACE=str(workspace), GITHUB_OUTPUT=str(output),
                               RELEASE_VERSION="1.0.0-SNAPSHOT", SOURCE_COMMIT="a" * 40,
                               PUBLICATION_MODE="snapshot", REJECT_MANIFEST=str(int(failure == "identity")))
                    result = subprocess.run(["bash", "-c", script], cwd=workspace, env=env,
                                            text=True, capture_output=True)
                    if failure == "none":
                        self.assertEqual(0, result.returncode, result.stderr)
                        self.assertIn("publish=true", output.read_text())
                    else:
                        self.assertNotEqual(0, result.returncode)
                        self.assertFalse(output.exists())


CUDA_13_1_CONTAINER = (
    "nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04"
    "@sha256:08d6facb6a72f918beb3ffe5b57cff72402a203f44428831262e95c7466d4188"
)


class WorkflowMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = prepare_worker.load_json(ROOT / "release/aws/release-plan.json")
        cls.matrix = prepare_worker.load_json(ROOT / "release/github/workflow-matrix.json")

    def test_linux_containers_are_pinned_and_install_from_an_archive_snapshot(self):
        # A container tag or a live apt archive lets the toolchain change between two
        # runs of the same commit (gcc-11 ~22.04.4 on 2026-12-11), and a new compiler
        # binary invalidates every compiler-cache key.
        containers = {
            shard_id: runtime["container"]
            for shard_id, runtime in self.matrix["shards"].items()
            if "container" in runtime
        }
        self.assertTrue(containers)
        for shard_id, image in containers.items():
            with self.subTest(shard=shard_id):
                self.assertRegex(image, r"^[a-z0-9./-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$")
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        install = bootstrap.split("install_linux_packages() {", 1)[1].split("\n}\n", 1)[0]
        apt_branch = install.split("elif command -v dnf", 1)[0]
        self.assertLess(
            apt_branch.index('as_root bash "${script_dir}/ubuntu-apt-snapshot.sh"'),
            apt_branch.index("apt-get update"),
        )
        snapshot = (ROOT / "release/github/ubuntu-apt-snapshot.sh").read_text()
        identifiers = re.findall(r"^UBUNTU_APT_SNAPSHOT=([0-9]{8}T[0-9]{6}Z)$", snapshot, re.MULTILINE)
        self.assertEqual(1, len(identifiers))

    def test_every_worker_compiler_is_installed_at_a_named_build(self):
        # Installing a compiler by name takes whatever build the distribution
        # published last; each release worker names the exact build instead.
        pins = ROOT / "release/github/linux-compiler-pins.sh"
        distributions = set()
        for runtime in self.matrix["shards"].values():
            image = runtime.get("container")
            if image is None:
                continue
            tag = image.split("@", 1)[0]
            ubuntu = re.search(r"ubuntu:?([0-9]{2}\.[0-9]{2})", tag)
            if ubuntu:
                distributions.add(("ubuntu", ubuntu.group(1)))
            elif tag.startswith("almalinux:8"):
                distributions.add(("almalinux", "8.10"))
            else:
                self.fail(f"no distribution known for container {image}")
        self.assertEqual({("ubuntu", "22.04"), ("ubuntu", "24.04"), ("almalinux", "8.10")}, distributions)
        with tempfile.TemporaryDirectory() as tmp:
            for distribution, version in sorted(distributions) + [("debian", "12")]:
                arches = ["x86_64", "aarch64"] if (distribution, version) == ("ubuntu", "22.04") else ["x86_64"]
                for arch in arches:
                    with self.subTest(distribution=distribution, version=version, arch=arch):
                        os_release = Path(tmp) / f"{distribution}-{version}-{arch}"
                        os_release.write_text(f'ID={distribution}\nVERSION_ID="{version}"\n')
                        result = subprocess.run(
                            ["bash", str(pins), "specs"],
                            env={**os.environ, "DL4J_OS_RELEASE": str(os_release), "DL4J_COMPILER_PIN_ARCH": arch},
                            capture_output=True,
                            text=True,
                        )
                        if distribution == "debian":
                            self.assertNotEqual(0, result.returncode)
                            self.assertIn("no pinned compiler build", result.stderr)
                            continue
                        self.assertEqual(0, result.returncode, result.stderr)
                        specs = result.stdout.split()
                        separator = "=" if distribution == "ubuntu" else "-"
                        self.assertGreaterEqual(len(specs), 4)
                        builds = set()
                        for spec in specs:
                            match = re.fullmatch(
                                r"(gcc|g\+\+|cpp|gfortran|gcc-c\+\+|gcc-gfortran)(-[0-9]+)?"
                                + re.escape(separator)
                                + r"([0-9][^=\s]*)",
                                spec,
                            )
                            self.assertIsNotNone(match, spec)
                            builds.add(match.group(3))
                        self.assertEqual(1, len(builds), specs)
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        install = bootstrap.split("install_linux_packages() {", 1)[1].split("\n}\n", 1)[0]
        apt_branch, dnf_branch = install.split("elif command -v dnf", 1)
        self.assertIn('"${compiler_pins[@]}" \\\n      autoconf', apt_branch)
        self.assertLess(
            dnf_branch.index('as_root dnf install -y "${compiler_pins[@]}"'),
            dnf_branch.index('dnf groupinstall -y "Development Tools"'),
        )
        linux = bootstrap.split("\n  Linux)\n", 1)[1].split("\n    ;;\n", 1)[0]
        self.assertLess(linux.index("ensure_cuda_sbsa_cross"), linux.index("linux-compiler-pins.sh\" verify"))
        sbsa = bootstrap.split("ensure_cuda_sbsa_cross() {", 1)[1].split("\n}\n", 1)[0]
        self.assertNotRegex(sbsa, r"deb(-src)? (\[[^]]*\] )?https?://ports\.ubuntu\.com")
        self.assertNotIn("dpkg --add-architecture", sbsa)
        self.assertIn("https://launchpad.net/ubuntu/+archive/primary/+files/", sbsa)
        self.assertIn("sha256sum --check", sbsa)
        nvidia = re.findall(r"\b([a-z0-9][a-z0-9-]*-cross-sbsa[a-z0-9-]*)(=[^\s\\]+)?", sbsa)
        self.assertEqual(25, len(nvidia), nvidia)
        for package, build in nvidia:
            with self.subTest(nvidia=package):
                self.assertTrue(build, f"{package} is installed without a build")
        darwin = bootstrap.split("\n  Darwin)\n", 1)[1].split("\n    ;;\n", 1)[0]
        self.assertLess(darwin.index("select_pinned_xcode"), darwin.index("install_macos_packages"))
        self.assertRegex(bootstrap, r"(?m)^DL4J_XCODE_APP=/Applications/Xcode_[0-9]+(\.[0-9]+)+\.app$")

        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        setup = action.split("uses: msys2/setup-msys2@v2", 1)[1].split("\n    - name:", 1)[0]
        self.assertNotIn("install:", setup)
        self.assertIn("run: bash release/github/msys2-pinned-toolchain.sh", action)
        self.assertLess(action.index("uses: msys2/setup-msys2@v2"), action.index("msys2-pinned-toolchain.sh"))
        self.assertLess(action.index("msys2-pinned-toolchain.sh"), action.index("bootstrap-worker.ps1"))
        msys2 = (ROOT / "release/github/msys2-pinned-toolchain.sh").read_text()
        self.assertRegex(msys2, r"(?m)^GCC_BUILD=[0-9]+\.[0-9]+\.[0-9]+-[0-9]+$")
        self.assertIn('"gcc ${GCC_BUILD}"', msys2)
        self.assertLess(msys2.index("\npacman -U --noconfirm"), msys2.index("\npacman -S --noconfirm"))

    def test_both_publishers_retain_verified_payloads_before_sonatype(self):
        for name in ("_release-worker.yml", "publish-release-worker-artifacts.yml"):
            with self.subTest(workflow=name):
                workflow = (ROOT / ".github/workflows" / name).read_text()
                preparation, deployment = workflow.split("\n  deploy:\n", 1)
                preparation = preparation.split("\n  publish:\n", 1)[1]
                self.assertNotIn("concurrency:", preparation)
                self.assertNotIn("CENTRAL_SONATYPE_TOKEN_PASSWORD", preparation)
                self.assertIn("needs.publish.outputs.publish == 'true'", deployment)
                if name == "_release-worker.yml":
                    self.assertIn(
                        "if: ${{ always() && needs.matrix.result == 'success' && needs.publish.result == 'success' && needs.publish.outputs.publish == 'true' }}",
                        deployment,
                    )
                self.assertIn("group: ossrh-upload-${{ needs.publish.outputs['publication-mode'] == 'snapshot' && 'snapshots' || inputs.stagingRepositoryId }}", deployment)
                self.assertIn("name: verified-maven-handoff", preparation)
                self.assertIn("name: verified-maven-handoff", deployment)
                self.assertIn("--commit \"$SOURCE_COMMIT\"", deployment)
                self.assertIn("sha256sum --check repository-manifest.json.sha256", deployment)
                self.assertIn("R2_ACCESS_KEY_ID:\n        required: true", workflow)
                self.assertIn("R2_SECRET_ACCESS_KEY:\n        required: true", workflow)
                retain = workflow.index("      - name: Retain verified Maven payload in R2 before publication")
                configure = workflow.index("      - name: Configure Maven Central snapshots")
                step = workflow[retain:workflow.index("      - name: Hand off verified Maven repository")]
                self.assertIn("uses: ./.github/actions/retain-maven-payload", step)
                self.assertNotIn("if:", step)  # Verified dry-run payloads are retained too.
                self.assertLess(retain, workflow.index("      - name: Publish merged staged Maven snapshot"))
                self.assertLess(retain, workflow.index("      - name: Upload merged Maven release to shared OPEN staging"))

    def test_prebuilt_snapshot_publisher_uses_the_same_lock(self):
        workflow = (ROOT / ".github/workflows/publish-central-from-release.yml").read_text()
        self.assertIn("endsWith(inputs.releaseVersion, '-SNAPSHOT') && 'ossrh-upload-snapshots'", workflow)
        self.assertIn("cancel-in-progress: false", workflow)

    def test_cross_platform_tokenizers_activate_their_reactor_profile(self):
        env = dict(os.environ, DL4J_PLATFORM="linux-x86_64", DL4J_OS="linux",
                   DL4J_BUILD_SDX="0", DL4J_TOKENIZERS_JAVA="0")
        script = str(ROOT / "build-scripts/release/cross-platform.sh")
        tokenizers = shlex.split(subprocess.check_output(
            ["bash", script, "--print-tokenizers"], env=env, text=True))
        self.assertIn("-Ptokenizers-native", tokenizers)
        self.assertNotIn("-Dlibtokenizers.cpu.compile.skip=true", tokenizers)
        java = shlex.split(subprocess.check_output(
            ["bash", script, "--print-java"], env=env, text=True))
        self.assertNotIn("-pl", java)
        self.assertNotIn("-Pnative", java)
        self.assertNotIn("-Ptokenizers-native", java)

    def test_existing_dispatch_workflow_can_select_branch_only_matrices(self):
        workflow = (ROOT / ".github/workflows/build-deploy-cross-platform.yml").read_text()
        self.assertIn("workflow:\n        description: Canonical release workflow matrix to execute.", workflow)
        self.assertIn("workflow: ${{ inputs.workflow }}", workflow)

    def test_every_release_job_requires_a_github_hosted_runner_before_checkout(self):
        workflow = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        guard = (
            "      - name: Require a GitHub-hosted runner\n"
            "        if: runner.environment != 'github-hosted'\n"
            "        shell: bash\n"
            "        run: |\n"
            "          echo \"::error::Release jobs run on GitHub-hosted runners only; "
            "this runner reports '${{ runner.environment }}'.\"\n"
            "          exit 1\n"
        )
        self.assertEqual(6, workflow.count(guard))
        for job in ("matrix", "linux", "host-cuda-base", "host", "publish", "deploy"):
            with self.subTest(job=job):
                body = workflow.split(f"\n  {job}:\n", 1)[1]
                self.assertTrue(body.split("    steps:\n", 1)[1].startswith(guard))

    def test_reusable_worker_resolves_abbreviated_source_refs_once(self):
        workflow = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        self.assertIn("const ref = process.env.SOURCE_REF || context.sha;", workflow)
        self.assertIn("github.rest.repos.getCommit", workflow)
        self.assertIn("source: ${{ steps.source.outputs.result }}", workflow)
        self.assertEqual(
            1, workflow.count("ref: ${{ steps.source.outputs.result }}")
        )
        self.assertEqual(
            3, workflow.split("\n  publish:", 1)[0].count("ref: ${{ needs.matrix.outputs.source }}")
        )
        # Workers build the pinned source; the publisher must use tooling that
        # understands the invoking workflow's verification flags.
        self.assertIn("ref: ${{ github.workflow_sha }}", workflow.split("\n  publish:", 1)[1])
        self.assertNotIn("ref: ${{ inputs.sourceRef }}", workflow)

    def test_dispatchers_share_one_worker_and_cover_every_logical_release_matrix(self):
        primary = ROOT / ".github/workflows/build-deploy-cross-platform.yml"
        callers = sorted((ROOT / ".github/workflows").glob("build-deploy-*"))
        self.assertIn(primary, callers)
        for caller in callers:
            with self.subTest(caller=caller.name):
                text = caller.read_text()
                self.assertIn("uses: ./.github/workflows/_release-worker.yml", text)
                self.assertIn("runnerOverride: ${{ inputs.runsOn }}", text)
                self.assertIn("secrets: inherit", text)
                if caller != primary:
                    self.assertIn(caller.name, self.matrix["workflows"])
                    self.assertIn(f"workflow: {caller.name}", text)
        workflow = primary.read_text()
        self.assertIn("      workflow:\n", workflow)
        self.assertIn("      classifiers:\n", workflow)
        self.assertIn("      targetedRetry:\n", workflow)
        self.assertIn("      workflow: ${{ inputs.workflow }}", workflow)
        self.assertIn("      targetedRetry: ${{ inputs.targetedRetry }}", workflow)

        # A few lanes also keep a dedicated entry point (the compat and arm64
        # CUDA classifiers). Those are thin wrappers that pin their own matrix
        # key and call the same reusable worker; they carry no build steps.
        for wrapper in callers:
            if wrapper == primary:
                continue
            with self.subTest(wrapper=wrapper.name):
                text = wrapper.read_text()
                self.assertIn("uses: ./.github/workflows/_release-worker.yml", text)
                self.assertIn(f"      workflow: {wrapper.name}\n", text)
                self.assertIn("      targetedRetry: ${{ inputs.targetedRetry }}", text)
                self.assertNotIn("steps:", text)
                self.assertIn(wrapper.name, self.matrix["workflows"])

        # Every other name is a logical matrix ID, not a physical workflow
        # file. The registered cross-platform dispatcher passes any of them
        # to prepare-worker.py through the reusable release worker.
        self.assertGreater(len(self.matrix["workflows"]), 1)

        reusable = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        self.assertIn("          TARGETED_RETRY: ${{ inputs.targetedRetry }}", reusable)
        self.assertEqual(3, reusable.count('--selection-mode "$selection_mode"'))

    def test_every_covered_release_workflow_has_exactly_one_worker_mapping(self):
        self.assertEqual(
            set(self.plan["coveredWorkflows"]),
            set(self.matrix["workflows"]),
        )

    def test_every_plan_shard_is_reachable_from_a_workflow(self):
        plan_shards = set(prepare_worker.plan_shards(self.plan))
        mapped_shards = {
            row["shard"]
            for rows in self.matrix["workflows"].values()
            for row in rows
        }
        self.assertEqual(plan_shards, mapped_shards)

    def test_every_plan_variant_is_reachable_from_a_canonical_workflow(self):
        plan_shards = prepare_worker.plan_shards(self.plan)
        expected = {
            prepare_worker.public_artifact_id(
                shard_id,
                prepare_worker.canonical_variant_name(shard, str(variant["name"])),
                variant,
            )
            for shard_id, shard in plan_shards.items()
            for variant in shard["build"].get("variants", [])
        }
        actual = set()
        for workflow in self.plan["coveredWorkflows"]:
            rows = (
                prepare_worker.workflow_rows(self.plan, self.matrix, workflow, "linux")
                + prepare_worker.workflow_rows(self.plan, self.matrix, workflow, "host")
            )
            actual.update(row["selector"] for row in rows)
        self.assertEqual(expected, actual)

    def test_public_artifact_id_does_not_duplicate_shard_suffix(self):
        self.assertEqual(
            "linux-x86_64-compat",
            prepare_worker.public_artifact_id("linux-x86_64-compat", "compat"),
        )
        self.assertEqual(
            "linux-x86_64",
            prepare_worker.public_artifact_id("linux-x86_64-cpu", "base"),
        )
        self.assertEqual(
            "linux-x86_64-avx2",
            prepare_worker.public_artifact_id("linux-x86_64-cpu", "avx2"),
        )
        self.assertEqual(
            "linux-x86_64-cuda-12-9",
            prepare_worker.public_artifact_id(
                "linux-x86_64-cuda-12-9", "base", {"classifierSuffix": "-cuda-12.9"}
            ),
        )
        self.assertEqual(
            "linux-x86_64-cuda-12.9-zluda-rocm-6.2.4",
            prepare_worker.public_artifact_id(
                "linux-x86_64-zluda-rocm-6.2.4",
                "cuda-12.9",
                {"classifierSuffix": "-cuda-12.9-zluda-rocm-6.2.4"},
            ),
        )
        self.assertEqual(
            "linux-x86_64-cuda-12.9-zluda-rocm-10.0.0",
            prepare_worker.public_artifact_id(
                "linux-x86_64-zluda-rocm-10.0.0",
                "cuda-12.9",
                {"classifierSuffix": "-cuda-12.9-zluda-rocm-10.0.0"},
            ),
        )

    def test_every_matrix_row_is_an_explicit_plan_variant(self):
        plan_shards = prepare_worker.plan_shards(self.plan)
        for workflow in self.plan["coveredWorkflows"]:
            rows = (
                prepare_worker.workflow_rows(self.plan, self.matrix, workflow, "linux")
                + prepare_worker.workflow_rows(self.plan, self.matrix, workflow, "host")
            )
            self.assertTrue(rows, workflow)
            self.assertEqual(len(rows), len({row["name"] for row in rows}), workflow)
            self.assertEqual(len(rows), len({row["artifactId"] for row in rows}), workflow)
            for row in rows:
                self.assertNotIn("--", row["name"], workflow)
                self.assertNotIn("--", row["artifactId"], workflow)
                self.assertNotIn("zluda-zluda", row["name"], workflow)
                self.assertNotIn("zluda-zluda", row["artifactId"], workflow)
                self.assertNotRegex(row["artifactId"], r"-cpu(?:-|$)", workflow)
                if "-zluda" in row["shard"]:
                    self.assertRegex(
                        row["artifactId"], r"-rocm-[0-9]+\.[0-9]+\.[0-9]+(?:-compile)?$", workflow
                    )
                self.assertEqual(row["name"], row["artifactId"], workflow)
                self.assertTrue(
                    row["dependencyCacheKey"].startswith(f'{row["shard"]}-'), workflow
                )
                self.assertEqual(row["artifactId"], row["selector"], workflow)
                self.assertNotIn("--", row["selector"], workflow)
                if row["variant"] == "base":
                    self.assertEqual(
                        prepare_worker.public_artifact_id(row["shard"], "base"),
                        row["artifactId"],
                        workflow,
                    )
                variants = {
                    variant["name"]
                    for variant in plan_shards[row["shard"]]["build"]["variants"]
                }
                self.assertIn(row["variant"], variants, row["name"])

    def test_linux_cpu_preserves_all_nine_workflow_classifiers(self):
        rows = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-linux-x86_64.yml", "linux"
        )
        self.assertEqual(
            [
                "base", "avx2", "avx512", "onednn", "onednn-avx2",
                "onednn-avx512", "compile", "compile-avx2", "compile-avx512",
            ],
            [row["variant"] for row in rows],
        )

    def test_windows_cpu_does_not_invent_managed_llvm_isa_variants(self):
        rows = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-windows.yml", "host"
        )
        self.assertEqual(
            [
                "base", "avx2", "avx512", "onednn", "onednn-avx2",
                "onednn-avx512", "compile",
            ],
            [row["variant"] for row in rows],
        )
        self.assertNotIn("compile-avx2", {row["variant"] for row in rows})
        self.assertNotIn("compile-avx512", {row["variant"] for row in rows})

    def test_dependency_caches_are_scoped_by_variant_toolchain_contract(self):
        linux_cpu = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-linux-x86_64.yml", "linux"
        )
        linux_scopes = {row["variant"]: row["dependencyCacheKey"] for row in linux_cpu}
        self.assertEqual("linux-x86_64-cpu-default", linux_scopes["base"])
        self.assertEqual(linux_scopes["base"], linux_scopes["avx2"])
        self.assertEqual(linux_scopes["onednn"], linux_scopes["onednn-avx512"])
        self.assertIn("-onednn-", linux_scopes["onednn"])
        self.assertEqual(linux_scopes["compile"], linux_scopes["compile-avx512"])
        self.assertIn("-mlir-", linux_scopes["compile"])
        self.assertNotEqual(linux_scopes["base"], linux_scopes["compile"])

        linux_cuda = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-linux-cuda-12.9.yml", "linux"
        )
        cuda_scopes = {row["variant"]: row["dependencyCacheKey"] for row in linux_cuda}
        self.assertEqual("linux-x86_64-cuda-12-9-default", cuda_scopes["base"])
        self.assertIn("-cudnn-", cuda_scopes["cudnn"])
        self.assertIn("-triton-", cuda_scopes["compile"])
        self.assertEqual(3, len(set(cuda_scopes.values())))

        windows_cpu = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-windows.yml", "host"
        )
        windows_scopes = {
            row["variant"]: row["dependencyCacheKey"] for row in windows_cpu
        }
        self.assertIn("-windows-native-compile-", windows_scopes["compile"])
        self.assertNotEqual(windows_scopes["base"], windows_scopes["compile"])

    def test_linux_arm64_cpu_includes_unified_compile_variants_with_distinct_caches(self):
        rows = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-linux-arm64.yml", "linux"
        )
        self.assertEqual(
            ["base", "armcompute", "onednn", "compile", "onednn-compile", "armcompute-compile"],
            [row["variant"] for row in rows],
        )
        scopes = {row["variant"]: row["dependencyCacheKey"] for row in rows}
        self.assertEqual(6, len(set(scopes.values())))
        self.assertIn("-onednn-mlir-", scopes["onednn-compile"])
        self.assertIn("-armcompute-mlir-", scopes["armcompute-compile"])
        by_variant = {row["variant"]: row for row in rows}
        self.assertEqual("linux-arm64-onednn-compile", by_variant["onednn-compile"]["artifactId"])
        self.assertEqual("linux-arm64-armcompute-compile", by_variant["armcompute-compile"]["artifactId"])
        self.assertEqual("ubuntu-22.04-arm", by_variant["onednn-compile"]["runner"])
        self.assertEqual("ubuntu-22.04-arm", by_variant["armcompute-compile"]["runner"])

    def test_linux_arm64_cuda_13_1_is_a_native_dgx_spark_matrix(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-linux-arm64-cuda-13.1.yml",
            "linux",
        )
        self.assertEqual(["base", "cudnn", "compile"], [row["variant"] for row in rows])
        self.assertEqual(
            [
                "linux-arm64-cuda-13-1",
                "linux-arm64-cuda-13-1-cudnn",
                "linux-arm64-cuda-13-1-compile",
            ],
            [row["artifactId"] for row in rows],
        )
        self.assertEqual({"ubuntu-22.04"}, {row["runner"] for row in rows})
        self.assertEqual(
            {CUDA_13_1_CONTAINER},
            {row["container"] for row in rows},
        )
        shard = prepare_worker.plan_shards(self.plan)["linux-arm64-cuda-13-1"]
        self.assertEqual("arm64", shard["architecture"])
        self.assertEqual("linux-arm64", shard["build"]["javacppPlatform"])
        self.assertIs(True, shard["build"]["crossCompileSbsa"])
        self.assertEqual(["-Dlibnd4j.compute=12.1"], shard["build"]["mavenArgs"])
        self.assertEqual(4, shard["build"]["buildThreads"])
        self.assertEqual(1, shard["build"]["cudaThreads"])
        self.assertEqual(1, shard["build"]["cudaSplitCompile"])
        self.assertNotIn(
            "nd4j-cuda-13.1-platform", shard["artifactRules"]["artifactIds"]
        )

    def test_linux_and_windows_x86_cuda_13_1_are_complete_matrices(self):
        linux_rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-linux-cuda-13.1.yml",
            "linux",
        )
        windows_rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-windows-cuda-13.1.yml",
            "host",
        )
        expected_variants = ["base", "cudnn", "compile"]
        self.assertEqual(expected_variants, [row["variant"] for row in linux_rows])
        self.assertEqual(expected_variants, [row["variant"] for row in windows_rows])
        self.assertEqual(
            [
                "linux-x86_64-cuda-13-1",
                "linux-x86_64-cuda-13-1-cudnn",
                "linux-x86_64-cuda-13-1-compile",
            ],
            [row["artifactId"] for row in linux_rows],
        )
        self.assertEqual(
            [
                "windows-x86_64-cuda-13-1",
                "windows-x86_64-cuda-13-1-cudnn",
                "windows-x86_64-cuda-13-1-compile",
            ],
            [row["artifactId"] for row in windows_rows],
        )
        self.assertEqual(
            {CUDA_13_1_CONTAINER},
            {row["container"] for row in linux_rows},
        )
        self.assertEqual({"windows-2022"}, {row["runner"] for row in windows_rows})
        shards = prepare_worker.plan_shards(self.plan)
        for shard_id, platform in (
            ("linux-x86_64-cuda-13-1", "linux-x86_64"),
            ("windows-x86_64-cuda-13-1", "windows-x86_64"),
        ):
            shard = shards[shard_id]
            self.assertEqual("13.1", shard["build"]["cudaVersion"])
            self.assertEqual(platform, shard["build"]["javacppPlatform"])
            self.assertIn(
                "nd4j-cuda-13.1-platform",
                shard["artifactRules"]["artifactIds"],
            )
            self.assertIn(":nd4j-cuda-13.1-platform", shard["build"]["modules"])

    def test_windows_cuda_host_warmup_splits_base_before_secondary_variants(self):
        windows_cuda = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-windows-cuda-12.9.yml", "host"
        )
        warmup, remaining = prepare_worker.split_host_cuda_warmup(windows_cuda)
        self.assertEqual(["windows-x86_64-cuda-12-9"], [r["artifactId"] for r in warmup])
        self.assertEqual(
            ["windows-x86_64-cuda-12-9-cudnn", "windows-x86_64-cuda-12-9-compile"],
            [r["artifactId"] for r in remaining],
        )

        # Single-variant targeted retry must not split (runs directly in host).
        single = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-windows-cuda-12.9.yml",
            "host",
            classifiers="windows-x86_64-cuda-12-9",
            selection_mode="targeted",
        )
        w_single, r_single = prepare_worker.split_host_cuda_warmup(single)
        self.assertEqual([], w_single)
        self.assertEqual(["windows-x86_64-cuda-12-9"], [r["artifactId"] for r in r_single])

        # Non-CUDA Windows CPU stays entirely in remaining.
        win_cpu = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-windows.yml", "host"
        )
        w_cpu, r_cpu = prepare_worker.split_host_cuda_warmup(win_cpu)
        self.assertEqual([], w_cpu)
        self.assertEqual(len(win_cpu), len(r_cpu))

    def test_windows_arm64_cuda_13_5_uses_windows_11_arm_without_cudnn(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-windows-arm64-cuda-13.5.yml",
            "host",
        )
        self.assertEqual(["base", "compile"], [row["variant"] for row in rows])
        self.assertEqual(
            [
                "windows-arm64-cuda-13-5",
                "windows-arm64-cuda-13-5-compile",
            ],
            [row["artifactId"] for row in rows],
        )
        self.assertEqual({"windows-11-arm"}, {row["runner"] for row in rows})
        shard = prepare_worker.plan_shards(self.plan)["windows-arm64-cuda-13-5"]
        self.assertEqual("13.5", shard["build"]["cudaVersion"])
        self.assertEqual("windows-arm64", shard["build"]["javacppPlatform"])

    def test_cuda_lane_identities_are_distinct_across_release_providers(self):
        expected = {
            f"{platform}-cuda-{version.replace('.', '-')}": version
            for platform in ("linux-x86_64", "windows-x86_64")
            for version in ("12.6", "12.9", "13.1")
        }
        expected["linux-arm64-cuda-13-1"] = "13.1"
        expected["windows-arm64-cuda-13-5"] = "13.5"
        for provider in ("aws", "gcp"):
            plan = prepare_worker.load_json(ROOT / f"release/{provider}/release-plan.json")
            shards = prepare_worker.plan_shards(plan)
            cuda = {key: shard for key, shard in shards.items()
                    if shard["build"]["backend"] == "cuda" and "zludaVersion" not in shard["build"]}
            self.assertEqual(set(expected), set(cuda), provider)
            for key, version in expected.items():
                with self.subTest(provider=provider, shard=key):
                    shard = cuda[key]
                    build, rules = shard["build"], shard["artifactRules"]
                    self.assertEqual(version, build["cudaVersion"])
                    identity = f"nd4j-cuda-{version}"
                    for artifact in rules["artifactIds"] + rules["unclassifiedArtifactIds"]:
                        self.assertTrue(artifact == identity or artifact.startswith(identity + "-"), artifact)
                    for module in build["modules"]:
                        if module.startswith(":nd4j-cuda-"):
                            self.assertTrue(module == ":" + identity or module.startswith(":" + identity + "-"), module)
                    expected_variants = {
                        "base": f"-cuda-{version}",
                        "compile": f"-cuda-{version}-compile",
                    }
                    # NVIDIA CUDA 13.5.0 ships windows-arm64 toolkit packages without a windows-arm64 cuDNN archive.
                    if key != "windows-arm64-cuda-13-5":
                        expected_variants["cudnn"] = f"-cuda-{version}-cudnn"
                    self.assertEqual(
                        expected_variants,
                        {variant["name"]: variant["classifierSuffix"] for variant in build["variants"]},
                    )
                    if shard["os"] == "linux":
                        self.assertTrue(shard["containerImage"].startswith(f"nvidia/cuda:{version}."))
            for key, shard in shards.items():
                if "zludaVersion" in shard["build"]:
                    self.assertEqual("12.9", shard["build"]["cudaVersion"], (provider, key))
                    for variant in shard["build"]["variants"]:
                        self.assertTrue(variant["classifierSuffix"].startswith("-cuda-12.9-zluda-"))

    def test_cuda_updater_source_scope_excludes_release_matrices(self):
        # Lightweight source contract; Java behavior tests live beside the updater.
        source = (ROOT / "contrib/version-updater/src/main/java/org/nd4j/fileupdater/impl/CudaFileUpdater.java").read_text()
        scope = source.split("public boolean pathMatches", 1)[1].split("@Override", 1)[0]
        self.assertRegex(scope, r'return\s+name\.equals\("pom\.xml"\);')
        for token in ("release-plan.json", ".yml", ".yaml"):
            self.assertNotIn(token, scope)

    def test_android_arm64_workflow_includes_cpu_and_vulkan_shards(self):
        rows = prepare_worker.workflow_rows(
            self.plan, self.matrix, "build-deploy-android-arm64.yml", "linux"
        )
        self.assertEqual(
            {"android-arm64", "android-arm64-vulkan"},
            {row["shard"] for row in rows},
        )
        compile_rows = [row for row in rows if row["variant"] == "compile-nnapi"]
        self.assertTrue(compile_rows)
        self.assertEqual(1, len({row["dependencyCacheKey"] for row in compile_rows}))
        self.assertIn("-mlir-no-triton-", compile_rows[0]["dependencyCacheKey"])

    def test_exact_classifier_filter_selects_only_requested_row(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-android-arm64.yml",
            "linux",
            classifiers="android-arm64-vulkan",
            selection_mode="targeted",
        )
        self.assertEqual(
            [("android-arm64-vulkan", "base")],
            [(row["shard"], row["variant"]) for row in rows],
        )
        self.assertEqual("android-arm64-vulkan", rows[0]["artifactId"])
        self.assertEqual("android-arm64-vulkan", rows[0]["selector"])

    def test_vulkan_and_zluda_resolved_compile_matrix(self):
        rows = []
        for workflow in ("build-deploy-linux-vulkan.yml",
                         "build-deploy-linux-vulkan-mlir.yml",
                         "build-deploy-linux-zluda.yml", "build-deploy-android-arm64.yml"):
            for group in ("linux", "host"):
                rows.extend(row for row in prepare_worker.workflow_rows(
                    self.plan, self.matrix, workflow, group)
                    if "vulkan" in row["shard"] or "zluda" in row["shard"])
        expected = {"linux-x86_64-vulkan", "linux-arm64-vulkan", "windows-x86_64-vulkan",
                    "linux-x86_64-vulkan-mlir-compile", "linux-arm64-vulkan-mlir-compile",
                    "android-arm64-vulkan"}
        expected.update(
            f"{os_name}-x86_64-cuda-12.9-zluda-rocm-{rocm}{extension}"
            for os_name in ("linux", "windows")
            for rocm in ("6.2.4", "7.2.4", "10.0.0")
            for extension in (("", "-compile") if os_name == "linux" else ("",))
        )
        self.assertEqual(expected, {row["artifactId"] for row in rows})
        self.assertEqual(len(expected), len(rows))
        for row in rows:
            group = "host" if row["os"] == "windows" else "linux"
            resolved = prepare_worker.workflow_rows(
                self.plan, self.matrix, "build-deploy-cross-platform.yml", group,
                classifiers=row["artifactId"], selection_mode="targeted",
            )
            self.assertEqual([row], resolved)
            print(f"resolved-plan {row['artifactId']} shard={row['shard']} "
                  f"variant={row['variant']} cache={row['dependencyCacheKey']}")
        shards = prepare_worker.plan_shards(self.plan)
        for shard_id, original_base in {
            "linux-x86_64-vulkan": {"name": "base", "suffix": "", "mlir": True, "triton": True},
            "windows-x86_64-vulkan": {"name": "base", "suffix": ""},
        }.items():
            self.assertEqual(original_base, shards[shard_id]["build"]["variants"][0])
            self.assertEqual(prepare_worker.dependency_cache_key(shard_id, original_base),
                             next(row["dependencyCacheKey"] for row in rows if row["shard"] == shard_id))
        for shard in shards.values():
            build = shard["build"]
            if not build.get("zludaVersion"):
                continue
            rocm = build["rocmVersion"]
            original_base = {"name": "cuda-12.9",
                             "classifierSuffix": f"-cuda-12.9-zluda-rocm-{rocm}",
                             "platformExtension": f"-zluda-rocm-{rocm}"}
            self.assertEqual(original_base, build["variants"][0])
            self.assertEqual(
                prepare_worker.dependency_cache_key(shard["id"], original_base),
                next(row["dependencyCacheKey"] for row in rows
                     if row["shard"] == shard["id"] and row["variant"] == "cuda-12.9"),
            )
            if shard["os"] == "linux":
                self.assertNotEqual(
                    prepare_worker.dependency_cache_key(shard["id"], original_base),
                    prepare_worker.dependency_cache_key(shard["id"], build["variants"][1]),
                )

    def test_targeted_classifier_auto_resolves_unique_canonical_workflow(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-cross-platform.yml",
            "host",
            classifiers="windows-x86_64-cuda-12.9-zluda-rocm-7.2.4",
            selection_mode="targeted",
        )
        self.assertEqual(
            [("windows-x86_64-zluda", "cuda-12.9")],
            [(row["shard"], row["variant"]) for row in rows],
        )
        self.assertEqual(
            "windows-x86_64-cuda-12.9-zluda-rocm-7.2.4",
            rows[0]["artifactId"],
        )
        self.assertNotIn("--", rows[0]["artifactId"])
        self.assertNotIn("zluda-zluda", rows[0]["artifactId"])
        self.assertIn("-rocm-7.2.4", rows[0]["artifactId"])
        self.assertEqual(rows[0]["artifactId"], rows[0]["selector"])

    def test_public_classifier_id_resolves_to_public_selector(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-windows.yml",
            "host",
            classifiers="windows-x86_64-avx2",
            selection_mode="targeted",
        )
        self.assertEqual(
            [("windows-x86_64-cpu", "avx2")],
            [(row["shard"], row["variant"]) for row in rows],
        )
        self.assertEqual("windows-x86_64-avx2", rows[0]["selector"])
        self.assertNotIn("--", rows[0]["selector"])

    def test_public_zluda_classifier_id_auto_resolves_canonical_workflow(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-cross-platform.yml",
            "host",
            classifiers="windows-x86_64-cuda-12.9-zluda-rocm-7.2.4",
            selection_mode="targeted",
        )
        self.assertEqual(
            [("windows-x86_64-zluda", "cuda-12.9")],
            [(row["shard"], row["variant"]) for row in rows],
        )
        self.assertEqual(
            "windows-x86_64-cuda-12.9-zluda-rocm-7.2.4",
            rows[0]["artifactId"],
        )

    def test_rocm_10_classifier_auto_resolves_linux_zluda_workflow(self):
        rows = prepare_worker.workflow_rows(
            self.plan,
            self.matrix,
            "build-deploy-cross-platform.yml",
            "linux",
            classifiers="linux-x86_64-cuda-12.9-zluda-rocm-10.0.0",
            selection_mode="targeted",
        )
        self.assertEqual(
            [("linux-x86_64-zluda-rocm-10.0.0", "cuda-12.9")],
            [(row["shard"], row["variant"]) for row in rows],
        )
        self.assertEqual(
            "linux-x86_64-cuda-12.9-zluda-rocm-10.0.0",
            rows[0]["artifactId"],
        )

    def test_classifier_filter_rejects_unknown_row(self):
        with self.assertRaisesRegex(ValueError, "does not contain requested classifiers"):
            prepare_worker.workflow_rows(
                self.plan,
                self.matrix,
                "build-deploy-android-arm64.yml",
                "linux",
                classifiers="android-arm64-vulkan-missing",
                selection_mode="targeted",
            )

    def test_complete_matrix_rejects_classifier_filters(self):
        with self.assertRaisesRegex(ValueError, "selection_mode='targeted'"):
            prepare_worker.workflow_rows(
                self.plan,
                self.matrix,
                "build-deploy-windows.yml",
                "host",
                classifiers="windows-x86_64-avx2",
            )

    def test_targeted_matrix_requires_explicit_classifiers(self):
        with self.assertRaisesRegex(ValueError, "requires at least one classifier"):
            prepare_worker.workflow_rows(
                self.plan,
                self.matrix,
                "build-deploy-windows.yml",
                "host",
                selection_mode="targeted",
            )

    def test_native_release_commands_activate_root_native_profile(self):
        families = (
            "linux-x86_64", "linux-arm64", "macos-arm64", "windows-cpu",
            "android-x86_64", "android-arm64", "linux-cuda", "windows-cuda",
            "android-arm64-vulkan", "android-x86_64-vulkan", "windows-vulkan",
            "vulkan", "vulkan-mlir", "hexagon", "tpu", "compat", "zluda",
            "windows-zluda",
        )
        for family in families:
            for prebuilt in (False, True):
                with self.subTest(family=family, prebuilt=prebuilt):
                    env = {k: v for k, v in os.environ.items() if not k.startswith("DL4J_")}
                    env.update({
                        "DL4J_FAMILY": family,
                        "DL4J_BUILD_THREADS": "2",
                        "DL4J_CUDA_VERSION": "12.9",
                        "DL4J_PLATFORM_EXTENSION": "-zluda",
                        "DL4J_CLASSIFIER": "test-zluda",
                        "ANDROID_NDK": "/offline/ndk",
                        "DL4J_LIBND4J_URL": "https://example.invalid/native.zip" if prebuilt else "",
                        "DL4J_LIBND4J_FILE_DOWNLOAD": "native.zip" if prebuilt else "",
                    })
                    script = "linux-x86_64.sh" if family == "linux-x86_64" else "native-platform.sh"
                    result = subprocess.run(
                        ["bash", str(ROOT / "build-scripts/release" / script), "--print"],
                        env=env, check=True, capture_output=True, text=True,
                    )
                    command = shlex.split(result.stdout)
                    modules = command[command.index("-pl") + 1].split(",")
                    selects_native = not prebuilt or family in ("compat", "zluda", "windows-zluda")
                    self.assertEqual(selects_native, ":libnd4j" in modules)
                    self.assertEqual(selects_native, "-Pnative" in command)
                    self.assertIn("--also-make", command)

    def test_worker_python_selection_ignores_shadowing_toolchain_python(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        self.assertIn("id: setup-python", action)
        self.assertIn("SETUP_PYTHON: ${{ steps.setup-python.outputs.python-path }}", action)
        self.assertIn('"${python_bin}" -m pip install', action)
        self.assertIn('"${python_bin}" release/github/prepare-worker.py', action)
        self.assertIn('"${python_bin}" release/aws/build-platform.py', action)
        selection = textwrap.dedent(
            "        python_bin=" + action.split("        python_bin=", 1)[1].split(
                "        printf 'python-executable=", 1
            )[0]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / "setup python"
            # Model setup-python's successful version probe independently of the
            # Python version running this offline contract suite.
            selected.write_text("#!/bin/sh\nexit 0\n")
            selected.chmod(0o755)
            # Every PATH candidate is executable but fails, like a wrong toolchain runtime.
            for name in ("python3.11", "python3.10", "python", "python3"):
                candidate = root / name
                candidate.write_text("#!/bin/sh\nexit 42\n")
                candidate.chmod(0o755)
            env = dict(os.environ, PATH=directory, SETUP_PYTHON=str(selected), INPUT_SHARD="windows-x86_64-cpu")
            shell = shutil.which("bash")
            result = subprocess.run(
                [shell, "-c", 'set -Eeuo pipefail\n' + selection + '\nprintf "%s" "$python_bin"'],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(str(selected), result.stdout)
            for invalid in ("", str(root / "python"), str(root / "missing")):
                with self.subTest(invalid=invalid):
                    result = subprocess.run(
                        [shell, "-c", 'set -Eeuo pipefail\n' + selection],
                        env=dict(env, SETUP_PYTHON=invalid), capture_output=True, text=True,
                    )
                    self.assertNotEqual(0, result.returncode)
            (root / "python3.11").unlink()
            (root / "python3.11").symlink_to(selected)
            result = subprocess.run(
                [shell, "-c", 'set -Eeuo pipefail\n' + selection + '\nprintf "%s" "$python_bin"'],
                env=dict(env, INPUT_SHARD="linux-x86_64-compat", SETUP_PYTHON=""),
                capture_output=True, text=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(str(root / "python3.11"), result.stdout)

    def test_linux_compile_isa_rows_emit_distinct_classifiers(self):
        script = ROOT / "build-scripts/release/linux-x86_64.sh"
        for extension in ("avx2", "avx512"):
            env = os.environ.copy()
            env.update(
                {
                    "DL4J_BUILD_THREADS": "2",
                    "DL4J_EXTENSION": extension,
                    "DL4J_HELPER": "compile",
                    "DL4J_MAVEN_GOAL": "install",
                }
            )
            result = subprocess.run(
                ["bash", str(script), "--print"],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                f"-Dlibnd4j.classifier=linux-x86_64-compile-{extension}",
                result.stdout,
            )
            self.assertIn(
                f"-Djavacpp.platform.extension=-compile-{extension}",
                result.stdout,
            )

    def test_windows_cuda_bootstrap_preserves_required_cusparse_redists(self):
        bootstrap = (ROOT / "release/github/bootstrap-worker.ps1").read_text()
        self.assertIn("1bd33888dea7d372de612ec9ecc87343ec8dba4a", bootstrap)
        self.assertIn("12.5.4.2", bootstrap)
        self.assertIn("12.5.10.65", bootstrap)
        self.assertIn("cusparse_v2.h", bootstrap)
        self.assertIn("Windows.flatc.binary.zip", bootstrap)
        self.assertIn("DL4J_FLATC_EXECUTABLE", bootstrap)
        self.assertIn("VC\\Auxiliary\\Build\\vcvars64.bat", bootstrap)
        self.assertIn("Microsoft.VisualStudio.Component.VC.Tools.x86.x64", bootstrap)
        self.assertIn("Get-Command cl.exe", bootstrap)
        self.assertIn("Add-Content -Path $env:GITHUB_PATH", bootstrap)
        self.assertIn("$originalPathSet.Contains($pathEntry)", bootstrap)
        self.assertNotIn("if ($pathEntry) {\n      Add-Content -Path $env:GITHUB_PATH", bootstrap)
        self.assertIn("'INCLUDE'", bootstrap)
        self.assertIn("'LIB'", bootstrap)

    def test_macos_mlx_sources_match_the_pinned_mlx_api(self):
        builder = (ROOT / "libnd4j/include/graph/cpu/MlxIRBuilder.cpp").read_text()
        header = (ROOT / "libnd4j/include/graph/cpu/MlxIRBuilder.h").read_text()
        platform = (ROOT / "libnd4j/cmake/Platform.cmake").read_text()
        detection = (ROOT / "libnd4j/cmake/PlatformDetection.cmake").read_text()
        types = (ROOT / "libnd4j/include/types/types.h").read_text()
        mps_dir = ROOT / "libnd4j/include/ops/declarable/platform/mps"
        mps_header = (mps_dir / "mpsUtils.h").read_text()
        mps_sources = "\n".join(path.read_text() for path in mps_dir.glob("*.mm"))
        # The header names MLX types only by forward declaration, so framework TUs built as C++17
        # never include the C++20 MLX SDK.
        self.assertIn("namespace mlx { namespace core { struct Stream; } }", header)
        self.assertNotIn("#include <mlx/", header)
        self.assertIn("GraphAnalysisUtils::computeExternallyVisibleOutputs", builder)
        # mx::array has no default constructor in the pinned MLX API: a value built later is held
        # in std::optional, never default-constructed.
        self.assertIn("std::optional<mx::array>", builder)
        self.assertNotIn("OpCategoryTable::categorize", builder)
        self.assertNotIn("mx::array()", builder)
        self.assertNotIn("mmacosx-version-min=10.10", platform)
        self.assertNotIn("mmacosx-version-min=10.10", detection)
        self.assertIn('CACHE STRING "Minimum macOS deployment target" FORCE', platform)
        self.assertIn('CACHE STRING "Minimum macOS deployment target" FORCE', detection)
        self.assertIn("!defined(_WIN32) && !defined(__OBJC__)", types)
        self.assertIn("static constexpr auto BOOL = sd::DataType::BOOL;", types)
        self.assertLess(
            mps_header.index("#import <Foundation/Foundation.h>"),
            mps_header.index("#import <Metal/Metal.h>"),
        )
        self.assertNotIn("const sd::NDArray", mps_header)
        self.assertNotIn("const sd::NDArray", mps_sources)
        self.assertNotIn("const NDArray", mps_sources)

    def test_compat_worker_uses_modern_container_python(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn("inputs.shard != 'linux-x86_64-compat'", action)
        self.assertIn("python3.11 python3.10 python python3", action)
        self.assertIn("sys.version_info < (3, 10)", action)
        self.assertIn("python3 python3.11", bootstrap)

    def test_worker_stages_only_release_outputs_and_prunes_android_vulkan_intermediates(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        workflow = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        vulkan_pom = (
            ROOT
            / "nd4j/nd4j-backends/nd4j-backend-impls/nd4j-vulkan/pom.xml"
        ).read_text()

        self.assertIn(
            'work_root="${RUNNER_TEMP}/dl4j-release-work/${INPUT_SHARD}/${INPUT_VARIANT}"',
            action,
        )
        self.assertIn('--repository "${work_root}/m2"', action)
        self.assertNotIn('--repository "${artifact_root}/m2"', action)
        self.assertIn("source-commit:", action)
        self.assertIn('--commit "${INPUT_SOURCE_COMMIT}"', action)
        self.assertIn("source-commit: ${{ needs.matrix.outputs.source }}", workflow)
        # Native worker uploads are distinct from the retained merged repository.
        worker_jobs = workflow.split("\n  publish:", 1)[0]
        self.assertEqual(3, worker_jobs.count("compression-level: 0"))
        self.assertIn(
            '<target if="dl4j.prune.native.intermediates">', vulkan_pom
        )
        self.assertIn('<include name="**/*.o"/>', vulkan_pom)
        self.assertIn('<include name="**/*.a"/>', vulkan_pom)
        self.assertIn("<value>android-arm64</value>", vulkan_pom)
        self.assertIn("<value>android-x86_64</value>", vulkan_pom)

    def test_every_worker_reuses_native_and_maven_dependency_downloads(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        workflow = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        preparer = (ROOT / "release/github/prepare-worker.py").read_text()

        self.assertIn("name: Restore Maven dependency repository", action)
        self.assertIn(
            "${RUNNER_TEMP}/dl4j-release-work/"
            "${{ inputs.shard }}/${{ inputs.variant }}/m2",
            action,
        )
        self.assertIn("release/github/r2-cache.py restore", action)
        self.assertIn("--name maven-m2", action)
        self.assertIn("maven-m2-v1-${{ runner.os }}-${{ runner.arch }}", action)
        self.assertIn("name: Keep only third-party Maven dependencies in cache", action)
        self.assertIn(
            '"${maven_cache}/org/eclipse/deeplearning4j"', action
        )
        self.assertIn("name: Restore managed dependency downloads", action)
        self.assertIn("--name libnd4j-dep-cache", action)
        self.assertIn("libnd4j-dep-v5-${{ runner.os }}-${dep_key}", action)
        # Managed dependency caches live in Cloudflare R2 (never GitHub Actions
        # cache) and save under if: always() when the directory changed so a job
        # cut off at the hosted-runner limit still preserves built LLVM/MLIR/Triton.
        self.assertIn("name: Save managed dependency downloads", action)
        self.assertIn(
            "if: ${{ always() && steps.r2-python.outputs.python-executable != '' "
            "&& steps.dependency-cache.outputs.cache-identity != '' }}",
            action,
        )
        self.assertIn(
            "--if-changed-from \"${{ steps.dependency-cache.outputs.before-fingerprint }}\"",
            action,
        )
        self.assertEqual(
            3, workflow.count("dependency-cache-key: ${{ matrix.dependencyCacheKey }}")
        )
        self.assertNotIn("actions/cache", workflow)
        self.assertNotIn("actions/cache", action)
        self.assertNotIn("if: matrix.dependencyCacheKey != ''", workflow)
        self.assertIn("DL4J_DEPENDENCY_CACHE_HELPER: ${{ github.workspace }}/release/github/dependency-cache.py", action)
        self.assertIn("DL4J_CLOUD_IO: ${{ github.workspace }}/release/aws/cloud-io.py", action)
        self.assertIn("toolchainCache", preparer)
        self.assertIn("deeplearning4j/releases/toolchain-cache/v1", preparer)

    def test_shared_worker_selects_snapshot_or_manual_release_publication(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        workflow = (ROOT / ".github/workflows/_release-worker.yml").read_text()
        preparer = (ROOT / "release/github/prepare-worker.py").read_text()

        self.assertIn("release-version:", action)
        self.assertIn("python-executable:", action)
        self.assertIn(
            'print(json.load(open(sys.argv[1], encoding="utf-8"))["releaseVersion"])',
            action,
        )
        self.assertIn("worker-success", action)
        self.assertIn('subparsers.add_parser("release-version")', preparer)
        self.assertIn("release-version:\n    required: true", action)
        self.assertIn("snapshot-version:\n    required: true", action)
        self.assertIn('--release-version "${INPUT_RELEASE_VERSION}"', action)
        self.assertIn('--snapshot-version "${INPUT_SNAPSHOT_VERSION}"', action)
        self.assertIn("CENTRAL_SONATYPE_TOKEN_USERNAME:\n        required: false", workflow)
        self.assertIn("CENTRAL_SONATYPE_TOKEN_PASSWORD:\n        required: false", workflow)
        self.assertIn("Missing required publication secret:", workflow)
        self.assertIn("Validate publication configuration", workflow)
        self.assertIn("deployToReleaseStaging must be 0 or 1", workflow)
        self.assertEqual(1, workflow.count("name: Download staged worker results"))
        self.assertEqual(1, workflow.count("name: Publish merged staged Maven snapshot"))
        self.assertEqual(1, workflow.count("repository.py merge"))
        self.assertEqual(1, workflow.count("repository.py deploy-snapshot"))
        self.assertEqual(1, workflow.count("ossrh.py upload"))
        self.assertNotIn("repository.py sign-bundle", workflow)
        self.assertNotIn("repository.py upload", workflow)
        self.assertIn('sign_repository(repository)', (ROOT / "release/central/ossrh.py").read_text())
        self.assertIn('gpg-private-key: ${{ secrets.GPG_PRIVATE_KEY }}', workflow)
        self.assertIn('--receipt "${merged_root}/open-staging.json"', workflow)
        self.assertEqual(1, workflow.count("server-id: central-portal-snapshots"))
        self.assertEqual(1, workflow.count('-name worker-config.json'))
        self.assertEqual(
            1,
            workflow.count(
                "--url https://central.sonatype.com/repository/maven-snapshots/"
            ),
        )
        self.assertIn("needs: [matrix, linux, host, host-cuda-base]", workflow)
        self.assertIn("needs: [matrix, host-cuda-base]", workflow)
        self.assertNotIn("max-parallel: 1", workflow)
        self.assertIn("merge-multiple: false", workflow)
        self.assertIn("if: ${{ always() && needs.matrix.result == 'success'", workflow)
        self.assertNotIn("endsWith(steps.worker.outputs['release-version']", workflow)
        self.assertNotIn("--automatic", workflow)
        caller = ROOT / ".github/workflows/build-deploy-cross-platform.yml"
        contents = caller.read_text()
        self.assertIn("uses: ./.github/workflows/_release-worker.yml", contents)
        self.assertIn("secrets: inherit", contents)
        for forwarded in (
            "releaseVersion", "snapshotVersion", "deployToReleaseStaging", "dryRun"
        ):
            self.assertIn(
                f"      {forwarded}: ${{{{ inputs.{forwarded} }}}}", contents
            )

    def test_staged_worker_artifacts_can_be_republished_without_rebuilding(self):
        workflow = (
            ROOT / ".github/workflows/publish-release-worker-artifacts.yml"
        ).read_text()

        self.assertIn("sourceRunId:", workflow)
        self.assertIn("artifactPattern:", workflow)
        self.assertIn("listWorkflowRunArtifacts", workflow)
        self.assertIn("listJobsForWorkflowRun", workflow)
        self.assertIn("workerStep?.conclusion !== 'success'", workflow)
        self.assertIn("uploadStep?.conclusion !== 'success'", workflow)
        self.assertIn("for (const runId of runIds)", workflow)
        self.assertIn("sourceRunId: String(runId)", workflow)
        self.assertIn("['gh', 'run', 'download', item['sourceRunId']", workflow)
        self.assertIn("Duplicate worker artifact across source runs", workflow)
        self.assertIn("new Set(runIds).size !== runIds.length", workflow)
        self.assertIn("rows.length === previousCount", workflow)
        self.assertIn('if [ ! -f "${worker_root}/worker-success" ]', workflow)
        self.assertIn("sourceSha: sourceJob.head_sha", workflow)
        self.assertIn("RECEIPT_IS_AUTHORITATIVE", workflow)
        self.assertNotIn("expected %s, got %s", workflow)
        self.assertIn("VERIFIED_ARTIFACTS: ${{ needs.matrix.outputs.artifacts }}", workflow)
        self.assertIn("repository.py merge", workflow)
        self.assertIn("repository.py deploy-snapshot", workflow)
        self.assertEqual(1, workflow.count("repository.py deploy-snapshot"))
        self.assertEqual(1, workflow.count("ossrh.py upload"))
        self.assertNotIn("repository.py sign-bundle", workflow)
        self.assertNotIn("repository.py upload", workflow)
        self.assertIn('sign_repository(repository)', (ROOT / "release/central/ossrh.py").read_text())
        self.assertIn('gpg-private-key: ${{ secrets.GPG_PRIVATE_KEY }}', workflow)
        self.assertIn('--receipt "${merged_root}/open-staging.json"', workflow)
        self.assertIn("Release recovery requires a non-SNAPSHOT artifact version", workflow)
        self.assertNotIn("Skipping recovery publication because version", workflow)
        self.assertNotIn("run-release-worker", workflow)

        caller = (
            ROOT / ".github/workflows/build-deploy-cross-platform.yml"
        ).read_text()
        self.assertIn("publishSourceRunId:", caller)
        self.assertIn("permissions:\n  actions: read\n  contents: read", caller)
        self.assertIn("if: inputs.publishSourceRunId == ''", caller)
        self.assertIn("if: inputs.publishSourceRunId != ''", caller)
        self.assertIn(
            "uses: ./.github/workflows/publish-release-worker-artifacts.yml",
            caller,
        )
        self.assertIn(
            "      deployToReleaseStaging: ${{ inputs.deployToReleaseStaging }}",
            caller,
        )
        self.assertIn("      dryRun: ${{ inputs.dryRun }}", caller)

    def test_github_actions_use_current_node24_runtimes(self):
        github_files = sorted((ROOT / ".github").rglob("*.yml"))
        github_files.extend(sorted((ROOT / ".github").rglob("*.yaml")))
        contents = {path: path.read_text() for path in github_files}
        deprecated = (
            "actions/setup-java@v4",
            "actions/download-artifact@v4",
            "actions/upload-artifact@v4",
            "actions/cache@v4",
            "actions/github-script@v7",
        )
        for path, text in contents.items():
            for action in deprecated:
                self.assertNotIn(action, text, path)
            # All CI caching is standardized on Cloudflare R2; GitHub Actions
            # cache (10 GiB cap) is forbidden across every workflow and action.
            self.assertNotIn("actions/cache", text, path)
            self.assertNotRegex(
                text,
                r"(?m)^\s*cache:\s*['\"]?maven['\"]?\s*$",
                f"GitHub setup-java Maven cache is forbidden in {path}",
            )
        combined = "\n".join(contents.values())
        for action in (
            "actions/setup-java@v5",
            "actions/download-artifact@v8",
            "actions/upload-artifact@v7",
            "actions/github-script@v9",
        ):
            self.assertIn(action, combined)

    def test_artifact_uploads_under_dot_directories_include_hidden_files(self):
        # actions/upload-artifact skips hidden files and directories unless
        # include-hidden-files is true, and @actions/glob searches from the
        # common ancestor of all path patterns. A step whose paths run through a
        # dot-directory such as .release-worker-merged therefore uploads nothing;
        # its only trace is an if-no-files-found warning.
        hidden_component = re.compile(r"(?:^|[/\s])\.[A-Za-z0-9_-]")

        def leading_spaces(text):
            return len(text) - len(text.lstrip(" "))

        def key_indent(text):
            stripped = text.lstrip(" ")
            return leading_spaces(text) + (2 if stripped.startswith("- ") else 0)

        hidden_uploads = set()
        github_files = sorted((ROOT / ".github").rglob("*.yml"))
        github_files.extend(sorted((ROOT / ".github").rglob("*.yaml")))
        for path in github_files:
            lines = path.read_text().splitlines()
            for index, line in enumerate(lines):
                if "uses: actions/upload-artifact@" not in line:
                    continue
                indent = key_indent(line)
                start = index
                while not lines[start].lstrip(" ").startswith("- "):
                    start -= 1
                end = index + 1
                while end < len(lines) and (
                    not lines[end].strip() or leading_spaces(lines[end]) >= indent
                ):
                    end += 1
                step = lines[start:end]
                name = next(
                    (
                        entry.split("name:", 1)[1].strip()
                        for entry in step
                        if entry.lstrip(" -").startswith("name:")
                    ),
                    f"line {start + 1}",
                )
                path_lines = []
                for offset, entry in enumerate(step):
                    if entry.strip().startswith("path:"):
                        path_indent = leading_spaces(entry)
                        path_lines.append(entry.split("path:", 1)[1])
                        for more in step[offset + 1:]:
                            if more.strip() and leading_spaces(more) <= path_indent:
                                break
                            path_lines.append(more)
                        break
                if not hidden_component.search("\n".join(path_lines)):
                    continue
                hidden_uploads.add((path.name, name))
                self.assertIn(
                    "include-hidden-files: true",
                    "\n".join(step),
                    f"{path.relative_to(ROOT)}: '{name}' uploads from a dot-directory",
                )
        self.assertTrue(
            {
                ("_release-worker.yml", "Retain preparation evidence"),
                ("publish-release-worker-artifacts.yml", "Retain preparation evidence"),
            }
            <= hidden_uploads,
            hidden_uploads,
        )

    def test_linux_bootstrap_pins_a_supported_maven(self):
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn("ensure_modern_maven()", bootstrap)
        self.assertIn("maven_version=3.9.9", bootstrap)
        self.assertIn('"${target}/bin/mvn" --version', bootstrap)
        self.assertIn('"${target}/bin" >>"${GITHUB_PATH}"', bootstrap)

    def test_unix_rustup_bootstrap_retries_transient_tls_failures(self):
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn("ensure_rust_toolchain()", bootstrap)
        # --retry-all-errors is probed at runtime: curl <7.71 (almalinux:8)
        # rejects the flag, so the bootstrap keeps an empty retry array there.
        self.assertIn('CURL_RETRY_ALL=(--retry-all-errors)', bootstrap)
        self.assertIn('CURL_RETRY_ALL=()', bootstrap)
        self.assertIn('--retry 5 "${CURL_RETRY_ALL[@]}"', bootstrap)
        self.assertIn(
            'https://sh.rustup.rs -o "${work}/rustup-init.sh"', bootstrap
        )
        self.assertIn('sh "${work}/rustup-init.sh" -y', bootstrap)
        self.assertNotIn("https://sh.rustup.rs | sh", bootstrap)

    def test_linux_arm64_cuda_bootstrap_installs_pinned_sbsa_cross_toolchain(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn('"${{ inputs.variant }}"', action)
        self.assertIn("cuda-cross-sbsa-13-1", bootstrap)
        self.assertIn("cudnn9-cross-sbsa=9.19.1-1", bootstrap)
        self.assertIn("CUDNN_INCLUDE_DIR=", bootstrap)
        self.assertIn("CUDNN_LIBRARY=", bootstrap)
        self.assertIn("readelf -h", bootstrap)
        self.assertIn("gcc-aarch64-linux-gnu", bootstrap)
        cmake_cuda = (ROOT / "libnd4j/cmake/CudaConfiguration.cmake").read_text()
        self.assertIn("NO_CMAKE_FIND_ROOT_PATH", cmake_cuda)
        self.assertIn("targets/sbsa-linux/include", cmake_cuda)
        self.assertIn("targets/sbsa-linux/lib", cmake_cuda)
        self.assertIn("OpenJDK11U-jdk_aarch64_linux_hotspot_11.0.32.1_1.tar.gz", bootstrap)
        self.assertIn("JAVA_AARCH64_HOME", bootstrap)

    def test_android_worker_accepts_sccache_as_the_required_compiler_cache(self):
        builder = (ROOT / "libnd4j/buildnativeoperations.sh").read_text()
        self.assertIn("ccache|ccache.exe)", builder)
        self.assertIn("sccache|sccache.exe)", builder)
        self.assertIn("-DSCCACHE_PROGRAM:FILEPATH=$DL4J_COMPILER_CACHE", builder)
        cmake = (ROOT / "libnd4j/CMakeLists.txt").read_text()
        self.assertIn("unset(SCCACHE_PROGRAM CACHE)", cmake)
        self.assertIn('set(SD_USE_SCCACHE_VAL "$ENV{SD_USE_SCCACHE}")', cmake)
        self.assertNotIn(
            "Android smart-cache contract requires ccache",
            builder,
        )

    def test_external_dependencies_receive_complete_android_and_host_tool_contracts(self):
        dependencies = (ROOT / "libnd4j/cmake/Dependencies.cmake").read_text()
        libnd4j_pom = (ROOT / "libnd4j/pom.xml").read_text()
        self.assertIn("ONEDNN_CMAKE_ARGS -DANDROID_ABI=", dependencies)
        self.assertIn("ONEDNN_CMAKE_ARGS -DANDROID_PLATFORM=", dependencies)
        self.assertIn("DL4J_FLATC_EXECUTABLE", dependencies)
        self.assertEqual(4, libnd4j_pom.count("<argument>--cmake-arguments</argument>"))
        self.assertEqual(4, libnd4j_pom.count("<argument>${libnd4j.cmake}</argument>"))

    def test_sccache_actions_support_github_and_azure_backends(self):
        retry_patch = (ROOT / ".github/patches/sccache-retry.patch").read_text()
        self.assertIn("--- a/src/cache/azure.rs", retry_patch)
        self.assertIn("TimeoutLayer::new()", retry_patch)
        self.assertIn("with_io_timeout(Duration::from_secs(30))", retry_patch)
        self.assertIn("RetryLayer::new()", retry_patch)
        self.assertIn("--- a/src/cache/http_client.rs", retry_patch)
        self.assertIn("connect_timeout(Duration::from_secs(10))", retry_patch)
        self.assertIn("timeout(Duration::from_secs(30))", retry_patch)
        self.assertIn("--- a/src/compiler/nvcc.rs", retry_patch)
        self.assertIn("SCCACHE_NVCC_CACHE_OUTER", retry_patch)
        self.assertIn("-U__CUDA_ARCH__", retry_patch)
        self.assertIn("nvcc_outer_cache_plan", retry_patch)
        self.assertIn("--- a/src/compiler/cicc.rs", retry_patch)
        self.assertIn("is_cicc_input", retry_patch)
        self.assertIn("test_parse_cicc_input_before_simt_only", retry_patch)
        self.assertIn("--- a/src/compiler/ptxas.rs", retry_patch)
        self.assertIn("--- a/src/cache/cache.rs", retry_patch)
        self.assertIn('format!("preprocessor-cache/{}", normalize_key(key))', retry_patch)
        self.assertIn("--- a/src/cache/s3.rs", retry_patch)
        self.assertIn("--- a/src/compiler/c.rs", retry_patch)
        self.assertIn('slice[1..].starts_with(b"line ")', retry_patch)
        self.assertIn("--- a/src/compiler/preprocessor_cache.rs", retry_patch)
        for operating_system in ("linux", "windows", "macos"):
            action = (
                ROOT / f".github/actions/setup-sccache-{operating_system}/action.yml"
            ).read_text()
            self.assertIn("--features gha,azure,s3 --no-default-features", action)
            self.assertIn("gha-azure-s3", action)
            self.assertIn("sccache.patch-sha256", action)
        windows_action = (
            ROOT / ".github/actions/setup-sccache-windows/action.yml"
        ).read_text()
        self.assertIn('sha256sum < "$PATCH_FILE"', windows_action)
        linux_action = (
            ROOT / ".github/actions/setup-sccache-linux/action.yml"
        ).read_text()
        self.assertIn("getconf GNU_LIBC_VERSION", linux_action)
        self.assertIn("steps.runtime-abi.outputs.key", linux_action)
        self.assertIn(
            '"$PATCHED_SCCACHE" --version >/dev/null 2>&1', linux_action
        )
        self.assertIn("pinned musl fallback", linux_action)

    def test_unix_protoc_bootstrap_places_member_selector_before_destination(self):
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn(
            'unzip -qo "${work}/protoc.zip" bin/protoc -d "${toolchain_root}/protoc-21.7"',
            bootstrap,
        )
        self.assertIn('protoc-21.7/bin/protoc" --version', bootstrap)

    def test_optional_android_ndk_bootstrap_returns_successfully(self):
        bootstrap = (ROOT / "release/github/bootstrap-worker.sh").read_text()
        self.assertIn('[ -n "${ndk_version}" ] || return 0', bootstrap)
        self.assertNotIn('[ -n "${ndk_version}" ] || return\n', bootstrap)

    def test_native_launcher_expands_empty_arrays_safely_on_macos_bash(self):
        launcher = (ROOT / "build-scripts/release/native-platform.sh").read_text()
        self.assertIn('${split_flags[@]+"${split_flags[@]}"}', launcher)
        self.assertIn('${repo[@]+"${repo[@]}"}', launcher)
        self.assertIn('${win[@]+"${win[@]}"}', launcher)
        self.assertIn('${zluda_win[@]+"${zluda_win[@]}"}', launcher)

    def test_cross_platform_launcher_expands_empty_arrays_safely_on_macos_bash(self):
        launcher = (ROOT / "build-scripts/release/cross-platform.sh").read_text()
        self.assertIn('${mingw[@]+"${mingw[@]}"}', launcher)
        self.assertIn('${repository[@]+"${repository[@]}"}', launcher)
        self.assertIn('${protoc_profile[@]+"${protoc_profile[@]}"}', launcher)
        self.assertIn('${sdx_profile[@]+"${sdx_profile[@]}"}', launcher)
        self.assertEqual(2, launcher.count('${metadata_flags[@]+"${metadata_flags[@]}"}'))

    def test_windows_tokenizers_builds_rust_for_mingw(self):
        builder = (
            ROOT / "nd4j/nd4j-tokenizers/libtokenizers/buildnativetokenizers.sh"
        ).read_text()
        self.assertIn('CARGO_BUILD_TARGET="${TARGET}"', builder)
        self.assertIn('RUST_TOOLCHAIN="stable-${TARGET}"', builder)
        self.assertIn('DL4J_MINGW_BIN', builder)
        self.assertIn('gcc -dumpmachine', builder)
        self.assertIn('--target "${CARGO_BUILD_TARGET}"', builder)

    def test_windows_worker_pins_one_mingw_toolchain(self):
        action = (ROOT / ".github/actions/run-release-worker/action.yml").read_text()
        bootstrap = (ROOT / "release/github/bootstrap-worker.ps1").read_text()
        self.assertIn("msys2/setup-msys2@v2", action)
        self.assertIn("msystem: MINGW64", action)
        self.assertIn("release: false", action)
        self.assertIn("DL4J_MINGW_BIN", bootstrap)
        self.assertIn("x86_64-w64-mingw32", bootstrap)

    def test_cuda_linking_includes_cublas_lt(self):
        configuration = (ROOT / "libnd4j/cmake/CudaConfiguration.cmake").read_text()
        sdx_configuration = (ROOT / "libnd4j/cmake/BuildSDX.cmake").read_text()
        self.assertIn(
            "CUDA::cublas CUDA::cublasLt CUDA::cusolver",
            configuration,
        )
        self.assertIn(
            "CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cusolver",
            sdx_configuration,
        )
        self.assertIn('target_link_options(${main_target_name} PRIVATE "LINKER:--no-as-needed")', configuration)
        self.assertIn('target_link_options(${main_target_name} PRIVATE "LINKER:--no-as-needed")', sdx_configuration)

    def test_zluda_profile_skips_only_the_duplicate_cuda_assembly(self):
        pom = (ROOT / "libnd4j/pom.xml").read_text()
        self.assertIn(
            "<libnd4j.cuda.assembly.skip>false</libnd4j.cuda.assembly.skip>",
            pom,
        )
        self.assertIn(
            "<skipAssembly>${libnd4j.cuda.assembly.skip}</skipAssembly>",
            pom,
        )
        self.assertIn(
            "<id>zluda</id>",
            pom,
        )
        self.assertIn(
            "<libnd4j.cuda.assembly.skip>true</libnd4j.cuda.assembly.skip>",
            pom,
        )
        self.assertIn("<id>zluda-msvc</id>", pom)
        self.assertIn("<family>windows</family>", pom)
        self.assertIn("<name>libnd4j.zluda</name>", pom)
        self.assertIn("<compilerOption>/MT</compilerOption>", pom)

        api_pom = (
            ROOT
            / "nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/pom.xml"
        ).read_text()
        self.assertIn("<classifier>${libnd4j.classifier}</classifier>", api_pom)
        self.assertNotIn(
            "<classifier>${javacpp.platform}-cuda-${cuda.version}</classifier>",
            api_pom,
        )

    def test_zluda_uses_shared_cuda_runtime_archives(self):
        configuration = (ROOT / "libnd4j/cmake/CudaConfiguration.cmake").read_text()
        self.assertIn(
            "function(link_zluda_cuda_shared_library main_target_name imported_target library_name required)",
            configuration,
        )
        self.assertNotIn("link_zluda_cuda_static_library", configuration)
        self.assertNotIn("CUDA::cudart_static", configuration)
        self.assertNotIn("CUDA::nvrtc_static", configuration)
        self.assertNotIn("CUDA::cusolver_static", configuration)
        self.assertNotIn("cusolver_lapack_static", configuration)
        self.assertIn(
            "${main_target_name} CUDA::cudart cudart TRUE",
            configuration,
        )
        self.assertIn(
            "${main_target_name} CUDA::nvrtc nvrtc TRUE",
            configuration,
        )
        self.assertIn(
            '"ZLUDA build requires ${imported_target} (${library_name}); install the CUDA runtime toolkit"',
            configuration,
        )
        self.assertIn(
            'if(WIN32)\n        find_library(_zluda_cuda_shared_library',
            configuration,
        )
        self.assertIn(
            'PATH_SUFFIXES\n                lib/x64 lib64 lib',
            configuration,
        )
        self.assertIn(
            'CUDA::cuda_driver cuda TRUE',
            configuration,
        )
        self.assertIn(
            'set(_zluda_cuda_library_names cuda_driver cuda)',
            configuration,
        )
        main_build_flow = (
            ROOT / "libnd4j/cmake/MainBuildFlow.cmake"
        ).read_text()
        self.assertIn('CUDA_RESOLVE_DEVICE_SYMBOLS OFF', main_build_flow)
        self.assertIn('CUDA_RUNTIME_LIBRARY Shared', main_build_flow)
        self.assertIn('WINDOWS_EXPORT_ALL_SYMBOLS OFF', main_build_flow)
        self.assertIn('EXPORTS\\n', main_build_flow)
        self.assertIn('dsp_runtime_c.h', main_build_flow)
        self.assertIn(
            'ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"',
            main_build_flow,
        )
        self.assertIn(
            'LINK_FLAGS "/DEF:${_sdx_windows_def}"',
            main_build_flow,
        )
        self.assertIn(
            "Preserve the complete import library emitted by the DLL linker",
            main_build_flow,
        )
        self.assertNotIn(
            'COMMAND "${CMAKE_LINKER}"\n                        "/LIB"',
            main_build_flow,
        )
        self.assertNotIn(
            '"/OUT:${CMAKE_CURRENT_BINARY_DIR}/${MAIN_LIB_NAME}.lib"',
            main_build_flow,
        )
        self.assertIn(
            'ZLUDA supports compute_80, compute_86, and compute_89',
            configuration,
        )
        self.assertNotIn('set(_requested "8.6 9.0")', configuration)

        native_platform = (
            ROOT / "build-scripts/release/native-platform.sh"
        ).read_text()
        zluda_block = native_platform.split("  zluda|windows-zluda)", 1)[1].split(
            "    ;;", 1
        )[0]
        self.assertNotIn("-Dlibnd4j.compute=8.6 9.0", zluda_block)
        self.assertIn(
            "Let CMake resolve the ZLUDA virtual architecture",
            zluda_block,
        )

        zluda_configuration = (
            ROOT / "libnd4j/cmake/ZludaConfiguration.cmake"
        ).read_text()
        self.assertIn(
            'set(CMAKE_MSVC_RUNTIME_LIBRARY\n            "MultiThreaded$<$<CONFIG:Debug>:Debug>" PARENT_SCOPE)',
            zluda_configuration,
        )
        self.assertIn(
            'Windows ZLUDA MSVC runtime: static (/MT)',
            zluda_configuration,
        )

    def test_zluda_release_plans_leave_ptx_architecture_to_cmake(self):
        for provider in ("aws", "gcp"):
            plan = prepare_worker.load_json(ROOT / f"release/{provider}/release-plan.json")
            for shard in plan["shards"]:
                build = shard["build"]
                if build.get("zludaVersion"):
                    self.assertNotIn(
                        "-Dlibnd4j.compute=8.6 9.0",
                        build.get("mavenArgs", []),
                        f"{provider}:{shard['id']}",
                    )

        cmake_source = (ROOT / "libnd4j/CMakeLists.txt").read_text()
        self.assertIn(
            'if(WIN32 AND SD_CUDA)\n    # CMake defaults CUDA_RUNTIME_LIBRARY to Static',
            cmake_source,
        )
        self.assertIn(
            'set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)',
            cmake_source,
        )
        self.assertIn(
            'if(SD_ZLUDA)\n        set(_sd_cuda_msvc_runtime_flag "-MT")',
            cmake_source,
        )
        self.assertIn(
            'set(_sd_cuda_msvc_runtime_flag "-MD")',
            cmake_source,
        )
        self.assertIn(
            '-Xcompiler=${_sd_cuda_msvc_runtime_flag}',
            cmake_source,
        )
        self.assertIn(
            'if(SD_ZLUDA)\n            set(_sd_target_msvc_runtime',
            cmake_source,
        )
        self.assertIn(
            'MSVC_RUNTIME_LIBRARY "${_sd_target_msvc_runtime}"',
            cmake_source,
        )
        self.assertIn(
            'CUDA_RESOLVE_DEVICE_SYMBOLS OFF',
            cmake_source,
        )
        self.assertIn(
            'CUDA_SEPARABLE_COMPILATION OFF',
            cmake_source,
        )
        self.assertIn(
            'CUDA_RUNTIME_LIBRARY Shared',
            cmake_source,
        )
        self.assertIn(
            'CUDA_SEPARABLE_COMPILATION ON\n                                CUDA_RUNTIME_LIBRARY Shared',
            cmake_source,
        )

        cublas_helper = (
            ROOT / "libnd4j/include/helpers/cuda/cublasHelper.cu"
        ).read_text()
        svd_helper = (
            ROOT / "libnd4j/include/ops/declarable/helpers/cuda/svd.cu"
        ).read_text()
        lup_helper = (
            ROOT / "libnd4j/include/ops/declarable/helpers/cuda/lup.cu"
        ).read_text()
        self.assertIn("#if !defined(HAVE_ZLUDA)", cublas_helper)
        self.assertIn(
            "SVD requires cuSolver and is not supported by the ZLUDA backend",
            svd_helper,
        )
        self.assertIn(
            "LU factorization requires cuSolver and is not supported by the ZLUDA backend",
            lup_helper,
        )

    def test_native_builder_avoids_bash4_uppercase_expansion(self):
        builder = (ROOT / "libnd4j/buildnativeoperations.sh").read_text()
        self.assertNotIn("^^}", builder)
        self.assertIn("uppercase()", builder)

    def test_macos_mps_sources_use_supported_metal_and_ndarray_apis(self):
        cmake_source = (ROOT / "libnd4j/CMakeLists.txt").read_text()
        sdx_linking = (ROOT / "libnd4j/cmake/BuildSDX.cmake").read_text()
        self.assertIn("find_program(CMAKE_OTOOL NAMES otool)", cmake_source)
        self.assertIn(
            "target_link_libraries(${main_target_name} PUBLIC ${MPS_LIBRARIES})",
            sdx_linking,
        )

        mps_dir = ROOT / "libnd4j/include/ops/declarable/platform/mps"
        mps_header = (mps_dir / "mpsUtils.h").read_text()
        op_sources = {path.name: path.read_text() for path in mps_dir.glob("mps_*.mm")}
        all_op_sources = "\n".join(op_sources.values())

        # MPS is a delegation provider: its ops are DelegatedOp rows registered once for
        # ENGINE_MPS (mps_blas.mm), never hand-written PLATFORM_IMPL/PLATFORM_CHECK pairs.
        declared = set(re.findall(r"DECLARE_PLATFORM\((\w+), ENGINE_MPS\)", mps_header))
        implemented = set(re.findall(r"PLATFORM_IMPL\((\w+), ENGINE_MPS\)", all_op_sources))
        checked = set(re.findall(r"PLATFORM_CHECK\((\w+), ENGINE_MPS\)", all_op_sources))
        self.assertEqual(set(), declared)
        self.assertEqual(set(), implemented)
        self.assertEqual(set(), checked)
        self.assertEqual(
            1,
            len(re.findall(r'registerDelegationBackendProvider\(\s*"MPS",\s*samediff::Engine::ENGINE_MPS',
                           all_op_sources)),
        )

        blas = op_sources["mps_blas.mm"]
        self.assertNotIn(".subarray(", blas)
        self.assertNotIn("reshape(a->ordering(), {", blas)
        self.assertIn("kMpsMinGemmWork", blas)
        self.assertIn("kernel.batchSize = batchCount;", blas)
        self.assertIn("const NSUInteger rowBytes = cols * sizeof(float);", blas)

        conv = op_sources["mps_conv.mm"]
        self.assertNotIn("MPSOffsetMake", conv)
        self.assertIn("kMpsMinConvWork", conv)
        self.assertNotIn("PLATFORM_IMPL(depthwise_conv2d, ENGINE_MPS)", conv)
        self.assertNotIn("PLATFORM_CHECK(depthwise_conv2d, ENGINE_MPS)", conv)

        # No MPS source registers anything on the CPU engine; the one provider registration above
        # is the ENGINE_MPS entry point.
        for name, contents in [("mpsUtils.h", mps_header), *op_sources.items()]:
            self.assertNotIn("ENGINE_CPU", contents, name)

        self.assertNotIn("start:0", all_op_sources)
        self.assertNotIn("scale:nil", all_op_sources)

    def test_native_build_logs_are_compact_unless_verbose_is_explicit(self):
        setup = (ROOT / "libnd4j/cmake/Setup.cmake").read_text()
        compiler_flags = (ROOT / "libnd4j/cmake/CompilerFlags.cmake").read_text()
        cuda_config = (ROOT / "libnd4j/cmake/CudaConfiguration.cmake").read_text()
        smart_ccache = (ROOT / "libnd4j/cmake/SmartCcache.cmake").read_text()
        build_script = (ROOT / "libnd4j/buildnativeoperations.sh").read_text()
        nvcc_filter = (ROOT / "libnd4j/cmake/nvcc_filter.py").read_text()

        self.assertIn('option(SD_VERBOSE_BUILD "Print full native compiler command lines" OFF)', setup)
        self.assertNotIn("set(CMAKE_VERBOSE_MAKEFILE ON)", compiler_flags)
        self.assertNotIn("set(CMAKE_VERBOSE_MAKEFILE ON PARENT_SCOPE)", cuda_config)
        self.assertIn('VERBOSE="${VERBOSE:-false}"', build_script)
        self.assertIn("-DSD_VERBOSE_BUILD=$SD_VERBOSE_BUILD", build_script)
        self.assertIn('DL4J_NVCC_FILTER_VERBOSE', nvcc_filter)
        self.assertIn('if verbose_enabled():', nvcc_filter)
        self.assertNotIn('_log_count', nvcc_filter)
        self.assertIn('=== NVCC FAILED', nvcc_filter)
        self.assertIn('-print-prog-name=ld', smart_ccache)
        self.assertIn('compiler_linker', smart_ccache)
        self.assertIn('option(SD_CCACHE_TRACE "Record per-build ccache statistics and invocation reasons" OFF)', smart_ccache)
        self.assertIn('CCACHE_TRACE="${CCACHE_TRACE:-OFF}"', build_script)
        self.assertIn('-DSD_CCACHE_TRACE=$CCACHE_TRACE', build_script)
        self.assertIn('unset CCACHE_STATSLOG CCACHE_LOGFILE', smart_ccache)
        self.assertIn('unset CCACHE_STATSLOG CCACHE_LOGFILE', build_script)


class CcacheTraceDefaultsTests(unittest.TestCase):
    def test_generated_wrapper_trace_is_opt_in_and_can_be_disabled_again(self):
        self.assertIsNotNone(shutil.which("cmake"), "cmake is required for the trace fixture")
        with tempfile.TemporaryDirectory(prefix="ccache-trace-fixture-") as directory:
            root = Path(directory)
            fake = root / "ccache"
            fake.write_text('#!/bin/bash\nprintf "stats=%s debug=%s\\n" "${CCACHE_STATSLOG:-unset}" "${CCACHE_LOGFILE:-unset}"\n')
            fake.chmod(0o755)
            (root / "CMakeLists.txt").write_text(
                'cmake_minimum_required(VERSION 3.19)\nproject(trace_fixture NONE)\n'
                f'set(CMAKE_CXX_COMPILER_LAUNCHER "{fake.as_posix()}")\n'
                f'include("{(ROOT / "libnd4j/cmake/SmartCcache.cmake").as_posix()}")\n')
            build = root / "build"
            env = os.environ.copy()
            env.update(CCACHE_STATSLOG=str(root / "inherited-stats"),
                       CCACHE_LOGFILE=str(root / "inherited-debug"))
            for flag in (None, "ON", "OFF"):
                with self.subTest(trace=flag):
                    command = ["cmake", "-S", str(root), "-B", str(build)]
                    if flag:
                        command.append(f"-DSD_CCACHE_TRACE={flag}")
                    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    result = subprocess.run(["bash", str(build / "smart_ccache.sh")],
                                            env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    if flag == "ON":
                        self.assertIn(".ccache_trace/manual/ccache-stats.log", result.stdout)
                        self.assertIn("debug=unset", result.stdout)
                        self.assertTrue((build / ".ccache_trace/manual/events.tsv").is_file())
                    else:
                        self.assertIn("stats=unset debug=unset", result.stdout)
                    if flag is None:
                        self.assertFalse((build / ".ccache_trace").exists())


class WorkerConfigTests(unittest.TestCase):
    def args(self, **overrides):
        values = {
            "plan": ROOT / "release/aws/release-plan.json",
            "source": ROOT,
            "shard": "linux-x86_64-cpu",
            "variant": "compile-avx2",
            "build_threads": "8",
            "maven_flags": "-Dexample=true",
            "libnd4j_url": "",
            "build_aot": False,
            "aot_all_spins": False,
            "r2_cache": False,
            "release_version": "1.0.0-SNAPSHOT",
            "snapshot_version": "1.0.0-SNAPSHOT",
            "run_id": "gha-test",
            "commit": "abc123",
        }
        values.update(overrides)
        return type("Args", (), values)()

    def test_config_selects_one_variant_without_remote_caches_by_default(self):
        with patch.object(prepare_worker, "load_r2_dependency_cache") as r2:
            config = prepare_worker.worker_config(self.args())
        r2.assert_not_called()
        self.assertEqual(
            ["compile-avx2"],
            [variant["name"] for variant in config["shard"]["build"]["variants"]],
        )
        self.assertEqual(8, config["shard"]["build"]["buildThreads"])
        self.assertEqual("-Dexample=true", config["shard"]["build"]["workflowMvnFlags"])
        self.assertEqual("1.0.0-SNAPSHOT", config["snapshotVersion"])
        self.assertNotIn("compilerCache", config)
        self.assertNotIn("dependencyCache", config)
        self.assertRegex(config["shard"]["contractDigest"], r"^[0-9a-f]{64}$")

    def test_r2_config_selects_all_remote_caches_and_preserves_snapshot_keys(self):
        manifest = {"schemaVersion": 1, "backend": "s3", "bucket": "dl4j-cache"}
        with patch.object(prepare_worker, "load_r2_dependency_cache", return_value=manifest):
            config = prepare_worker.worker_config(self.args(
                r2_cache=True, shard="linux-arm64-cuda-13-1", variant="base"
            ))
        remote = config["compilerCache"]
        self.assertEqual("s3", remote["backend"])
        self.assertEqual("r2", remote["provider"])
        self.assertEqual("dl4j-cache", remote["bucket"])
        self.assertEqual("auto", remote["region"])
        self.assertFalse(remote["serverSideEncryption"])
        self.assertEqual("R2_ACCESS_KEY_ID", remote["accessKeyIdEnv"])
        self.assertEqual("R2_SECRET_ACCESS_KEY", remote["secretAccessKeyEnv"])
        self.assertNotIn("secretAccessKey", remote)
        self.assertEqual("azure", remote["snapshotIdentityBackend"])
        self.assertNotIn("localSnapshot", remote)
        self.assertEqual("deeplearning4j/releases/compiler-cache/v1", remote["keyPrefix"])
        self.assertEqual("deeplearning4j/releases/toolchain-cache/v1", remote["toolchainCache"]["keyPrefix"])
        self.assertNotIn("account", remote)
        self.assertNotIn("connectionStringEnv", remote)
        self.assertEqual(manifest, config["dependencyCache"])

    def test_config_preserves_explicit_release_and_source_snapshot_versions(self):
        config = prepare_worker.worker_config(
            self.args(
                release_version="1.0.0-rewrite-alpha",
                snapshot_version="1.0.0-SNAPSHOT",
            )
        )
        self.assertEqual("1.0.0-rewrite-alpha", config["releaseVersion"])
        self.assertEqual("1.0.0-SNAPSHOT", config["snapshotVersion"])

    def test_all_r2_shards_use_unified_sccache_without_ccache_l0_snapshot(self):
        with patch.object(prepare_worker, "load_r2_dependency_cache", return_value={}):
            for shard_id in (
                "linux-arm64-cuda-13-1",
                "linux-x86_64-cuda-13-1",
                "linux-x86_64-cuda-12-9",
                "windows-x86_64-cuda-13-1",
                "windows-x86_64-cuda-12-9",
                "linux-x86_64-cpu",
            ):
                config = prepare_worker.worker_config(
                    self.args(
                        shard=shard_id,
                        variant="base",
                        build_threads="",
                        maven_flags="",
                        r2_cache=True,
                    )
                )
                self.assertNotIn("localSnapshot", config["compilerCache"], msg=shard_id)
                self.assertRegex(config["shard"]["contractDigest"], r"^[0-9a-f]{64}$")

    def test_legacy_direct_zluda_variant_is_normalized(self):
        config = prepare_worker.worker_config(
            self.args(
                shard="windows-x86_64-zluda",
                variant="zluda",
            )
        )
        self.assertEqual(
            ["cuda-12.9"],
            [variant["name"] for variant in config["shard"]["build"]["variants"]],
        )

    def test_default_threads_are_capped_to_the_runner_cpu_count(self):
        with patch.object(prepare_worker.os, "cpu_count", return_value=4):
            config = prepare_worker.worker_config(self.args(build_threads=""))
        self.assertEqual(4, config["shard"]["build"]["buildThreads"])

    def test_maven_heap_is_capped_to_half_of_the_runner_memory(self):
        planned = prepare_worker.plan_shards(
            prepare_worker.load_json(ROOT / "release/aws/release-plan.json")
        )["linux-x86_64-cpu"]["build"]["mavenHeapGiB"]
        self.assertGreater(planned, 8)
        with patch.object(prepare_worker, "host_memory_gib", return_value=16):
            config = prepare_worker.worker_config(self.args())
        self.assertEqual(8, config["shard"]["build"]["mavenHeapGiB"])

    def test_maven_heap_keeps_the_plan_when_the_runner_is_large_or_unknown(self):
        planned = prepare_worker.plan_shards(
            prepare_worker.load_json(ROOT / "release/aws/release-plan.json")
        )["linux-x86_64-cpu"]["build"]["mavenHeapGiB"]
        for memory_gib in (0, planned * 2, planned * 8):
            with patch.object(prepare_worker, "host_memory_gib", return_value=memory_gib):
                config = prepare_worker.worker_config(self.args())
            self.assertEqual(planned, config["shard"]["build"]["mavenHeapGiB"])

    def test_maven_heap_bound_matches_the_cloud_launchers(self):
        self.assertEqual(8, prepare_worker.runner_maven_heap_gib(32, 16))
        self.assertEqual(3, prepare_worker.runner_maven_heap_gib(12, 7))
        self.assertEqual(2, prepare_worker.runner_maven_heap_gib(32, 2))
        self.assertEqual(12, prepare_worker.runner_maven_heap_gib(12, 64))
        self.assertEqual(24, prepare_worker.runner_maven_heap_gib(24, 0))

    def test_host_memory_is_reported_on_this_host(self):
        self.assertGreater(prepare_worker.host_memory_gib(), 0)

    def test_aot_defaults_to_base_unless_all_spins_is_enabled(self):
        self.assertFalse(
            prepare_worker.worker_config(self.args(build_aot=True))["shard"]["build"]["buildAot"]
        )
        self.assertTrue(
            prepare_worker.worker_config(
                self.args(build_aot=True, aot_all_spins=True)
            )["shard"]["build"]["buildAot"]
        )


if __name__ == "__main__":
    unittest.main()

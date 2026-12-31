"""Offline OPEN compatibility staging contracts; no Maven/network execution."""
import json
import re
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from release.central import ossrh
import test_release_publication_safety as safety
from test_release_publication_safety import step_script, WORKFLOWS


PROFILE = "org.eclipse.deeplearning4j"
REPO = "service-issued-repo-123"
OPEN = {"repositoryId": REPO, "type": "open", "transitioning": False}


class OpenStagingTests(unittest.TestCase):
    def test_exact_profile_and_repository_are_required(self):
        for profile, repo in (("", REPO), (PROFILE, ""), (PROFILE, "a,b"),
                              ("../profile", REPO), (PROFILE, "repo\n")):
            with self.subTest(profile=profile, repository=repo), mock.patch.object(ossrh, "request") as request:
                with self.assertRaises(ValueError):
                    ossrh.check_open(profile, repo)
                request.assert_not_called()

    def test_profile_scoped_exact_open_lookup_no_ip_selection(self):
        with mock.patch.object(ossrh, "request", return_value={"data": [OPEN]}) as request:
            self.assertEqual(OPEN, ossrh.check_open(PROFILE, REPO))
        request.assert_called_once_with("profile_repositories/" + PROFILE)

    def test_wrong_closed_released_transitioning_or_ambiguous_repository_fails(self):
        for rows in ([], [{**OPEN, "repositoryId": "other"}], [OPEN, OPEN],
                     [{**OPEN, "type": "closed"}], [{**OPEN, "type": "released"}],
                     [{**OPEN, "transitioning": True}],
                     [{"repositoryId": REPO, "type": "open"}]):
            with self.subTest(rows=rows), mock.patch.object(ossrh, "request", return_value={"data": rows}):
                with self.assertRaises(ValueError):
                    ossrh.check_open(PROFILE, REPO)

    def test_open_uses_returned_id_and_persists_before_postcheck(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.json"
            with mock.patch.object(ossrh, "request", side_effect=[
                {"data": [{"id": PROFILE}]}, {"data": {"stagedRepositoryId": REPO}},
                {"data": [OPEN]},
            ]) as request:
                self.assertEqual(REPO, ossrh.open_repository(PROFILE, path))
            self.assertEqual(REPO, json.loads(path.read_text())["stagingRepositoryId"])
            self.assertEqual([
                mock.call("profiles"),
                mock.call("profiles/" + PROFILE + "/start", {"data": {"description": "DL4J shared open staging"}}),
                mock.call("profile_repositories/" + PROFILE),
            ], request.call_args_list)
            with mock.patch.object(ossrh, "request", side_effect=[
                {"data": [{"id": PROFILE}]}, {"data": {"stagedRepositoryId": REPO}},
                OSError("status request failed"),
            ]):
                with self.assertRaises(OSError):
                    ossrh.open_repository(PROFILE, path)
            self.assertEqual(REPO, json.loads(path.read_text())["stagingRepositoryId"])

    def test_open_rejects_unknown_profile_without_post(self):
        with mock.patch.object(ossrh, "request", return_value={"data": []}) as request:
            with self.assertRaises(ValueError):
                ossrh.open_repository(PROFILE, Path("unused.json"))
        self.assertEqual([mock.call("profiles")], request.call_args_list)

    def test_upload_only_invokes_pinned_image_goal_with_no_close_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "image"
            repository.mkdir()
            output = Path(directory) / "receipt.json"
            with mock.patch.object(ossrh, "check_open") as check, \
                 mock.patch.object(ossrh, "sign_repository") as sign, \
                 mock.patch.object(ossrh, "resolve_maven_command", return_value=["mvn"]), \
                 mock.patch.object(ossrh.subprocess, "run") as run:
                ossrh.upload(repository, PROFILE, REPO, output)
            sign.assert_called_once_with(repository)
            self.assertEqual([mock.call(PROFILE, REPO)] * 3, check.call_args_list)
            command = run.call_args.args[0]
            self.assertIn(ossrh.PLUGIN + ":deploy-staged-repository", command)
            for flag in ("-DstagingProfileId=" + PROFILE, "-DstagingRepositoryId=" + REPO,
                         "-DskipStagingRepositoryClose=true", "-DautoReleaseAfterClose=false",
                         "-DkeepStagingRepositoryOnFailure=true"):
                self.assertIn(flag, command)
            self.assertNotIn("deploy", command)
            self.assertNotIn("rc-open", " ".join(command))
            self.assertNotIn("rc-close", " ".join(command))
            self.assertNotEqual(repository, Path(run.call_args.kwargs["cwd"]))
            self.assertEqual(REPO, json.loads(output.read_text())["stagingRepositoryId"])

    def test_resigning_refreshes_signature_checksums_without_a_bundle(self):
        from release.central import repository as image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "component.pom"
            path.write_text("<project/>")
            signature = Path(str(path) + ".asc")
            signature.write_text("old signature")
            image.write_checksums([signature])
            def sign(command, **kwargs):
                signature.write_text("new signature")
            with mock.patch.object(image, "verify_release_metadata"), \
                 mock.patch.object(image, "primary_files", return_value=[path]), \
                 mock.patch.object(image.subprocess, "run", side_effect=sign):
                image.sign_repository(Path(directory))
            for algorithm in image.CHECKSUMS:
                self.assertEqual(image.digest(signature, algorithm),
                                 Path(str(signature) + "." + algorithm).read_text().strip())
            self.assertFalse(list(Path(directory).glob("*.zip")))

    def test_upload_failure_never_attempts_lifecycle_cleanup(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(ossrh, "check_open"), \
             mock.patch.object(ossrh, "sign_repository"), \
             mock.patch.object(ossrh, "resolve_maven_command", return_value=["mvn"]), \
             mock.patch.object(ossrh.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "mvn")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                ossrh.upload(Path(directory), PROFILE, REPO, Path(directory) / "receipt.json")
            run.assert_called_once()
            self.assertFalse((Path(directory) / "receipt.json").exists())

    def test_invalid_target_blocks_signing_and_maven(self):
        with mock.patch.object(ossrh, "request", return_value={"data": []}), \
             mock.patch.object(ossrh, "sign_repository") as sign, \
             mock.patch.object(ossrh.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                ossrh.upload(Path("unused"), PROFILE, REPO, Path("unused.json"))
            sign.assert_not_called()
            run.assert_not_called()

    def test_all_installed_java_parent_poms_must_be_staged_byte_identically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = []
            for artifact in ("nd4j-backends", "nd4j-api-parent", "nd4j-backend-impls", "extra-parent"):
                relative = f"org/eclipse/deeplearning4j/{artifact}/1.0/{artifact}-1.0.pom"
                local = root / "repository" / relative
                staged = root / "staged" / relative
                for path in (local, staged):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("<project/>")
                lines.append(f"[INFO] Installing pom.xml to {local}")
            log = root / "install.log"
            log.write_text("\n".join(lines))
            ossrh.verify_java_parents(root / "staged", log, "1.0")
            staged.unlink()
            with self.assertRaisesRegex(ValueError, "extra-parent"):
                ossrh.verify_java_parents(root / "staged", log, "1.0")

    def test_workflow_lanes_forward_same_explicit_identity(self):
        caller = (WORKFLOWS / "build-deploy-cross-platform.yml").read_text()
        for job in ("java-only", "release", "publish-staged"):
            section = re.split(r"\n  [a-z][a-z-]*:\n", caller.split(f"  {job}:\n", 1)[1])[0]
            for field in ("stagingProfileId", "stagingRepositoryId"):
                self.assertIn("      " + field + ": ${{ fromJSON(inputs.staging || '{}')." + field + " }}", section)
        for name in ("java-hotfix-release.yml", "_release-worker.yml", "publish-release-worker-artifacts.yml"):
            source = (WORKFLOWS / name).read_text()
            self.assertIn("ossrh.py upload", source)
            self.assertIn("STAGING_PROFILE_ID: ${{ inputs.stagingProfileId }}", source)
            self.assertIn("STAGING_REPOSITORY_ID: ${{ inputs.stagingRepositoryId }}", source)
            self.assertIn("ossrh.py check", source)
            if name == "java-hotfix-release.yml":
                self.assertIn("group: ossrh-upload-${{ inputs.stagingRepositoryId || github.run_id }}", source)
            else:
                self.assertIn("group: ossrh-upload-${{ needs.publish.outputs['publication-mode'] == 'snapshot' && 'snapshots' || inputs.stagingRepositoryId }}", source)
                preparation, deployment = source.split("\n  deploy:\n", 1)
                self.assertNotIn("concurrency:", preparation.split("\n  publish:\n", 1)[1])
                self.assertIn("ossrh.py upload", deployment)
            self.assertNotIn("repository.py upload", source)
            self.assertNotIn("sign-bundle", source)
            self.assertNotIn("--bundle", source)

    def test_java_release_uses_local_explicit_goal_snapshot_stays_deploy(self):
        script = step_script("java-hotfix-release.yml", "Build and deploy Java-only modules")
        recorder = 'mvn() { printf "ARG=<%s>\\n" "$@"; }\n'
        runner = safety.PublicationWorkflowSafetyTests()
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("0", "1"):
                result, _ = runner.run_script(recorder + script, cwd=directory,
                                               DEPLOY_TO_RELEASE_STAGING=mode)
                self.assertEqual(0, result.returncode, result.stderr)
                if mode == "1":
                    self.assertNotIn("ARG=<deploy>", result.stdout)
                    self.assertIn("maven-deploy-plugin:3.1.4:deploy", result.stdout)
                    self.assertIn("-DaltDeploymentRepository=local::file://", result.stdout)
                    self.assertIn("-Dmaven.deploy.skip=false", result.stdout)
                else:
                    self.assertIn("ARG=<deploy>", result.stdout)
                    self.assertNotIn("altDeploymentRepository", result.stdout)
                    self.assertIn("-DskipPublishing=false", result.stdout)

    def test_java_and_cpu_publisher_scripts_use_identical_target_environment(self):
        recorder = ('python3() { printf "TARGET=<%s> PROFILE=<%s>\\n" '
                    '"$STAGING_REPOSITORY_ID" "$STAGING_PROFILE_ID"; '
                    'printf "ARG=<%s>\\n" "$@"; }\n')
        runner = safety.PublicationWorkflowSafetyTests()
        with tempfile.TemporaryDirectory() as directory:
            for folder in (".release-worker-merged", ".release-worker-recovery-merged"):
                (Path(directory) / folder).mkdir()
            for filename, step in (
                ("java-hotfix-release.yml", "Upload Java image to the shared OPEN repository"),
                ("_release-worker.yml", "Upload merged Maven release to shared OPEN staging"),
                ("publish-release-worker-artifacts.yml", "Upload merged Maven release to shared OPEN staging"),
            ):
                result, _ = runner.run_script(recorder + step_script(filename, step), cwd=directory,
                                               GITHUB_WORKSPACE=directory,
                                               STAGING_REPOSITORY_ID=REPO, STAGING_PROFILE_ID=PROFILE)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn(f"TARGET=<{REPO}> PROFILE=<{PROFILE}>", result.stdout)
                self.assertIn("ARG=<release/central/ossrh.py>", result.stdout)
                self.assertIn("ARG=<upload>", result.stdout)
                self.assertNotIn("ARG=<open>", result.stdout)

    def test_compatibility_http_uses_token_auth_and_only_start_post(self):
        import base64
        import io
        with mock.patch.dict(ossrh.os.environ, {
            "CENTRAL_SONATYPE_TOKEN_USERNAME": "user",
            "CENTRAL_SONATYPE_TOKEN_PASSWORD": "secret",
        }), mock.patch.object(ossrh, "build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(b'{"data": []}')
            ossrh.request("profiles")
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual("GET", request.get_method())
            self.assertEqual(ossrh.ENDPOINT + "/service/local/staging/profiles", request.full_url)
            self.assertEqual("Basic " + base64.b64encode(b"user:secret").decode(),
                             request.get_header("Authorization"))
            opener.return_value.open.return_value = io.BytesIO(b'{"data": {}}')
            ossrh.request("profiles/" + PROFILE + "/start", {"data": {"description": "test"}})
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual("POST", request.get_method())
            self.assertTrue(request.full_url.endswith("/start"))

    def test_bootstrap_is_explicit_separate_and_receipted(self):
        source = (WORKFLOWS / "build-deploy-cross-platform.yml").read_text()
        self.assertIn('default: \'{"action":"none"}\'', source)
        inputs = source.split("    inputs:\n", 1)[1].split("\npermissions:", 1)[0]
        input_count = len(re.findall(r"^      [A-Za-z][A-Za-z0-9]*:", inputs, re.M))
        self.assertLessEqual(input_count, 25)
        self.assertEqual(23, input_count)
        self.assertIn("Opening requires explicit dryRun=false", source)
        self.assertIn("name: open-staging-${{ github.run_id }}", source)
        self.assertEqual(3, source.count("fromJSON(inputs.staging || '{}').action == '' || fromJSON(inputs.staging || '{}').action == 'none'"))


    def test_upload_forwards_allow_classifier_only_to_signing(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "image"
            repository.mkdir()
            output = Path(directory) / "receipt.json"
            with mock.patch.object(ossrh, "check_open"), \
                 mock.patch.object(ossrh, "sign_repository") as sign, \
                 mock.patch.object(ossrh, "resolve_maven_command", return_value=["mvn"]), \
                 mock.patch.object(ossrh.subprocess, "run"):
                ossrh.upload(repository, PROFILE, REPO, output, allow_classifier_only=True)
            sign.assert_called_once_with(repository, allow_classifier_only=True)

    def test_manual_search_and_stage_portal_are_bearer_auth_and_never_automatic(self):
        import base64
        import io
        key = f"user/1.2.3.4/{REPO}"
        with mock.patch.dict(ossrh.os.environ, {
            "CENTRAL_SONATYPE_TOKEN_USERNAME": "user",
            "CENTRAL_SONATYPE_TOKEN_PASSWORD": "secret",
        }), mock.patch.object(ossrh, "build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(
                json.dumps({"repositories": [{"key": key, "state": "open"}]}).encode()
            )
            found = ossrh.search_repositories(PROFILE)
            self.assertEqual(key, found["repositories"][0]["key"])
            req = opener.return_value.open.call_args.args[0]
            self.assertEqual("GET", req.get_method())
            self.assertEqual("Bearer " + base64.b64encode(b"user:secret").decode(),
                             req.get_header("Authorization"))
            self.assertIn("/manual/search/repositories?", req.full_url)
            self.assertIn("ip=any", req.full_url)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "portal.json"
            with self.assertRaisesRegex(ValueError, "automatic release is forbidden"):
                ossrh.stage_to_portal(PROFILE, REPO, output, publishing_type="automatic")

            calls = []

            def fake_manual(path, method="GET", query=None, timeout=60):
                calls.append((method, path, query))
                if path == "search/repositories":
                    return {"repositories": [{"key": key, "state": "open" if len(calls) == 1 else "closed",
                                              "portal_deployment_id": "dep-123"}]}
                return {"status": 200}

            with mock.patch.dict(ossrh.os.environ, {
                "CENTRAL_SONATYPE_TOKEN_USERNAME": "token-user-abc",
                "CENTRAL_SONATYPE_TOKEN_PASSWORD": "token-password-xyz",
            }), mock.patch.object(ossrh, "check_open") as checked, \
                 mock.patch.object(ossrh, "manual_request", side_effect=fake_manual):
                key_with_user = f"token-user-abc/any/{REPO}"
                calls.clear()

                def fake_manual_redacted(path, method="GET", query=None, timeout=60):
                    calls.append((method, path, query))
                    if path == "search/repositories":
                        return {"repositories": [{"key": key_with_user, "state": "open" if len(calls) == 1 else "closed",
                                                  "portal_deployment_id": "dep-123"}]}
                    return {"status": 200}

                with mock.patch.object(ossrh, "manual_request", side_effect=fake_manual_redacted), \
                     mock.patch.object(ossrh, "portal_deployment_status", return_value={
                         "deploymentId": "dep-123",
                         "deploymentState": "VALIDATED",
                         "purls": ["pkg:maven/org.eclipse.deeplearning4j/nd4j-api@1.0.0-rewrite-alpha"],
                     }):
                    result = ossrh.stage_to_portal(PROFILE, REPO, output)
            checked.assert_called_once_with(PROFILE, REPO)
            self.assertEqual(
                ("POST", "upload/repository/" + key_with_user, {"publishing_type": "user_managed"}),
                calls[1],
            )
            self.assertEqual("user_managed", result["publishingType"])
            self.assertEqual("dep-123", result["portalDeploymentId"])
            self.assertEqual("VALIDATED", result["portalStatus"]["deploymentState"])
            self.assertEqual(f"<redacted>/any/{REPO}", result["repositoryKey"])
            receipt_text = output.read_text(encoding="utf-8")
            self.assertNotIn("token-user-abc", receipt_text)
            self.assertNotIn("token-password-xyz", receipt_text)

        source = (WORKFLOWS / "build-deploy-cross-platform.yml").read_text()
        self.assertIn("Staging to Central Portal requires explicit dryRun=false", source)

    def test_stage_portal_fails_loudly_on_502_when_repo_stays_open(self):
        import io
        from urllib.error import HTTPError
        key = f"user/any/{REPO}"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failed-portal.json"

            def fake_manual(path, method="GET", query=None, timeout=60):
                if path == "search/repositories":
                    return {"repositories": [{"key": key, "state": "open", "portal_deployment_id": None}]}
                raise HTTPError("https://example.invalid", 502, "Bad Gateway", {}, io.BytesIO(b"origin_bad_gateway"))

            with mock.patch.object(ossrh, "check_open"), \
                 mock.patch.object(ossrh, "manual_request", side_effect=fake_manual):
                with self.assertRaisesRegex(RuntimeError, "Central Portal transfer failed"):
                    ossrh.stage_to_portal(PROFILE, REPO, output)
            self.assertTrue(output.is_file())
            written = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(502, written["uploadResponse"]["httpError"])
            self.assertIsNone(written["portalDeploymentId"])

    def test_status_report_combines_ossrh_portal_and_central_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "status.json"
            summary = Path(directory) / "summary.md"
            with mock.patch.dict(ossrh.os.environ, {
                "CENTRAL_SONATYPE_TOKEN_USERNAME": "secret-user",
                "CENTRAL_SONATYPE_TOKEN_PASSWORD": "secret-password",
            }), mock.patch.object(ossrh, "search_repositories", return_value={
                "repositories": [
                    {"key": f"secret-user/any/{REPO}", "state": "closed",
                     "portal_deployment_id": "dep-live", "warnings": []},
                ]
            }), mock.patch.object(ossrh, "request", return_value={
                "data": [{"repositoryId": REPO, "type": "closed", "transitioning": False}]
            }), mock.patch.object(ossrh, "portal_deployment_status", return_value={
                "deploymentId": "dep-live",
                "deploymentName": "org.eclipse.deeplearning4j",
                "deploymentState": "PUBLISHED",
                "purls": [
                    "pkg:maven/org.eclipse.deeplearning4j/nd4j-api@1.0.0-rewrite-alpha",
                    "pkg:maven/org.eclipse.deeplearning4j/nd4j-cuda-12.9@1.0.0-rewrite-alpha",
                ],
            }), mock.patch.object(ossrh, "check_maven_central_purls", return_value={
                "checked": 2, "live": 1, "pending": 1, "samples": [],
            }):
                report = ossrh.status_report(PROFILE, output, summary_path=summary)
            self.assertEqual(1, len(report["repositories"]))
            entry = report["repositories"][0]
            self.assertEqual("PUBLISHED", entry["portal"]["deploymentState"])
            self.assertEqual(["nd4j-api@1.0.0-rewrite-alpha"], entry["componentBreakdown"]["javaModules"])
            self.assertEqual(["nd4j-cuda-12.9@1.0.0-rewrite-alpha"], entry["componentBreakdown"]["nativeModules"])
            md = summary.read_text(encoding="utf-8")
            self.assertIn("dep-live", md)
            self.assertIn("PUBLISHED", md)
            self.assertIn("1/2 live", md)
            self.assertNotIn("secret-user", output.read_text(encoding="utf-8"))

    def test_summarize_repository_counts_artifacts_and_classifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "org/eclipse/deeplearning4j/nd4j-cuda-12.9/1.0.0-rewrite-alpha"
            base.mkdir(parents=True)
            (base / "nd4j-cuda-12.9-1.0.0-rewrite-alpha.pom").write_text("<project/>")
            (base / "nd4j-cuda-12.9-1.0.0-rewrite-alpha-linux-x86_64.jar").write_bytes(b"1234")
            (base / "nd4j-cuda-12.9-1.0.0-rewrite-alpha-linux-x86_64.jar.asc").write_text("sig")
            summary = ossrh.summarize_repository(root)
            self.assertEqual(3, summary["fileCount"])
            self.assertEqual(1, summary["artifactCount"])
            self.assertEqual(["linux-x86_64"], summary["artifacts"]["nd4j-cuda-12.9"]["classifiers"])

    def test_status_treats_post_publish_archived_purls_as_normal_and_flags_stub_jars(self):
        archived_portal = {
            "deploymentId": "dep-pub",
            "deploymentName": "org.eclipse.deeplearning4j (via OSSRH Staging API)",
            "deploymentState": "PUBLISHED",
            "purls": [],
            "errors": {"common": ["Deployment components info not found"]},
        }
        self.assertTrue(ossrh._is_post_publish_archived_info(archived_portal))
        report = {
            "stagingProfileId": PROFILE,
            "repositories": [{
                "repositoryId": REPO,
                "state": "closed",
                "transitioning": False,
                "portalDeploymentId": "dep-pub",
                "warnings": [],
                "portal": archived_portal,
            }],
            "releaseCentralMatrix": {
                "version": "1.0.0-rewrite-alpha",
                "total": 2,
                "live": 1,
                "stub": 1,
                "missing": 0,
                "rows": [
                    {"lane": "Core Java", "artifactId": "nd4j-api", "classifier": "(main)", "httpStatus": 200, "bytes": 1000000, "live": True, "stubWarning": False},
                    {"lane": "Tokenizers", "artifactId": "tokenizers-native", "classifier": "linux-x86_64", "httpStatus": 200, "bytes": 4582, "live": True, "stubWarning": True},
                ],
            },
        }
        md = ossrh.render_status_markdown(report)
        self.assertNotIn("validation error", md)
        self.assertIn("archived (published)", md)
        self.assertIn("STUB (<64KB!)", md)

    def test_prune_excluded_artifacts_removes_only_stub_tokenizers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for aid in ("nd4j-api", "libtokenizers", "tokenizers-native", "tokenizers-native-preset"):
                d = root / "org/eclipse/deeplearning4j" / aid / "1.0.0-rewrite-alpha"
                d.mkdir(parents=True)
                (d / f"{aid}-1.0.0-rewrite-alpha.pom").write_text("<project/>")
            removed = ossrh.prune_excluded_artifacts(
                root, ["libtokenizers", "tokenizers-native", "tokenizers-native-preset"]
            )
            self.assertEqual(["libtokenizers", "tokenizers-native", "tokenizers-native-preset"], removed)
            self.assertTrue((root / "org/eclipse/deeplearning4j/nd4j-api").is_dir())
            self.assertFalse((root / "org/eclipse/deeplearning4j/tokenizers-native").exists())
        java_wf = (WORKFLOWS / "java-hotfix-release.yml").read_text()
        self.assertIn("--exclude-artifacts libtokenizers,tokenizers-native-preset,tokenizers-native", java_wf)

    def test_keep_only_and_prune_published_artifacts_and_empty_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for aid in ("nd4j-vulkan", "nd4j-sdx", "nd4j-presets-common"):
                d = root / "org/eclipse/deeplearning4j" / aid / "1.0.0-rewrite-alpha"
                d.mkdir(parents=True)
                (d / f"{aid}-1.0.0-rewrite-alpha.pom").write_text("<project/>")
            removed = ossrh.keep_only_artifacts(root, ["nd4j-vulkan", "nd4j-presets-common"])
            self.assertEqual(["nd4j-sdx"], removed)
            self.assertFalse((root / "org/eclipse/deeplearning4j/nd4j-sdx").exists())

            def fake_head(url, timeout=15):
                if "/nd4j-presets-common/" in url:
                    return 200, 1234
                return 404, None

            with mock.patch.object(ossrh, "_head_url", side_effect=fake_head):
                pruned = ossrh.prune_published_artifacts(root)
            self.assertEqual(["nd4j-presets-common:1.0.0-rewrite-alpha"], pruned)
            self.assertFalse((root / "org/eclipse/deeplearning4j/nd4j-presets-common").exists())
            self.assertTrue((root / "org/eclipse/deeplearning4j/nd4j-vulkan").is_dir())

            # Empty repository skips Maven upload cleanly when allow_empty=True
            ossrh.prune_excluded_artifacts(root, ["nd4j-vulkan"])
            receipt_path = Path(directory) / "receipt.json"
            with mock.patch.object(ossrh, "check_open") as checked, \
                 mock.patch.object(ossrh, "sign_repository") as signed, \
                 mock.patch.object(ossrh.subprocess, "run") as run:
                ossrh.upload(root, PROFILE, REPO, receipt_path, allow_empty=True)
            checked.assert_called_once_with(PROFILE, REPO)
            signed.assert_not_called()
            run.assert_not_called()
            self.assertTrue(receipt_path.is_file())

        pub_wf = (WORKFLOWS / "publish-release-worker-artifacts.yml").read_text()
        self.assertIn("STAGING_EXCLUDE_ARTIFACTS: ${{ inputs.excludeArtifacts }}", pub_wf)
        self.assertIn("STAGING_ONLY_ARTIFACTS: ${{ inputs.onlyArtifacts }}", pub_wf)
        self.assertIn("STAGING_SKIP_PUBLISHED: ${{ inputs.skipPublished }}", pub_wf)
        cross_wf = (WORKFLOWS / "build-deploy-cross-platform.yml").read_text()
        self.assertIn("excludeArtifacts: ${{ fromJSON(inputs.staging || '{}').excludeArtifacts || '' }}", cross_wf)
        self.assertIn("onlyArtifacts: ${{ fromJSON(inputs.staging || '{}').onlyArtifacts || '' }}", cross_wf)
        self.assertIn("skipPublished: ${{ fromJSON(inputs.staging || '{}').skipPublished || 'false' }}", cross_wf)
        for mobile_wf in ("build-mobile-android-sdx.yml", "build-mobile-ios-sdx.yml"):
            text = (WORKFLOWS / mobile_wf).read_text()
            self.assertIn("STAGING_EXCLUDE_ARTIFACTS: ${{ inputs.excludeArtifacts }}", text)
            self.assertIn("STAGING_ONLY_ARTIFACTS: ${{ inputs.onlyArtifacts }}", text)
            self.assertIn("STAGING_SKIP_PUBLISHED: ${{ inputs.skipPublished }}", text)

    def test_upload_signs_before_pruning_published_parent_poms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            for aid in ("deeplearning4j", "nd4j-vulkan", "nd4j-sdx"):
                d = root / "org/eclipse/deeplearning4j" / aid / "1.0.0-rewrite-alpha"
                d.mkdir(parents=True)
                (d / f"{aid}-1.0.0-rewrite-alpha.pom").write_text("<project/>")
            receipt_path = Path(directory) / "receipt.json"
            events = []

            def fake_sign(repo, allow_classifier_only=False):
                # Parent POM must still be present during ancestry validation; excluded nd4j-sdx already gone.
                events.append((
                    "sign",
                    (repo / "org/eclipse/deeplearning4j/deeplearning4j").is_dir(),
                    (repo / "org/eclipse/deeplearning4j/nd4j-sdx").exists(),
                ))

            def fake_head(url, timeout=15):
                return (200, 500) if "/deeplearning4j/1.0.0-rewrite-alpha/" in url else (404, None)

            def fake_run(cmd, cwd=None, check=False):
                # Parent POM must be pruned BEFORE Maven uploads!
                events.append((
                    "mvn",
                    (root / "org/eclipse/deeplearning4j/deeplearning4j").exists(),
                    (root / "org/eclipse/deeplearning4j/nd4j-vulkan").is_dir(),
                ))

            with mock.patch.object(ossrh, "check_open"), \
                 mock.patch.object(ossrh, "sign_repository", side_effect=fake_sign), \
                 mock.patch.object(ossrh, "_head_url", side_effect=fake_head), \
                 mock.patch.object(ossrh.subprocess, "run", side_effect=fake_run):
                ossrh.upload(
                    root,
                    PROFILE,
                    REPO,
                    receipt_path,
                    allow_classifier_only=True,
                    exclude_artifacts=["nd4j-sdx"],
                    skip_published=True,
                )
            self.assertEqual([("sign", True, False), ("mvn", False, True)], events)

    def test_close_repository_uses_nexus_bulk_close_and_never_promotes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "close.json"
            calls = []

            def fake_request(path, payload=None, timeout=60):
                calls.append((path, payload))
                if path == "bulk/close":
                    return {"status": 201}
                return {"data": [{"repositoryId": REPO, "type": "closed", "transitioning": False}]}

            with mock.patch.object(ossrh, "check_open") as checked, \
                 mock.patch.object(ossrh, "request", side_effect=fake_request), \
                 mock.patch.object(ossrh, "search_repositories", return_value={"repositories": []}):
                result = ossrh.close_repository(PROFILE, REPO, output)
            checked.assert_called_once_with(PROFILE, REPO)
            self.assertEqual("bulk/close", calls[0][0])
            self.assertEqual([REPO], calls[0][1]["data"]["stagedRepositoryIds"])
            self.assertFalse(calls[0][1]["data"]["autoDropAfterRelease"])
            self.assertEqual("close", result["action"])

    def test_sign_repository_signs_and_checksums_zip_classifier_artifacts(self):
        from release.central import repository as image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sdx_dir = root / "org/eclipse/deeplearning4j/sdx-aot/1.0.0-rewrite-alpha"
            sdx_dir.mkdir(parents=True)
            android_zip = sdx_dir / "sdx-aot-1.0.0-rewrite-alpha-android-arm64.zip"
            ios_zip = sdx_dir / "sdx-aot-1.0.0-rewrite-alpha-ios-arm64-metal-xcframework.zip"
            android_zip.write_bytes(b"android-zip-payload")
            ios_zip.write_bytes(b"ios-zip-payload")

            def fake_gpg(command, **kwargs):
                out_index = command.index("--output") + 1
                Path(command[out_index]).write_text("fake-gpg-signature\n", encoding="ascii")

            with mock.patch.object(image.subprocess, "run", side_effect=fake_gpg):
                image.sign_repository(root, allow_classifier_only=True)

            for artifact in (android_zip, ios_zip):
                sig = Path(str(artifact) + ".asc")
                self.assertTrue(sig.is_file(), f"missing signature for {artifact.name}")
                for ext in (".md5", ".sha1", ".sha256", ".sha512"):
                    self.assertTrue(Path(str(artifact) + ext).is_file(), f"missing {ext} for {artifact.name}")
                    self.assertTrue(Path(str(sig) + ext).is_file(), f"missing {ext} for {sig.name}")

    def test_sign_repository_rejects_unsigned_unknown_artifact_suffix(self):
        from release.central import repository as image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comp = root / "org/eclipse/deeplearning4j/sdx-aot/1.0.0-rewrite-alpha"
            comp.mkdir(parents=True)
            pom = comp / "sdx-aot-1.0.0-rewrite-alpha.pom"
            pom.write_text(
                "<project><groupId>org.eclipse.deeplearning4j</groupId>"
                "<artifactId>sdx-aot</artifactId><version>1.0.0-rewrite-alpha</version>"
                "<packaging>pom</packaging><name>sdx-aot</name><description>d</description>"
                "<url>https://example.org</url><scm><connection>c</connection>"
                "<developerConnection>d</developerConnection><url>u</url></scm>"
                "<licenses><license><name>Apache</name><url>https://apache.org</url></license></licenses>"
                "<developers><developer><id>dev</id><name>Dev</name></developer></developers></project>",
                encoding="utf-8",
            )
            unknown = comp / "sdx-aot-1.0.0-rewrite-alpha-linux.tgz"
            unknown.write_bytes(b"unknown-archive")

            def fake_gpg(command, **kwargs):
                out_index = command.index("--output") + 1
                Path(command[out_index]).write_text("fake-gpg-signature\n", encoding="ascii")

            with mock.patch.object(image.subprocess, "run", side_effect=fake_gpg):
                with self.assertRaisesRegex(ValueError, "Unsigned or unchecksummed release artifacts"):
                    image.sign_repository(root)

    def test_publish_validated_deployments_publishes_only_validated_and_skips_published(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "publish-validated.json"
            published_calls = []
            states = {
                "dep-val": ["VALIDATED", "PUBLISHING"],
                "dep-pub": ["PUBLISHED"],
                "dep-fail": ["FAILED"],
            }

            def fake_status(dep_id):
                seq = states[dep_id]
                state = seq.pop(0) if len(seq) > 1 else seq[0]
                return {"deploymentId": dep_id, "deploymentState": state}

            def fake_publish(dep_id):
                published_calls.append(dep_id)
                return {"status": 204}

            with mock.patch.object(ossrh, "portal_deployment_status", side_effect=fake_status), \
                 mock.patch.object(ossrh, "portal_publish_deployment", side_effect=fake_publish):
                data = ossrh.publish_validated_deployments("dep-val,dep-pub", output)
            self.assertEqual(["dep-val"], published_calls)
            self.assertEqual(1, data["publishedCount"])
            self.assertEqual(1, data["skippedCount"])
            self.assertEqual(0, data["refusedCount"])

            with mock.patch.object(ossrh, "portal_deployment_status", side_effect=fake_status), \
                 mock.patch.object(ossrh, "portal_publish_deployment", side_effect=fake_publish):
                with self.assertRaisesRegex(RuntimeError, "1 refused"):
                    ossrh.publish_validated_deployments("dep-fail", output)
            self.assertEqual(["dep-val"], published_calls)


if __name__ == "__main__":
    unittest.main()
